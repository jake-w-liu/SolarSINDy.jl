using HTTP
using Dates
using Sockets

@testset "Realtime And Monitor" begin
    @testset "SWPC decoding preserves transport-owned bytes" begin
        body = """[{"time_tag":"2017-01-02T20:00:00","dst":-40},
                   {"time_tag":"2017-01-02T21:00:00","dst":-55}]"""
        bytes = collect(codeunits(body))
        getpage(url;kwargs...) = (;status=200,body=bytes)
        readpage() = SolarSINDy.fetch_swpc_dst(;http_get=getpage,max_retries=1)
        expected = ([DateTime(2017,1,2,20),DateTime(2017,1,2,21)],[-40.,-55.])
        @test readpage()==expected
        @test bytes==codeunits(body)
        @test readpage()==expected
        @test bytes==codeunits(body)
        duplicate = replace(body,"\"dst\":-40"=>"\"dst\":0,\"dst\":-40")
        bytes = collect(codeunits(duplicate))
        @test_throws ErrorException readpage()
        @test bytes==codeunits(duplicate)
    end

    @testset "Stale feeds cannot seed state, send alarms or write predictions" begin
        mktempdir() do tmp
            coef, ens = joinpath(tmp, "c.csv"), joinpath(tmp, "e.csv")
            write_table(coef, DataFrame(term=["Bs", "Dst_star"], coefficient=[-2., -.05]))
            write_table(ens, DataFrame(term=["Bs", "Dst_star"], inclusion_prob=[.95, .99],
                                       ci_025=[-2.2, -.06], ci_975=[-1.8, -.04]))
            now_utc = DateTime(2015, 3, 17, 12)
            function sample(last_hour, measured; levels=fill(-130., 4), missing=false)
                times = collect(last_hour-Hour(3):Hour(1):last_hour)
                wind = SolarWindData(collect(0.:3.), fill(400., 4), fill(missing ? NaN : 0., 4),
                                     zeros(4), fill(5., 4), fill(2., 4), levels, levels)
                # The propagated arrival time can lie in the future.
                return wind, times, measured+Minute(55), measured
            end
            function replay(sequence, cycles=length(sequence))
                sent = SolarSINDy.Alarm[]
                cfg = default_alarm_config(callback=a -> push!(sent, a))
                hours_requested, pauses = Int[], Int[]
                function fetch_wind(; hours, dst, propagate_l1_to_earth)
                    @test propagate_l1_to_earth
                    push!(hours_requested, hours)
                    next = sequence[length(hours_requested)]
                    next isa Exception && throw(next)
                    return next
                end
                path = tempname(tmp)
                run_monitor(; coefficients_csv=coef, ensemble_csv=ens, alarm_config=cfg,
                            clock=() -> now_utc, fetch_wind, fetch_dst=() -> (DateTime[], Float64[]),
                            pause=s -> push!(pauses, s), forecast_horizon_hr=3, max_cycles=cycles,
                            display=false, log_file=path)
                return sent, isfile(path) ? readlines(path) : String[], hours_requested, pauses
            end
            stale = sample(now_utc-Hour(10), now_utc-Hour(10))
            boundary = sample(now_utc-Hour(3), now_utc-Hour(3))
            future = sample(now_utc+Hour(1), now_utc+Second(1))
            gap = sample(now_utc-Hour(4), now_utc)
            silent = sample(now_utc-Hour(1), now_utc; missing=true)
            fresh = sample(now_utc-Hour(1), now_utc-Minute(1))
            bad = [stale, boundary, future, gap, silent]
            sent, lines, hours, waits = replay(bad)
            @test isempty(sent) && isempty(lines)
            @test hours == fill(48, 5)
            @test waits == fill(300, 4)
            # Nothing from the bad startup should suppress the first good alert.
            sent, lines, hours, waits = replay([bad; fresh; stale; fresh])
            @test length(sent) == 4
            @test length(lines) == 1 && startswith(only(lines), "2015-03-17 11:00,")
            @test hours == [fill(48, 6); 6; 6]
            @test waits == fill(300, 7)
            # A later arrival bin must not get through on an old measurement.
            # An earlier bin with a recent measurement must not rewind the model.
            quiet = sample(now_utc-Hour(1), now_utc-Minute(2); levels=zeros(4))
            advanced = sample(now_utc, now_utc-Hour(4))
            earlier = sample(now_utc-Hour(2), now_utc-Minute(1))
            sent, lines, _, _ = replay([quiet, advanced, earlier])
            @test isempty(sent) && length(lines) == 1
            sent, lines, _, _ = replay([quiet, advanced, earlier, sample(now_utc, now_utc)])
            @test length(sent) == 4 && length(lines) == 2
            @test startswith(last(lines), "2015-03-17 12:00,")
            # Exhausted startup retries must leave the next poll able to warm.
            failure = ErrorException("upstream outage")
            sent, lines, hours, waits = replay(Any[failure, failure, failure, fresh], 2)
            @test length(sent) == 4 && length(lines) == 1
            @test hours == fill(48, 4) && waits == [10, 10, 300]
            @test !SolarSINDy._monitor_data_stale(Millisecond(499), 0.5/3600)
            @test SolarSINDy._monitor_data_stale(Millisecond(500), 0.5/3600)
        end
    end

    @testset "Direct SWPC queries respect transfer and attempt limits" begin
        payload = """[{"time_tag":"2017-01-02T20:00:00","dst":-40},
                      {"time_tag":"2017-01-02T21:00:00","dst":-55}]"""
        signature = ([DateTime(2017,1,2,20),DateTime(2017,1,2,21)],[-40.,-55.])
        cap = 16*1024*1024
        padded(n) = payload * repeat(" ",n-ncodeunits(payload))
        opts = Ref{Any}(nothing)
        function getbytes(url;kw...)
            opts[] = keys(kw)
            if haskey(kw,:request_timeout)
                @test kw[:request_timeout]==60
                @test !kw[:cookies] && !kw[:redirect] && iszero(kw[:retries])
                @test length(kw[:response_stream])==kw[:max_decompressed_size]==cap
            end
            (;status=200,body=codeunits(payload))
        end
        @test fetch_swpc_dst(;http_get=getbytes,max_retries=1)==signature
        @test all(in(opts[]),(:request_timeout,:response_stream,:redirect,:cookies,:max_decompressed_size))
        bytes = padded(cap)
        @test ncodeunits(bytes)==cap
        exact(url;kw...) = (;status=200,body=bytes)
        @test fetch_swpc_dst(;http_get=exact,max_retries=1)==signature
        bad = collect(codeunits(payload))
        insert!(bad,4,0xff)
        invalid(url;kw...) = (;status=200,body=bad)
        @test_throws ErrorException fetch_swpc_dst(;http_get=invalid,max_retries=1)
        @test bad[4]==0xff
        bytes = padded(cap+1)
        @test ncodeunits(bytes)==cap+1
        for transport in (bytes,collect(codeunits(bytes)))
            answer(url;kw...) = (;status=200,body=transport)
            @test_throws ErrorException fetch_swpc_dst(;http_get=answer,max_retries=1)
        end
        # A followed redirect is a second HTTP request even if there is
        # only one attempt. This local server must never see that request.
        seen = Threads.Atomic{Int}(0)
        function handle(request)
            n=Threads.atomic_add!(seen,1)+1
            if n==1
                return HTTP.Response(302,["Location"=>"/alternate"],"moved")
            end
            HTTP.Response(200,n==3 ? bytes : payload)
        end
        svc=HTTP.serve!(handle,"127.0.0.1",0;verbose=false)
        try
            url="http://127.0.0.1:$(HTTP.port(svc))/data"
            @test_throws ErrorException fetch_swpc_dst(;url,max_retries=1)
            @test seen[]==1
            @test fetch_swpc_dst(;url,max_retries=1)==signature
            @test_throws ErrorException fetch_swpc_dst(;url,max_retries=1)
            @test seen[]==3
        finally
            close(svc)
        end
    end

    @testset "Invalid magnitudes and UTC clocks cannot seed an observed field" begin
        base=(active=true,overall_quality=0,bx_gsm=2.,by_gsm=-3.,bz_gsm=-6.,bt=8.)
        function decode(rows)
            body=SolarSINDy.JSON.json([merge(r,(time_tag=string(DateTime(2016,3,1)+Minute(i)),))
                            for (i,r) in pairs(rows)])
            getrows(url;kw...)=(;status=200,body)
            fetch_swpc_mag(;http_get=getrows,max_retries=1)
        end
        broken = Any[merge(base,z) for z in ((bt=-8.,),(bt=501.,),(bt=9999.,),
                (bt=0.,bz_gsm=-.1,bx_gsm=0.,by_gsm=0.),(bx_gsm=-9999.,),
                (by_gsm=1001.,),(bt="unreadable",),(bx_gsm=true,))]
        result=decode([base;broken;merge(base,(bt=nothing,bx_gsm=nothing))])
        @test result.time_tag==[DateTime(2016,3,1,0,1),DateTime(2016,3,1,0,length(broken)+2)]
        @test result.bz_gsm==[-6.,-6.]
        @test_throws ErrorException decode(broken)
        for s in ("0000-01-01T00:00:00","2016-02-29T24:00:00.001Z","2016-02-29T24:00:00",
                  "9999-12-31T24:00:00","2016-02-29T00:60:00","2016-02-29T23:59:60")
            @test isnothing(SolarSINDy._parse_swpc_time(s))
        end
        @test SolarSINDy._parse_swpc_time("2016-02-29T23:59:59.999Z")==DateTime(2016,2,29,23,59,59,999)
    end

    @testset "Outer retry limits bound actual HTTP requests" begin
        requests = Threads.Atomic{Int}(0)
        success_at = Ref(typemax(Int))
        body = """[{"time_tag":"2026-01-01T00:00:00","active":true,"proton_speed":400,"proton_density":5},
                   {"time_tag":"2026-01-01T00:01:00","active":true,"proton_speed":401,"proton_density":5}]"""
        server = HTTP.serve!((request -> begin
            count = Threads.atomic_add!(requests, 1) + 1
            count >= success_at[] ? HTTP.Response(200, body) : HTTP.Response(503)
        end), "127.0.0.1", 0; verbose=false)
        port = HTTP.port(server)
        try
            @test_throws ErrorException fetch_swpc_plasma(; url="http://127.0.0.1:$port/wind",
                max_retries=3, retry_delay_sec=0)
            @test requests[] == 3
            requests[] = 0; success_at[] = 2
            result = fetch_swpc_plasma(; url="http://127.0.0.1:$port/wind",
                max_retries=3, retry_delay_sec=0)
            @test requests[] == 2
            @test result.speed == [400.0, 401.0]
        finally
            close(server)
        end
    end

    @testset "Dst refresh retains the last successful feed" begin
        refreshed = ([DateTime(2026, 1, 1)], [-40.0])
        current = SolarSINDy._refresh_dst_feed(nothing, () -> refreshed)
        @test current === refreshed
        failures = Ref(0)
        current = @test_logs (:warn, r"Kyoto Dst is unavailable") SolarSINDy._refresh_dst_feed(current, () -> error("transient"); failures)
        @test current === refreshed && failures[] == 1
        @test_logs foreach(_ -> SolarSINDy._refresh_dst_feed(current, () -> error("transient"); failures), 2:9)
        @test_logs (:warn, r"Kyoto Dst is unavailable") SolarSINDy._refresh_dst_feed(current, () -> error("transient"); failures)
        @test SolarSINDy._refresh_dst_feed(current, () -> refreshed; failures) === refreshed && failures[] == 0
        @test SolarSINDy._refresh_dst_feed(current, () -> (DateTime[], Float64[])) === refreshed
        @test SolarSINDy._refresh_dst_feed(current, () -> ([DateTime(2025)], [-8.])) === refreshed
        @test SolarSINDy._refresh_dst_feed(current, () -> (current[1], [NaN])) === refreshed
        revised = (current[1], [-41.])
        @test SolarSINDy._refresh_dst_feed(current, () -> revised) === revised
        @test_throws InterruptException SolarSINDy._refresh_dst_feed(
            current, () -> throw(InterruptException()),
        )
    end

    @testset "NUL bytes after the end of a file cost nothing" begin
        page = """[{"time_tag":"2015-03-17T01:00:00","dst":-40},{"time_tag":"2015-03-17T02:00:00","dst":-60}]"""
        answer(body) = (url; kwargs...) -> (; status=200, body)
        expected = ([DateTime(2015, 3, 17, 1), DateTime(2015, 3, 17, 2)], [-40., -60.])
        for padding in ("", "\0"^406, "\n\0\0"), body in (page * padding, collect(codeunits(page * padding)))
            @test fetch_swpc_dst(; http_get=answer(body), max_retries=1) == expected
        end
        @test_throws "Failed to fetch" fetch_swpc_dst(; http_get=answer(page[1:end-3] * "\0"), max_retries=1)
    end

    @testset "A contradictory Kyoto hour costs only this hour" begin
        row(h, v) = Dict{Symbol,Any}(:time_tag => string(DateTime(2015, 3, 17, h)), :dst => v)
        rows = SolarSINDy._swpc_dst_rows
        for list in ([row(1,-20), row(2,-220), row(1,-21), row(2,-220)], [row(1,-21), row(1,-20), row(1,-21), row(2,-220)])
            empty!(SolarSINDy.LAST_NOTICE)
            @test ([DateTime(2015, 3, 17, 2)], [-220.]) == @test_logs (:warn, r"two different values") rows(list)
        end
        @test_logs rows([row(1,-20), row(1,-21), row(2,-220)])             # the same notice comes once an hour
        @test_throws "no valid measurements" rows([row(1,-20), row(1,-21)])
        # A page that is kept as evidence must be free of contradictions.
        @test_throws "conflicting" rows([row(1,-20), row(1,-21), row(2,-220)]; require_hour_starts=true)
    end

    @testset "A gap in the wind does not end a storm, and a restart adds no second line" begin
        lib = build_minimal_library(); ξ = [0., 0., 0.]
        init(t, d) = ForecastState(t, d, lib, ξ, repeat(ξ', 5), 1., ForecastResult[])
        t0 = DateTime(2015, 3, 17); times = collect(t0:Hour(1):t0+Hour(9))
        function wind(dst; gap=3:7)
            v = fill(500., 10); v[gap] .= NaN
            SolarWindData(collect(0.:9.), v, fill(-10., 10), zeros(10), fill(5., 10), fill(2., 10), copy(dst), dst)
        end
        start(dst; gap=3:7, previous=nothing) = redirect_stdout(devnull) do
            SolarSINDy._warmup_and_init_monitor(init, wind(dst; gap), times; history_cap=10, previous)
        end
        known(pairs...) = (d = fill(NaN, 10); foreach(((i, v),) -> d[i] = v, pairs); d)
        # Kyoto went on during the gap: its newest value before the wind returned counts. At most six hours old.
        state, r, seen = start(known(1 => -60., 2 => -150., 5 => -220.))
        @test state.dst_current == -220. && seen == times[5] && state.t_current == times[10] && r.dst_predicted == -220.
        @test start(known(2 => -150.))[1].dst_current == -150.
        @test start(known(1 => -150.))[1].dst_current == 0.                  # seven hours
        @test start(known(5 => -220., 9 => -180.))[1].dst_current == -180.   # an observation after the gap is better
        # Without an observation the last estimate of the monitor counts.
        before = init(times[3], -200.)
        state, _, seen = start(known(); previous=before)
        @test state.dst_current == -200. && seen === nothing
        @test start(known(5 => -220.); previous=before)[1].dst_current == -220.
        @test start(known(); previous=init(t0, -200.))[1].dst_current == 0.
        mktempdir() do tmp
            path = joinpath(tmp, "monitor.log"); steady = wind(fill(-30., 10); gap=1:0)
            poll(cycles) = redirect_stdout(devnull) do
                SolarSINDy._run_monitor(init; fetch_wind=(; kw...) -> (steady, times, times[end], times[end]), clock=() -> times[end] + Hour(1), fetch_dst=() -> (times, fill(-30., 10)),
                                        alarm_config=AlarmConfig(default_alarm_config().thresholds, true, a -> nothing, 6), max_cycles=cycles, display=false, forecast_horizon_hr=0, pause=x -> nothing, log_file=path)
            end
            poll(2); poll(1)
            @test readlines(path) == ["2015-03-17 09:00,-30.0,-30.0,-30.0"]
            write(path, "2015-03-17 08:00,-31.0,-31.0,-31.0\n"); poll(1)
            @test length(readlines(path)) == 2
            write(path, "unreadable\n"); poll(1)
            @test length(readlines(path)) == 2
        end
    end

    @testset "Raw field components must fit the reported magnitude" begin
        t = DateTime(2016, 3, 1)
        base = (active=true, overall_quality=0, bx_gsm=0., by_gsm=1., bz_gsm=-6., bt=6.1)
        function observed(rows)
            body = SolarSINDy.JSON.json([merge(r,(time_tag=string(t+Minute(i-1)),)) for (i,r) in pairs(rows)])
            fetch_swpc_mag(; http_get=(url; kw...) -> (; status=200, body), max_retries=1)
        end
        damaged = [merge(base, x) for x in ((bz_gsm=-85.,), (bz_gsm=-999.,), (bt=0.,),
                     (bx_gsm=5.5,by_gsm=5.5), (bx_gsm=nothing,bz_gsm=-9.),
                     (bt=nothing,bz_gsm=-999.))]
        @test_throws ErrorException observed(damaged)
        rows = Any[base for _ in 1:61]
        rows[20] = damaged[2]
        mag = observed(rows)
        @test nrow(mag)==60 && all(==(-6.),mag.bz_gsm)
        @test t+Minute(19) ∉ mag.time_tag
        # A large coherent field, a short vector mean and history with
        # no total field or transverse components must remain usable.
        accepted = [merge(base,x) for x in ((by_gsm=50.,bz_gsm=-120.,bt=130.),
                    (by_gsm=0.,bz_gsm=-500.,bt=500.), (bt=55.,),
                    (bt=nothing,), (bx_gsm=nothing,by_gsm=nothing,bt=nothing))]
        data = observed(accepted)
        @test data.bz_gsm==[-120.,-500.,-6.,-6.,-6.]
        @test isnan(data.bt[end]) && isnan(data.bx_gsm[end]) && isnan(data.by_gsm[end])
    end

    @testset "Ambiguous observations cannot be resolved by page order" begin
        t = DateTime(2016, 3, 1)
        answer(body) = (url; kwargs...) -> (; status=200, body)
        for fetch in (fetch_swpc_mag, fetch_swpc_plasma, fetch_swpc_dst)
            text = """[{"time_tag":"2016-03-01T00:00:00","active":false,"active":true,
                       "proton_speed":410,"proton_density":4,"bz_gsm":-10,"dst":-31},null]"""
            @test_throws ErrorException fetch(; http_get=answer(text), max_retries=1)
        end
        row(x) = (time_tag=string(t),dst=x)
        for values in ([-10.,-188.,-10.],[-188.,-10.,-188.])
            getter = answer(SolarSINDy.JSON.json(row.(values)))
            @test_throws ErrorException fetch_swpc_dst(; http_get=getter, max_retries=1)
            lookup = SolarSINDy._hourly_dst_lookup([t,t,t,t+Hour(1)],[values; -15.])
            @test lookup==Dict(t+Hour(1)=>-15.)
        end
        repeated = answer(SolarSINDy.JSON.json([row(-6),row(-6)]))
        @test fetch_swpc_dst(; http_get=repeated, max_retries=1)==([t],[-6.])
    end

    @testset "Hourly Dst support at the forecast boundary" begin
        t = DateTime(2016, 1, 1)
        good = [-3000.,nextfloat(-3000.),-1000.,-999.,-998.,-4.,-4.,prevfloat(500.),500.]
        bad = [prevfloat(-3000.),nextfloat(500.),-8999.,8999.,9999.]
        vals = [good; bad]
        ts = [t + Hour(i-1) for i in eachindex(vals)]
        body = SolarSINDy.JSON.json([(time_tag=string(ti),dst=v) for (ti,v) in zip(ts,vals)])
        fetch = (url; kwargs...) -> (; status=200, body)
        @test fetch_swpc_dst(; http_get=fetch, max_retries=1)==(ts[eachindex(good)],good)
        @test SolarSINDy._hourly_dst_lookup(ts,vals)==Dict(zip(ts,good))
        @test isempty(SolarSINDy._hourly_dst_lookup(ts[1:5],Any[missing,false,NaN,Inf,nothing]))
    end

    @testset "Repeated RTSW minutes cannot satisfy coverage" begin
        t = DateTime(2017,3,17,23)
        p(t) = (time_tag=string(t),source="ACE",active=true,overall_quality=0,
                proton_speed=410.,proton_density=8.)
        m(t) = (time_tag=string(t),source="ACE",active=true,overall_quality=0,
                bx_gsm=0.,by_gsm=1.,bz_gsm=-5.,bt=5.1)
        getter(v) = (url; kwargs...) -> (; status=200,body=SolarSINDy.JSON.json(v))
        readp(raw) = fetch_swpc_plasma(; http_get=getter(raw),max_retries=1)
        readm(raw) = fetch_swpc_mag(; http_get=getter(raw),max_retries=1)
        repeated = [t+Millisecond(59_999); [t+Millisecond(i) for i in 20:-1:1]]
        times = [repeated; t+Hour(1); t+Hour(1)+Minute(1)]
        plasma = readp(p.(times))
        mag = readm(m.(times))
        @test plasma.time_tag == mag.time_tag == times[end-2:end]
        @test_throws ArgumentError fetch_realtime_solar_wind(; hours=1,plasma,mag)
        # Nine more genuine UTC minutes complete ten, including a
        # subsecond reading next to the next minute's boundary.
        ts = [repeated; [t+Minute(i) for i in 1:9]; t+Hour(1)]
        plasma = readp(p.(ts))
        mag = readm(m.(ts))
        wind = first(fetch_realtime_solar_wind(; hours=1,plasma,mag))
        @test only(wind.V) == 410. && only(wind.Bz) == -5.
        bad = m.(ts)
        bad[2] = merge(bad[2],(bz_gsm=5.,))
        @test nrow(readm(bad)) == 10
        @test_throws ArgumentError fetch_realtime_solar_wind(; hours=1,plasma,mag=readm(bad))

        # The same physical zero can be encoded with either sign. One
        # genuine disagreement must still remove the entire minute.
        clocks = [t+Minute(i) for i in 0:9]
        push!(clocks,t+Hour(1))
        zero_mag = m.(clocks)
        zero_plasma = [merge(p(u),(;proton_density=0.)) for u in clocks]
        negative_mag = merge(first(zero_mag),(;bx_gsm=-0.))
        negative_plasma = merge(first(zero_plasma),(;proton_density=-0.))
        for order in (identity,reverse)
            f = readm(order([zero_mag;negative_mag]))
            w = readp(order([zero_plasma;negative_plasma]))
            @test f.time_tag == w.time_tag == clocks
            @test isequal(first(f.bx_gsm),0.) && isequal(first(w.density),0.)
            data = first(fetch_realtime_solar_wind(; hours=1,plasma=w,mag=f))
            @test only(data.Bz)== -5. && iszero(only(data.Pdyn))
            changed = merge(negative_mag,(;by_gsm=1.01))
            @test readm(order([zero_mag;negative_mag;changed])).time_tag == clocks[2:end]
        end
        same = readm(zero_mag)
        item = same[[1],:]
        item.bx_gsm[1] = -0.
        wire = vcat(item,same)
        @test isequal(SolarSINDy._ordered_measurements(wire),same)
        @test signbit(first(wire.bx_gsm))
    end

    @testset "HTTP success with unusable measurements still retries" begin
        good = """[{"time_tag":"2019-01-01T00:01:00","active":true,"overall_quality":0,
                     "bz_gsm":-4,"proton_speed":430,"proton_density":5},
                    {"time_tag":"2019-01-01T00:00:00","active":true,"overall_quality":1,
                     "bz_gsm":-50,"proton_speed":950,"proton_density":30}]"""
        for fetch in (fetch_swpc_mag, fetch_swpc_plasma)
            calls = String[]
            function answer(url; kwargs...)
                push!(calls, url)
                (; status=200, body=url == "mirror" ? good : "[{},{}]")
            end
            result = fetch(; url="primary", fallback_url="mirror", http_get=answer,
                           max_retries=2, retry_delay_sec=0)
            @test calls == ["primary", "primary", "mirror"]
            @test result.time_tag == [DateTime(2019, 1, 1, 0, 1)]
            @test_throws ArgumentError fetch(; http_get=answer, retry_delay_sec=NaN)
            @test length(calls) == 3
        end
        n = Ref(0)
        function dst_answer(url; kwargs...)
            n[] += 1
            bad = """[{"time_tag":"2019-01-01T00:00:00","dst":9999},null]"""
            ok = """[null,0,{"time_tag":"2019-01-01T00:00:00","dst":-25}]"""
            return (; status=200, body=n[] == 1 ? bad : ok)
        end
        @test fetch_swpc_dst(; http_get=dst_answer, max_retries=2, retry_delay_sec=0) ==
              ([DateTime(2019)], [-25.])
        @test n[] == 2
        @test_throws ErrorException fetch_swpc_dst(; http_get=(u; kw...) -> (; status=200, body="[{},{}]"),
                                                   max_retries=1)
    end

    @testset "Duplicate or reversed samples cannot change hourly coverage or transit" begin
        t = DateTime(2019)
        function inputs(times)
            n = length(times)
            return (DataFrame(time_tag=times, speed=fill(400., n), density=fill(4., n)),
                    DataFrame(time_tag=times, bz_gsm=fill(-20., n), by_gsm=fill(-2., n)))
        end
        # A repeated packet cannot meet the ten-sample coverage threshold.
        p, m = inputs(vcat(fill(t, 10), t + Hour(1)))
        @test_throws ArgumentError fetch_realtime_solar_wind(; plasma=p, mag=m)
        p, m = inputs([t+Minute(i) for i in 0:10:180])
        p.speed[2:2:end] .= 1000.
        m.bz_gsm .= 1:nrow(m)
        run(x, y) = fetch_realtime_solar_wind(; plasma=x, mag=y, min_hourly_samples=1,
                                             propagate_l1_to_earth=true)
        a = run(p, m)
        @test a[1].Bz == [3., 5.5, 11.5, 15.75]  # 62.5 or 25 minutes to Earth
        for (x, y) in ((p, reverse(m)), (reverse(p), m), (vcat(p, p[1:3, :]), vcat(m, m[8:10, :])))
            before = (copy(x), copy(y))
            b = run(x, y)
            @test isequal(b[1].Bz, a[1].Bz) && isequal(b[1].V, a[1].V) && b[2:end] == a[2:end]
            @test isequal(before, (x, y))
        end
        # Two disagreeing readings with one timestamp have no unique value.
        conflicting = vcat(m, m[2:2, :])
        conflicting.bz_gsm[end] = -99.
        @test isequal(run(p, conflicting)[1].Bz, run(p, m[Not(2), :])[1].Bz)
    end

    @testset "A/B: fetch_realtime_solar_wind performs hourly averaging and interpolation" begin
        plasma = DataFrame(
            time_tag = [
                DateTime(2026, 1, 1, 0, 0, 0),
                DateTime(2026, 1, 1, 0, 30, 0),
                DateTime(2026, 1, 1, 2, 15, 0),
                DateTime(2026, 1, 1, 2, 45, 0),
                DateTime(2026, 1, 1, 3, 0, 0),
            ],
            density = [5.0, 7.0, 9.0, 11.0, 11.0],
            speed = [400.0, 420.0, 440.0, 460.0, 460.0],
            temperature = [1.0e5, 1.1e5, 1.2e5, 1.3e5, 1.3e5],
        )
        mag = DataFrame(
            time_tag = [
                DateTime(2026, 1, 1, 0, 0, 0),
                DateTime(2026, 1, 1, 0, 30, 0),
                DateTime(2026, 1, 1, 2, 15, 0),
                DateTime(2026, 1, 1, 2, 45, 0),
                DateTime(2026, 1, 1, 3, 0, 0),
            ],
            bx_gsm = [1.0, 1.0, 1.0, 1.0, 1.0],
            by_gsm = [2.0, 4.0, 8.0, 10.0, 10.0],
            bz_gsm = [-3.0, -5.0, -7.0, -9.0, -9.0],
            bt = [3.7, 6.4, 10.7, 13.5, 13.5],
        )

        # Coarse synthetic fixture (2 samples/hour): opt out of the 1-min-cadence
        # coverage gate so this test exercises the averaging/interpolation path.
        swd, tags, t_fresh = fetch_realtime_solar_wind(hours=3; plasma=plasma, mag=mag,
                                                       min_hourly_samples=1)

        @test length(tags) == 3
        # Freshness anchor is the newest actual common sample (03:00), not the last hour-floored
        # bin start (02:00) — the monitor uses this so a live feed is not falsely flagged STALE.
        @test t_fresh == DateTime(2026, 1, 1, 3, 0, 0)
        @test tags[end] == DateTime(2026, 1, 1, 2, 0, 0)
        @test swd.t == [0.0, 1.0, 2.0]
        @test swd.V[1] ≈ 410.0 atol=1e-12
        @test swd.n[1] ≈ 6.0 atol=1e-12
        @test swd.Bz[1] ≈ -4.0 atol=1e-12
        @test swd.By[1] ≈ 3.0 atol=1e-12
        @test swd.V[2] ≈ 430.0 atol=1e-12  # One missing bin linearly interpolated between 410 and 450.
        @test swd.n[2] ≈ 8.0 atol=1e-12
        @test swd.Bz[2] ≈ -6.0 atol=1e-12
        @test swd.V[3] ≈ 450.0 atol=1e-12
        @test swd.Pdyn[1] ≈ 1.6726e-6 * 6.0 * 410.0^2 atol=1e-12
        @test all(isnan, swd.Dst_star)
    end

    @testset "INGEST-01: one-pass hourly aggregation matches the mask oracle" begin
        t0 = DateTime(2026, 1, 1)
        times = [
            t0 + Hour(1) + Minute(45), # deliberately unsorted
            t0 - Minute(1),            # before the retained window
            t0 + Minute(10),
            t0 + Hour(3),              # right edge is excluded
            t0 + Minute(50),
            t0 + Hour(1),
            t0 + Hour(2) + Minute(10),
            t0 + Hour(1) + Minute(20),
        ]
        x = [9.0, 999.0, 1.0, 111.0, 3.0, 5.0, Inf, 7.0]
        y = [8.0, 999.0, NaN, 111.0, 4.0, 6.0, 10.0, 2.0]
        min_samples = 2

        function mask_oracle(values)
            return [begin
                left = t0 + Hour(i - 1)
                right = left + Hour(1)
                selected = [Float64(values[j]) for j in eachindex(times)
                            if left <= times[j] < right && isfinite(values[j])]
                length(selected) >= min_samples ? mean(selected) : NaN
            end for i in 1:3]
        end

        actual_x = fill(NaN, 3)
        actual_y = fill(NaN, 3)
        SolarSINDy._hourly_means!(actual_x, actual_y, times, x, y, t0, min_samples)
        expected_x = mask_oracle(x)
        expected_y = mask_oracle(y)
        @test all(isequal.(actual_x, expected_x))
        @test all(isequal.(actual_y, expected_y))
    end

    @testset "A/D: RTSW named-key parsers retry truncated JSON, keep active source, guard schema" begin
        # Captured-sample payloads matching the live NOAA SWPC RTSW products (arrays of OBJECTS
        # with named keys). Each time_tag carries an active primary (SOLAR1) and an inactive
        # secondary (ACE); the parser must keep only the active, physically-valid rows.
        plasma_calls = Ref(0)
        function flaky_plasma_get(url; kwargs...)
            plasma_calls[] += 1
            @test kwargs[:retries] == 0
            if plasma_calls[] == 1
                return (; status=200, body="""[{"time_tag":"2026-01-01T00:00:00",""")  # truncated
            end
            return (; status=200, body="""
                [{"time_tag":"2026-01-01T00:01:00","active":true,"source":"SOLAR1",
                  "proton_speed":610.0,"proton_density":5.5,"proton_temperature":500000},
                 {"time_tag":"2026-01-01T00:01:00","active":false,"source":"ACE",
                  "proton_speed":123.0,"proton_density":99.0,"proton_temperature":1.0},
                 {"time_tag":"2026-01-01T00:00:00","active":true,"source":"SOLAR1",
                  "proton_speed":600.0,"proton_density":5.0,"proton_temperature":490000},
                 {"time_tag":"2026-01-01T00:02:00","active":true,"source":"SOLAR1",
                  "proton_speed":null,"proton_density":6.0,"proton_temperature":null}]
                """)
        end

        plasma_df = fetch_swpc_plasma(;
            http_get=flaky_plasma_get,
            max_retries=2,
            retry_delay_sec=0,
        )
        @test plasma_calls[] == 2
        # Only the two active rows with finite speed AND density survive (the null-speed row and the
        # inactive ACE row are dropped), and the frame is sorted ascending by time_tag.
        @test plasma_df.speed == [600.0, 610.0]
        @test plasma_df.density == [5.0, 5.5]
        @test 123.0 ∉ plasma_df.speed        # the inactive ACE source never masquerades as primary

        # NOAA's live RTSW endpoint occasionally serializes missing measurements as bare NaN
        # rather than standard-JSON null. The transport must accept the feed, while the existing
        # field guards drop a row whose required speed is non-finite and retain NaN only for the
        # optional temperature field.
        nonfinite_get(url; kwargs...) = (; status=200, body="""
            [{"time_tag":"2026-01-01T00:00:00","active":true,"source":"SOLAR1",
              "proton_speed":400.0,"proton_density":5.0,"proton_temperature":NaN},
             {"time_tag":"2026-01-01T00:01:00","active":true,"source":"SOLAR1",
              "proton_speed":NaN,"proton_density":6.0,"proton_temperature":500000},
             {"time_tag":"2026-01-01T00:02:00","active":true,"source":"SOLAR1",
              "proton_speed":410.0,"proton_density":5.5,"proton_temperature":510000}]
            """)
        nonfinite_df = fetch_swpc_plasma(;
            http_get=nonfinite_get,
            max_retries=1,
            retry_delay_sec=0,
        )
        @test nonfinite_df.speed == [400.0, 410.0]
        @test nonfinite_df.density == [5.0, 5.5]
        @test isnan(nonfinite_df.temperature[1])

        function mag_get(url; kwargs...)
            return (; status=200, body="""
                [{"time_tag":"2026-01-01T00:00:00","active":true,"source":"SOLAR1",
                  "bt":8.31,"bx_gsm":1.0,"by_gsm":2.0,"bz_gsm":-8.0},
                 {"time_tag":"2026-01-01T00:00:00","active":false,"source":"ACE",
                  "bt":77.0,"bx_gsm":9.0,"by_gsm":9.0,"bz_gsm":-1.0}]
                """)
        end

        mag_df = fetch_swpc_mag(; http_get=mag_get)
        @test mag_df.bz_gsm == [-8.0]
        @test mag_df.bt == [8.31]
        @test mag_df.by_gsm == [2.0]
        @test mag_df.bt != [77.0]      # the inactive ACE record is not selected
    end

    @testset "C2: fetch_swpc_dst parses feed and Dst anchoring populates Dst*" begin
        @test SolarSINDy._parse_swpc_time("2026-01-01T00:00:00.1Z") ==
              DateTime(2026, 1, 1, 0, 0, 0, 100)
        @test SolarSINDy._parse_swpc_time("2026-01-01 00:00:00.123456") ==
              DateTime(2026, 1, 1, 0, 0, 0, 123)
        @test SolarSINDy._parse_swpc_time("2026-01-01T00:00:00.123garbage") === nothing
        @test SolarSINDy._parse_swpc_time("2026-01-01T00:00:00.123+08:00") === nothing

        # The live Kyoto Dst product is an array of OBJECTS with ISO-8601 (`T`) timestamps
        # and numeric dst — NOT the header + array-of-arrays format of the plasma/mag feeds.
        # This mock matches the real feed so the parser is actually guarded against it.
        function dst_get(url; kwargs...)
            return (; status=200, body="""
                [{"time_tag":"2026-01-01T00:00:00","dst":-40},
                 {"time_tag":"2026-01-01T01:00:00","dst":-55}]
                """)
        end
        times, dst = fetch_swpc_dst(; http_get=dst_get)
        @test times == [DateTime(2026, 1, 1, 0), DateTime(2026, 1, 1, 1)]
        @test dst == [-40.0, -55.0]

        # A legacy array-of-arrays form (with header, space-separated time) is still tolerated.
        legacy_get(url; kwargs...) = (; status=200, body="""
            [["time_tag","dst"], ["2026-01-01 00:00:00","-40"], ["2026-01-01 01:00:00","-55"]]
            """)
        times2, dst2 = fetch_swpc_dst(; http_get=legacy_get)
        @test times2 == [DateTime(2026, 1, 1, 0), DateTime(2026, 1, 1, 1)]
        @test dst2 == [-40.0, -55.0]

        malformed_time_get(url; kwargs...) = (; status=200, body="""
            [{"time_tag":"2026-01-01T00:00:00.123garbage","dst":-999},
             {"time_tag":"2026-01-01T01:00:00.250Z","dst":-55}]
            """)
        strict_times, strict_dst = fetch_swpc_dst(; http_get=malformed_time_get)
        @test strict_times == [DateTime(2026, 1, 1, 1, 0, 0, 250)]
        @test strict_dst == [-55.0]

        plasma = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0, 0), DateTime(2026, 1, 1, 0, 30, 0),
                        DateTime(2026, 1, 1, 1, 15, 0), DateTime(2026, 1, 1, 2, 0, 0)],
            density = [5.0, 7.0, 9.0, 9.0],
            speed = [400.0, 420.0, 440.0, 440.0],
            temperature = [1.0e5, 1.1e5, 1.2e5, 1.2e5],
        )
        mag = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0, 0), DateTime(2026, 1, 1, 0, 30, 0),
                        DateTime(2026, 1, 1, 1, 15, 0), DateTime(2026, 1, 1, 2, 0, 0)],
            bx_gsm = [1.0, 1.0, 1.0, 1.0],
            by_gsm = [2.0, 4.0, 8.0, 8.0],
            bz_gsm = [-3.0, -5.0, -7.0, -7.0],
            bt = [3.7, 6.4, 10.7, 10.7],
        )

        # Coarse synthetic fixture (≤2 samples/hour): opt out of the coverage gate.
        # Without Dst the forecaster is unanchored (regression: must stay NaN).
        swd0, _ = fetch_realtime_solar_wind(hours=2; plasma=plasma, mag=mag,
                                            min_hourly_samples=1)
        @test all(isnan, swd0.Dst_star)

        # With observed Dst, the matching hour bins are anchored.
        swd, tags = fetch_realtime_solar_wind(hours=2; plasma=plasma, mag=mag,
                                              dst=(times, dst), min_hourly_samples=1)
        @test swd.Dst[1] == -40.0
        @test swd.Dst[2] == -55.0
        @test swd.Dst_star[1] ≈ -40.0 - 7.26 * sqrt(swd.Pdyn[1]) + 11.0 atol=1e-9
        # A monitor warm-up would now seed dst0 from a real observation, not 0.
        dst0 = NaN
        for i in length(tags):-1:1
            if !isnan(swd.Dst_star[i]); dst0 = swd.Dst_star[i]; break; end
        end
        @test !isnan(dst0)
        @test dst0 != 0.0
    end

    @testset "NEW-1/NEW-2: non-hour-aligned feed start still anchors observed Dst*" begin
        # Live SWPC feeds are 1-min cadence, so the earliest time_tag is
        # generically NOT on the hour (here :17:30). Before flooring the binning
        # grid, the bin starts straddled hour boundaries and never matched the
        # hour-floored Kyoto Dst keys, leaving Dst_star all-NaN. With the floor,
        # at least one bin coincides with a top-of-hour Dst observation.
        plasma = DataFrame(
            time_tag = [
                DateTime(2026, 1, 1, 0, 17, 30),
                DateTime(2026, 1, 1, 0, 47, 30),
                DateTime(2026, 1, 1, 1, 17, 30),
                DateTime(2026, 1, 1, 1, 47, 30),
                DateTime(2026, 1, 1, 2, 17, 30),
            ],
            density = [5.0, 7.0, 9.0, 11.0, 12.0],
            speed = [400.0, 420.0, 440.0, 460.0, 470.0],
            temperature = [1.0e5, 1.1e5, 1.2e5, 1.3e5, 1.35e5],
        )
        mag = DataFrame(
            time_tag = [
                DateTime(2026, 1, 1, 0, 17, 30),
                DateTime(2026, 1, 1, 0, 47, 30),
                DateTime(2026, 1, 1, 1, 17, 30),
                DateTime(2026, 1, 1, 1, 47, 30),
                DateTime(2026, 1, 1, 2, 17, 30),
            ],
            bx_gsm = [1.0, 1.0, 1.0, 1.0, 1.0],
            by_gsm = [2.0, 4.0, 8.0, 10.0, 11.0],
            bz_gsm = [-3.0, -5.0, -7.0, -9.0, -10.0],
            bt = [3.7, 6.4, 10.7, 13.5, 14.9],
        )
        # Top-of-hour Kyoto Dst (the published cadence).
        dst_times = [DateTime(2026, 1, 1, 1), DateTime(2026, 1, 1, 2)]
        dst_vals = [-40.0, -55.0]

        swd, _ = fetch_realtime_solar_wind(hours=3; plasma=plasma, mag=mag,
                                           dst=(dst_times, dst_vals), min_hourly_samples=1)

        # Mutation guard for NEW-1: without flooring the grid, the hour-floored
        # Dst keys never match any bin start and Dst_star is all-NaN.
        @test count(!isnan, swd.Dst_star) >= 1
    end

    @testset "NF-DATA-02: NaN-Pdyn Dst* fallback uses the quiet-time pressure" begin
        # Density is missing for the whole window, so Pdyn is NaN. Rather than the
        # physically impossible Pdyn=0 (flat Dst+11) fallback, the anchor uses the
        # climatological quiet-time pressure, matching the train-time data_cleaning
        # Dst* definition and the canonical resolve_pdyn/dst_to_dst_star helpers.
        plasma = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0, 0), DateTime(2026, 1, 1, 0, 30, 0),
                        DateTime(2026, 1, 1, 1, 0, 0)],
            density = [NaN, NaN, NaN],
            speed = [400.0, 420.0, 440.0],
            temperature = [1.0e5, 1.1e5, 1.2e5],
        )
        mag = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0, 0), DateTime(2026, 1, 1, 0, 30, 0),
                        DateTime(2026, 1, 1, 1, 0, 0)],
            bx_gsm = [1.0, 1.0, 1.0],
            by_gsm = [2.0, 4.0, 6.0],
            bz_gsm = [-3.0, -5.0, -7.0],
            bt = [3.7, 6.4, 9.2],
        )
        dst_times = [DateTime(2026, 1, 1, 0)]
        dst_vals = [-40.0]

        swd, _ = fetch_realtime_solar_wind(hours=1; plasma=plasma, mag=mag,
                                           dst=(dst_times, dst_vals), min_hourly_samples=1)
        @test isnan(swd.Pdyn[1])           # confirm we exercise the NaN-Pdyn branch
        @test swd.Dst[1] == -40.0
        # With no observed or prior Pdyn, the fallback uses the climatological quiet-time
        # pressure (Dst* = Dst - 7.26√Pdyn0 + 11), not the physically-impossible +11-only
        # (Pdyn=0) baseline that left outage-hour anchors ~10 nT too shallow.
        @test swd.Dst_star[1] ≈ -40.0 - 7.26 * sqrt(SolarSINDy.QUIET_PDYN_NPA) + 11.0 atol=1e-9
    end

    @testset "COV: a sparse hour bin below the coverage floor is not a measured average" begin
        # A feed-brownout hour with 2 of ~60 finite 1-min samples must NOT be
        # served as a measured hourly average. With the coverage gate it is left
        # as a gap (interpolated from full-coverage neighbours), so a 2-minute
        # spike is rejected; with the gate disabled the spike becomes the "average".
        base = DateTime(2026, 1, 1, 0, 0, 0)
        h0 = [base + Minute(m) for m in 0:5:55]                 # 12 samples, hour 0
        h1 = [base + Hour(1) + Minute(1), base + Hour(1) + Minute(2)]  # 2 samples, hour 1 (brownout)
        h2 = [base + Hour(2) + Minute(m) for m in 0:5:55]       # 12 samples, hour 2
        closer = [base + Hour(3)]                               # closes the hour-2 bin
        ptimes = vcat(h0, h1, h2, closer)
        spd = vcat(fill(400.0, length(h0)), fill(900.0, length(h1)),
                   fill(400.0, length(h2)), [400.0])            # hour-1 samples are a 900 km/s spike
        nden = fill(5.0, length(ptimes))
        plasma = DataFrame(time_tag = ptimes, density = nden, speed = spd,
                           temperature = fill(1.0e5, length(ptimes)))
        mag = DataFrame(time_tag = ptimes, bx_gsm = fill(1.0, length(ptimes)),
                        by_gsm = fill(2.0, length(ptimes)), bz_gsm = fill(-5.0, length(ptimes)),
                        bt = fill(5.5, length(ptimes)))

        swd, _ = fetch_realtime_solar_wind(hours=3; plasma=plasma, mag=mag,
                                           min_hourly_samples=10)
        @test !isnan(swd.V[1])                     # hour 0 measured
        @test !isnan(swd.V[3])                     # hour 2 measured
        # Hour 1 (2 samples) is gated out and interpolated from its 400/400 neighbours,
        # so the 900 spike never reaches the served average.
        @test swd.V[2] ≈ 400.0 atol=1e-9

        # Mutation guard: with the gate disabled the 2-sample spike IS served.
        swd1, _ = fetch_realtime_solar_wind(hours=3; plasma=plasma, mag=mag,
                                            min_hourly_samples=1)
        @test swd1.V[2] ≈ 900.0 atol=1e-9
    end

    @testset "freshness requires a coverage-qualified recent hour" begin
        base = DateTime(2026, 1, 1)
        covered = [base + Minute(5m) for m in 0:11]
        brownout = base + Hour(5) + Minute(59)
        times = vcat(reverse(covered), [brownout])
        plasma = DataFrame(
            time_tag=times, density=fill(5.0, length(times)),
            speed=fill(400.0, length(times)),
            temperature=fill(1.0e5, length(times)),
        )
        mag = DataFrame(
            time_tag=times, bx_gsm=fill(1.0, length(times)),
            by_gsm=fill(2.0, length(times)), bz_gsm=fill(-5.0, length(times)),
            bt=fill(5.5, length(times)),
        )
        swd, _, fresh = fetch_realtime_solar_wind(
            hours=6, plasma=plasma, mag=mag, min_hourly_samples=10,
        )
        @test fresh == base + Minute(55)
        @test findlast(isfinite.(swd.V) .& isfinite.(swd.Bz)) == 1
        @test DateTime(2026, 1, 1, 6) - fresh > Hour(5)
    end

    @testset "SENT-1: fetch_swpc_dst rejects a numeric fill sentinel" begin
        # A 9999-type fill value in the Kyoto feed must not survive as a real Dst.
        sentinel_get(url; kwargs...) = (; status=200, body="""
            [{"time_tag":"2026-01-01T00:00:00","dst":-40},
             {"time_tag":"2026-01-01T01:00:00","dst":9999},
             {"time_tag":"2026-01-01T02:00:00","dst":-55}]
            """)
        times, dst = fetch_swpc_dst(; http_get=sentinel_get)
        @test times == [DateTime(2026, 1, 1, 0), DateTime(2026, 1, 1, 2)]  # the 01:00 fill is dropped
        @test dst == [-40.0, -55.0]
        @test !any(v -> abs(v) > 9000, dst)
    end

    @testset "SENT-2: sentinel Dst is never anchored into the forecast bins" begin
        # _hourly_dst_lookup drops out-of-range fill values, and end-to-end a
        # sentinel Dst tuple leaves the forecaster unanchored (NaN), not pinned high.
        lookup = SolarSINDy._hourly_dst_lookup(
            [DateTime(2026, 1, 1, 0), DateTime(2026, 1, 1, 1)], [-40.0, 9999.0])
        @test lookup[DateTime(2026, 1, 1, 0)] == -40.0
        @test !haskey(lookup, DateTime(2026, 1, 1, 1))     # sentinel not anchored
        @test_throws DimensionMismatch SolarSINDy._hourly_dst_lookup(
            [DateTime(2026, 1, 1, 0), DateTime(2026, 1, 1, 1)], [-40.0],
        )
        @test_throws DimensionMismatch SolarSINDy._hourly_dst_lookup(
            [DateTime(2026, 1, 1, 0)], [-40.0, -50.0],
        )

        plasma = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0), DateTime(2026, 1, 1, 0, 30),
                        DateTime(2026, 1, 1, 1, 0)],
            density = [5.0, 6.0, 7.0], speed = [400.0, 410.0, 420.0],
            temperature = [1.0e5, 1.0e5, 1.0e5])
        mag = DataFrame(
            time_tag = [DateTime(2026, 1, 1, 0, 0), DateTime(2026, 1, 1, 0, 30),
                        DateTime(2026, 1, 1, 1, 0)],
            bx_gsm = [1.0, 1.0, 1.0], by_gsm = [2.0, 3.0, 4.0],
            bz_gsm = [-3.0, -4.0, -5.0], bt = [3.7, 5.0, 6.4])
        swd, _ = fetch_realtime_solar_wind(hours=1; plasma=plasma, mag=mag,
                                           dst=([DateTime(2026, 1, 1, 0)], [9999.0]),
                                           min_hourly_samples=1)
        @test all(isnan, swd.Dst)          # the 9999 was rejected, not anchored
        @test all(isnan, swd.Dst_star)
    end

    @testset "SCHEMA: a renamed RTSW field fails closed (no silent wrong physics)" begin
        # Named-key parsing means a reordered column is harmless, but a renamed/removed
        # field yields no valid rows and must raise rather than ingest garbage.
        bad_get(url; kwargs...) = (; status=200, body="""
            [{"time_tag":"2026-01-01T00:00:00","active":true,"speed":610.0,"density":5.5},
             {"time_tag":"2026-01-01T00:01:00","active":true,"speed":611.0,"density":5.6}]
            """)   # proton_speed/proton_density renamed to speed/density
        @test_throws ErrorException fetch_swpc_plasma(; http_get=bad_get,
                                                        max_retries=1, retry_delay_sec=0.0)
    end

    @testset "M1: forecast stepping rejects duplicate or skipped model time" begin
        # The state transition itself now enforces the hourly clock contract, so
        # callers cannot accidentally compound a repeated bin or compress a gap.
        mktempdir() do tmp
            coef_path = joinpath(tmp, "coefficients.csv")
            ens_path = joinpath(tmp, "ensemble.csv")
            # Strong southward driver pushes Dst* down each step.
            write_table(coef_path, DataFrame(term = ["Bs", "Dst_star"],
                                           coefficient = [-2.0, -0.05]))
            write_table(ens_path, DataFrame(term = ["Bs", "Dst_star"],
                                          inclusion_prob = [0.95, 0.99],
                                          ci_025 = [-2.1, -0.06], ci_975 = [-1.9, -0.04]))
            t = DateTime(2026, 1, 1, 0)
            Bz = -15.0; V = 600.0; n = 10.0; Pd = 1.6726e-6 * n * V^2

            # One legitimate hourly step from the anchor.
            s1 = init_forecast(coefficients_csv = coef_path, ensemble_csv = ens_path,
                               t0 = t, dst0 = -50.0)
            r1 = step_forecast!(s1, t + Hour(1), V, Bz, 0.0, n, Pd)
            @test isfinite(r1.dst_predicted)

            @test_throws ArgumentError step_forecast!(s1, t + Hour(1), V, Bz, 0.0, n, Pd)
            @test_throws ArgumentError step_forecast!(s1, t + Hour(3), V, Bz, 0.0, n, Pd)
        end
    end

    @testset "M1b: warm-up uses a past anchor inside the newest contiguous driver block" begin
        times = [DateTime(2026, 1, 1) + Hour(i) for i in 0:5]
        swd = SolarWindData(collect(0.0:5.0),
            [400.0, 410.0, NaN, 430.0, 440.0, 450.0],
            [-2.0, -3.0, NaN, -5.0, -6.0, -7.0], zeros(6), fill(5.0, 6),
            fill(2.0, 6), fill(NaN, 6), [NaN, -90.0, NaN, NaN, -60.0, -55.0])
        start, last, anchor = SolarSINDy._monitor_warmup_window(swd, times)
        @test (start, last, anchor) == (4, 6, 5)
        # The older observation at index 2 is separated by a driver gap and may
        # not initialise the newer block.
        @test anchor != 2
    end

    @testset "NEW-3: live-loop index selection requires finite V AND Bz" begin
        # A window with finite V in the trailing bin but NaN Bz there: selecting
        # on V alone would land on the trailing NaN-Bz bin (forcing Bz=0, a
        # suppressed/under-alarmed storm). The fix selects the last bin where
        # BOTH are finite.
        V = [400.0, 450.0, 500.0]
        Bz = [-15.0, -18.0, NaN]   # strong southward driving, then a mag gap
        idx = SolarSINDy._latest_finite_VBz_idx(V, Bz)
        @test idx == 2                     # not 3 (Bz is NaN there)
        @test !isnan(Bz[idx])

        # All-Bz-NaN window must be skipped (return nothing), as warm-up does.
        @test SolarSINDy._latest_finite_VBz_idx([400.0, 450.0], [NaN, NaN]) === nothing
        @test SolarSINDy._latest_finite_VBz_idx([400.0, Inf], [-5.0, -6.0]) == 1
        @test SolarSINDy._latest_finite_VBz_idx([400.0, 450.0], [-5.0, Inf]) == 1
        @test_throws DimensionMismatch SolarSINDy._latest_finite_VBz_idx([400.0], [-5.0, -6.0])

        # Behavioural consequence: stepping from the last finite-Bz bin keeps the
        # southward-driving signal, whereas the old Bz=0 substitution (what the
        # V-only selection would feed via _safe_val) produces a less-alarmed
        # forecast. Verify the two differ in the alarming direction.
        mktempdir() do tmp
            coef_path = joinpath(tmp, "coefficients.csv")
            ens_path = joinpath(tmp, "ensemble.csv")
            # Active Bs (southward) driver pushes Dst* down.
            write_table(coef_path, DataFrame(
                term = ["Bs", "Dst_star"],
                coefficient = [-2.0, -0.05],
            ))
            write_table(ens_path, DataFrame(
                term = ["Bs", "Dst_star"],
                inclusion_prob = [0.95, 0.99],
                ci_025 = [-2.2, -0.06],
                ci_975 = [-1.8, -0.04],
            ))
            state_true = init_forecast(coefficients_csv=coef_path,
                                       ensemble_csv=ens_path,
                                       t0=DateTime(2026, 1, 1, 0), dst0=-50.0)
            state_bz0 = init_forecast(coefficients_csv=coef_path,
                                      ensemble_csv=ens_path,
                                      t0=DateTime(2026, 1, 1, 0), dst0=-50.0)
            Pd = 1.6726e-6 * 5.0 * 500.0^2
            r_true = step_forecast!(state_true, DateTime(2026, 1, 1, 1),
                                    500.0, Bz[idx], 0.0, 5.0, Pd)
            r_bz0 = step_forecast!(state_bz0, DateTime(2026, 1, 1, 1),
                                   500.0, 0.0, 0.0, 5.0, Pd)
            # True (southward) forecast must be more storm-like (lower Dst*) than
            # the spurious Bz=0 forecast the buggy selection would have produced.
            @test r_true.dst_predicted < r_bz0.dst_predicted
        end
    end

    @testset "NEW-3b: delayed Dst anchor replays every intervening hour" begin
        lib = build_minimal_library() # [1, Dst_star, V*Bs]
        ξ = [0.0, -0.1, 0.0]
        state = ForecastState(DateTime(2025, 12, 31, 23), -5.0, lib,
                              ξ, repeat(ξ', 5), 1.0, ForecastResult[])
        times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:3]
        swd = SolarWindData(collect(0.0:3.0), fill(400.0, 4), fill(5.0, 4),
                            zeros(4), fill(5.0, 4), fill(2.0, 4),
                            [-100.0, NaN, NaN, NaN], [-100.0, NaN, NaN, NaN])
        result = SolarSINDy._replay_monitor_from_anchor!(state, swd, times, 1, 4)
        # Three hourly Euler updates from -100 with dDst/dt=-0.1*Dst:
        # -100 -> -90 -> -81 -> -72.9. The old one-step path returned -90.
        @test result.dst_predicted ≈ -72.9 atol=1e-12
        @test state.dst_current ≈ -72.9 atol=1e-12
        @test state.t_current == times[4]
        @test length(state.history) == 3

        # Without any Dst observation, a three-bin fetch gap must also take
        # three steps from the existing state instead of only the newest bin.
        free = ForecastState(times[1], -100.0, lib, ξ, repeat(ξ', 5), 1.0,
                             ForecastResult[])
        free_swd = SolarWindData(swd.t, swd.V, swd.Bz, swd.By, swd.n, swd.Pdyn,
                                 fill(NaN, 4), fill(NaN, 4))
        free_result = SolarSINDy._replay_monitor_from_anchor!(free, free_swd,
                                                              times, nothing, 4)
        @test free_result.dst_predicted ≈ -72.9 atol=1e-12
        @test length(free.history) == 3

        # A same-bin observation is an anchor, not another elapsed model hour.
        same = ForecastState(times[1], -10.0, lib, ξ, repeat(ξ', 5), 1.0,
                             ForecastResult[])
        same_result = SolarSINDy._replay_monitor_from_anchor!(same, swd, times, 1, 1)
        @test same_result.dst_predicted == -100.0
        @test same.dst_current == -100.0
        @test length(same.history) == 1

        # Hourly row j contains the driver average for [t[j], t[j+1]). A
        # transition to t[2] must therefore use row 1, never future row 2.
        drive_ξ = [0.0, 0.0, -0.01]
        varying = SolarWindData(
            [0.0, 1.0], [100.0, 200.0], [-1.0, -1.0], zeros(2),
            fill(5.0, 2), fill(2.0, 2), fill(NaN, 2), fill(NaN, 2),
        )
        causal = ForecastState(times[1], 0.0, lib, drive_ξ,
                               repeat(drive_ξ', 5), 1.0, ForecastResult[])
        causal_result = SolarSINDy._replay_monitor_from_anchor!(
            causal, varying, times[1:2], nothing, 2,
        )
        oracle = simulate_sindy(drive_ξ, lib, varying, 1.0; Dst0=0.0)
        @test causal_result.dst_predicted == oracle[2] == -1.0

        unavailable_predecessor = ForecastState(
            times[1] - Hour(1), 0.0, lib, drive_ξ,
            repeat(drive_ξ', 5), 1.0, ForecastResult[],
        )
        @test_throws ArgumentError SolarSINDy._replay_monitor_from_anchor!(
            unavailable_predecessor, varying, times[1:2], nothing, 2,
        )
    end

    @testset "status and alerts show the value that crossed the configured threshold" begin
        t = DateTime(2017, 7, 4)
        observed = ForecastResult(t, -162., -162., -162., -162., -162.)
        ahead = ForecastResult(t+Hour(1), -110., -120., -260., -80., NaN)
        verified = ForecastResult(t, -85., -88., -105., -66., -162.)
        sent = SolarSINDy.Alarm[]
        edge = default_alarm_config(callback=a -> push!(sent, a))
        point = AlarmConfig(edge.thresholds, false, edge.callback, 6)
        function panel(r, fc, c)
            mktemp() do path, io
                alert = SolarSINDy._strongest_crossing(c, fc)
                redirect_stdout(io) do
                    SolarSINDy.print_status(r, fc, nothing, 450., -5., 5.;
                                            alarm_config=c, horizon_alarm=alert)
                end
                flush(io)
                read(path, String)
            end
        end
        display = panel(observed, [ahead], point)
        nofc = panel(observed, ForecastResult[], edge)
        @test occursin("Observed", display)
        @test !occursin(r"\[\s*-162\.0,\s*-162\.0\]", display)
        @test occursin("(-110.0 nT)", display)
        @test !occursin("(-260.0 nT)", display)
        @test occursin("(-260.0 nT)", panel(observed, [ahead], edge))
        @test !occursin("0-hr Forecast", nofc) && !occursin("90% band", nofc)
        @test !occursin("Observed", panel(verified, [ahead], edge))
        @test isempty(sent)
        SolarSINDy.check_alarm(edge, observed, DateTime(1970))
        SolarSINDy.check_alarm(edge, verified, DateTime(1970))
        @test occursin("Observed Dst* -162.0 nT", sent[1].message)
        @test !occursin("band", sent[1].message)
        @test occursin("lower edge -105.0 nT, point -85.0 nT", sent[2].message)
        @test !occursin("Observed", sent[2].message)
        for (cfg, severity, label) in ((edge, SUPERINTENSE, "lower edge -260.0 nT"),
                                       (point, INTENSE, "point -110.0 nT"))
            seen = Dict{DateTime,SolarSINDy.StormSeverity}()
            SolarSINDy.maybe_fire_horizon_alarm!(cfg, ahead, seen)
            @test last(sent).severity == severity
            @test occursin(label, last(sent).message)
            @test last(sent).message == SolarSINDy._strongest_crossing(cfg, [ahead]).message
        end
    end

    @testset "NEW-4: print_status flags a stale feed and not a fresh one" begin
        fr = ForecastResult(DateTime(2026, 1, 1, 0), -30.0, -30.0, -45.0, -15.0, NaN)
        forecast = ForecastResult[]

        # Capture terminal output by redirecting stdout through a temp file.
        capture_status(; data_age, stale) = mktemp() do path, io
            redirect_stdout(io) do
                SolarSINDy.print_status(fr, forecast, nothing, 450.0, -5.0, 5.0;
                                        data_age=data_age, stale=stale)
            end
            flush(io)
            read(path, String)
        end

        # >= 6 h old newest hour: staleness banner present.
        stale_out = capture_status(data_age=Hour(6), stale=true)
        @test occursin("STALE", stale_out)

        # Fresh window: no staleness banner.
        fresh_out = capture_status(data_age=Minute(20), stale=false)
        @test !occursin("STALE", fresh_out)
    end

    @testset "A/D: init_forecast maps coefficient CSVs into deterministic state" begin
        mktempdir() do tmp
            coef_path = joinpath(tmp, "coefficients.csv")
            ens_path = joinpath(tmp, "ensemble.csv")

            write_table(coef_path, DataFrame(
                term = ["Bs", "Dst_star"],
                coefficient = [-2.0, -0.125],
            ))
            write_table(ens_path, DataFrame(
                term = ["Bs", "Dst_star", "V"],
                inclusion_prob = [0.95, 0.99, 0.50],
                ci_025 = [-2.0, -0.125, 99.0],
                ci_975 = [-2.0, -0.125, 101.0],
            ))

            state = init_forecast(
                coefficients_csv = coef_path,
                ensemble_csv = ens_path,
                t0 = DateTime(2026, 1, 1, 0),
                dst0 = -75.0,
            )

            terms = get_term_names(state.lib)
            bs_idx = findfirst(==("Bs"), terms)
            dst_idx = findfirst(==("Dst_star"), terms)
            v_idx = findfirst(==("V"), terms)

            @test state.dst_current == -75.0
            @test state.ξ_primary[bs_idx] == -2.0
            @test state.ξ_primary[dst_idx] == -0.125
            @test state.ξ_primary[v_idx] == 0.0
            @test all(state.ξ_ensemble[:, bs_idx] .== -2.0)
            @test all(state.ξ_ensemble[:, dst_idx] .== -0.125)
            @test all(state.ξ_ensemble[:, v_idx] .== 0.0)
        end
    end

    @testset "M5b/M5g: ensemble is centered on the deployed point model" begin
        mktempdir() do tmp
            coef_path = joinpath(tmp, "coefficients.csv")
            ens_path = joinpath(tmp, "ensemble.csv")
            # Point model: Bs and an active n*Bs term.
            write_table(coef_path, DataFrame(
                term = ["Bs", "n*Bs"],
                coefficient = [-0.7, 0.016],
            ))
            # Ensemble CSV deliberately disagrees: Bs CI is centered on -0.8 (not
            # -0.7), and n*Bs has inclusion 0.002 (< 0.9) — the old code would
            # have centered on -0.8 and dropped n*Bs entirely.
            write_table(ens_path, DataFrame(
                term = ["Bs", "n*Bs"],
                inclusion_prob = [0.95, 0.002],
                ci_025 = [-1.0, 0.011],
                ci_975 = [-0.6, 0.021],
            ))

            state = init_forecast(
                coefficients_csv = coef_path,
                ensemble_csv = ens_path,
                t0 = DateTime(2026, 1, 1, 0),
                dst0 = -50.0,
            )
            terms = get_term_names(state.lib)
            bs_idx = findfirst(==("Bs"), terms)
            nbs_idx = findfirst(==("n*Bs"), terms)

            # M5b: ensemble mean tracks ξ_primary (-0.7), NOT the CSV median (-0.8).
            @test mean(state.ξ_ensemble[:, bs_idx]) ≈ -0.7 atol = 0.02
            @test abs(mean(state.ξ_ensemble[:, bs_idx]) - (-0.8)) > 0.05
            @test std(state.ξ_ensemble[:, bs_idx]) > 0.0   # has spread

            # M5g: the active n*Bs term is seeded despite inclusion < 0.9.
            @test all(state.ξ_ensemble[:, nbs_idx] .!= 0.0)
            @test mean(state.ξ_ensemble[:, nbs_idx]) ≈ 0.016 atol = 0.003
        end
    end

    @testset "Phase D: SWPC secondary-vendor fallback" begin
        # Hand-written RTSW-shaped JSON (array of named-key objects, 2 active rows), no encoder dep.
        good_body = Vector{UInt8}(
            "[{\"time_tag\":\"2026-01-01T00:00:00\",\"active\":true,\"source\":\"SOLAR1\"," *
            "\"proton_density\":5.0,\"proton_speed\":400.0,\"proton_temperature\":1.0e5}," *
            "{\"time_tag\":\"2026-01-01T01:00:00\",\"active\":true,\"source\":\"SOLAR1\"," *
            "\"proton_density\":6.0,\"proton_speed\":410.0,\"proton_temperature\":1.1e5}]")
        primary = "https://primary.example/plasma.json"
        secondary = "https://secondary.example/plasma.json"

        # Mock transport: primary always errors, secondary returns good rows.
        function mock_get(u; kwargs...)
            u == secondary || error("primary down")
            return (; status = 200, body = good_body)
        end

        # With a fallback supplied, the secondary vendor rescues the fetch.
        df = fetch_swpc_plasma(; url = primary, fallback_url = secondary,
                                 max_retries = 2, retry_delay_sec = 0.0, http_get = mock_get)
        @test nrow(df) == 2
        @test df.speed[1] ≈ 400.0 atol = 1e-9

        # Without a fallback (default nothing), primary failure still throws — non-breaking.
        @test_throws ErrorException fetch_swpc_plasma(; url = primary, max_retries = 2,
                                                        retry_delay_sec = 0.0, http_get = mock_get)
    end

    @testset "Phase D: shadow-state recovery + feed dead-man" begin
        sentinel = (:loaded,)
        boot = (:bootstrapped,)
        # load succeeds -> use it
        @test recover_shadow_state(() -> sentinel, () -> boot) === sentinel
        # load returns nothing (missing state) -> bootstrap
        @test recover_shadow_state(() -> nothing, () -> boot) === boot
        # load throws (torn/corrupt state) -> bootstrap
        @test recover_shadow_state(() -> error("torn file"), () -> boot) === boot
        @test_throws InterruptException recover_shadow_state(
            () -> throw(InterruptException()), () -> boot,
        )
        @test_throws InterruptException SolarSINDy._fetch_swpc_json(
            "https://example.invalid";
            max_retries=2,
            retry_delay_sec=0.0,
            http_get=(args...; kwargs...) -> throw(InterruptException()),
        )

        # dead-man predicate
        @test feed_deadman_tripped(0) == false
        @test feed_deadman_tripped(DEFAULT_FEED_DEADMAN_THRESHOLD - 1) == false
        @test feed_deadman_tripped(DEFAULT_FEED_DEADMAN_THRESHOLD) == true
        @test feed_deadman_tripped(2; threshold = 2) == true
        @test feed_deadman_tripped(1; threshold = 2) == false
        @test_throws ArgumentError feed_deadman_tripped(1; threshold = 0)
        @test_throws ArgumentError feed_deadman_tripped(-1)
    end

    @testset "M4b: print_status banner uses the caller's alarm_config" begin
        # Custom MODERATE=-40; a ci05=-45 fires a MODERATE alarm, so the status
        # banner must read MODERATE, not the QUIET the default -50 threshold gives.
        config = AlarmConfig(
            Dict(MODERATE => -40.0, INTENSE => -100.0, SUPERINTENSE => -200.0),
            true, x -> nothing, 6,
        )
        fr = ForecastResult(DateTime(2026, 1, 1, 0), -45.0, -45.0, -45.0, -30.0, NaN)

        capture(cfg) = mktemp() do path, io
            redirect_stdout(io) do
                SolarSINDy.print_status(fr, ForecastResult[], nothing, 450.0, -5.0, 5.0;
                                        alarm_config = cfg)
            end
            flush(io)
            read(path, String)
        end

        out = capture(config)
        # The banner severity matches what check_alarm would classify for this config.
        fired = classify_severity(config.use_worst_case ? fr.dst_ci_05 : fr.dst_predicted,
                                  config.thresholds)
        @test fired == MODERATE
        @test occursin("Status: MODERATE STORM", out)
        # Mutation guard: the old code hardcoded default thresholds and read QUIET here.
        @test !occursin("Status: QUIET", out)

        # use_worst_case=false must classify on the median/predicted, not ci05.
        config_pred = AlarmConfig(config.thresholds, false, x -> nothing, 6)
        out_pred = capture(config_pred)   # predicted -45 <= -40 -> still MODERATE
        @test occursin("Status: MODERATE STORM", out_pred)
    end

    @testset "M3: _cap_history! bounds the retained forecast history" begin
        mktempdir() do tmp
            coef_path = joinpath(tmp, "coefficients.csv")
            ens_path = joinpath(tmp, "ensemble.csv")
            write_table(coef_path, DataFrame(term = ["Bs"], coefficient = [-1.0]))
            write_table(ens_path, DataFrame(term = ["Bs"], inclusion_prob = [0.95],
                                          ci_025 = [-1.1], ci_975 = [-0.9]))
            state = init_forecast(coefficients_csv = coef_path, ensemble_csv = ens_path,
                                  t0 = DateTime(2026, 1, 1, 0), dst0 = -20.0)
            for h in 1:50
                push!(state.history,
                      ForecastResult(DateTime(2026, 1, 1, 0) + Hour(h),
                                     Float64(-h), Float64(-h), Float64(-h - 1),
                                     Float64(-h + 1), NaN))
            end
            SolarSINDy._cap_history!(state, 10)
            @test length(state.history) == 10
            # FIFO: oldest dropped, newest retained.
            @test state.history[end].t == DateTime(2026, 1, 1, 0) + Hour(50)
            @test state.history[1].t == DateTime(2026, 1, 1, 0) + Hour(41)
            # Non-positive cap disables trimming.
            SolarSINDy._cap_history!(state, 0)
            @test length(state.history) == 10
        end
    end

    @testset "M3: _rotate_log! caps an append-only log by size" begin
        mktempdir() do tmp
            path = joinpath(tmp, "monitor.log")
            write(path, "x"^2000)

            # Under threshold: no rotation.
            SolarSINDy._rotate_log!(path, 10_000)
            @test isfile(path) && !isfile(path * ".1")

            # Over threshold: current file rotated to .1, active path cleared for reuse.
            SolarSINDy._rotate_log!(path, 1000)
            @test !isfile(path)
            @test isfile(path * ".1") && filesize(path * ".1") == 2000

            # A subsequent append starts a fresh, bounded file.
            open(path, "a") do io; println(io, "new row"); end
            @test isfile(path) && filesize(path) < 2000

            # Disabled rotation (max_bytes <= 0) never rotates.
            write(path, "y"^5000)
            SolarSINDy._rotate_log!(path, 0)
            @test isfile(path) && filesize(path) == 5000
        end
    end

    @testset "RTSW active flag honors explicit non-Bool encodings" begin
        act = SolarSINDy._rtsw_active
        @test act(Dict(:active => true)) == true
        @test act(Dict(:active => false)) == false
        @test act(Dict(:active => "true")) == true
        @test act(Dict(:active => "false")) == false      # explicit NOT active
        @test act(Dict(:active => "FALSE")) == false       # case-insensitive
        @test act(Dict(:active => 1)) == true
        @test act(Dict(:active => 0)) == false             # integer 0 -> inactive
        @test act(Dict(:source => "ACE")) == false
        @test act(Dict(:active => nothing)) == false
        @test act("not-a-dict") == false
        for value in (NaN, Inf, -1, 2, 0.5, "unknown", [], Dict())
            @test !act(Dict(:active => value))
        end
        @test act(Dict(:active => 1.0))
        @test !act(Dict(:active => 0.0))
        unselected(url;kwargs...) = (;status=200,body="""
            [{"time_tag":"2026-01-01T00:00:00","proton_speed":400,"proton_density":5,"bz_gsm":-5},
             {"time_tag":"2026-01-01T00:01:00","active":null,"proton_speed":401,"proton_density":5,"bz_gsm":-6}]
            """)
        @test_throws ErrorException fetch_swpc_plasma(;http_get=unselected,max_retries=1,retry_delay_sec=0)
        @test_throws ErrorException fetch_swpc_mag(;http_get=unselected,max_retries=1,retry_delay_sec=0)
    end

    @testset "Ballistic L1->Earth propagation shifts driver bins by transit lag" begin
        # Raw L1-time binning pairs a driver bin with the Earth-UT Dst hour of the
        # SAME clock label; the OMNI training convention (and the deployed issuance
        # path) instead pairs Earth hour H with the L1 wind measured ~one transit
        # lag earlier. With V=400 km/s the lag is a full hour, so the Earth 01:00
        # bin must carry the L1 wind measured near 00:00 (strong Bz here), not the
        # 01:00 L1 wind (weak Bz).
        function feed(bz_by_hour)
            ptime = DateTime[]; bz = Float64[]
            for (h, b) in bz_by_hour, m in (10, 30, 50)
                push!(ptime, DateTime(2026, 1, 1, h, m, 0)); push!(bz, b)
            end
            n = length(ptime)
            plasma = DataFrame(time_tag = ptime, density = fill(5.0, n),
                               speed = fill(400.0, n), temperature = fill(1e5, n))
            mag = DataFrame(time_tag = ptime, bx_gsm = fill(1.0, n),
                            by_gsm = fill(2.0, n), bz_gsm = bz, bt = fill(6.0, n))
            return plasma, mag
        end
        plasma, mag = feed([0 => -10.0, 1 => -2.0, 2 => -8.0, 3 => -1.0])
        raw, raw_tags, raw_fresh = fetch_realtime_solar_wind(
            hours = 8; plasma = plasma, mag = mag, min_hourly_samples = 1)
        prop, prop_tags, prop_fresh = fetch_realtime_solar_wind(
            hours = 8; plasma = plasma, mag = mag, min_hourly_samples = 1,
            propagate_l1_to_earth = true)

        raw_at1 = findfirst(==(DateTime(2026, 1, 1, 1, 0, 0)), raw_tags)
        prop_at1 = findfirst(==(DateTime(2026, 1, 1, 1, 0, 0)), prop_tags)
        @test raw_at1 !== nothing && prop_at1 !== nothing
        @test raw.Bz[raw_at1] ≈ -2.0 atol = 1e-12          # raw: 01:00 L1 wind
        @test prop.Bz[prop_at1] ≈ -10.0 atol = 1e-12       # propagated: ~00:00 L1 wind
        # Uniform speed -> every sample shifts by exactly the transit lag.
        @test prop_fresh - raw_fresh == Millisecond(SolarSINDy._l1_transit_ms(400.0))
        @test prop_fresh - raw_fresh == Millisecond(round(Int, (1.5e6 / 400 / 3600) * 3_600_000))
    end

    @testset "Each raw SWPC sample must exist at its own response time" begin
        at = DateTime(2015,3,17,9)
        stamp(t) = Dates.format(t,dateformat"yyyy-mm-ddTHH:MM:SS")
        p(tag,v=250) = """{"time_tag":"$tag","active":true,"overall_quality":0,"proton_speed":$v,"proton_density":5}"""
        m(tag) = """{"time_tag":"$tag","active":true,"overall_quality":0,"bz_gsm":-6,"by_gsm":3}"""
        times = collect(at-Hour(4):Minute(1):at)
        plasma = p.(stamp.(times))
        field = m.(stamp.(times))
        rows(v) = "[" * join(v,",") * "]"
        function poll(plas,mag;start=at,lag=Second(10),attempts=1,clock=true)
            wall = Ref(start)
            requests = Symbol[]
            function response(url;kwargs...)
                source = url==SolarSINDy.SWPC_PLASMA_URL ? :plasma : :field
                isempty(requests) || (wall[] += lag)
                push!(requests,source)
                return (;status=200,body=rows(source==:plasma ? plas : mag))
            end
            answer=fetch_realtime_solar_wind(;http_get=response,max_retries=attempts,retry_delay_sec=0.,
                utc_clock=clock ? ()->wall[] : nothing,propagate_l1_to_earth=true)
            answer,requests
        end
        base,requests=poll(plasma,field)
        @test requests==[:plasma,:field]
        @test base[1].V[end]==250. && base[4]==at
        future = [plasma[1:end-1]; p(stamp(at+Second(5)),1000)]
        delayed,_=poll(future,field;start=at+Second(5))
        @test delayed[1].V[end] > 250.
        # A record from after the receipt is left out, and the others stay in use.
        left_out = (:warn, r"records from after the receipt were left out")
        for (plas,mag,lag) in ((future,field,10), ([plasma; p(stamp(at+Second(1)),1000)],field,10), ([plasma; p(stamp(at+Hour(3)),1000)],field,10),
                               ([plasma[1:end-1]; p(stamp(at)*".000001Z",1000)],field,0), (plasma,[field; m(stamp(at+Second(10))*".0000001Z")],10))
            empty!(SolarSINDy.LAST_NOTICE)
            used,_ = @test_logs left_out match_mode=:any poll(plas,mag;lag=Second(lag))
            @test used[1].V==base[1].V && isequal(used[1].Bz,base[1].Bz) && used[4]<=at
        end
        # Many records far ahead show a wrong clock of the computer. A page without any earlier record is useless.
        ahead(n,t) = p.(stamp.(t .+ Minute.(1:n)))
        @test_throws "ahead of the computer's clock" poll([plasma; ahead(10,at+Minute(15))],field)
        slow,_ = poll([plasma; ahead(9,at+Minute(15))],field)
        @test slow[1].V==base[1].V
        slow,_ = poll([plasma; ahead(15,at)],field)
        @test slow[1].V==base[1].V
        @test_throws "timestamp follows receipt" poll(ahead(3,at),field)
        exact,_=poll(plasma,[field[1:end-1]; m(stamp(at+Second(10))*".0000000Z")])
        @test exact[1].V==base[1].V
        retry,sequence=poll(future,field;attempts=2)
        @test sequence==[:plasma,:field]
        @test retry[1].V==base[1].V
        prior,_=poll(future,field;clock=false)
        @test prior[1].V==delayed[1].V
        badtag=p(stamp(at+Second(15)))
        rejected=replace(badtag,"\"overall_quality\":0"=>"\"overall_quality\":1")
        valid,_=poll([plasma;rejected],field)
        @test valid[1].V==base[1].V
    end

    @testset "Receipt boundaries before collapsing rows or combining feeds" begin
        t=DateTime(2016,2,29,23,59,59,123)
        raw(tag) = """[{"time_tag":"2016-02-29T23:00:00Z","dst":-51},
                       {"time_tag":"2016-02-29T23:59:59.$(tag)Z","dst":-51}]"""
        page(tag) = (url;kwargs...)->(;status=200,body=raw(tag))
        good = fetch_swpc_dst(;http_get=page("1230000"),utc_clock=()->t,max_retries=1)
        @test good==([floor(t,Hour)],[-51.])
        for tag in ("12300001","124")
            empty!(SolarSINDy.LAST_NOTICE)
            @test good == @test_logs (:warn, r"Dst records from after the receipt were left out") fetch_swpc_dst(;http_get=page(tag),utc_clock=()->t,max_retries=1)
        end
        @test fetch_swpc_dst(;http_get=page("12301"),max_retries=1)==good
        @test fetch_swpc_dst(;http_get=page("12301"),utc_clock=()->t+Millisecond(1),max_retries=1)==good
        @test_throws InterruptException fetch_swpc_dst(;http_get=page("123"),utc_clock=()->throw(InterruptException()))
        # Supplied values predate any network transfer in the same call.
        before=DateTime(2016,2,29,23)
        times=collect(before-Hour(4):Minute(1):before)
        plasma=DataFrame(time_tag=[times[1:end-1];before+Millisecond(1)],speed=fill(400.,length(times)),density=ones(length(times)))
        b="""[{"time_tag":"2016-02-29T19:00:00Z","active":true,"bz_gsm":-6},
              {"time_tag":"2016-02-29T23:00:00Z","active":true,"bz_gsm":-5}]"""
        wall=Ref(before)
        function readmag(url;kwargs...)
            wall[]+=Second(2)
            (;status=200,body=b)
        end
        @test_throws "timestamp follows receipt" fetch_realtime_solar_wind(;plasma,http_get=readmag,
            utc_clock=()->wall[],max_retries=1,min_hourly_samples=1)
    end

    @testset "Supplied tables use the entry clock and one coverage policy" begin
        t = DateTime(2012,2,29,22)
        times = collect(t:Minute(1):t+Hour(4))
        n = length(times)
        base = DataFrame(time_tag=times,speed=fill(500.,n),density=fill(5.,n))
        field = DataFrame(time_tag=times,bz_gsm=fill(-5.,n),by_gsm=fill(2.,n))
        poll(p,m,propagate=false) = fetch_realtime_solar_wind(;plasma=p, mag=m,
            utc_clock=()->last(times), propagate_l1_to_earth=propagate,
            dst=(times[1:60:end],fill(-40.,5)))
        for (src,key) in ((base,:speed),(field,:bz_gsm))
            extra = src[[n,n],:]
            extra.time_tag .+= Millisecond(1)
            extra[1,key] += 1.
            for x in (vcat(src,extra), vcat(extra,src))
                @test_throws "timestamp follows receipt" src === base ? poll(x,field) : poll(base,x)
            end
            stamped = allowmissing(src,:time_tag)
            @test last(poll(src === base ? stamped : base, src === field ? stamped : field)) ==
                  t + Minute(239)
            stamped.time_tag[3] = missing
            @test_throws ArgumentError src === base ? poll(stamped,field) : poll(base,stamped)
        end
        for (src,key,outside) in ((base,:speed,9999.),(base,:density,-1.),
                                   (field,:bz_gsm,-999.),(field,:by_gsm,999.))
            observed(x,propagate) = src === base ? poll(x,field,propagate) : poll(base,x,propagate)
            hole = copy(src)
            hole[end-14:end,key] .= NaN
            variants = Any[missing,nothing,true,outside,Inf]
            for propagate in (false,true)
                a,u,f,j = observed(hole,propagate)
                for value in variants
                    v = copy(src)
                    v[!,key] = convert(Vector{Union{Float64,typeof(value)}},v[!,key])
                    v[end-14:end,key] .= value
                    before = copy(v)
                    b,g,h,k = observed(v,propagate)
                    @test (u,f,j) == (g,h,k)
                    @test all(c -> isequal(getfield(a,c),getfield(b,c)),fieldnames(typeof(a)))
                    @test isequal(v,before)
                end
            end
        end
    end

    @testset "Supplied field vectors and simultaneous boundary values" begin
        t = DateTime(2004,2,29,23)
        ticks = collect(t:Minute(1):t+Hour(3))
        n = length(ticks)
        p = DataFrame(time_tag=ticks, speed=fill(500.,n), density=ones(n))
        m = DataFrame(time_tag=ticks, by_gsm=fill(400.,n), bz_gsm=fill(-300.,n))
        readwind(p,m) = fetch_realtime_solar_wind(;plasma=p, mag=m)
        good = readwind(p,m)
        @test all(==(-300.),first(good).Bz)
        @test last(good) == t+Minute(179)
        m.by_gsm[end-9:end-1] .= nextfloat(400.)
        saved = copy(m)
        z = readwind(p,m)
        @test last(z) == t+Minute(170)
        @test all(==(400.),first(z).By)
        @test isequal(saved,m)
        m.by_gsm .= 401.
        @test_throws "no common" readwind(p,m)
        m.by_gsm .= 0.
        p.speed .= 50.
        p.density .= 1000.
        m.bz_gsm .= -500.
        a = first(readwind(p,m))
        @test all(==(50.),a.V) && all(==(-500.),a.Bz)
        @test_throws ArgumentError readwind(transform(p, :speed => ByRow(string) => :speed),m)
        # Invalid supplied measurements are refused before other HTTP calls.
        calls = Ref(0)
        p.time_tag[1] = ticks[end]+Millisecond(1)
        @test_throws "timestamp follows receipt" fetch_realtime_solar_wind(;
            plasma=p, utc_clock=()->ticks[end], http_get=(args...;kw...)->(calls[]+=1))
        @test calls[] == 0
    end

    @testset "A missing speed row cannot change the field transit" begin
        t=DateTime(2018,1,31,23)
        times=collect(t:Minute(1):t+Hour(4))
        valid=trues(length(times))
        valid[21:40].=false
        wind=DataFrame(time_tag=times,speed=ifelse.(valid,250.,NaN),density=ifelse.(valid,5.,NaN))
        field=DataFrame(time_tag=times,by_gsm=ones(length(times)),bz_gsm=ifelse.(valid,-2.,-120.))
        _,arrival=SolarSINDy._l1_earth_arrival_times(wind,field)
        @test count(!=(Minute(100)),arrival.-times)==0
        run(p)=fetch_realtime_solar_wind(;plasma=p,mag=field,propagate_l1_to_earth=true)
        withgap=run(wind)
        sparse=run(wind[valid,:])
        @test withgap[2:end]==sparse[2:end]
        @test withgap[1].Bz==sparse[1].Bz
        @test withgap[1].Bz[findfirst(==(t+Hour(2)),withgap[2])]≈(-120*20-2*40)/60
        @test sparse[1].Bz[findfirst(==(t+Hour(2)),sparse[2])]≈(-120*20-2*40)/60
        # Exact ties retain the later valid observation as in the ordered data path.
        tiny=DataFrame(time_tag=t.+Minute.([0,5,10]),speed=[600.,NaN,250.])
        probes=DataFrame(time_tag=t.+Minute.([0,4,5,6,15]))
        p,q=SolarSINDy._l1_earth_arrival_times(tiny,probes)
        @test q==probes.time_tag.+Millisecond.(SolarSINDy._l1_transit_ms.([600.,600.,250.,250.,250.]))
        @test p[2]==tiny.time_tag[2]+Millisecond(SolarSINDy._l1_transit_ms(400.))
        tiny.speed.=[-Inf,NaN,Inf]
        _,nominal=SolarSINDy._l1_earth_arrival_times(tiny,probes)
        @test nominal==probes.time_tag.+Millisecond(SolarSINDy._l1_transit_ms(400.))
    end

    @testset "Both arrival clocks agree with a direct nearest-speed search" begin
        t = DateTime(2012,12,31,23)
        ticks = t .+ Second.([0,30,45,90,105,240,360])
        probes = t .+ Second.(-20:5:405)
        speed = Float32[50,NaN,250,NaN,600,5000,400]
        valid = findall(isfinite,speed)
        lag(v) = Millisecond(round(Int,1.5e9/clamp(Float64(v),100,5000)))
        nearest(u) = argmin(j -> (abs(ticks[j]-u), -j), valid)
        p,m = SolarSINDy._l1_earth_arrival_times(ticks,speed,probes)
        @test p == [ticks[j]+lag(isfinite(speed[j]) ? speed[j] : 400) for j in eachindex(ticks)]
        @test m == [u+lag(speed[nearest(u)]) for u in probes]
        @test_throws DimensionMismatch SolarSINDy._l1_earth_arrival_times(ticks,speed[1:6],probes)
        empty,unchanged = SolarSINDy._l1_earth_arrival_times(DateTime[],Float64[],probes)
        @test isempty(empty) && unchanged == probes && unchanged !== probes
    end

    @testset "The live clock precedes propagation" begin
        # A future fast parcel can propagate inside a complete Earth
        # hour. It must not contaminate the drivers or the cached Dst.
        for t in (DateTime(2016,2,29,23), DateTime(2016,3,1))
            ts = collect(t-Hour(4):Minute(1):t)
            p = DataFrame(time_tag=ts, speed=fill(250.,length(ts)),density=fill(5.,length(ts)))
            m = DataFrame(time_tag=ts[1:end-1], by_gsm=fill(1.,length(ts)-1),bz_gsm=fill(-6.,length(ts)-1))
            fast = DataFrame(time_tag=[t+Minute(i) for i in 1:30],speed=fill(1000.,30),density=fill(50.,30))
            late = DataFrame(time_tag=[t+Millisecond(1)],by_gsm=[1.],bz_gsm=[-100.])
            dst = ([t],[-5.])
            future = ([t+Millisecond(1)],[-120.])
            fetch = SolarSINDy._monitor_wind(fetch_realtime_solar_wind, () -> t)
            result = fetch(; plasma=p, mag=m, dst, propagate_l1_to_earth=true)
            @test result[2][end] == t && result[3] > t
            @test result[4] == t-Minute(1)
            @test result[1].V[end] == 250. && result[1].n[end] == 5.
            @test_throws ArgumentError fetch(; plasma=vcat(p,fast),mag=m,dst,propagate_l1_to_earth=true)
            @test_throws ArgumentError fetch(; plasma=p,mag=vcat(m,late),dst,propagate_l1_to_earth=true)
            @test_throws ArgumentError fetch(; plasma=p,mag=m,dst=future)
            @test_throws ArgumentError SolarSINDy._monitor_dst(dst, () -> future, () -> t)
            corrected = ([t],[-9.])
            @test SolarSINDy._monitor_dst(dst, () -> corrected, () -> t) === corrected
            # A delayed issue may legitimately contain the faster stream.
            later = fetch_realtime_solar_wind(; plasma=vcat(p,fast),mag=m,dst,
                propagate_l1_to_earth=true,utc_clock=() -> t+Minute(30))
            @test later[1].V[end] == 500. && later[1].n[end] == 20.
            @test later[1].Pdyn[end] ≈ 16*result[1].Pdyn[end]
        end
        synthetic(; hours) = hours
        @test SolarSINDy._monitor_wind(synthetic, () -> error("custom clock"))(;hours=6) == 6
    end

    @testset "Faster plasma cannot advance the field measurement clock" begin
        t = DateTime(2016,2,29)
        prior = -80:-61
        p = [prior; 0:9; 55:69]
        m = [prior; 5:19]
        mag = DataFrame(time_tag=t .+ Minute.(m), bz_gsm=fill(-10.,length(m)),
                        by_gsm=fill(1.,length(m)))
        # Field minutes 5:19 inherit 250 km/s (100 min in transit).
        # Plasma minutes 55:69 at 500 km/s arrive at the very same times.
        # The last field still precedes the last plasma by fifty minutes.
        for v in (490.,500.,510.)
            plasma = DataFrame(time_tag=t .+ Minute.(p), speed=ifelse.(p .>= 55,v,250.),
                               density=fill(8.,length(p)))
            wind, bins, arrival, measured = fetch_realtime_solar_wind(;
                hours=4, plasma, mag, propagate_l1_to_earth=true)
            @test isfinite(wind.Bz[end]) && isfinite(wind.V[end])
            p_end = t + Minute(69) + Millisecond(round(Int,1.5e9/v))
            limit = min(p_end,t+Minute(119))
            p_last = p_end - Minute(cld(Dates.value(p_end-limit),60_000))
            m_last = floor(limit,Minute)
            @test arrival == min(p_last,m_last)
            @test measured == m_last-Minute(100)
            @test SolarSINDy._monitor_data_stale(t+Minute(199)-measured,3.)
            @test !SolarSINDy._monitor_data_stale(t+Minute(199)-(last(bins)+Hour(1)),3.)
        end
    end

    @testset "G03-02: monitor data age uses measurement time, not propagated arrival" begin
        # 1-min live feed at 400 km/s, last L1 sample at T. The propagated freshness
        # stamp leads T by the ~1.04 h transit; staleness must use measurement time.
        T = DateTime(2026, 5, 1, 12, 28)
        ts = collect(T - Hour(8):Minute(1):T)
        n = length(ts)
        plasma = DataFrame(time_tag = ts, density = fill(5.0, n), speed = fill(400.0, n),
                           temperature = fill(1e5, n))
        mag = DataFrame(time_tag = ts, bx_gsm = fill(1.0, n), by_gsm = fill(2.0, n),
                        bz_gsm = fill(-5.0, n), bt = fill(6.0, n))
        _, _, prop_fresh, prop_meas = fetch_realtime_solar_wind(
            hours = 6; plasma = plasma, mag = mag, propagate_l1_to_earth = true)
        _, _, raw_fresh, raw_meas = fetch_realtime_solar_wind(
            hours = 6; plasma = plasma, mag = mag)
        @test prop_fresh > T                       # arrival stamp is in the future
        @test prop_meas == T                       # measurement stamp is the newest sample
        @test raw_meas == raw_fresh == T           # unpropagated: both stamps agree
        stale = SolarSINDy._monitor_data_stale
        live_age = (T + Minute(2)) - prop_meas
        @test abs(live_age) < Minute(5)            # live feed is minutes old, not -1 h
        @test !stale(live_age, 3.0)
        # Frozen feed: flagged STALE exactly at threshold after the last sample.
        @test !stale((T + Minute(179)) - prop_meas, 3.0)
        @test stale((T + Hour(3)) - prop_meas, 3.0)
    end

    @testset "R1-01: measurement stamp never re-gates coverage on raw L1 hours" begin
        # Two sparse raw hours (9 samples each, below the 10-sample floor) merge into one
        # covered Earth-arrival hour after a speed jump (600 -> 1000 km/s). The propagated
        # fetch must succeed, and its measurement stamp must be the raw time of the sample
        # that defines the arrival freshness stamp.
        ts = vcat([DateTime(2026, 1, 1, 10, 41) + Minute(i) for i in 0:8],
                  [DateTime(2026, 1, 1, 11, 0) + Minute(i) for i in 0:8],
                  [DateTime(2026, 1, 1, 12, 30)])
        sp = vcat(fill(600.0, 9), fill(1000.0, 9), [400.0])
        n = length(ts)
        plasma = DataFrame(time_tag = ts, density = fill(5.0, n), speed = sp,
                           temperature = fill(1e5, n))
        mag = DataFrame(time_tag = ts, bx_gsm = fill(1.0, n), by_gsm = fill(2.0, n),
                        bz_gsm = fill(-5.0, n), bt = fill(6.0, n))
        _, _, fresh, measured = fetch_realtime_solar_wind(
            hours = 6; plasma = plasma, mag = mag, propagate_l1_to_earth = true,
            min_hourly_samples = 10)
        p_arr, _ = SolarSINDy._l1_earth_arrival_times(plasma, mag)
        idx = findall(==(fresh), p_arr)
        @test !isempty(idx)
        @test measured == maximum(ts[idx])
        @test measured < fresh
        @test measured in ts
    end

    @testset "M5: monitor poll-cycle glue is testable in isolation" begin
        # --- staleness computation ---
        stale = SolarSINDy._monitor_data_stale
        @test stale(Minute(179), 3.0) == false
        @test stale(Minute(180), 3.0) == true
        @test stale(Minute(200), 3.0) == true
        @test stale(-Minute(200), 3.0) == true             # future-dated -> |age|
        # 2.5 h threshold is 150 min (not the 2 h that Hour(round(Int,2.5)) would give).
        @test stale(Minute(149), 2.5) == false
        @test stale(Minute(150), 2.5) == true

        # --- horizon_seen pruning: keep the current hour, drop the past ---
        t = DateTime(2026, 1, 1, 12)
        seen = Dict(t - Hour(1) => MODERATE, t => INTENSE, t + Hour(1) => MODERATE)
        SolarSINDy._prune_horizon_seen!(seen, t)
        @test !haskey(seen, t - Hour(1))
        @test haskey(seen, t) && haskey(seen, t + Hour(1))

        # --- anti-compounding new-bin gate + one-step advance ---
        lib = build_minimal_library() # [1, Dst_star, V*Bs]
        ξ = [0.0, -0.1, 0.0]
        times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:3]
        swd = SolarWindData(collect(0.0:3.0), fill(400.0, 4), fill(-5.0, 4),
                            zeros(4), fill(5.0, 4), fill(2.0, 4),
                            fill(NaN, 4), fill(NaN, 4))
        cfg = default_alarm_config()
        prior = ForecastResult(times[4], -50.0, -50.0, -55.0, -45.0, NaN)
        seen2 = Dict{DateTime,SolarSINDy.StormSeverity}()

        # Same bin (t_new[latest] == state.t_current): NO advance, forecast reused.
        state_same = ForecastState(times[4], -50.0, lib, ξ, repeat(ξ', 5), 1.0,
                                   ForecastResult[])
        out_same = SolarSINDy._monitor_cycle!(
            state_same, swd, times, 4, 400.0, -5.0, 0.0, 5.0, 2.0;
            forecast_horizon_hr = 3, alarm_config = cfg, history_cap = 2000,
            last_result = prior, last_forecast = ForecastResult[prior],
            last_alarm = nothing, last_alarm_time = DateTime(1970),
            last_horizon_alarm = nothing, last_obs_time = times[4],
            horizon_seen = seen2)
        @test out_same.new_bin == false
        @test state_same.t_current == times[4]             # model time unchanged
        @test out_same.result === prior

        # New bin: exactly one replay step from the preceding driver bin.
        state_new = ForecastState(times[3], -50.0, lib, ξ, repeat(ξ', 5), 1.0,
                                  ForecastResult[])
        out_new = SolarSINDy._monitor_cycle!(
            state_new, swd, times, 4, 400.0, -5.0, 0.0, 5.0, 2.0;
            forecast_horizon_hr = 3, alarm_config = cfg, history_cap = 2000,
            last_result = prior, last_forecast = ForecastResult[prior],
            last_alarm = nothing, last_alarm_time = DateTime(1970),
            last_horizon_alarm = nothing, last_obs_time = times[3],
            horizon_seen = seen2)
        @test out_new.new_bin == true
        @test state_new.t_current == times[4]              # advanced exactly one hour
        @test length(state_new.history) == 1               # one Euler step, not four
        @test out_new.result.dst_predicted ≈ -45.0 atol = 1e-12   # -50 + 0.1*50
        @test length(out_new.forecast) == 3

        # Thread the returned last_alarm_time back into a SECOND new-bin cycle, exactly
        # as run_monitor's loop does (store cyc.last_alarm_time, pass it back next poll).
        # check_alarm returns an AlarmCooldownState, so after the first new-bin advance
        # this field is no longer a bare DateTime; under the old ::DateTime keyword the
        # second call threw TypeError and run_monitor wedged (adv-pkg-code CRITICAL).
        @test out_new.last_alarm_time isa SolarSINDy.AlarmCooldownState
        times5 = [DateTime(2026, 1, 1) + Hour(h) for h in 0:4]
        swd5 = SolarWindData(collect(0.0:4.0), fill(400.0, 5), fill(-5.0, 5),
                             zeros(5), fill(5.0, 5), fill(2.0, 5),
                             fill(NaN, 5), fill(NaN, 5))
        out_new2 = SolarSINDy._monitor_cycle!(
            state_new, swd5, times5, 5, 400.0, -5.0, 0.0, 5.0, 2.0;
            forecast_horizon_hr = 3, alarm_config = cfg, history_cap = 2000,
            last_result = out_new.result, last_forecast = out_new.forecast,
            last_alarm = out_new.last_alarm, last_alarm_time = out_new.last_alarm_time,
            last_horizon_alarm = out_new.last_horizon_alarm,
            last_obs_time = out_new.last_obs_time, horizon_seen = seen2)
        @test out_new2.new_bin == true
        @test state_new.t_current == times5[5]             # advanced a second hour, no wedge
        @test out_new2.last_alarm_time isa SolarSINDy.AlarmCooldownState
    end

    @testset "M5r: run_monitor threads the cooldown state across new-bin cycles" begin
        # Regression for the run_monitor wedge (adv-pkg-code CRITICAL): check_alarm
        # returns an AlarmCooldownState, which run_monitor stores as last_alarm_time and
        # threads straight back into the next _monitor_cycle!. Under the old ::DateTime
        # keyword the second new-bin cycle threw TypeError, so run_monitor's recovery
        # guard warn/re-warmed forever and never issued another forecast. This drives the
        # exact store-and-pass-back discipline over several genuinely new bins.
        lib = build_minimal_library() # [1, Dst_star, V*Bs]
        ξ = [0.0, -0.1, 0.0]
        nbin = 6
        times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:(nbin - 1)]
        # Deep, sustained southward driving so check_alarm crosses a storm tier and the
        # fired-alarm AlarmCooldownState (not only the QUIET-path conversion) is exercised.
        swd = SolarWindData(collect(0.0:(nbin - 1)), fill(600.0, nbin), fill(-20.0, nbin),
                            zeros(nbin), fill(8.0, nbin), fill(4.0, nbin),
                            fill(NaN, nbin), fill(NaN, nbin))
        fired = SolarSINDy.Alarm[]
        cfg = default_alarm_config(callback = a -> push!(fired, a))
        state = ForecastState(times[1], -120.0, lib, ξ, repeat(ξ', 5), 1.0, ForecastResult[])

        # Bootstrap value is a bare DateTime, exactly as run_monitor initialises it.
        last_alarm_time = DateTime(1970)
        last_result = ForecastResult(times[1], -120.0, -120.0, -125.0, -115.0, -120.0)
        last_forecast = ForecastResult[]
        last_alarm = nothing
        last_horizon_alarm = nothing
        last_obs_time = times[1]
        horizon_seen = Dict{DateTime,SolarSINDy.StormSeverity}()

        saw_cooldown_state = false
        for k in 2:nbin
            cyc = SolarSINDy._monitor_cycle!(
                state, swd, times, k, 600.0, -20.0, 0.0, 8.0, 4.0;
                forecast_horizon_hr = 3, alarm_config = cfg, history_cap = 2000,
                last_result = last_result, last_forecast = last_forecast,
                last_alarm = last_alarm, last_alarm_time = last_alarm_time,
                last_horizon_alarm = last_horizon_alarm, last_obs_time = last_obs_time,
                horizon_seen = horizon_seen)
            @test cyc.new_bin == true
            # run_monitor's store step: thread every returned field back into the loop.
            last_result = cyc.result
            last_forecast = cyc.forecast
            last_alarm = cyc.last_alarm
            last_alarm_time = cyc.last_alarm_time
            last_horizon_alarm = cyc.last_horizon_alarm
            last_obs_time = cyc.last_obs_time
            cyc.last_alarm_time isa SolarSINDy.AlarmCooldownState && (saw_cooldown_state = true)
        end
        @test saw_cooldown_state                       # the threaded value is the cooldown state
        @test last_alarm_time isa SolarSINDy.AlarmCooldownState
        @test state.t_current == times[nbin]           # advanced through every bin, never wedged
        @test !isempty(fired)                          # deep driving armed a real alarm
    end

    @testset "a ground observation can arrive after the wind hour" begin
        lib = build_minimal_library()
        ξ = [0., -0.1, 0.]
        times = collect(DateTime(2015, 1, 1):Hour(1):DateTime(2015, 1, 1, 4))
        init(t, d) = ForecastState(t, d, lib, ξ, repeat(ξ', 5), 1., ForecastResult[])
        sample(x) = SolarWindData(collect(0.:4.), fill(400., 5), zeros(5), zeros(5),
                                  fill(5., 5), fill(2., 5), fill(NaN, 5), x)
        # The final row is outside this poll. Never read its observation.
        wind = sample([NaN, NaN, -150., NaN, -500.])
        state = init(times[4], -1.)
        prior = ForecastResult(times[4], -1., -1., -1., -1., NaN)
        push!(state.history, prior)
        sent = SolarSINDy.Alarm[]
        cfg = default_alarm_config(callback=a -> push!(sent, a))
        seen = Dict{DateTime,SolarSINDy.StormSeverity}()
        start = (; result=prior, forecast=[prior], last_alarm=nothing, last_alarm_time=DateTime(1970),
                 last_horizon_alarm=nothing, last_obs_time=nothing, last_obs_value=nothing)
        function poll(previous; speed=400.)
            return SolarSINDy._monitor_cycle!(
                state, wind, times, 4, speed, 0., 0., 5., 2.;
                forecast_horizon_hr=2, alarm_config=cfg, history_cap=2,
                last_result=previous.result, last_forecast=previous.forecast,
                last_alarm=previous.last_alarm, last_alarm_time=previous.last_alarm_time,
                last_horizon_alarm=previous.last_horizon_alarm,
                last_obs_time=previous.last_obs_time, last_obs_value=previous.last_obs_value,
                horizon_seen=seen)
        end

        # A middle gap can fail after a successful step. An invalid horizon
        # can fail after all steps. Neither may alter the committed state.
        wind.Dst_star[1] = -100.
        wind.V[2] = NaN
        @test_throws ArgumentError SolarSINDy._replay_monitor_from_anchor!(state, wind, times, 1, 4)
        @test (state.t_current, state.dst_current, state.history) == (times[4], -1., [prior])
        @test_throws ArgumentError poll(start; speed=NaN)
        @test (state.t_current, state.dst_current, state.history) == (times[4], -1., [prior])
        @test isempty(sent) && isempty(seen)
        wind.Dst_star[3] = NaN
        @test poll(start).forecast === start.forecast  # observation predates the gap
        wind.V[2] = 400.
        early = poll(start)
        @test !early.new_bin && early.last_obs_time == times[1]
        @test early.result.dst_predicted ≈ -100 * 0.9^3
        @test [r.t for r in state.history] == times[3:4]
        @test length(sent) == 3

        wind.Dst_star[3] = -150.
        late = poll(early)
        @test !late.new_bin && late.last_obs_time == times[3] && late.last_obs_value == -150.
        @test state.dst_current ≈ -135.
        @test late.result.dst_predicted ≈ -135.
        @test [r.dst_predicted for r in late.forecast] ≈ [-121.5, -109.35]
        @test length(sent) == 6  # strictly higher tier at all three hours
        @test poll(late).forecast === late.forecast
        wind.Dst_star[3] = NaN
        @test poll(late).forecast === late.forecast  # no retreat to times[1]
        @test length(sent) == 6 && state.t_current == times[4]

        wind.Dst_star[3] = -10.
        corrected = poll(late)
        @test corrected.last_obs_time == times[3] && corrected.last_obs_value == -10.
        @test corrected.last_alarm === corrected.last_horizon_alarm === nothing
        @test state.dst_current ≈ -9.
        wind.Dst_star[4] = -300.
        present = poll(corrected)
        @test present.result.dst_observed == present.result.dst_predicted == -300.
        @test present.last_alarm.severity == SUPERINTENSE
        @test [r.t for r in state.history] == times[3:4]
        @test poll(present).forecast === present.forecast
        @test length(sent) == 9
    end

    @testset "warm-up, same-time revisions and first issuance logging" begin
        lib = build_minimal_library()
        ξ = [0., -0.1, 0.]
        init(t, d) = ForecastState(t, d, lib, ξ, repeat(ξ', 5), 1., ForecastResult[])
        times = collect(DateTime(2015, 1, 1):Hour(1):DateTime(2015, 1, 1, 3))
        sample(x) = SolarWindData(collect(0.:3.), fill(400., 4), zeros(4), zeros(4),
                                  fill(5., 4), fill(2., 4), fill(NaN, 4), [-10., NaN, NaN, x])
        state, r, obs = SolarSINDy._warmup_and_init_monitor(init, sample(-155.), times; history_cap=3)
        @test r.dst_predicted == r.dst_observed == state.dst_current == -155.
        @test r.dst_ci_05 == r.dst_ci_95 == r.dst_median == -155.
        @test r.t == obs == last(times)
        @test last(state.history).dst_predicted ≈ -10 * 0.9^3
        sent = SolarSINDy.Alarm[]
        cfg = default_alarm_config(callback=a -> push!(sent, a))
        levels = [0., -155., -155., -350., -350.]
        n = Ref(0)
        function fetch_wind(; kwargs...)
            n[] += 1
            return sample(levels[n[]]), times, times[end], times[end]
        end
        mktempdir() do tmp
            path = joinpath(tmp, "monitor.log")
            SolarSINDy._run_monitor(init; alarm_config=cfg, fetch_wind, clock=() -> times[end]+Hour(1),
                                    fetch_dst=() -> (DateTime[], Float64[]), max_cycles=length(levels),
                                    display=false, forecast_horizon_hr=0, pause=x -> nothing, log_file=path)
            @test n[] == length(levels)
            @test readlines(path) == ["2015-01-01 03:00,0.0,0.0,0.0"]
            @test [a.dst_predicted for a in sent] == [-155., -350.]
            @test all(a -> a.time == times[4], sent)
        end
    end

    @testset "revised wind changes the horizon at fixed model time" begin
        times = collect(DateTime(2015, 1, 1):Hour(1):DateTime(2015, 1, 1, 3))
        lib = build_minimal_library()
        ξ = [0., 0., -0.01]  # one-step change = -0.01 V Bs
        init(t, d) = ForecastState(t, d, lib, ξ, repeat(ξ', 5), 1., ForecastResult[])
        sent = SolarSINDy.Alarm[]
        cfg = default_alarm_config(callback=a -> push!(sent, a))
        base = times[end] + Minute(59)
        # Bz, arrival coverage and raw L1 measurement relative to base.
        # Ignore the earlier coverage. Permit a later arrival measured at
        # L1 before the previous parcel. Equal times can also be revised.
        cases = [(0., 0, -40), (-40., -10, -50), (-15., 0, -40), (-15., 0, -40),
                 (-30., 1, -42), (-30., 1, -42), (0., 1, -42)]
        n = Ref(0)
        function feed(; kwargs...)
            n[] += 1
            bz, arrival, measured = cases[n[]]
            wind = SolarWindData(collect(0.:3.), fill(400., 4), [0., 0., 0., bz], zeros(4),
                                 fill(5., 4), fill(2., 4), zeros(4), zeros(4))
            return wind, times, base + Minute(arrival), base + Minute(measured)
        end
        mktempdir() do tmp
            path = joinpath(tmp, "monitor.log")
            SolarSINDy._run_monitor(init; clock=() -> base + Minute(5), alarm_config=cfg,
                                    fetch_wind=feed, fetch_dst=() -> (DateTime[], Float64[]),
                                    max_cycles=length(cases), display=false, forecast_horizon_hr=1,
                                    pause=x -> nothing, log_file=path)
            @test n[] == length(cases)
            @test readlines(path) == ["2015-01-01 03:00,0.0,0.0,0.0"]
            @test [a.dst_predicted for a in sent] == [-60., -120.]
            @test all(a -> a.time == times[end] + Hour(1), sent)
        end
    end

    @testset "a warmed state is evaluated at once and a failed alarm stays due" begin
        # After a start in mid-hour there is no new bin for up to an hour. The state decays by
        # 10 % per hour: -120 now, then -108 (INTENSE), -97.2 and -87.48 nT (MODERATE).
        lib = build_minimal_library()
        ξ = [0.0, -0.1, 0.0]
        times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:3]
        swd = SolarWindData(collect(0.0:3.0), fill(400.0, 4), zeros(4), zeros(4), fill(5.0, 4),
                            fill(2.0, 4), fill(NaN, 4), fill(NaN, 4))
        sent = SolarSINDy.Alarm[]
        calls = Ref(0)
        cfg = default_alarm_config(callback = a -> begin
            calls[] += 1
            calls[] == 1 && error("webhook down")
            push!(sent, a)
        end)
        state = ForecastState(times[4], -120.0, lib, ξ, repeat(ξ', 5), 1.0, ForecastResult[])
        warmed = ForecastResult(times[4], -120.0, -120.0, -120.0, -120.0, NaN)
        seen = Dict{DateTime,SolarSINDy.StormSeverity}()
        poll(evaluate, forecast, alarm, alarm_time; current=warmed) = SolarSINDy._monitor_cycle!(
            state, swd, times, 4, 400.0, 0.0, 0.0, 5.0, 2.0; evaluate,
            forecast_horizon_hr = 3, alarm_config = cfg, history_cap = 2000,
            last_result = current, last_forecast = forecast, last_alarm = alarm,
            last_alarm_time = alarm_time, last_horizon_alarm = nothing,
            last_obs_time = times[4], horizon_seen = seen)

        for (lo, mid, hi) in ((-140., -120., Inf), (-140., NaN, -100.), (-100., -120., -140.))
            current = ForecastResult(times[4], -120., mid, lo, hi, NaN)
            @test_throws ArgumentError poll(true, ForecastResult[], nothing, DateTime(1970); current)
            @test calls[] == 0 && isempty(seen)
        end
        first_poll = poll(true, ForecastResult[], nothing, DateTime(1970))
        @test state.t_current == times[4] && isempty(state.history)      # evaluated, not stepped
        @test [r.dst_predicted for r in first_poll.forecast] ≈ [-108.0, -97.2, -87.48]
        @test first_poll.delivery_error isa ErrorException               # the first delivery failed
        @test [a.time for a in sent] == times[4] .+ Hour.(1:3)           # the others were sent

        retry = poll(true, first_poll.forecast, first_poll.last_alarm, first_poll.last_alarm_time)
        @test retry.delivery_error === nothing
        @test [a.time for a in sent] == [times[4] .+ Hour.(1:3); times[4]]   # only the lost one
        # The panel names the strongest crossing even when its announcement is not new.
        @test retry.last_horizon_alarm.time == times[4] + Hour(1)
        @test retry.last_horizon_alarm.severity == INTENSE

        quiet = poll(false, retry.forecast, retry.last_alarm, retry.last_alarm_time)
        @test quiet.last_alarm === retry.last_alarm && length(sent) == 4
    end

    @testset "M6: unguarded replay bridge is reachable and recoverable" begin
        # The daemon-killing exception (realtime-monitor-01): a state older than the
        # fetch window with no Dst anchor makes the replay bridge raise ArgumentError.
        # _monitor_cycle! propagates it (so run_monitor's guard must catch it), and
        # re-warming rebuilds a valid state from the same window.
        lib = build_minimal_library()
        ξ = [0.0, -0.1, 0.0]
        times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:3]
        # Dst feed outage (all-NaN anchor) + a state that has fallen behind the
        # window => the bridge cannot anchor and raises.
        swd_gap = SolarWindData(collect(0.0:3.0), fill(400.0, 4), fill(-5.0, 4),
                                zeros(4), fill(5.0, 4), fill(2.0, 4),
                                fill(NaN, 4), fill(NaN, 4))
        stranded = ForecastState(times[1] - Hour(1), -20.0, lib, ξ,
                                 repeat(ξ', 5), 1.0, ForecastResult[])
        cfg = default_alarm_config()
        @test_throws ArgumentError SolarSINDy._monitor_cycle!(
            stranded, swd_gap, times, 2, 400.0, -5.0, 0.0, 5.0, 2.0;
            forecast_horizon_hr = 6, alarm_config = cfg, history_cap = 2000,
            last_result = ForecastResult(times[1], -20.0, -20.0, -25.0, -15.0, NaN),
            last_forecast = ForecastResult[], last_alarm = nothing,
            last_alarm_time = DateTime(1970), last_horizon_alarm = nothing,
            last_obs_time = nothing, horizon_seen = Dict{DateTime,SolarSINDy.StormSeverity}())

        # Recovery re-warms from a window that carries an observed Dst* anchor.
        swd_good = SolarWindData(collect(0.0:3.0), fill(400.0, 4), fill(-5.0, 4),
                                 zeros(4), fill(5.0, 4), fill(2.0, 4),
                                 [-30.0, NaN, NaN, NaN], [-30.0, NaN, NaN, NaN])
        mktempdir() do tmp
            coef = joinpath(tmp, "c.csv"); ens = joinpath(tmp, "e.csv")
            write_table(coef, DataFrame(term = ["Bs", "Dst_star"], coefficient = [-2.0, -0.05]))
            write_table(ens, DataFrame(term = ["Bs", "Dst_star"], inclusion_prob = [0.95, 0.99],
                                     ci_025 = [-2.2, -0.06], ci_975 = [-1.8, -0.04]))
            state, last_result, last_obs_time = SolarSINDy._warmup_and_init_monitor(
                swd_good, times; coefficients_csv = coef, ensemble_csv = ens, history_cap = 2000)
            @test state.t_current == times[4]               # recovered to newest bin
            @test last_obs_time == times[1]                 # anchored on observed Dst*
            @test last_result !== nothing
        end
    end

    @testset "G03-03: interior driver gap with lagging Dst does not wedge the monitor" begin
        # >3 h interior Bz gap (bins 3-6) while Kyoto has published only pre-gap hours
        # (bins 1-2). The previous state is anchored at bin 2. Before the fix every new
        # bin re-selected the pre-gap anchor, the replay threw, and the recovery served
        # an empty forecast with no alarms, repeating every hour.
        mktempdir() do tmp
            coef = joinpath(tmp, "c.csv"); ens = joinpath(tmp, "e.csv")
            write_table(coef, DataFrame(term = ["Bs", "Dst_star"], coefficient = [-2.0, -0.05]))
            write_table(ens, DataFrame(term = ["Bs", "Dst_star"], inclusion_prob = [0.95, 0.99],
                                     ci_025 = [-2.2, -0.06], ci_975 = [-1.8, -0.04]))
            N = 10
            times = [DateTime(2026, 1, 1) + Hour(h) for h in 0:(N - 1)]
            Bz = fill(-15.0, N); Bz[3:6] .= NaN
            dst = fill(NaN, N); dst[1:2] .= [-110.0, -120.0]
            swd = SolarWindData(collect(0.0:(N - 1)), fill(600.0, N), Bz, zeros(N),
                                fill(10.0, N), fill(6.0, N), dst, dst)
            cfg = default_alarm_config()
            seen = Dict{DateTime,SolarSINDy.StormSeverity}()
            kw(lr, lf, lot) = (forecast_horizon_hr = 6, alarm_config = cfg, history_cap = 2000,
                               last_result = lr, last_forecast = lf, last_alarm = nothing,
                               last_alarm_time = DateTime(1970), last_horizon_alarm = nothing,
                               last_obs_time = lot, horizon_seen = seen)
            latest = SolarSINDy._latest_finite_VBz_idx(swd.V, swd.Bz)
            @test latest == N

            # A state anchored before the gap genuinely cannot be bridged: the cycle
            # throws and run_monitor recovers via _rewarm_monitor.
            st = SolarSINDy.init_forecast(; coefficients_csv = coef, ensemble_csv = ens,
                                          t0 = times[2], dst0 = -120.0)
            lr0 = ForecastResult(times[2], -120.0, -120.0, -120.0, -120.0, -120.0)
            @test_throws ArgumentError SolarSINDy._monitor_cycle!(
                st, swd, times, latest, 600.0, -15.0, 0.0, 10.0, 6.0;
                kw(lr0, ForecastResult[], times[2])...)

            # Recovery must serve a real horizon forecast, not an empty one.
            state, last_result, last_obs_time, last_forecast = SolarSINDy._rewarm_monitor(
                swd, times, 600.0, -15.0, 0.0, 10.0, 6.0; coefficients_csv = coef,
                ensemble_csv = ens, history_cap = 2000, forecast_horizon_hr = 6)
            @test state.t_current == times[N]
            @test length(last_forecast) == 6
            same = SolarSINDy._monitor_cycle!(state, swd, times, latest, 600.0, -15.0, 0.0,
                                              10.0, 6.0; kw(last_result, last_forecast,
                                                           last_obs_time)...)
            @test same.new_bin == false
            @test length(same.forecast) == 6

            # Next bin arrives with Dst still lagging: the unbridgeable pre-gap anchor
            # is ignored and the cycle continues from the post-gap state (no throw).
            N2 = N + 1
            times2 = [DateTime(2026, 1, 1) + Hour(h) for h in 0:(N2 - 1)]
            swd2 = SolarWindData(collect(0.0:(N2 - 1)), fill(600.0, N2), vcat(Bz, -15.0),
                                 zeros(N2), fill(10.0, N2), fill(6.0, N2),
                                 vcat(dst, NaN), vcat(dst, NaN))
            t_before = state.t_current
            cyc = SolarSINDy._monitor_cycle!(state, swd2, times2, N2, 600.0, -15.0, 0.0,
                                             10.0, 6.0; kw(same.result, same.forecast,
                                                          same.last_obs_time)...)
            @test cyc.new_bin == true
            @test state.t_current == times2[N2] == t_before + Hour(1)
            @test length(cyc.forecast) == 6
            @test cyc.last_obs_time === last_obs_time       # not rewound to the pre-gap hour

            # An observation older than the state's current anchor is not re-selected
            # even when it is bridgeable: the cycle continues from the current state.
            times3 = [DateTime(2026, 1, 1) + Hour(h) for h in 0:3]
            swd3 = SolarWindData(collect(0.0:3.0), fill(600.0, 4), fill(-15.0, 4), zeros(4),
                                 fill(10.0, 4), fill(6.0, 4),
                                 [-50.0, NaN, NaN, NaN], [-50.0, NaN, NaN, NaN])
            st3 = SolarSINDy.init_forecast(; coefficients_csv = coef, ensemble_csv = ens,
                                           t0 = times3[3], dst0 = -80.0)
            cyc3 = SolarSINDy._monitor_cycle!(
                st3, swd3, times3, 4, 600.0, -15.0, 0.0, 10.0, 6.0;
                kw(ForecastResult(times3[3], -80.0, -80.0, -80.0, -80.0, -80.0),
                   ForecastResult[], times3[2])...)
            @test length(st3.history) == 1                  # one step from 02:00, no rewind
            @test cyc3.last_obs_time == times3[2]
        end
    end

end
