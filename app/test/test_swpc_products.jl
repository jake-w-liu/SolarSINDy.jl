@testset "RTSW source choice uses quality and freshness separately" begin
    t = DateTime(2015,2,1,13)
    row(u; primary=true, bz=-18., source="A", quality=0) = (
        time_tag=jdt(u), source, active=primary, bz_gsm=bz, bt=28., overall_quality=quality)
    pick(rows) = _rtsw_latest(rows, [:bt,:bz_gsm]; reference=t)
    backup = row(t-Minute(1); primary=false,source="B")
    edge = t-Minute(15)
    current, stale = row(edge),row(edge-Millisecond(1))
    for arrange in (identity, reverse)
        @test pick(arrange([current,backup])) == current
        @test pick(arrange([stale,backup])) == backup
        @test pick(arrange([stale,merge(backup,(overall_quality=1,))])) == stale
        @test pick(arrange([stale,row(t+Minute(2);source="B")])).source == "B"
        @test pick(arrange([stale,row(t+Minute(2)+Millisecond(1);source="B")])) == stale
    end
    # The product has one reading per source per minute. Do not
    # move the clock forward when the same reading arrives again.
    original = row(t)
    replay = row(t+Second(40))
    changed = row(t+Second(39);bz=18.)
    for rows in ([original,replay], [replay,original,replay])
        @test pick(rows) == original
    end
    for rows in ([original,changed,replay], [changed,original,changed], [replay,changed,original])
        @test pick(rows) === nothing
        @test pick([rows;backup]) == backup
        @test pick([rows;current;backup]) == current
        @test pick([rows;row(t+Minute(1))]).time_tag == jdt(t+Minute(1))
    end
    @test pick([original,row(t+Second(5);quality=1,bz=0.)]) == original
    @test pick([original,row(t+Second(5);primary=false)]) === nothing
    @test pick([original,row(t-Second(1);bz=4.)]) == original
    @test pick([changed,row(t;source="B",primary=false)]) == changed
end

@testset "RTSW minute conflicts and repeated source flags" begin
    t = DateTime(2015,4,2,3)
    stamp = jdt(t)
    field = (;time_tag=stamp, source="IMAP", bt=12., bz_gsm=-7.)
    plasma = (;time_tag=stamp, source="ACE", proton_speed=485., proton_density=3.)
    function summary(m, p)
        download(path; kwargs...) = occursin("_mag_", path) ? m : p
        swpc_solar_wind(; fetch_product=download, reference=t)
    end
    # The same spacecraft can appear in a new and a historical spelling.
    bad_m = merge(field,(;source=" imap ",bz_gsm=2.))
    bad_p = merge(plasma,(;source="ace",proton_speed=610.))
    backup = merge(field,(;time_tag=jdt(t-Minute(1)),source="A",active=false))
    for order in (identity,reverse)
        m = order([field,bad_m])
        p = order([plasma,bad_p])
        @test !summary(m,p)[:available]
        old = summary([m;backup],p)
        @test old[:mag_source]=="A" && !haskey(old,:plasma_source)
        @test summary([field],p)[:mag_source]=="IMAP"
        @test summary(m,[plasma])[:plasma_source]=="ACE"
    end

    # If the same measurement has an explicit designation in one copy,
    # prefer that flag at the same timestamp. Keep the earliest time.
    for flag in (true,false)
        m = merge(field,(;active=flag))
        p = merge(plasma,(;active=flag))
        a = merge(field,(;source="imap "))
        b = merge(plasma,(;source="Ace"))
        if !flag
            a = merge(a,(;active=nothing))
            b = merge(b,(;active="unknown"))
        end
        for order in (identity,reverse)
            result = summary(order(Any[a,m]),order(Any[b,p]))
            @test result[:mag_active]===flag && result[:plasma_active]===flag
            @test result[:mag_source]=="IMAP" && result[:plasma_source]=="ACE"
            prior = merge(a,(;time_tag=jdt(t-Second(1))))
            # Earlier and later timestamps inside one minute.
            later = merge(m,(;time_tag=jdt(t+Second(2))))
            earlier = summary(order(Any[a,later]),Any[])
            @test earlier[:mag_time_utc]==stamp && earlier[:mag_active]===nothing
            @test summary(order(Any[prior,m]),Any[])[:mag_time_utc]==stamp
        end
    end
    # A sign on zero cannot make the wire-format result order dependent.
    a = merge(field,(;bz_gsm=0.))
    b = merge(field,(;bz_gsm=-0.))
    @test isequal(summary([a,b],Any[]),summary([b,a],Any[]))
end

@testset "One Kp per interval and valid geomagnetic scales" begin
    t = DateTime(2015,2,1,12)
    kp(rows) = _parse_swpc_kp(rows; reference=t)
    quiet = (time_tag=jdt(t-Hour(3)),Kp="1.")
    high = merge(quiet,(Kp=7.,))
    prev = (time_tag=jdt(t-Hour(6)),Kp=4.)
    @test kp([high,quiet]) === nothing
    for rows in ([quiet,high,quiet],[high,high,quiet],[high,quiet,high])
        summary = kp([prev;rows])
        @test summary.value == 4.
        @test only(summary.trend).kp == 4.
        @test summary.time_utc == prev.time_tag
    end
    @test length(kp([prev,quiet,merge(quiet,(Kp=1.,))]).trend)==2
    data = [(time_tag=jdt(t-Hour(3i)),Kp=i%10) for i in 1:10]
    @test getproperty.(kp([data;reverse(data)]).trend,:kp) == collect(8:-1.:1)
    @test kp([quiet,merge(quiet,(Kp=NaN,))]).value == 1.
    for value in (nothing,missing,1,true,"-","", "12","G2","unknown","1.0"," 0")
        a = upstream_assessment((available=true,scales=(time_utc=jdt(t),G=value)); reference=t)
        @test !a.elevated && !a.available && isnothing(a.inputs.scales)
    end
    for value in 0:5
        a = upstream_assessment((available=true,scales=(time_utc=jdt(t),G=string(value))); reference=t)
        @test a.available && a.elevated==(value>0) && a.inputs.scales==(0,1,1,2,3,4)[value+1]
    end
    # Kp is given in thirds. The level begins at the full value, as the classes G1 to G5 do.
    for (value,level) in ((0.,0),(4.67,0),(5.,1),(6.67,1),(7.,2),(7.67,2),(8.,3),(8.67,3),(9.,4))
        a = upstream_assessment((available=true,kp=(time_utc=jdt(t),value=value)); reference=t)
        @test a.inputs.kp==level && a.elevated==(level>0)
    end
end

@testset "Independent NOAA products reach the upstream alert" begin
    t = DateTime(2015,2,1,12)
    mag = [(time_tag=jdt(t-Minute(16)), active=true, source="ACE", bt=5., bz_gsm=2.),
           (time_tag=jdt(t-Minute(1)), active=false, source="B", bt=26., bz_gsm=-18.)]
    wind = [(time_tag=jdt(t), active=true, source="A", proton_speed=710., proton_density=6.)]
    function snapshot(; field=nothing, plasma=nothing, scales=nothing, kp=nothing)
        function product(path; kwargs...)
            body = occursin("rtsw_mag",path) ? field :
                   occursin("rtsw_wind",path) ? plasma :
                   occursin("planetary-k",path) ? kp :
                   endswith(path,"noaa-scales.json") ? scales : nothing
            return JSON.parse(JSON.json(body))
        end
        return _build_swpc_snapshot(; fetch_product=product, reference=t)
    end
    observe(snap) = upstream_assessment(snap; reference=t)
    state(snap) = (reset_notify!(); compute_alert_state((available=false,),observe(snap),nothing))
    @test !snapshot().available
    for (field,plasma) in ((mag,nothing),(nothing,wind),(reverse(mag),wind))
        snap = snapshot(;field,plasma)
        sw = snap.solar_wind
        u = observe(snap)
        @test snap.available && sw[:available] && u.available && u.elevated
        @test length(u.reasons) == 2-isnothing(field)-isnothing(plasma)
        @test u.plasma_stale == isnothing(plasma)
        @test u.mag_stale == isnothing(field)
        @test u.solar_wind_stale == (isnothing(field) || isnothing(plasma))
        @test state(snap).level == 1 && state(snap).reasons == u.reasons
        if field !== nothing
            @test sw[:mag_source]=="B" && sw[:mag_active]===false
            @test sw[:bz_gsm_nt]==-18. && u.inputs.bz==1
        end
        if plasma !== nothing
            @test sw[:plasma_source]=="A" && sw[:plasma_active]===true
            @test sw[:speed_kms]==710. && u.inputs.speed==1
        end
        after = upstream_assessment(snap; reference=t+Minute(16))
        @test !after.available && !after.elevated
    end
    old = snapshot(; field=[mag[1]])
    @test old.available && !observe(old).available
    @test state(old).level == 0
    single = snapshot(;field=[(time_tag=jdt(t),bt=25.,bz_gsm=-16.)])
    @test observe(single).elevated && single.solar_wind[:mag_active]===nothing
    feed(value) = Dict("0" => (DateStamp="2015-02-01", TimeStamp="12:00:00",
                      G=(Scale=value,Text="valid text"), S=(Scale="0",), R=nothing))
    for val in ("","?", "12",nothing,true,"0","5")
        snap = snapshot(;scales=feed(val))
        ok = val in ("0","5")
        @test snap.scales.S=="0" && snap.scales.R===nothing
        @test snap.scales.G==(ok ? val : nothing)
        @test observe(snap).available==ok
        @test observe(snap).elevated==(val=="5")
        @test state(snap).level==(val=="5" ? 4 : 0)
    end
    extra = snapshot(;scales=feed("?"),field=mag)
    @test observe(extra).scales_stale && observe(extra).inputs.scales===nothing
    @test state(extra).level==1 && length(state(extra).reasons)==1
end

@testset "Magnetic consistency before picking a dashboard alert" begin
    t = DateTime(2015,3,1)
    base = (time_tag=jdt(t), source="A", active=true, bt=20., bz_gsm=-22.)
    other = merge(base, (source="B",active=false,bz_gsm=3.))
    choose(row) = _rtsw_latest([row,other],[:bt,:bz_gsm];reference=t)
    @test choose(base) == base
    for patch in ((;bx_gsm=nothing), (;by_gsm="NaN"), (;bx_gsm=NaN),
                  (;bt=500.,bz_gsm=500.), (;bt=.01,bz_gsm=0.),
                  (;bt=20.,bx_gsm=12.,by_gsm=16.,bz_gsm=0.))
        row = merge(base,patch)
        @test isequal(choose(row),row)
    end
    for patch in ((;bz_gsm=prevfloat(-22.)), (;bt=0.), (;bt=-1.), (;bt=501.),
                  (;by_gsm=true), (;bx_gsm="corrupt"), (;by_gsm=Inf),
                  (;bt=500.,bz_gsm=501.), (;bt=20.,bx_gsm=21.,bz_gsm=-7.),
                  (;bt=21.,bx_gsm=35.,bz_gsm=-20.), (;bt=5.,bz_gsm=-20.))
        @test choose(merge(base,patch)) == other
    end
end

@testset "A wind speed counts without a density" begin
    t = DateTime(2017,9,7,23)
    row(density; speed=950., k=1, more...) = (;time_tag=jdt(t-Minute(k)),active=true,source="SOLAR1",proton_speed=speed,proton_density=density,more...)
    wind(rows) = swpc_solar_wind(;fetch_product=(path;kw...)->occursin("wind",path) ? JSON.parse(JSON.json(rows)) : nothing,reference=t)
    for density in (nothing,"NaN",-5.,5000.)
        sw = wind([row(density)])
        @test sw[:available] && sw[:speed_kms]==950. && sw[:density_cm3]===nothing
        @test upstream_assessment((available=true,solar_wind=sw);reference=t).inputs.speed==1
    end
    @test wind([row(7.)])[:density_cm3]==7.
    # Two records of one minute that differ in the density contradict each other.
    @test wind([row(7.),row(8.),row(3.;k=2,speed=700.)])[:speed_kms]==700.
    @test !wind([row(7.;speed=nothing)])[:available]
end

@testset "NOAA and USGS request budgets and unambiguous responses" begin
    raw = UInt8[0x5b,0x5d]
    options = Ref{Any}()
    function capture(url; kwargs...)
        options[] = (;kwargs...)
        return (;status=200,body=raw)
    end
    for (reader,limit,deadline) in (
            (() -> _swpc_get("/json/rtsw/rtsw_mag_1m.json"; http_get=capture,
                             readtimeout=5,connect_timeout=3), 16*1024^2,13),                 # the limit to connect and twice the longest silence
            (() -> _swpc_get("/products/noaa-scales.json"; http_get=capture), 2*1024^2,40),
            (() -> _fetch_usgs("FRD",40;http_get=capture), 2*1024^2,40))
        @test isempty(reader())
        @test raw == UInt8[0x5b,0x5d]
        cfg = options[]
        @test cfg.status_exception && !cfg.redirect && !cfg.cookies && iszero(cfg.retries)
        @test cfg.request_timeout == deadline
        @test length(cfg.response_stream) == cfg.max_decompressed_size == limit
        options[] = nothing
    end
    readmock(data; status=200) = _upstream_json(
        (url; kwargs...) -> (;status,body=data), "fixture", 64;
        readtimeout=1,connect_timeout=1)
    for code in (206,302,503)
        @test_throws ErrorException readmock("[]";status=code)
    end
    for s in (rpad("[]",64),collect(codeunits(rpad("[]",64))),"[]"*"\0"^62,collect(codeunits("[]"*"\0"^62)))
        @test isempty(readmock(s))
        @test length(s)==64
    end
    for s in (rpad("[]",65),codeunits(rpad("[]",65)),UInt8[34,0xff,34])
        @test_throws ErrorException readmock(s)
    end
    duplicate = (url; kwargs...) -> (;status=200,body="""{"v":1,"v":2}""")
    @test_logs (:warn,"SWPC fetch failed") begin
        @test _swpc_get("/test";http_get=duplicate)===nothing
    end
    @test_logs (:warn,"USGS dB/dt fetch failed") begin
        @test _fetch_usgs("FRD",40;http_get=duplicate)===nothing
    end
    stop = (url; kwargs...) -> throw(InterruptException())
    @test_throws InterruptException _swpc_get("/test"; http_get=stop)
    @test_throws InterruptException _fetch_usgs("FRD",40;http_get=stop)
end
