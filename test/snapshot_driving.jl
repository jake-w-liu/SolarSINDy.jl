@testset "Wind assumptions in issued packets" begin
    standard = load_snapshot_model(;stations=nothing)
    detailed = load_snapshot_model(;stations=nothing,report_driving=true)
    equations = load_snapshot_model(nothing;stations=nothing,report_driving=true)
    @test !standard.report_driving && detailed.report_driving
    @test standard.model_sha256 == detailed.model_sha256
    ground = merge(base,(dst=[page],))
    # Incomplete magnetic vectors are unusable even with a finite Bz.
    partial = [merge(x,(bt=nothing,bx_gsm=nothing,by_gsm=nothing)) for x in wind]
    rejected = merge(full,(wind=[merge(feed,(mag=partial,))],))
    # Two measured field bins cannot set the wind scale. Carrying the older
    # Bz across two intervening bins still supports a recent driver.
    mag = [wind[1:5];wind[16:20]]
    sparse = merge(full,(wind=[merge(feed,(;mag))],))
    sample = prepare_snapshot(detailed,sparse)
    cut = S.newest_known(sample.history,sample.known,sample.minute)
    window = S.WindWindow()
    S.fill_window!(window,sample.history,cut)
    @test count(isfinite,window.b[end-5:end])==2
    @test count(isfinite,window.driver[end-5:end])==4
    @test isnan(S.trailing_mean(window.b,6)) && isnan(S.trailing_mean(window.b,36))
    @test S.recent_driver(window)>.35
    for (packet,model,source,reason) in (
        (full,detailed,"fitted","none"),
        (sparse,detailed,"relaxation","no_scale"),
        (rejected,detailed,"quiet","no_scale"),
        (ground,detailed,"quiet","no_scale"),
        (full,equations,"relaxation","no_model"),
        (ground,equations,"quiet","no_model"))
        snap = prepare_snapshot(model,packet)
        issued = forecast_snapshot(model,snap)
        @test issued == forecast_snapshot(model,packet)
        @test issued.status=="issued"
        report = issued.forecast.driving
        @test (report.source,report.reason)==(source,reason)
        age = issued.input.ages_minutes.field
        @test report.origin == (isnothing(age) ? nothing : SS.stamp(T-Minute(age)))
        direct = S.forecast_if_current(model.model,snap.history,snap.minute;known=snap.known)
        @test report.hourly_mv_m==direct.driving.hourly
        @test length(report.hourly_mv_m)==7
        @test all(x->0<=x<Inf,report.hourly_mv_m)
        if source=="quiet"
            @test isnothing(report.origin) && all(==(.35),report.hourly_mv_m)
        else
            @test age==5
            @test report.origin!=issued.issued
            if source=="relaxation"
                @test all(diff(collect(report.hourly_mv_m)).<0)
            end
        end
        text,ok = SS.encode_packet(model,JSON.json(packet))
        @test ok && JSON.parse(text).forecast.driving.hourly_mv_m==collect(report.hourly_mv_m)
        if model===detailed
            plain = forecast_snapshot(standard,snap)
            @test !hasproperty(plain.forecast,:driving)
            without = Base.structdiff(issued.forecast,(driving=nothing,))
            @test JSON.json(plain)==JSON.json(merge(issued,(forecast=without,)))
        end
    end
    @test forecast_snapshot(detailed,base)==forecast_snapshot(standard,base)
    @test isnothing(forecast_snapshot(detailed,base).forecast)

    function record(origin,values,source,reason; raw=fill(NaN,7))
        driving = S.DriverForecast(origin,Tuple(values),source,reason)
        (;time=T,driving,driver=raw)
    end
    quiet = fill(.35,7)
    @test_throws "missing storm driving" SS.driving_details((driving=nothing,),nothing,false)
    for row in (record(nothing,quiet,:quiet,:no_model),
                record(nothing,quiet,:unknown,:no_scale),
                record(nothing,quiet,:fitted,:none;raw=quiet),
                record(nothing,quiet,:relaxation,:no_scale),
                record(nothing,quiet,:quiet,:no_scale;raw=quiet),
                record(T,quiet,:quiet,:no_scale),
                record(nothing,ones(7),:quiet,:no_scale))
        @test_throws "invalid storm driving" SS.driving_details(row,nothing,true)
    end
    for bad in (NaN,Inf,-0.01)
        values = [quiet[1:6];bad]
        row = record(T-Minute(5),values,:relaxation,:no_scale)
        @test_throws "invalid storm driving" SS.driving_details(row,5,true)
    end
    out = IOBuffer()
    batch = join(JSON.json.([full,base,ground]),"\n")
    args = ["--stream","--report-driving","--no-stations","-"]
    @test cli.execute(args;input=IOBuffer(batch),output=out)==2
    packets = JSON.parse.(readlines(IOBuffer(take!(out))))
    @test length(packets)==3
    @test packets[1].forecast.driving.source=="fitted"
    @test isnothing(packets[2].forecast)
    @test packets[3].forecast.driving.source=="quiet"
    @test_throws ArgumentError cli.options([args;"--report-driving"])

    mktempdir() do root
        dir = mkdir(joinpath(root,"receipts"))
        folder = mkdir(joinpath(root,"checkpoints"))
        t = floor(T,Day)
        body = JSON.json([(time_tag=SS.stamp(t-Hour(k)),dst=-20-k) for k in 1:5])
        SS.save_receipt(dir,:dst,t,body)
        for quiet_bias in (false,true)
            a = RangeReplay(standard;quiet_bias)
            b = RangeReplay(detailed;quiet_bias)
            @test a.sha256!=b.sha256
            first = forecast_receipts(a,dir,t)
            next = forecast_receipts(b,dir,t)
            @test first.result.receipts==next.result.receipts
            @test first.result.feedback.sha256!=next.result.feedback.sha256
            @test next.result.forecast.driving.source=="quiet"
            @test next.result.forecast.hourly==first.result.forecast.hourly
            @test_throws "expected sequence" forecast_receipts(b,dir,t;
                expected_replay_sha256=first.result.feedback.sha256)
            saved = save_replay_checkpoint(next.replay,folder)
            @test_throws "mode changed" restore_replay(standard,dir,folder,saved.sha256;quiet_bias)
            restored = restore_replay(detailed,dir,folder,saved.sha256;quiet_bias)
            @test forecast_receipts(restored,dir,t).result==next.result
            @test forecast_receipts(restored,dir,t+Minute(5)).result==
                forecast_receipts(next.replay,dir,t+Minute(5)).result
        end
        run = StormReceiptsCLI.execute
        flag = "--report-driving"
        @test run([flag,"forecast",dir,SS.stamp(t)];output=out)==0
        @test JSON.parse(String(take!(out))).forecast.driving.source=="quiet"
        @test run([flag,"replay",dir,"--adaptive"];input=IOBuffer(SS.stamp(t)),output=out)==0
        @test JSON.parse(String(take!(out))).forecast.driving.reason=="no_scale"
        @test_throws ArgumentError run([flag,flag,"forecast",dir,SS.stamp(t)];output=out)
        @test_throws ArgumentError run([flag,"capture",dir,"dst"];capture=(args...)->error("capture"))
        @test isempty(take!(out))
    end
end
