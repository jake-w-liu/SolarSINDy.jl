# Pair an independently encoded forest with the small fitted model. A
# single constant leaf in each continuation carries its entire prediction.
function wind_gap_fixture(folder; available=DateTime(2014), parent=nothing,
                          count=750, last_hour=7, first_size=1, offset=0.)
    fields = SF.read_fields(IOBuffer(read(joinpath(folder,"model.txt"))),"model")
    hashes = [bytes2hex(open(sha256,joinpath(folder,name))) for name in
              ("wind.trees","pressure.trees","wind_spread.txt","corrections.trees","range.trees")]
    canonical(key) = join(parse.(Float64,split(fields[key],',')),',')
    key = join((hashes...,"OriginalCurve",canonical("equation"),canonical("second_opinion")),"\n")
    io = IOBuffer()
    tag = isnothing(parent) ? bytes2hex(sha256(key)) : parent
    write(io,"WINDGAP1",Dates.format(available,dateformat"yyyy-mm-ddTHH:MM:SS"),tag,"STORMTR1")
    for h in 2:last_hour, j in 1:2
        name = "residual_$(h)_$(j)"
        value = j==1 ? -2.f0 : h==3 ? 1.f0 : h==4 ? -3.f0 : -1.f0
        sizes = fill(UInt8(1),count)
        sizes[1] = first_size
        write(io,UInt8(ncodeunits(name)),name,htol(Int32(count)),htol(offset),sizes)
        write(io,htol(value),zeros(Float32,count-1))
    end
    b = take!(io)
    return vcat(b,sha256(b))
end

@testset "Paired wind outage continuations" begin
    SS = SolarSINDy.StormSnapshots
    mktempdir() do dir
        folder = mkdir(joinpath(dir,"model"))
        small_model(folder)
        path = joinpath(dir,"wind.model")
        plain = SF.load_storm_model(folder)
        load() = SF.load_storm_model(folder;wind_gap=path)
        @test isnothing(plain.wind_gap)
        @test_throws ArgumentError load()
        @test_throws ArgumentError SS.load_snapshot_model(nothing;wind_gap=path)
        @test_throws ArgumentError SF.load_storm_model(joinpath(dir,"none");wind_gap=path,on_missing=:equation)
        @test_throws ArgumentError SS.load_snapshot_model(joinpath(dir,"none");wind_gap=path,on_missing=:fallback)
        b = wind_gap_fixture(folder)
        for bad in (b[1:10], b[1:end-1], vcat(b,0x00), wind_gap_fixture(folder;count=749),
                    wind_gap_fixture(folder;first_size=49), wind_gap_fixture(folder;offset=1.),
                    wind_gap_fixture(folder;last_hour=6), wind_gap_fixture(folder;last_hour=8),
                    wind_gap_fixture(folder;parent="0"^64),
                    wind_gap_fixture(folder;available=DateTime(2014,1,1,0,1)))
            write(path,bad)
            @test_throws ArgumentError load()
        end
        for i in (1,9,28,92,length(b)÷2,length(b))
            bad = copy(b)
            bad[i] ⊻= 0x01
            write(path,bad)
            @test_throws "checksum mismatch" load()
        end
        write(path,b)
        fit = load()
        gap = fit.wind_gap
        @test gap.checksum==bytes2hex(b[end-31:end])
        @test gap.available==DateTime(2014)
        @test fit.identity=="small+wind-gap-"*gap.checksum[1:16]
        config = SS.load_snapshot_model(folder;stations=nothing,wind_gap=path)
        baseline = SS.load_snapshot_model(folder;stations=nothing)
        @test config.model.identity==fit.identity
        @test config.model_sha256==bytes2hex(sha256(baseline.model_sha256*"\n"*gap.checksum))
        @test SS.verify_model(config)===true
        config.model.wind_gap.trees[1,1].leaf[1] += 1
        @test_throws ArgumentError SS.verify_model(config)

        ages = (7200,7200,10,120)
        @test SF.wind_gap_start(18.541033f0,ages)
        @test SF.wind_gap_start(1.,(7200,7204,9,124))
        for sd in (NaN,Inf,0.,-1.,nextfloat(18.541033f0))
            @test !SF.wind_gap_start(sd,ages)
        end
        for a in ((2880,7200,10,120),(7200,7199,10,120),(7200,7200,11,120),
                  (7200,7200,10,125),(7200,7200,7200,120),(7200,7200,10,7200))
            @test !SF.wind_gap_start(1.,a)
        end

        shift!(p,initial=copy(p),second=fit.second,depth=-15.) =
            SF.wind_gap_point!(p,initial,gap,1.,ages,Float32[NaN],second,depth)
        p = fill(-15.,8)
        @test shift!(p)
        @test p==[-15.,-16.,-15.,-17.,-16.,-16.,-16.,-17.]
        @test shift!(p,fill(-15.,7))==false
        for t in (-30.,-50.,-100.,-150.,-200.,-250.,-300.)
            p = fill(t+1,8)
            @test !shift!(p)
            @test p==fill(t+1,8)
        end
        p = fill(-1999.5,8)
        @test shift!(p)
        @test p[end]==minimum(p)==-2000.
        p = fill(-15.,8)
        @test shift!(p,copy(p),SF.SecondOpinion(1.,-100.,.8,-297.),-150.)
        @test p[7]==-15.5

        h = history(sample_history())
        issue = 60*24*34
        lost = SF.KnownUntil(0,0,issue÷5-1,issue÷60-1,2.)
        a = SF.forecast_if_current(plain,h,issue;known=lost)
        f = SF.forecast_if_current(fit,h,issue;known=lost)
        @test f.identity==fit.identity
        @test f.hourly==a.hourly+[0.,-1.,0.,-2.,-1.,-1.,-1.]
        @test f.lowest==min(a.lowest,minimum(f.hourly))
        @test f.low==a.low && f.median==a.median && f.high==a.high && f.odds==a.odds
        @test f.equation==a.equation
        fresh = SF.known_at(issue;level_error=2.)
        for known in (fresh,SF.KnownUntil(0,0,lost.index,lost.hour),
                      SF.KnownUntil(0,0,lost.index-2,lost.hour,2.))
            @test SF.forecast(fit,h,issue;known).hourly==SF.forecast(plain,h,issue;known).hourly
        end
        @test isnothing(SF.forecast_if_current(fit,h,issue;known=SF.KnownUntil(0,0,0,SF.NO_HOUR)))
        write(path,wind_gap_fixture(folder;available=h.origin+Minute(issue)))
        @test SF.forecast(load(),h,issue;known=lost).hourly==f.hourly
        @test_throws "unavailable" SF.forecast(load(),h,issue-1)
        small_model(folder;second="0.1,-40,0.8,-2000")
        @test_throws "different fit" load()
    end
end
