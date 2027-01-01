@testset "Driving used by the storm equation" begin
    m = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    t = 18*1440 + 13
    k = SF.known_at(t; wind_delay=23)
    ws = SF.Workspace()
    predict(model, h) = SF.forecast_if_current(model, h, t; known=k, workspace=ws)
    full = constant_history()
    f = predict(m,full)
    @test f.driving isa SF.DriverForecast
    @test f.driving.origin == full.origin + Minute(5k.field) == f.time - Minute(f.ages[1])
    @test f.driving.source === :fitted && f.driving.reason === :none
    @test f.driving.hourly == Tuple(f.driver)
    @test all(x -> isapprox(x,.6;rtol=1e-6), f.driving.hourly)

    # Field strength can be missing even with usable speed and Bz.
    h = constant_history(x -> fill!(x.b,NaN))
    g = predict(m,h)
    @test g.driving.origin == f.driving.origin
    @test g.driving.source === :relaxation && g.driving.reason === :no_scale
    @test all(isnan,g.driver)
    @test all(isfinite, [g.hourly; g.lowest; g.equation; g.low; g.median; g.high; vec(g.odds)])
    # 400 km/s and -1 nT give 0.4 mV/m. Solve the scalar relaxation
    # once at 30 minutes, then advance by one hour per knot.
    q = exp(-1/3)
    expected = [.35 + .05*sqrt(q)*q^(j-1) for j in 1:7]
    @test collect(g.driving.hourly) ≈ expected
    @test all(diff(collect(g.driving.hourly)) .< 0)
    e = predict(SF.equation_only_model(),full)
    @test e.driving.source === :relaxation && e.driving.reason === :no_model
    @test e.driving.hourly == g.driving.hourly && all(isnan,e.driver)

    # A real northward field implies zero initial driving. This is
    # distinguishable from no usable wind at all.
    north = constant_history(x -> (fill!(x.b,NaN); fill!(x.bz,1.)))
    r = predict(m,north)
    @test r.driving.source === :relaxation
    @test first(r.driving.hourly) ≈ .35*(1-sqrt(q))
    @test all(diff(collect(r.driving.hourly)) .> 0)

    missing = constant_history(x -> fill!(x.bz,NaN))
    a = predict(m,missing)
    @test a.driving.origin === nothing
    @test a.driving.source === :quiet && a.driving.reason === :no_scale
    @test a.driving.hourly == ntuple(_ -> .35,7)
    @test all(isfinite,a.hourly) && all(isnan,a.driver)
    @test SF.forecast_if_current(m,missing,t;known=SF.KnownUntil(0,0,0,SF.NO_HOUR)) === nothing

    # A lone bin can supply the wind clock but too little information
    # for a trailing mean. Later packets must never fill the gap.
    sparse = constant_history() do x
        x.b[1:k.field] .= NaN
        x.bz[1:k.field-1] .= NaN
    end
    u = predict(m,sparse)
    @test u.driving.origin == f.driving.origin
    @test u.driving.source === :quiet && u.driving.hourly == a.driving.hourly
    for x in (sparse.bz,sparse.b,sparse.bx,sparse.by)
        x[k.field+1:end] .= 42.
    end
    @test same(u,predict(m,sparse))
    @test same(g,predict(m,h))
    @test same(f,predict(m,full))
    fill!(f.driver,0.)
    @test all(>(.5),f.driving.hourly)

    # Preserve both previous construction interfaces. Older hand-built
    # objects cannot identify how the missing wind was filled.
    for n in (13,15)
        old = SF.StormForecast(ntuple(i -> getfield(g,i), n)...)
        @test old.driving === nothing
        @test old.hourly == g.hourly && isequal(old.driver,g.driver)
        @test SF.chance_of_lowest(old,-50.) == SF.chance_of_lowest(g,-50.)
    end

    # A partial or corrupt prediction cannot be labeled a valid fallback.
    state = SF.prepare!(ws,full,m.equation,SF.WindRun(m.equation,full),t,k)
    SF.predict_wind!(ws,m,state)
    ws.hours[3] = NaN
    @test_throws ArgumentError SF.driving_forecast(m,full,state,ws)
    @test_throws ArgumentError SF.driving_forecast(SF.equation_only_model(),full,state,ws)
end
