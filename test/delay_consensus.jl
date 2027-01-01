@testset "Wind cutoffs and actual observations" begin
    t = 14400
    allows(age=(90,90,5,0),level=-72.,sd=0.; known=SF.known_at(t;wind_delay=60)) =
        SF.delayed_wind(t,known,age,level,sd)
    @test allows()
    @test allows((15,15,10,55),-50.;known=SF.known_at(t;wind_delay=15))
    @test !allows(;known=SF.known_at(t))
    @test !allows(;known=SF.known_at(t;wind_delay=10))
    @test !allows(;known=SF.known_at(t;wind_delay=60,plasma_delay=30))
    for age in ((55,55,5,0),(90,85,5,0),(7200,7200,5,0),(90,90,11,0),
                (90,90,-1,0),(90,90,5,60),(90,90,5,-1))
        @test !allows(age)
    end
    for level in (-150.,-151.,-49.,NaN)
        @test !allows((90,90,5,0),level)
    end
    for sd in (1.,NaN,Inf)
        @test !allows((90,90,5,0),-80.,sd)
    end
end

@testset "Constant electric field and pressure" begin
    w = SF.Workspace().window
    fill!(w.driver,2.)
    fill!(w.pressure,4.)
    level = -71.
    # Keep all three hours inside the measured wind. For constant input,
    # the exact solution approaches its equilibrium exponentially.
    measured = SF.PresentWind(2.,4.,4.,36,180.,SF.WINDOW_BINS-35)
    refs = SF.delay_trajectories(w,measured,level,fill(3.,7))
    @test eltype(refs)==Float32 && size(refs)==(3,4)
    for (c,tau,q,p) in ((1,2.4exp(9.74/6.69),-4.4*1.51,7.26*2-11),
                         (3,7.7,-5.4*1.5,.20sqrt(6241.5*4)-20))
        x = level-p
        for h in 1:3
            expected = sum(p+q*tau+(x-q*tau)*exp(-j/(12tau)) for j in 12(h-1)+1:12h)/12
            @test isapprox(refs[h,c],expected;atol=3e-5,rtol=0.)
            @test refs[h,c]==refs[h,c+1]
        end
    end
    # When wind has already arrived, the pressure at the beginning of
    # the reference is the measured half-hour mean, not its extrapolation.
    late = SF.PresentWind(2.,4.,2.,8,40.,SF.WINDOW_BINS+13)
    driving = Float64[3,4,1,3,2,1,0]
    delayed = SF.delay_trajectories(w,late,level,driving)
    back = SF.run_second!(zeros(8),w,late,level;driving)
    @test delayed[:,2] ≈ back[1:3] atol=4e-5 rtol=0.
    @test delayed[:,3] ≈ SF.burton_relaxing(w,late,level)[1:3] atol=4e-5 rtol=0.
    @test delayed[:,1]!=delayed[:,2] && delayed[:,3]!=delayed[:,4]
    @test SF.delay_trajectories(w,late,level,fill(NaN,7))==
          SF.delay_trajectories(w,late,level,fill(SF.QUIET_FIELD_MV_M,7))
    @test_throws DimensionMismatch SF.delay_trajectories(w,late,level,zeros(6))
    @test_throws ArgumentError SF.delay_trajectories(w,late,level,fill(-1.,7))
    @test_throws ArgumentError SF.delay_trajectories(w,late,level,fill(Inf,7))
end

@testset "Ground support and a unanimous physical vote" begin
    up = (4.,8.,12.,1.,2.,3.)
    down = .-up
    refs = fill(-64.,3,4)
    before = [-74.,-78.,-86.,-69.,-69.,-69.,-69.,-93.]
    p = copy(before)
    @test SF.delay_consensus!(p,refs,-70.,90,.5,30.,90,up)
    @test p ≈ [-74.,-78+24/7,-79.6,-69.,-69.,-69.,-69.,-93.]
    for h in 2:3, ref in (-70.,refs[h,:]...)
        @test abs(p[h]-ref)<abs(before[h]-ref)
    end
    dissent = copy(refs)
    dissent[1,1] = -76.
    p = copy(before)
    @test SF.delay_consensus!(p,dissent,-70.,90,.5,30.,90,up)
    @test p[2] ≈ -78+24/7
    @test p[3]==before[3]
    p = copy(before)
    @test !SF.delay_consensus!(p,dissent,-70.,91,.5,30.,91,up)
    @test p==before
    p[3] = -76.
    @test SF.delay_consensus!(p,refs,-70.,90,.5,30.,90,up)
    @test p[3]==-74.5
    # A short decline is attenuated only after checking the warning band.
    p = [-79.,-80.,-84.,-71.,-71.,-71.,-71.,-84.]
    @test SF.delay_consensus!(p,fill(-92.,3,4),-90.,60,0.,50.,60,down)
    @test p[3]==-84.75 && p[end]==minimum(p[1:7])
    p = [-45.,-47.,-44.,-40.,-40.,-40.,-40.,-47.]
    @test SF.delay_consensus!(p,fill(-57.,3,4),-70.,60,.25,50.,60,down)
    @test p[2]==-47. && p[3]<-44.
    for motion in (down,(0.,0.,9.,2.,2.,2.),(1.,1.,12.,-6.1,0.,0.),
                   (1.,2.,NaN,2.,3.,4.),(1.,2.,12.,NaN,3.,4.))
        p = copy(before)
        @test !SF.delay_consensus!(p,refs,-70.,90,.5,30.,90,motion)
        @test p==before
    end
    for (age,lag,ok) in ((120,120,true),(121,120,false),(749,749,false),(750,750,true),
                         (755,750,true),(840,749,false),(7199,750,true))
        p = copy(before)
        @test SF.delay_consensus!(p,refs,-70.,age,.5,30.,lag,up)==ok
        @test (p==before)==!ok
    end
    for (e,ok) in ((.5,true),(Float64(nextfloat(.5f0)),false))
        @test SF.delay_consensus!(copy(before),refs,-70.,90,e,30.,90,up)==ok
    end
    p = [-115.,-117.,-120.,-108.,-108.,-108.,-108.,-122.]
    @test !SF.delay_consensus!(copy(p),fill(-104.,3,4),-110.,60,0.,50.,60,up)
    @test SF.delay_consensus!(p,fill(-104.,3,4),-110.,900,1.,50.,900,up)
    @test p[2]==-117. && p[3]>-120.
    for (motion,ok) in ((up,true),((-1.,1.,1.,0.,0.,0.),true),((-1.,-1.,1.,0.,0.,0.),false),
                       ((1.,NaN,1.,0.,0.,0.),false),((1.,1.,1.,0.,-1.,0.),false),
                       ((1.,1.,1.,0.,1.,-1.),false),((1.,1.,1.,0.,NaN,1.),false))
        @test SF.delay_consensus!(copy(before),refs,-70.,900,.5,30.,800,motion)==ok
    end
    p = [-60.,-61.,-62.,-60.,-60.,-60.,-60.,-70.]
    @test SF.delay_consensus!(copy(p),fill(-78.,3,4),-70.,850,2.,50.,850,down)
    @test !SF.delay_consensus!(copy(p),fill(-78.,3,4),-70.,850,3.,50.,850,down)
    deep = [-102.,-103.,-104.,-90.,-90.,-90.,-90.,-120.]
    @test !SF.delay_consensus!(copy(deep),fill(-124.,3,4),-110.,900,0.,50.,900,(-2.,-1.,-2.,-2.,1.,-1.))
    @test SF.delay_consensus!(copy(deep),fill(-124.,3,4),-110.,900,0.,50.,900,down)
    @test_throws DimensionMismatch SF.delay_consensus!(copy(before),refs,-75.,60,0.,50.,60,up[1:5])
    @test_throws DimensionMismatch SF.delay_consensus!(zeros(8),zeros(2,4),-75.,60,0.,50.,60,up)
    @test_throws ArgumentError SF.delay_consensus!(copy(before),fill(NaN,3,4),-75.,60,0.,50.,60,up)
    @test_throws ArgumentError SF.delay_consensus!(copy(before),refs,-75.,60,0.,0.,60,up)
    @test_throws ArgumentError SF.delay_consensus!(copy(before),refs,-75.,60,0.,50.,61,up)
    @test_throws ArgumentError SF.delay_consensus!(copy(before),refs,-75.,60,0.,50.,60,fill(Inf,6))
end

@testset "Delivery delay at the public forecast boundary" begin
    mktempdir() do dir
        update = small_model(dir)
        tree_file(joinpath(dir,"corrections.trees"),
                  (ensemble_bytes("correction_$k",0,-12.0-6k) for k in 1:8)...)
        update()
        model = SF.load_storm_model(dir)
        t = 14400
        k = SF.known_at(t;wind_delay=90)
        h = constant_history(;origin=DateTime(2014)-Day(10)) do a
            a.index .= -80.
            a.index[k.index-1:k.index] .+= 17.
            a.dst .= -75.
            a.bz .= 1.
        end
        @test_throws ArgumentError SF.forecast(model,h,t-1;known=k,delay_consensus=true)
        @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,delay_consensus=true)
        base = SF.forecast(model,h,t;known=k)
        @test same(base,SF.forecast(model,h,t;known=k,delay_consensus=false))
        revised = SF.forecast_if_current(model,h,t;known=k,delay_consensus=true)
        @test revised !== nothing
        @test revised.identity == base.identity*"+delay-consensus"
        @test revised.hourly[[1,4,5,6,7]] == base.hourly[[1,4,5,6,7]]
        @test revised.hourly[2:3] != base.hourly[2:3]
        @test revised.lowest == min(base.lowest,minimum(revised.hourly))
        for field in (:driver,:level,:equation,:ages,:odds,:low,:median,:high)
            @test isequal(getproperty(revised,field),getproperty(base,field))
        end
        # Readings after either cutoff are invisible. A fresh feed with
        # the same actual holes in the history is not a declared delay.
        for series in (h.bx,h.by,h.bz,h.b,h.v,h.n,h.t,h.p)
            series[k.field+1:end] .= NaN
        end
        @test same(revised,SF.forecast(model,h,t;known=k,delay_consensus=true))
        current = SF.forecast(model,h,t)
        @test current.ages==base.ages
        @test SF.forecast(model,h,t;delay_consensus=true).hourly==current.hourly
    end
end
