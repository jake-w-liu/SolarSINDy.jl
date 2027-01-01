@testset "Delayed wind and falling ground levels" begin
    t = 3600
    a = (5,30,10,55)
    cutoff = SF.KnownUntil(719,714,718,58)
    start(k=cutoff,ages=a,sd=0.) = SF.ground_decline_start(t,k,ages,sd)
    @test start()
    @test start(cutoff,a,18.541033f0)
    @test start(SF.KnownUntil(714,719,720,59),(30,5,0,0),3.)
    @test start(SF.KnownUntil(0,0,718,58),(7200,7200,10,59))
    @test !start(SF.KnownUntil(715,719,718,58),(250,35,10,55))
    @test !start(SF.KnownUntil(719,719,718,58),(7200,7200,10,55))
    @test !SF.ground_decline_start(t-1,cutoff,a,0.)
    for sd in (-1.,Inf,NaN,nextfloat(18.541033f0))
        @test !start(cutoff,a,sd)
    end
    for ages in ((10,10,10,0),(-1,30,10,0),(30,-1,10,0),(5,30,11,5),
                 (5,30,-1,0),(5,30,10,-1),(5,30,10,60))
        @test !start(cutoff,ages)
    end
    cols = SF.GROUND_DECLINE_COLUMNS()
    names = last(SF.input_name_lists())
    @test Tuple(names[collect(cols)]) == ("index_change_15","index_change_30","index_change_60",
                                         "equation_error_1","equation_error_3")
    x = (-3.,-7.,-13.,-10.,4.)
    # Slopes −12, −14 and −13 have median −13. A first hourly mean
    # 2 nT below issue explains −4 nT/h. The remaining rate is −9.
    rate(y=x,l=-60.,m=-62.) = SF.ground_decline_rate(l,m,y)
    @test rate()==-9.
    @test rate((-9.,-50.,-110.,-80.,0.))==-30.
    @test rate((-2.,-8.,-12.,-4.,2.))==-4.
    @test rate(x,-60.,-60.)==0.
    @test rate(x,-60.,-59.)==0.
    @test rate(x,-60.,-68.)==0.
    @test rate(x,Inf,-62.)==0.
    for i in 1:5, bad in (NaN,Inf,-Inf)
        @test rate(Base.setindex(x,bad,i))==0.
    end
    for i in 1:4
        @test rate(Base.setindex(x,0.,i))==0.
    end
    # Independently integrate the response and its area with RK4.
    u = clock = 0.
    f(t,x) = exp(-t)-x/7.7
    dt = 1/240
    for hour in 1:3
        area = 0.
        for _ in 1:240
            k1 = f(clock,u)
            v2 = u+dt*k1/2
            k2 = f(clock+dt/2,v2)
            v3 = u+dt*k2/2
            k3 = f(clock+dt/2,v3)
            v4 = u+dt*k3
            k4 = f(clock+dt,v4)
            area += dt*(u+2v2+2v3+v4)/6
            u += dt*(k1+2k2+2k3+k4)/6
            clock += dt
        end
        @test area ≈ SF.ground_decline_response(hour) atol=2.e-10
    end
    adjust!(p) = SF.ground_decline_point!(p,-60.,x)
    @test_throws DimensionMismatch adjust!(zeros(7))
    @test_throws DimensionMismatch SF.ground_decline_point!(zeros(8),-60.,x[1:4])
    invalid = [fill(-62.,7);NaN]
    @test_throws ArgumentError adjust!(invalid)
    @test isequal(invalid,[fill(-62.,7);NaN])
    p = fill(-62.,8)
    @test adjust!(p)
    @test p[1:3] ≈ -62 .- 9 .* [.097015672581385,.060700153417560,.045100322934723] atol=1.e-12
    @test p[4:7]==fill(-62.,4) && p[end]==p[1]
    for threshold in (-30.,-50.,-100.,-150.,-200.,-250.,-300.), T in (Float32,Float64)
        points = fill(nextfloat(T(threshold)),8)
        old = copy(points)
        @test !SF.ground_decline_point!(points,threshold+2.,x)
        @test points==old
        fill!(points,T(threshold))
        @test SF.ground_decline_point!(points,threshold+2.,x)
        @test all(points[1:3].<threshold) && points[8]==points[1]
    end
    p = [-62.,-99.9,-93.,-89.,-88.,-87.,-85.,-104.]
    @test adjust!(p)
    @test p[1]<-62. && p[2]==-99.9 && p[3]<-93. && p[8]==-104.
end

@testset "The wind cutoff controls the falling-index adjustment" begin
    m = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    t = 18*1440+45
    k = SF.known_at(t;wind_delay=30,plasma_delay=30)
    function decline_inputs!(x)
        fill!(x.bz,-3.)
        fill!(x.b,hypot(3.,3.))
        fill!(x.index,-40.)
        fill!(x.dst,-40.)
        for i in k.index-12:k.index
            x.index[i] = -40-2*(i-k.index+12)
        end
    end
    h = constant_history(decline_inputs!)
    raw = SF.forecast(m,h,t;known=k)
    f = SF.forecast_if_current(m,h,t;known=k,ground_decline=true)
    @test f.ages==(30,30,5,45)
    @test f.identity==raw.identity*"+ground-decline"
    @test f.hourly[1]<raw.hourly[1] && raw.hourly[1]<raw.level
    @test f.hourly[4:7]==raw.hourly[4:7]
    @test f.lowest==min(raw.lowest,minimum(f.hourly))
    @test f.lowest<=raw.lowest
    for key in fieldnames(SF.StormForecast)
        key in (:identity,:hourly,:lowest) && continue
        @test isequal(content(getfield(f,key)),content(getfield(raw,key)))
    end
    for lag in (0,5,6,25)
        known = SF.known_at(t;wind_delay=lag,plasma_delay=lag)
        p = SF.forecast(m,h,t;known)
        q = SF.forecast(m,h,t;known,ground_decline=true)
        @test p.hourly==q.hourly && p.lowest==q.lowest
    end
    @test same(raw,SF.forecast(m,h,t;known=k))
    @test same(f,SF.forecast(m,h,t;known=k,ground_decline=true))
    @test SF.forecast(m,h,t;known=k,estimated_dst=true,ground_decline=true).hourly==raw.hourly
    for sd in (2.,18.541033f0,nextfloat(18.541033f0))
        known = SF.KnownUntil(k.field,k.plasma,k.index,k.hour,sd)
        p = SF.forecast(m,h,t;known)
        q = SF.forecast(m,h,t;known,ground_decline=true)
        @test (p.hourly!=q.hourly)==(sd<=18.541033f0)
        @test content(q.distributions)==content(p.distributions)
    end
    @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,ground_decline=true)
    before = constant_history(decline_inputs!;origin=DateTime(2013))
    @test_throws ArgumentError SF.forecast(m,before,t;known=k,ground_decline=true)
    # Alter every wind bin after cutoff and all subsequent ground data.
    h.bz[k.field+1:end].=-20.
    h.b[k.field+1:end].=30.
    h.v[k.plasma+1:end].=900.
    h.p[k.plasma+1:end].=22.
    h.dst[k.hour+2:end].=-200.
    h.index[k.index+1:end].=-200.
    @test same(f,SF.forecast(m,h,t;known=k,ground_decline=true))
end

@testset "Short ground declines during an interruption of both wind feeds" begin
    t = 18*1440+45
    k = SF.known_at(t;wind_delay=240)
    aged = (135,120,5,45)
    start(cut=k,ages=aged,sd=0.,level=-32.,travel=60.) =
        SF.short_decline_start(t,cut,ages,sd,level,travel)
    @test start()
    @test start(k,(140,120,10,55),18.541033f0,nextfloat(-50f0))
    @test !start(k,aged,0.,nextfloat(-50.))
    @test !start(k,aged,1.,-50.)
    @test !start(k,aged,1.,-32.,nextfloat(60f0))
    for value in (NaN,Inf,-Inf)
        @test !start(k,aged,0.,value)
        @test !start(k,aged,0.,-32.,value)
    end
    for bad in (NaN,Inf,-1.,nextfloat(18.541033f0))
        @test !start(k,aged,bad)
    end
    for ages in ((134,120,5,45),(135,120,10,45),(135,25,5,45),
                 (135,120,0,45),(135,120,15,45),(135,120,5,60))
        @test !start(k,ages)
    end
    @test start(SF.known_at(t;wind_delay=30,plasma_delay=30))
    for (a,b) in ((5,240),(240,5),(240,25),(25,240))
        @test !start(SF.known_at(t;wind_delay=a,plasma_delay=b))
    end
    j = k.index
    h = constant_history()
    sample!(v) = (h.index[j-4:j] .= v)
    p = fill(-20.,8)
    for bad in (NaN,Inf,-Inf,1.e6)
        for i in j-2:j
            sample!((-20.,-20.,-21.,-22.,-23.))
            h.index[i] = bad
            @test SF.short_decline_rate(h,j)==0.
        end
    end
    @test SF.short_decline_rate(h,0)==SF.short_decline_rate(h,length(h.index)+1)==0.
    for v in ((-21.,-21.,-18.,-22.,-21.),(-21.,-21.,-22.,-20.,-21.),
              (-26.,-26.,-20.,-21.,-22.),(NaN,NaN,-20.,-21.,-22.))
        sample!(v)
        @test !SF.short_decline_point!(p,h,j)
        @test p==fill(-20.,8)
    end
    sample!((-20.,NaN,-20.,-21.,-22.))
    @test SF.short_decline_rate(h,j)==-12.
    @test SF.short_decline_point!(p,h,j)
    @test p[1:3] ≈ -20 .- 12 .* [0.022212007710134905,0.026026739594968415,0.03919911896693224]
    @test all(==(-20.),p[4:7]) && p[8]==p[3]
    @test_throws DimensionMismatch SF.short_decline_point!(zeros(7),h,j)
    bad = [zeros(7);NaN]
    @test_throws ArgumentError SF.short_decline_point!(bad,h,j)
    @test isequal(bad,[zeros(7);NaN])
    sample!((-20.,-20.,-20.,-25.,-31.))
    @test SF.short_decline_rate(h,j)==-50.
    for T in (Float32,Float64), bound in (-30,-50,-100,-150,-200,-250,-300)
        buffer = fill(nextfloat(T(bound)),8)
        saved = copy(buffer)
        @test !SF.short_decline_point!(buffer,h,j)
        @test buffer==saved
        fill!(buffer,T(bound))
        @test SF.short_decline_point!(buffer,h,j)==(bound> -100)
        @test buffer[8]==minimum(buffer[1:7])
    end
    p = [-12.,-49.95,-103.,-28.,-33.,-10.,-9.,-111.]
    @test SF.short_decline_point!(p,h,j)
    @test p[1]<-12. && p[2:end]==[-49.95,-103.,-28.,-33.,-10.,-9.,-111.]
end

@testset "Short declines respect issue-time limits" begin
    m = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    t = 18*1440+45
    k = SF.known_at(t;wind_delay=240)
    function fall!(x)
        x.index[k.index-4:k.index] .= (-20.,-20.,-21.,-22.,-23.)
    end
    h = constant_history(fall!)
    a = SF.forecast(m,h,t;known=k)
    b = SF.forecast_if_current(m,h,t;known=k,short_decline=true)
    @test b.identity==a.identity*"+short-decline"
    @test b.ages==(240,240,5,45)
    @test b.hourly[1:3] ≈ a.hourly[1:3] .- 12 .* collect(SF.SHORT_DECLINE_GAIN)
    @test b.hourly[4:7]==a.hourly[4:7]
    @test b.lowest==min(a.lowest,minimum(b.hourly))
    for key in fieldnames(SF.StormForecast)
        key in (:identity,:hourly,:lowest) && continue
        @test isequal(content(getfield(a,key)),content(getfield(b,key)))
    end
    @test same(a,SF.forecast(m,h,t;known=k,short_decline=false))
    @test a.hourly==SF.forecast(m,h,t;known=k,short_decline=true,estimated_dst=true).hourly
    @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,short_decline=true)
    early = constant_history(fall!;origin=DateTime(2013))
    @test_throws ArgumentError SF.forecast(m,early,t;known=k,short_decline=true)
    for sd in (3.,18.541033f0,nextfloat(18.541033f0))
        c = SF.known_at(t;wind_delay=240,level_error=sd)
        pre = SF.forecast(m,h,t;known=c)
        post = SF.forecast(m,h,t;known=c,short_decline=true)
        @test (pre.hourly!=post.hourly)==(sd<=18.541033f0)
    end
    h.index[k.index+1:end].=-200.
    h.dst[k.hour+2:end].=-200.
    h.bz[k.field+1:end].=-40.
    h.b[k.field+1:end].=45.
    h.v[k.plasma+1:end].=1100.
    h.p[k.plasma+1:end].=37.
    @test same(b,SF.forecast(m,h,t;known=k,short_decline=true))
end
