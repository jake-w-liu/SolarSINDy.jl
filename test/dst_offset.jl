@testset "Offsets during a delayed Dst report" begin
    change(args...)=SF.dst_offset_change(args...)
    ages = (5,5,5,120)
    @test change(-50.,ages,0.,.5,12.,2.) == -2.5
    @test change(-50.,ages,0.,.5,-12.,-2.) == 2.5
    @test change(-50.,ages,0.,nextfloat(.5),-12.,-2.) == 2.5
    @test change(-50.,ages,0.,nextfloat(.5f0),-12.,-2.) == 0.
    @test change(-50.,ages,0.,3.,12.,2.) == -2.5
    @test change(-50.,(10,10,10,419),0.,0.,30.,0.) == -5.
    @test change(-50.,(10,10,10,415),0.,0.,-30.,0.) == 5.
    for bad in ((5,5,5,119),(5,5,5,420),(11,5,5,120),(5,11,5,120),
                (5,5,11,120),(-1,5,5,120),(5,-1,5,120),(5,5,-1,120))
        @test change(-60.,bad,0.,.1,4.,0.)==0.
    end
    for level in (NaN,Inf,-Inf,-49.9,nextfloat(-50f0))
        @test change(level,ages,0.,.4,10.,4.)==0.
    end
    for error in (NaN,Inf,1.e-12,1.,18.54)
        @test change(-60.,ages,error,.4,10.,4.)==0.
    end
    for bad in (NaN,Inf,-Inf)
        @test change(-60.,ages,0.,bad,0.,2.)==0.
        @test change(-60.,ages,0.,.4,bad,2.)==0.
        @test change(-60.,ages,0.,.4,0.,bad)==0.
    end
    update!(p,adj)=SF.dst_offset_point!(p,-60.,ages,0.,.4,0.,adj*4)
    @test_throws DimensionMismatch update!(zeros(7),2.)
    bad = [fill(-70.,7);NaN]
    @test_throws ArgumentError update!(bad,-2.)
    @test bad[1:7]==fill(-70.,7)
    @test !update!(fill(-70.,8),0.)
    for threshold in (-30.,-50.,-100.,-150.,-200.,-250.,-300.), sign in (1,-1)
        p=fill(sign==1 ? threshold : threshold+1.,8)
        orig=copy(p)
        @test !update!(p,sign*3.)
        @test p==orig
    end
    p=[-99.,-75.,-50.,-65.,-67.,-69.,-73.,-105.]
    @test update!(p,-4.)
    @test p==[-99.,-79.,-54.,-65.,-67.,-69.,-73.,-105.]
    q=fill(-65.,8)
    @test update!(q,-3.)
    @test q==[fill(-68.,3);fill(-65.,4);-68.]
    @test update!(q,3.)
    @test q==[fill(-65.,7);-68.]
end

@testset "A delayed ground report uses only data received before issue" begin
    m = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    t = 18*1440+15
    k = SF.known_at(t;dst_delay_hours=2)
    function inputs(x)
        fill!(x.index,-80.)
        fill!(x.dst,-80.)
        x.dst[k.hour+1]=-68.
    end
    h = constant_history(inputs)
    raw = SF.forecast(m,h,t;known=k)
    d = SF.forecast_if_current(m,h,t;known=k,dst_offset=true)
    @test d.ages==(5,5,5,135)
    @test d.level<=-50.
    @test d.identity==raw.identity*"+dst-offset"
    # Dst−SYM-H equals 12 nT in the last known hour and zero in
    # the preceding five. Shrinking 12 toward 2 changes it by −2.5 nT.
    expected = copy(raw.hourly)
    for j in 1:3
        next = expected[j]-2.5
        if all(a->(expected[j]<=a)==(next<=a),(-30,-50,-100,-150,-200,-250,-300))
            expected[j] = next
        end
    end
    @test expected!=raw.hourly && d.hourly==expected
    @test d.lowest==min(raw.lowest,minimum(expected))
    @test content(raw.distributions)==content(d.distributions)
    for key in (:time,:ages,:level,:equation,:odds,:low,:median,:high,:driver,:driving)
        @test isequal(getproperty(d,key),getproperty(raw,key))
    end
    @test SF.forecast(m,h,t;known=k,dst_offset=true,dst_lag=true).hourly==expected
    @test SF.forecast(m,h,t;known=k,dst_offset=true,estimated_dst=true).hourly==raw.hourly
    for lag in (0,1,7,24)
        known=SF.known_at(t;dst_delay_hours=lag)
        @test SF.forecast(m,h,t;known,dst_offset=true).hourly==SF.forecast(m,h,t;known).hourly
    end
    @test same(raw,SF.forecast(m,h,t;known=k))
    @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,dst_offset=true)
    before=constant_history(inputs;origin=DateTime(2013))
    @test_throws ArgumentError SF.forecast(m,before,t;known=k,dst_offset=true)
    h.dst[k.hour+2:end].=-450.
    h.index[k.index+1:end].=-450.
    @test same(d,SF.forecast(m,h,t;known=k,dst_offset=true))
end
