@testset "An explicit plasma interruption and fresh ground data" begin
    t = 14400
    limits = SF.known_at(t;plasma_delay=1805)
    use(ages=(5,1805,5,0),level=-150.,sd=0.,k=limits) =
        SF.plasma_injection_start(t,k,ages,level,sd)
    @test use()
    @test use((10,7195,10,59),-201.)
    @test !use((5,1805,5,0),-150.,0.,SF.known_at(t))
    @test !use((5,1805,5,0),-150.,0.,SF.known_at(t;plasma_delay=1810))
    @test !use((5,1805,5,0),-150.,0.,SF.known_at(t;wind_delay=15,plasma_delay=1805))
    @test !use((5,1805,5,0),nextfloat(-150f0))
    @test !use((5,1805,5,0),-150.,.1)
    for age in ((11,1805,5,0),(5,1800,5,0),(5,7200,5,0),(5,1805,11,0),
                (5,1805,5,60),(5,1805,5,-1),(-1,1805,5,0))
        @test !use(age)
    end
    names = last(SF.input_name_lists())
    @test Tuple(names[k] for k in SF.INJECTION_COLUMNS())==SF.INJECTION_FIELDS
    @test_throws ArgumentError SF.injection_columns([names;"bz_15"])
    @test_throws ArgumentError SF.injection_columns(filter(!=("driver_now"),names))
end

@testset "Mean response, saturation and warning boundaries" begin
    for level in (-150.,-216.,-270.),net in (0.,1.,21.),h in (2,3)
        # Integrate the exact constant-forcing solution by midpoint quadrature.
        expected = sum(level-net*7.7*(1-exp(-(h-1+(j-.5)/2048)/7.7)) for j in 1:2048)/2048
        @test SF.injection_mean(level,net,h) ≈ expected atol=2e-7
    end
    x = (-18.,3.,20.,-13.,-10.,60.,-50.,-70.,-8.,-20.,-36.,10.)
    function adjust(;values=x,point=fill(-190.,8),bound=-244.,start=-195.)
        refs = fill(bound,3,4)
        refs[:,1:2] .= -165.
        before = copy(point)
        moved = SF.plasma_injection!(point,refs,start,values)
        @test moved==(before!=point)
        @test point[[1,4,5,6,7]]==before[[1,4,5,6,7]]
        @test point[8]==min(before[8],minimum(point[1:7]))
        @test !SF.changes_warning_class(point[8],before[8])
        return point
    end
    # Both hourly proposals would pass -200. The existing minimum
    # must already have warned of that crossing.
    issued = [fill(-190.,7);-200.]
    p = adjust(;point=copy(issued))
    @test p[2:3]==[-204.,-200.]
    @test p[end]==-204.
    @test adjust()==fill(-190.,8)
    @test adjust(;point=copy(issued),bound=-185.)==issued
    @test adjust(;point=copy(issued),bound=-194.)[2] ≈ -190. - 4*(1-195/(7.7*5.4*9.5))
    shift(k,v) = Base.setindex(x,v,k)
    for (k,v) in ((1,1.),(1,-10.),(2,9.1),(3,26.),(4,0.),(5,-18.),(5,-8.99),
                  (6,0.),(6,149.),(7,0.),(8,0.),(9,0.),(10,0.),(12,1.9),(12,4.))
        @test adjust(;point=copy(issued),values=shift(k,v))==issued
    end
    for k in ((1:10)...,12)
        @test adjust(;point=copy(issued),values=shift(k,NaN))==issued
    end
    @test adjust(;point=copy(issued),values=shift(6,148.))==p
    @test adjust(;point=copy(issued),values=shift(5,-9.))==p
    @test adjust(;point=copy(issued),values=shift(2,-9.))==p
    @test adjust(;point=copy(issued),values=shift(11,NaN))[2:3]==[-190.,-200.]
    @test adjust(;point=copy(issued),values=shift(10,-10.))[3]==-190.
    @test_throws DimensionMismatch SF.plasma_injection!(zeros(7),zeros(3,4),-150.,x)
    @test_throws DimensionMismatch SF.plasma_injection!(zeros(8),zeros(2,4),-150.,x)
    @test_throws DimensionMismatch SF.plasma_injection!(zeros(8),zeros(3,4),-150.,x[1:11])
    @test_throws ArgumentError SF.plasma_injection!(fill(NaN,8),zeros(3,4),-150.,x)
    @test_throws ArgumentError SF.plasma_injection!(zeros(8),fill(Inf,3,4),-150.,x)
    @test_throws ArgumentError SF.plasma_injection!(zeros(8),zeros(3,4),NaN,x)
    @test_throws ArgumentError SF.plasma_injection!(zeros(8),zeros(3,4),-150.,shift(1,-Inf))
end

@testset "Severe plasma loss at the forecast boundary" begin
    mktempdir() do dir
        t = 14400
        k = SF.known_at(t;plasma_delay=2400)
        h = constant_history(;origin=DateTime(2014)-Day(10)) do a
            last = k.field
            a.index .= -90.
            a.dst .= -90.
            a.index[last-35:last] .= range(-91.,-202.;length=36)
            a.dst[k.hour-1:k.hour+1] .= (-98.,-120.,-181.)
            a.bz .= 1.
            a.bz[last-65:last-12] .= -14.
            a.bz[last-11:last] .= -19.
            a.b .= hypot.(a.by,a.bz,1.)
        end
        update = small_model(dir)
        tree_file(joinpath(dir,"corrections.trees"),
                  (ensemble_bytes("correction_$j",0,j==8 ? -80. : 25.) for j in 1:8)...)
        update()
        model = SF.load_storm_model(dir)
        @test_throws ArgumentError SF.forecast(model,h,t-1;known=k,plasma_injection=true)
        @test_throws ArgumentError SF.forecast(SF.equation_only_model(),h,t;known=k,plasma_injection=true)
        base = SF.forecast(model,h,t;known=k)
        @test same(base,SF.forecast(model,h,t;known=k,plasma_injection=false))
        new = SF.forecast_if_current(model,h,t;known=k,plasma_injection=true)
        @test new !== nothing
        @test new.identity==base.identity*"+plasma-injection"
        @test all(new.hourly[2:3] .< base.hourly[2:3])
        @test new.hourly[[1,4,5,6,7]]==base.hourly[[1,4,5,6,7]]
        @test !SF.changes_warning_class(new.lowest,base.lowest)
        for field in (:driver,:level,:equation,:ages,:odds,:low,:median,:high)
            @test isequal(getproperty(new,field),getproperty(base,field))
        end
        together = SF.forecast(model,h,t;known=k,plasma_injection=true,delay_consensus=true)
        @test together.hourly==new.hourly
        @test together.identity==base.identity*"+delay-consensus+plasma-injection"
        for series in (h.v,h.n,h.t,h.p)
            series[k.plasma+1:end] .= NaN
        end
        @test same(new,SF.forecast(model,h,t;known=k,plasma_injection=true))
        current = SF.forecast(model,h,t)
        @test current.ages==base.ages
        @test SF.forecast(model,h,t;plasma_injection=true).hourly==current.hourly
    end
end
