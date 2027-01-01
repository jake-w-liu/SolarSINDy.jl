@testset "Outage wind model, pressure units and receipt cutoffs" begin
    t = 32*1440
    n = t÷5 + 12*8
    origin = DateTime(2000,2,1)
    blank(v) = fill(Float64(v),n)
    history() = SF.StormHistory(origin,blank(3),blank(0),blank(-4),blank(5),
        blank(430),blank(6),blank(1e5),blank(2),blank(0),0,Float64[])
    h = history()
    k = SF.known_at(t;plasma_delay=48*60)
    window = SF.WindWindow()
    coef(x,n=SF.OUTAGE_SPEED_FEATURES) = ntuple(i -> i==1 ? x : 0.,n)
    function model(v=11.; pressure=nothing,first=origin)
        p = ntuple(j->coef(isnothing(pressure) ? Float64(j) : pressure,SF.OUTAGE_FEATURES),7)
        SF.OutageWindModel(first,200,210,80.,coef(v),p)
    end
    getwind(m=nothing;known=k,extended=false) = SF.forecast_outage_speed(h,t;known,window,
        extended_memory=extended,wind_model=m,include_pressure=!isnothing(m))
    plain = getwind()
    @test propertynames(plain)==(:issue,:field_age,:plasma_age,:baseline,:hourly,:source)
    @test plain == SF.forecast_outage_speed(h,t;known=k)
    # An unchanging vector has zero directional and magnitude variance.
    initial = SF.newest_known(h,k,t)
    raw = SF.outage_profile(h,initial,plain)
    profile = SF.outage_speed_profile(raw)
    @test length(profile)==SF.OUTAGE_SPEED_FEATURES && all(isfinite,profile)
    @test collect(profile[1:21])==collect(raw)
    @test maximum(abs,profile[22:24])<1.e-7
    # Equal field strengths and opposite unit vectors separate a turn
    # from compression, independently of the choice of component axes.
    flip = initial.field-35:initial.field
    h.bx[flip] .*= -1
    h.bz[flip] .*= -1
    turn = SF.outage_speed_profile(SF.outage_profile(h,initial,plain))
    @test turn[22]≈36/37 && turn[23]≈1. && iszero(turn[24])
    h=history()
    h.b[flip].=15.
    h.bx[flip].=9.
    h.bz[flip].=-12.
    compressed = SF.outage_speed_profile(SF.outage_profile(h,initial,plain))
    @test compressed[22]<1.e-12 && compressed[23]<1.e-7 && compressed[24]≈.5
    h=history()
    m = model()
    f = getwind(m)
    drifting = SF.OutageWindModel(origin,200,210,80.,coef(11.),m.pressure;trend=coef(-2.))
    drift = getwind(drifting)
    @test drifting.checksum != m.checksum && drift.hourly[4]==f.hourly[4]
    @test drift.pressure_npa == f.pressure_npa
    for j in 1:7
        change=11. - 2*(j-4)
        @test drift.hourly[j]≈plain.hourly[j]+change/hypot(1.,change/(600-plain.hourly[j]))
    end
    @test_throws ArgumentError SF.OutageWindModel(origin,200,210,80.,coef(0.),m.pressure;trend=coef(Inf))
    @test_throws DimensionMismatch SF.OutageWindModel(origin,200,210,80.,coef(0.),m.pressure;trend=(0.,))
    @test f.baseline == plain.baseline
    @test all(isapprox(f.hourly[j],plain.hourly[j]+11/hypot(1.,11/(600-plain.hourly[j]))) for j in 1:7)
    @test all(==(:magnetic),f.source)
    @test f.pressure_npa == ntuple(j->1.0+0.5j,7)
    @test f.pressure_source==:magnetic && f.model_checksum==m.checksum
    only_speed=SF.forecast_outage_speed(h,t;known=k,wind_model=m)
    @test only_speed.hourly==f.hourly && only_speed.pressure_npa===nothing
    @test only_speed.pressure_source==:disabled
    @test_throws ArgumentError SF.forecast_outage_speed(h,t;known=k,include_pressure=true)
    @test getwind(model(first=origin+Minute(t))).hourly == f.hourly
    @test_throws ArgumentError getwind(model(first=origin+Minute(t+1)))
    @test all(<(600.),getwind(model(300.)).hourly)       # a 600 km/s crossing
    @test getwind(model(-220.)).hourly == plain.hourly      # below the speed range
    @test getwind(model(1.e300)).source == plain.source
    for bad in (0.,-1.,nextfloat(5000.),1.e300)
        p = getwind(model(pressure=bad))
        @test p.pressure_npa===nothing && p.pressure_source==:out_of_range
    end
    @test all(==(2501.),getwind(model(pressure=5000.)).pressure_npa)
    @test_throws ArgumentError model(NaN)
    @test_throws ArgumentError model(pressure=Inf)
    @test_throws ArgumentError SF.OutageWindModel(origin,1,100,80.,coef(2.),m.pressure)
    @test_throws DimensionMismatch SF.OutageWindModel(origin,200,200,80.,coef(2.),m.pressure[1:6])
    mktempdir() do dir
        path = joinpath(dir,"wind.txt")
        @test_throws ArgumentError SF.load_outage_wind_model(path)
        @test getwind()==plain
        text = SF.outage_wind_record(m.available,m.speed_rows,m.pressure_rows,m.speed_rmse,m.speed,m.pressure)
        write(path,text*m.checksum*"\n")
        loaded = SF.load_outage_wind_model(path)
        @test getwind(loaded)==f
        dtext=SF.outage_wind_record(origin,200,210,80.,drifting.speed,drifting.pressure,drifting.trend)
        write(path,dtext*drifting.checksum*"\n")
        @test getwind(SF.load_outage_wind_model(path))==drift
        write(path,replace(dtext,"-2.0"=>"-3.0")*drifting.checksum*"\n")
        @test_throws ArgumentError SF.load_outage_wind_model(path)
        write(path,text*m.checksum)
        @test_throws ArgumentError SF.load_outage_wind_model(path)
        write(path,replace(text,"11.0"=>"12.0")*m.checksum*"\n")
        @test_throws ArgumentError SF.load_outage_wind_model(path)
        write(path,text)
        @test_throws ArgumentError SF.load_outage_wind_model(path)
        @test getwind(loaded)==f
    end
    # Corrupt everything after each independent product limit. No
    # later vector, temperature, speed or pressure may enter the fit.
    for key in (:bx,:by,:bz,:b)
        getproperty(h,key)[k.field+1:end] .= 100.
    end
    for key in (:v,:n,:p,:t)
        getproperty(h,key)[k.plasma+1:end] .= 500.
    end
    @test getwind(m)==f && getwind()==plain
    h.bx[k.field] = NaN
    @test getwind(m).pressure_npa===nothing && getwind(m).hourly==plain.hourly
    h.bx[k.field] = 501.
    @test getwind(m).pressure_source==:insufficient_history
    h.bx[k.field] = 3.
    h.bz[k.field-1:k.field] .= NaN
    @test isnothing(getwind(m))
    h=history()
    h.b[k.field-11:k.field].=15.
    @test getwind(m).hourly==getwind().hourly
    h=history()
    h.v[k.plasma] = 1200.
    @test all(>=(600.),getwind().hourly)
    @test getwind(model(-220.)).hourly==getwind().hourly
    h=history()
    lost=SF.known_at(t;plasma_delay=7*1440)
    for extension in (false,true)
        f0=getwind(;known=lost,extended=extension)
        f1=getwind(m;known=lost,extended=extension)
        @test f1.baseline==f0.baseline && f1.plasma_age==f0.plasma_age
        @test all(isapprox(f1.hourly[j],f0.hourly[j]+11/hypot(1.,11/(600-f0.hourly[j]))) for j in 1:7)
        @test getwind(;known=lost,extended=extension) == f0
    end
end

@testset "No added speed step at the two model boundaries" begin
    issue=32*1440
    known=SF.known_at(issue;plasma_delay=48*60)
    n=issue÷5
    a(x)=fill(Float64(x),n)
    h=SF.StormHistory(DateTime(2005),a(0),a(0),a(-5),a(5),a(600),a(4),a(1.e5),a(2),a(0),0,Float64[])
    weights(x,n=SF.OUTAGE_SPEED_FEATURES)=ntuple(i->i==1 ? x : 0.,n)
    pressure=ntuple(j->weights(1.,SF.OUTAGE_FEATURES),7)
    model=SF.OutageWindModel(h.origin,200,200,80.,weights(-80.),pressure)
    @test_throws ArgumentError SF.OutageWindModel(h.origin,200,200,0.,weights(-80.),pressure)
    for value in (NaN,Inf)
        @test_throws ArgumentError SF.OutageWindModel(h.origin,200,200,value,weights(-80.),pressure)
    end
    window=SF.WindWindow()
    plain()=SF.forecast_outage_speed(h,issue;known,window)
    fitted()=SF.forecast_outage_speed(h,issue;known,window,wind_model=model)
    function approach(target)
        lo,hi=600.,1200.
        for _ in 1:50
            mid=(lo+hi)/2
            h.v[known.plasma]=mid
            if plain().baseline<target
                lo=mid
            else
                hi=mid
            end
        end
        c=plain()
        @test abs(c.baseline-target)<1.e-8
        z=fitted()
        @test all(v->(v>=600)==(target>=600),z.hourly)
        return z.hourly.-c.hourly
    end
    for previous in (395.,430.,595.), edge in SF.SPEED_GUESS_RANGE
        f(x)=SF.corrected_speed(previous,previous,5.,x-previous,80.)
        for v in (edge-1e-5,edge,edge+1e-5)
            @test abs(previous-f(v))<1e-7
        end
        @test f(edge+copysign(1.,edge-previous))==previous
    end
    for prior in (400.,600.,800.)
        h.v[1:known.plasma].=prior
        low=approach(600-1.e-5)
        high=approach(600+1.e-5)
        @test maximum(abs,low.-high)<1.e-7
    end
    h.v[1:known.plasma].=420.
    for b in (15-1.e-6,15.,15+1.e-6)
        h.b[known.field-11:known.field].=b
        h.bz[known.field-11:known.field].=-b
        @test maximum(abs,fitted().hourly.-plain().hourly)<1.e-7
    end
end
