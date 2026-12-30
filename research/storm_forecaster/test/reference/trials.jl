const T = R.StormTrial
# Historical rows express sensor ages in five-minute bins.
start(;level=0.,driver=0.,error=1.,field=1,plasma=1,index=1,dst=0) =
    T.Start(level,driver,error,5 .* (field,plasma,index,dst))
base_curve() = repeat(Z,1,8)
missing_measurements() = fill(NaN,5)

@testset "Recovery uses the precision of stored inputs" begin
    levels = [-149.9999999,-150.,nextfloat(-150f0),-150.]
    falls = [-40.,-39.9999999,-40.,nextfloat(-40f0)]
    recover(a,b) = S.plasma_recovery!(fill(-190.,8),fill(-150.,7),a,4.,(5,1440,5,0),b)
    online = recover.(levels,falls)
    @test online==recover.(Float32.(levels),Float32.(falls))
    @test first.(online)==[-170.,-170.,-190.,-190.]
end

@testset "Plasma recovery gates, bounds and direction" begin
    p = fill(288.,16)
    p[1:4] = [36,162,288,1440]
    p[end] = NaN
    f,i = ones(16),ones(16)
    f[2] = i[2] = 2
    f[12:13] = i[14:15] = [3,-1]
    sd,level,fall = fill(4.,16),fill(-150.,16),fill(-40.,16)
    sd[4:7] = [1e200,2.,0.,NaN]
    level[8] = -149.99
    fall[9:11] = [-39.99,NaN,-Inf]
    initial = repeat([-190. .* ones(7); -200.],1,16)
    equation = fill(-150.,7,16)
    equation[1,:] .= -210.
    raw = repeat(base_curve(),1,1,16)
    function apply_recovery(rows;recover=true)
        point = copy(rows.initial)
        q = copy(rows.raw)
        for k in 1:16
            ages = 5 .* (f[k],p[k],i[k],0)
            # Follow the same clock and adaptive stages before recovery.
            # NaN is invalid for the native integer age tuple. Exercise the
            # physical gate directly on that last malformed row.
            if all(isfinite,ages)
                s = T.Start(level[k],0.,sd[k],Int.(ages))
                base = T.points(s,point[:,k],0.,zeros(7),zeros(7))
                point[:,k],q[:,1,k] = T.adaptive(s,base,q[:,:,k],zeros(7),missing_measurements())
            end
            recover && S.plasma_recovery!(@view(point[:,k]),equation[:,k],level[k],sd[k],ages,fall[k])
        end
        return point,q
    end
    old,ranges = apply_recovery((;initial,raw);recover=false)
    expected = copy(old)
    expected[2:7,2:5] .+= [10. 20. 20. 8.]
    point,q = apply_recovery((;initial,raw))
    @test point==expected
    @test q==ranges==raw
    @test initial==old==repeat([fill(-190.,7);-200.],1,16)
    @test first(apply_recovery((;initial,raw,y=fill(-500.,7,16),kind=fill(5,16))))==expected
    equation[2,3] = NaN
    @test_throws "nonfinite recovery" apply_recovery((;initial,raw))
    @test_throws DimensionMismatch S.plasma_recovery!(copy(initial[:,1]),equation[1:1,1],level[1],sd[1],(5,180,5,0),fall[1])
end

@testset "Pressure sign, horizon and missing measurements" begin
    point = fill(-100.,8)
    q = 10base_curve() .- 100
    ramp = [1/3,2/3,1.] .* (10/sqrt(2pi))
    for k in 1:8
        s = start(;level=k==7 ? -49.99 : -50.,driver=k==6 ? 1.99 : 2.,
                  field=k==4 ? 3 : 1,plasma=k==5 ? 3 : 1)
        obs = [k==3 ? NaN : 1.,k==2 ? 1. : 3.,k==2 ? 1. : k==8 ? -1. : 2.,NaN,NaN]
        obrien = fill(-100.,7)
        original = T.points(s,point,0.,obrien,zeros(7))
        adjusted,first = T.adaptive(s,original,q,obrien,obs)
        expected = copy(original)
        if k==1
            expected[5:7] .-= (7/25).*ramp
            expected[8] = expected[7]
        elseif k==2
            expected[5:7] .+= (8/10).*ramp
        end
        @test adjusted ≈ expected atol=1e-12 rtol=0
        @test first==q[:,1]
        @test original==point
    end
end

@testset "Old offset and uncertainty use elapsed hours" begin
    q = base_curve()
    for (k,dst) in pairs([11,12,59,72,72,72])
        s = start(;dst,index=k==5 ? 3 : 1,error=k==6 ? 1. : 0.)
        p,first = T.adaptive(s,zeros(8),q,zeros(7),[NaN,NaN,NaN,7.,2.])
        @test p[1] ≈ [0.,0.,-1.5,-2.5,0.,0.][k] atol=1e-12 rtol=0
        @test p[7]==p[1]/2
        @test p[8]==p[1]
        if k==3
            @test all(isapprox.(first,-1.5 .+ sqrt(5).*Z;rtol=1e-12,atol=0))
        elseif k in (1,5,6)
            @test first==q[:,1]
        end
        @test all(>(0),diff(first))
        @test q==base_curve()
    end
end

@testset "Uncertain onset uses observable inputs" begin
    initial = [-30.,-50.,-75.,-100.,-200.,-300.,-400.,-400.]
    function onset(row,obs)
        s = start(;dst=48,error=0.,level=row.level,index=row.index)
        T.adaptive(s,initial,base_curve(),fill(-40.,7),obs)
    end
    for k in 1:3
        row = (;level=k==2 ? -50. : 0.,index=k==3 ? 1440 : 1)
        obs = missing_measurements()
        issued = onset(row,obs)
        @test issued[1]==(k==1 ? [-30.,-50.,-66.25,-70.,-120.,-170.,-220.,-400.] : initial)
        @test issued==onset((;row...,y=fill(-500.,7),kind=k-1,view=0),obs)
        @test_throws DimensionMismatch onset(row,ones(1))
    end
end

# The native history is already keyed by issue hour, with the archive and
# received streams separate. Reject mixed views or fractional keys on entry.
function hourly_errors(minutes,y;source_view=1,query_view=1)
    source_view==query_view || error("inconsistent view")
    all(iszero,minutes .% 60) || error("expected complete hours")
    return Dict(m÷60=>copy(y[:,k]) for (k,m) in pairs(minutes))
end

@testset "Clock maturity and interpolation" begin
    minutes = 60 .* ([0,24,2160,2161,2184,2185] .+ 1)
    y = repeat([6. 3. 5. -70. -999. -999.],7,1)
    y[7,2] = NaN
    issue = 60*2185+15
    expected = [fill(.75*(3+5)/32-.25*15/31,6);.75*5/31-.25*15/31]
    bias() = T.correction(hourly_errors(minutes,y),issue,start(),issue,true)
    @test bias()==expected
    y[:,5:6] .= 500.
    @test bias()==expected
    @test_throws "view" hourly_errors(minutes,y;query_view=0)
    minutes[2] += 5
    @test_throws "complete hours" bias()
end

@testset "Cold start and quiet thresholds" begin
    minutes = [60,1500,2940]
    function cold(driver)
        past = Dict{Int,Vector{Float64}}()
        map(eachindex(minutes)) do i
            s = start(;level=i==2 ? -30. : 0.,driver=i==1 ? driver : 0.)
            m = minutes[i]
            b = T.correction(past,m,s,m,true)
            T.quiet(s) && (past[m÷60]=ones(7))
            b
        end
    end
    a = cold(0.)
    @test all(iszero,a[1]) && all(iszero,a[2])
    @test all(==(1/31),a[3])
    @test all(v->all(iszero,v),cold(2.))
end

@testset "Delayed pages cannot resolve later residuals" begin
    y = repeat([3. 9.],7,1)
    bias(a) = T.correction(hourly_errors([60,1500],y),2940,start(),a,true)
    before = bias.([1624,1625,185])
    @test before[1]==fill(3/31,7)
    @test before[2]==[12/32;fill(3/31,6)]
    @test before[3]==[3/31;zeros(6)]
    y[2:7,2] .= -15
    @test bias.([1624,1625,185])==before
    @test_throws ArgumentError bias(2941)
end

@testset "Observable switches and minimum" begin
    initial = [zeros(7);-10.]
    for k in 1:10
        s = start(;field=k<=4 ? [84,85,85,85][k] : 1,index=k==3 ? 3 : k>=8 ? 1440 : 1,
                  error=k==4 ? 0. : k>=8 ? NaN : 1.,driver=k in 5:7 ? 2. : 0.,
                  plasma=k==6 ? 3 : 1,level=k>=7 ? [-100.,-50.,-49.,-50.][k-6] : 0.,
                  dst=k==10 ? 289 : 0)
        for alt in (-72.,-36.)
            expected = copy(initial)
            if k==2
                expected[[1,8]] .= -15.
            elseif k in (5,8)
                step = alt== -72. ? -6. : k==5 ? -3. : -1.5
                expected[1:7] .= step .* (0:6)
                expected[8] = minimum(expected)
            end
            @test T.points(s,initial,-30.,fill(alt,7),zeros(7))==expected
            @test initial[8]==-10.
        end
        if k==5
            @test_throws ArgumentError T.points(s,initial,-30.,[fill(-36.,6);NaN],zeros(7))
        end
    end
end

@testset "Clock taper uses the initial minimum" begin
    for (value,expected) in zip((0.,-15.,-30.,-60.,-150.),(4.,3.,2.,2.,2.))
        p = T.points(start(),[zeros(7);value],0.,zeros(7),fill(4.,7))
        @test p[1]==expected
        @test p[8]==value
    end
end

@testset "One-sided gap preserves all storm thresholds" begin
    for (k,age) in pairs([12,13,288,289,24,24])
        a = k==5 ? 2 : 1
        s = start(;field=a,plasma=a,index=age,dst=age)
        q = base_curve()
        q[:,1] .-= (k==6 ? 30. : 29.)
        initial = copy(q)
        _,first = T.adaptive(s,zeros(8),q,zeros(7),missing_measurements())
        @test first[6]-q[6,1]==[0,1,1,0,0,0][k]
        @test first[1:4]==q[1:4,1]
        @test q==initial
        odds(v,x) = S.probability_below(S.ErrorDistribution(Z,v,0.),x)
        for x in (-30.,-50.,-100.,-200.)
            @test odds(first,x)==odds(q[:,1],x)
        end
    end
end

@testset "Severity mixture and monotone probabilities" begin
    for k in 1:3
        q = 10base_curve() .- 100
        k==1 && (q[:,1:7] .+= 100)
        d = [S.ErrorDistribution(Z,q[:,h],0.) for h in 1:8]
        burton = k==1 ? [zeros(4);-125.;zeros(2)] : fill(k==2 ? -75. : -1000.,7)
        raw(x) = maximum(S.probability_below(v,x) for v in d)
        adjusted(x) = T.chance(d,burton,x)
        if k==1
            @test adjusted(-125.) ≈ (raw(-125.)+raw(-200.)+raw(-50.))/3 atol=5e-14 rtol=0
        else
            @test adjusted(-125.)==raw(-125.)
        end
        for x in (-300.,-200.,-50.,-30.)
            @test adjusted(x)==raw(x)
        end
        @test all(>=(0.),diff(adjusted.(-201:5:-49)))
    end
end
