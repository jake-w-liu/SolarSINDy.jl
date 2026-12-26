# Receipt times, units and damaged data.
module StartTimingTests
using Test, Dates
using SolarSINDy.DstNow
const root = joinpath(@__DIR__, "..", "deploy", "dst_now")
const D = DstNow
const P = load_parameters(joinpath(root,"dstnow_parameters.txt"))
const NAMES = ["HON","SJG","GUA","TUC"]
const DAY0 = DateTime(2016,2,13)
const ISSUE = DateTime(2016,3,9,3,5)
const MINUTE = Dates.value(ISSUE-DAY0) ÷ 60000
const HR = MINUTE ÷ 60
base(t) = -15 + 6sinpi(t/1700) + 2cospi(t/490)
measure(s,t) = 25000 + 420s + 10sinpi(t/720+s/2) + cosd(P.glat[findfirst(==(NAMES[s]),P.stations)]) * base(t)
const H = collect(0:HR-2)
const Y = [round(sum(base,60h:60h+59)/60) for h in H]
const AGE = Float64.(MINUTE .- 60H)
const STATIONS = [[measure(i,t) for t in 0:MINUTE] for i in eachindex(NAMES)]
const Q = QuickLookStore(Dict((DAY0 + Hour(h)) => (y, ISSUE) for (h,y) in zip(H,Y)))
const X = Dict(n=>s for (n,s) in zip(NAMES,STATIONS))
same(a,b) = isequal((a.status,a.last,a.running,a.index_dst,a.index_sym,a.newest_minute,a.quicklook_gap), (b.status,b.last,b.running,b.index_dst,b.index_sym,b.newest_minute,b.quicklook_gap))
@testset "Causal inputs and units" begin
    initial = nowcast(P,ISSUE,DAY0,X,Q)
    @test initial.status == "ok" && initial.quicklook_gap == 1
    @test initial.minutes == MINUTE-5-60:MINUTE
    @test initial.newest_minute == MINUTE && isfinite(initial.running.value)
    @test abs(initial.last.value-Y[end]) < 2
    @testset "future timestamps" begin
        @test minute_grid(ISSUE,ISSUE+Second(12),[ISSUE,ISSUE+Second(20)],[-4,-70]) == [-4.0]
        for d in [Millisecond(1),Second(30),Minute(2)]
            future = QuickLookStore(copy(Q.values))
            future.values[DAY0 + Hour(H[end])] = (Y[end], ISSUE+d)
            @test nowcast(P,ISSUE,DAY0,X,future).quicklook_gap == 2
        end
        y = [Y;fill(999.0, length(Y))]
        h = [H;H .+ HR]
        a = [AGE; fill(50.0,length(Y))]
        @test same(initial,nowcast(P,MINUTE,NAMES,STATIONS,nothing,h,y,a))
    end
    @testset "future contamination before filtering" begin
        spikes = Dict(k => [x[1:end-1]; x[end]+75] for (k,x) in X)
        later = Dict(k => [x;x[end];x[end]] for (k,x) in spikes)
        a = nowcast(P,ISSUE,DAY0,spikes,Q)
        b = nowcast(P,ISSUE,DAY0,later,Q)
        @test same(a,b)
        d4 = [base(t) for t in 0:MINUTE]; d4[end] += 65
        a = D.plain_input(ISSUE,DAY0,X,Q,d4)[4]
        b = D.plain_input(ISSUE,DAY0,X,Q,[d4;d4[end];d4[end]])[4]
        @test isequal(a,b[1:length(a)])
    end
    @testset "age and units" begin
        ts = [ISSUE, ISSUE+Minute(1)]
        t,w,p = wind_arrivals(ISSUE,ts,[400.0,-999.0],[5.0,5.0],[-10.0,-10.0];distance=1.44e6)
        @test t[1] == 60 && w[1] == 4
        @test isapprox(p[1]^2,1.16*1.6726e-27*5e6*400000^2*1e9;rtol=1e-14)
        @test length(p)==1 || isnan(p[2])
        @test nowcast(P,MINUTE,NAMES,[x[1:end-45] for x in STATIONS],nothing,H,Y,AGE).status == "ok"
        @test nowcast(P,MINUTE,NAMES,[x[1:end-46] for x in STATIONS],nothing,H,Y,AGE).status == "no stations"
    end
end
@testset "Receipt times, short arrays and names" begin
    latest = floor(ISSUE,Hour) - Hour(3)
    hours = [latest-Hour(1), latest]
    values = [-99., -8.]
    s = QuickLookStore()
    update!(s, ISSUE+Hour(3), hours, values)
    @test s.values[latest] == (-8., latest+Minute(D.FEED_LAG))
    @test isempty(D.plain_input(ISSUE,DAY0,Dict(),s,nothing)[5])
    update!(s, ISSUE+Hour(2), hours, [-17., -7.])
    @test first(s.values[latest]) == -8.
    @test D.plain_input(ISSUE+Hour(3),DAY0,Dict(),s,nothing)[7] == [60.0 + D.FEED_LAG,Float64(D.FEED_LAG)]
    fresh = QuickLookStore()
    update!(fresh, latest+Minute(45), hours, values)
    @test D.plain_input(latest+Minute(45),DAY0,Dict(),fresh,nothing)[6] == values
    @test D.plain_input(latest+Minute(45)-Millisecond(1),DAY0,Dict(),fresh,nothing)[5] == Int[]
    malformed = QuickLookStore()
    update!(malformed,ISSUE,[latest+Minute(1)],[-35.])
    @test isempty(malformed.values)
    mk(n) = [23000 + 2sinpi(t/60) for t in 1:n]
    for len in [0,1,59,181]
        @test nowcast(P,180.0,["HON"],[mk(len)],nothing,[0],[-15.],[180.]).status != "ok"
    end
    @test all(isnan,zero_level(P,180.,["HON"],[mk(181)],nothing,[0],[-15.],[180.],Int[]))
    @test isempty(D.State(P,MINUTE,["HON"],[[fill(NaN,MINUTE+1);1.]],nothing,Int[],Float64[],Float64[]).set)
    @test length(D.State(P,MINUTE,["HON","HON"],[mk(50),mk(40)],nothing,Int[],Float64[],Float64[]).set)==1
    if isdefined(D,:received_at)
        @test D.received_at(s,latest)==ISSUE+Hour(3)
        s.values[latest]=(-13.,ISSUE+Hour(4))
        @test D.received_at(s,latest)==ISSUE+Hour(4)
        @test D.received_at(fresh,latest)==latest+Minute(45)
        @test D.received_at(QuickLookStore(copy(fresh.values)),latest)==latest+Minute(45)
        q=QuickLookStore()
        update!(q, ISSUE, hours, values)
        update!(q, ISSUE+Minute(1),[latest, floor(ISSUE,Hour)],[-15.,-5.])
        @test D.received_at(q,latest)==ISSUE+Minute(1) && !haskey(q.received,latest)
    end
end
@testset "Corrupt, late and duplicated data" begin
    hours = [ISSUE - Minute(5) - Hour(j) for j in 1:10]
    values = [200., -2000., 201., -2001., 999., -999., 9999., Inf, -Inf, NaN]
    q = QuickLookStore()
    update!(q, ISSUE, hours, values)
    @test sort!(collect(keys(q.values))) == sort!(hours[1:2])
    for value in values[3:end]
        update!(q, ISSUE, [hours[1]], [value])
        @test first(q.values[hours[1]]) == 200.
        st = D.State(P, MINUTE, String[], Vector{Float64}[], nothing, [H[end]], [value], [AGE[end]])
        @test st.newest == 0
    end
    for age in [AGE[end]+1/60000,AGE[end]+1,1e12,NaN,Inf,-1.]
        st = D.State(P, MINUTE, String[], Vector{Float64}[], nothing, [H[end]], [-16.], [age])
        @test st.newest == 0
    end
    st = D.State(P, MINUTE, ["HON"], [[STATIONS[1]; fill(300.,54)]], [base.(0:MINUTE);fill(-80.,54)], Int[], Float64[], Float64[])
    @test all(isnan, @view st.X[:, MINUTE+2:end])
    @test st.X[1,MINUTE+1]==STATIONS[1][end]
    @test st.X[2,MINUTE+1]==base(MINUTE)
    ref = nowcast(P,MINUTE,NAMES,STATIONS,nothing,H,Y,AGE)
    @test same(ref,nowcast(P,MINUTE,[NAMES;"HON"],[STATIONS;[STATIONS[1]]],nothing,H,Y,AGE))
end
end
