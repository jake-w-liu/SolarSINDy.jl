# Replace only the external controls, range controller, past reference
# errors and warning report for the historical perfect-forecast example.
struct FullExample{D,C}
    rows::D
    control::C
    lo::Vector{Float64}
    hi::Vector{Float64}
    warnings::Base.RefValue{Int}
end
function Base.getproperty(x::FullExample,key::Symbol)
    key in fieldnames(typeof(x)) && return getfield(x,key)
    return getproperty(getfield(x,:rows),key)
end
R.controls(d::FullExample,folder) = d.control
R.interval_replay(d::FullExample,h) = (d.lo,d.hi,nothing)
R.past_errors(d::FullExample,h) = Dict(-1=>zeros(100))
R.warning_checks(io,d::FullExample,c,odds) = d.warnings[]

module NonfiniteUpper
using Printf
using Statistics: mean
import ..StormResearch: calibration_score, PROBS, STREAMS, require_assessment
import ..StormResearch: score_difference, score_order, upper_negative
# A nonfinite bootstrap endpoint must fail a point comparison.
quantile(sample,p) = NaN
include(joinpath(@__DIR__,"..","..","native","full_hours.jl"))
end

@testset "Full-hour comparisons on both sides of a year boundary" begin
    n = 1000
    t = collect(8760-500:8760+499)
    rows = (;full=1:n,y=fill(-60.,7,n),view=0,level=fill(-55.,n),mode=:default,
            point=fill(-60.,8,n),q=repeat(reshape(-63.:-57.,7,1,1),1,8,n),
            refs=zeros(7,4,n),last_level=zeros(n),tail=0.,years=1995:1996,
            driver=zeros(n),pressure=zeros(n),speed=zeros(n))
    rows.point[:,3:25:end] .-= 50
    rows.y[:,3:25:end] .-= 50
    rows.q[:,:,3:25:end] .-= 50
    y = rows.y[1,:]
    old = zeros(10,2,7,n)
    old[2,:,:,:] .= -100
    old[3,:,:,:] .= 10
    old[7,:,:,:] .= -55
    grid = zeros(n,length(R.CONTROLS),7)
    grid[:,12,:] .= -55
    c = (;t,old,grid,now=fill(-55.,n),decide=1:length(R.CONTROLS))
    d = FullExample(rows,c,y.-10.,y.+10.,Ref(0))
    d.lo[1:10:end] .+= 15
    check() = R.full_check(d,"invented";io=devnull)
    @test check().passed
    d.point[1,:] .= 10.
    @test check().c2>0
    d.point[1,:] = y
    @test NonfiniteUpper.ZSCORE == R.ZSCORE
    @test NonfiniteUpper.point_checks(devnull,1,y,y,grid[:,:,1],["all"=>trues(n)],t)>0
    d.warnings[] = 1
    @test check().c3==1
    d.warnings[] = 0
    # With zero past residuals and a perfect reference, its CRPS is zero.
    d.refs[1,2,:] = y
    odds = R.storm_odds(d)
    report = IOBuffer()
    @test R.odds_checks(report,d,c,1,y,1:n,odds)==1
    @test occursin("C4 1 h CRPS",String(take!(report)))
    d.refs[1,2,:] .= 0.
    odds[1,:,2] .= 0.
    @test R.odds_checks(report,d,c,1,y,1:n,odds)==1
    @test occursin("C4 1 h threshold -100.0 Brier",String(take!(report)))
    # Preserve 90% overall but miss 100 of the first year's 500 hours.
    d.lo .= y .- 10.
    d.lo[1:100] .+= 15
    @test check().c5>0
    d.lo .= y .- 10.
    @test check().c5>0
    d.lo[1:10:end] .+= 15
    old[2,2,1,:] = d.lo
    old[3,2,1,:] = d.hi
    @test check().c5==1
    old[2,2,1,1] = NaN
    @test check().c5==1
    grid[t.>=8760,10,1] .= NaN
    @test_throws "missing paired years" check()
end

@testset "A quiet day cannot establish a warning advantage" begin
    d = (;full=1:24,y=zeros(7,24))
    c = (;t=collect(0:23),now=zeros(24),decide=[4])
    out = IOBuffer()
    @test R.warning_checks(out,d,c,nothing)==2
    @test R.CONTROLS[only(c.decide)]=="Burton"
    text = String(take!(out))
    for limit in (-50.,-100.)
        @test occursin("C3 no qualifying storms for $limit",text)
    end
end

@testset "Full hour score comparability" begin
    n = 100
    t = collect(8760-50:8760+49)
    rows = (;full=1:n,y=fill(-60.,7,n),view=0,level=fill(-55.,n),mode=:default,
            point=fill(-60.,8,n),q=repeat(reshape(-63.:-57.,7,1,1),1,8,n),
            refs=zeros(7,4,n),last_level=zeros(n),tail=0.,years=1995:1996,
            driver=zeros(n),pressure=zeros(n),speed=zeros(n))
    rows.point[:,3:4:end] .-= 50
    rows.y[:,3:4:end] .-= 50
    rows.q[:,:,3:4:end] .-= 50
    y = rows.y[1,:]
    old = zeros(10,2,7,n)
    old[2,:,:,:] .= -100
    old[3,:,:,:] .= 10
    old[7,:,:,:] .= -55
    grid = zeros(n,length(R.CONTROLS),7)
    grid[:,12,:] .= -55
    c = (;t,old,grid,now=fill(-55.,n),decide=1:length(R.CONTROLS))
    d = FullExample(rows,c,y.-10.,y.+10.,Ref(0))
    d.lo[1:10:end] .+= 15

    # Point differences and interval widths can exceed the storage type.
    @test R.error_class(Int8(-120),Int8(30))==R.error_class(-120.,30.)
    @test R.crps_normal(Int8(50),15.,Int8(-120))≈R.crps_normal(50.,15.,-120.)
    odds = R.storm_odds(d)
    function comparison(s)
        o=IOBuffer()
        flags=R.odds_checks(o,d,s,1,y,1:n,odds)
        return flags,String(take!(o))
    end
    c.old[2,:,:,:].=-120
    c.old[3,:,:,:].=60
    @test comparison(c)==comparison(merge(c,(;old=Int8.(c.old))))
    @test comparison(c)==comparison(merge(c,(;old=Float32.(c.old))))
    c.old[2,1,1,5] = 70
    invalid = comparison(c)
    @test first(invalid)==1 && occursin("invalid reference interval",last(invalid))
    c.old[2,1,1,5] = -120
    report=IOBuffer()
    bad = merge(rows,(;y=copy(rows.y)))
    bad.y[7,:].=NaN
    @test_throws "missing paired" R.full_check(FullExample(bad,c,d.lo,d.hi,Ref(0)),"invented";io=report)
    @test position(report)==0
    take!(report)
    # 90% coverage, equal width and miss penalties except for a single last-bit difference.
    low = y.-1;high=y.+1
    low[1:10:end].+=2
    c.old[2,:,1,:] .= low'
    c.old[3,:,1,:] .= high'
    S=FullExample(rows,c,low,high,Ref(0))
    ran()=R.range_checks(devnull,S,c,1,y,1:n,["all"=>trues(n)])
    @test ran()==1
    c.old[3,:,1,2].=nextfloat(high[2])
    @test ran()==0
    c.old[3,:,1,2].=prevfloat(high[2])
    @test ran()==1
    # The mixtures were made from archive data. In the received view they decide neither ranges nor probabilities.
    received = FullExample(merge(rows,(;view=1)),c,low,high,Ref(0))
    report = IOBuffer()
    @test R.range_checks(report,received,c,1,y,1:n,["all"=>trues(n)])==0
    @test occursin("not deciding",String(take!(report)))
    c.old[1,:,1,:] .= y'; c.old[2,:,1,:] .= y' .- .001; c.old[3,:,1,:] .= y' .+ .001
    @test R.odds_checks(report,FullExample(rows,c,low,high,Ref(0)),c,1,y,1:n,odds)==1
    @test R.odds_checks(report,received,c,1,y,1:n,odds)==0
    # A threshold with too few events is not judged, and the report says so.
    few = copy(y); few .= -60.; few[1:19] .= -110.
    mild = merge(rows,(;y=repeat(few',7,1)))
    take!(report); R.odds_checks(report,FullExample(mild,c,low,high,Ref(0)),c,1,few,1:n,odds)
    @test occursin("threshold -100.0 not judged, 19 of at least 20 events",String(take!(report)))
end

@testset "Brier endpoints" begin
    n = 50
    t = collect(0:n-1)
    y = fill(-120.,n)
    rows = (;full=1:n,y=repeat(y',7,1),view=0,level=fill(-80.,n),mode=:default,
            point=fill(-120.,8,n),q=repeat(reshape(-123.:-117.,7,1,1),1,8,n),
            refs=zeros(7,4,n),last_level=zeros(n),tail=0.,years=1995:1995,
            driver=zeros(n),pressure=zeros(n),speed=zeros(n))
    old = zeros(10,2,7,n)
    old[2,:,:,:] .= -1
    old[3,:,:,:] .= 1
    c = (;t,old)
    d = FullExample(rows,c,y.-10.,y.+10.,Ref(0))
    function brier(t)
        io=IOBuffer()
        s=R.odds_checks(io,d,c,1,y,1:n,fill(t,8,n,3))
        s,String(take!(io))
    end
    # At probability zero all forecasts tie. Even a small positive
    # probability is closer to every observed event.
    @test first(brier(0.))==1
    @test first(brier(1.e-19))==0
    @test brier(.4f0)==brier(Float64(.4f0))
    @test brier(UInt8(0))==brier(0.)
    # Cover only an invalid direct interval, then a valid one.
    c.old[3,2,1,2] = Inf
    bad = brier(.5)
    @test first(bad)==1 && occursin("invalid reference interval",last(bad))
    c.old[3,2,1,2] = 1.
    c.old[1,2,1,2] = NaN
    bad = brier(.5)
    @test first(bad)==1 && occursin("invalid reference center",last(bad))
end
