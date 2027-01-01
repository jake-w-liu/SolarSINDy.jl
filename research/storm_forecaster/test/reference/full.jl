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
