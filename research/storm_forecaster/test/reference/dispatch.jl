# Test the trial's early exit with a local policy double. There are no
# archive bindings here. The process-wide seal never changes.
module TrialSeal
using Printf
import ..StormResearch: SF
allow_post2019() = true
include(joinpath(@__DIR__,"..","..","native","replay.jl"))
end

@testset "Trial diagnostics require a sealed later period" begin
    @test_throws "sealed assessment" TrialSeal.replay("absent",2014,2019,1,:trial)
    @test !R.allow_post2019()
end

# Supply only the two report results. Leave the command dispatch under test.
struct ReportProbe
    calls::Vector{Any}
    fail_gaps::Bool
end
R.checked_run(x::ReportProbe) = x
function R.replay(x::ReportProbe,first,last,view,mode;kwargs...)
    push!(x.calls,(first:last,view,mode))
    return x
end
function R.outage_check(x::ReportProbe;all_leads=false)
    push!(x.calls,(:outages,all_leads,x.fail_gaps ? "C8" : ""))
    (;passed=!x.fail_gaps)
end
function R.full_check(x::ReportProbe,path)
    push!(x.calls,(:full,path,"C3"))
    (;passed=false)
end

@testset "Both assessment reports run on failure" begin
    for both in (false,true)
        x = ReportProbe(Any[],both)
        @test !R.cli(Any["assess",x,"2014","2019","1","trial",HOME])
        @test x.calls[1]==(2014:2019,1,:trial)
        @test x.calls[2]==(:outages,false,both ? "C8" : "")
        @test x.calls[3]==(:full,HOME,"C3")
    end
end

# Weekly sensitivity is invoked only for cells with a larger RMSE.
function weekly_status(e,labels)
    n = size(e,1)
    length(labels)==n || throw(DimensionMismatch("one week per error row"))
    summary = R.error_summary(permutedims(e))
    summary.trial<=summary.best && return nothing
    issue = 60 .* (168 .* labels .+ 1)
    refs = permutedims(e[:,[3,4,3,4]])
    d = (;issue,point=reshape(e[:,2],1,n),y=zeros(1,n),last_level=e[:,3],
         refs=reshape(refs,1,4,n))
    return R.weekly_loss(d,1,1:n)
end

@testset "Weekly losses after removing each week" begin
    e = [0. 2. 0. 2.5; 0. 2. 2.5 0.]
    @test weekly_status(e,[3,4])==:persists
    @test weekly_status(e,[3,3])==:single
    e[:,2] = [0.,3.]
    @test weekly_status(e,[3,4])==:reverses
    e[2,2] = 0.
    @test isnothing(weekly_status(e,[3,4]))
    @test_throws DimensionMismatch weekly_status(e,[3])
end

# The native builder asks for a single window probability at a time.
# Each hourly probability is 1/2, as at the median of the original example.
struct OddsProbe{T}
    full::UnitRange{Int}
    mode::Symbol
    value::T
end
struct CurveProbe{T}
    value::T
end
R.replay_distribution(d::OddsProbe,h,i) = CurveProbe(d.value)
S.probability_below(::CurveProbe,x) = .5
S.chance_of_lowest(v::Vector{<:CurveProbe},x) = first(v).value
@testset "Reject invalid window probabilities" begin
    @test_throws MethodError R.storm_odds(OddsProbe(1:3,:default,ones(2)))
    for bad in (.49,1.01,NaN)
        @test_throws "invalid window probability" R.storm_odds(OddsProbe(1:3,:default,bad))
    end
    @test all(==(.5),R.storm_odds(OddsProbe(1:3,:default,.5)))
end

@testset "Reselect references after removing a group" begin
    e = [0. 1. 0. 4.; 0. -1. 0. -4.; 0. 2. 3. 1.]'
    a = R.group_sensitivity(e,[0,0,1])
    @test a.omit==[1.,1.]
    @test all(isapprox.(a.interval,[sqrt(2)-sqrt(3),1.];rtol=1e-14,atol=0))
    @test_throws "two groups" R.group_sensitivity(e,[0,0,0])
    @test_throws "one group" R.group_sensitivity(e,[0,1])
end
