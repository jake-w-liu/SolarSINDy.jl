using Test, Dates
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__, "..", "storm.jl"))
end

@testset "Experimental onset priority shares the forecast cutoff" begin
    R = StormResearch
    S = R.SF
    ages = (5,5,10,60)
    e(level,low,sd,k=ages) = S.onset_evidence(level,0.,low,sd,k,-50.)
    @test e(-50.,0.,0.) == 1
    @test e(-49.,-1.,0.) == .125
    @test e(-50.,0.,3.) == 0
    @test e(-53.,0.,3.) == .5
    @test e(-56.,0.,3.) == 1
    @test e(-60.,0.,NaN) == e(-60.,0.,0.,(5,5,11,11)) == 0
    @test e(-60.,0.,0.,(5,5,7200,10)) == 1
    @test S.onset_pair(.5,.1,(1.,0.)) == (1/3,.1)
    @test S.onset_pair(.5,.4,(1.,0.)) == (.4,.4)
    @test S.onset_pair(1.,0.,(1.,1.)) == (1.,0.)
    @test_throws ArgumentError S.onset_pair(.3,.5,(1.,1.))
    @test_throws ArgumentError S.onset_pair(.3,NaN,(1.,1.))
    @test_throws ArgumentError S.onset_columns(["dst_min_6","level_error"])
    n = 30*288
    h = S.StormHistory(DateTime(2015),fill(1.,n),fill(-2.,n),fill(5.,n),fill(6.,n),
        fill(400.,n),fill(5.,n),fill(1e5,n),fill(1.,n),fill(-56.,n),0,fill(-56.,n÷12))
    issue = 28*1440
    known = S.known_at(issue;index_delay=10,dst_delay_hours=1,level_error=3.)
    ws = S.Workspace()
    m = S.equation_only_model()
    before = S.forecast_if_current(m,h,issue;known)
    p = S.forecast_with_onset_priority(m,h,issue;known,workspace=ws)
    @test p.priority[1,:] == max.(before.odds[1,1:7]./(2 .-before.odds[1,1:7]),before.odds[2,1:7])
    @test p.priority[2,:] == before.odds[2,1:7]
    @test p.forecast.odds == before.odds
    @test p.forecast.low == before.low && p.forecast.high == before.high
    @test p.forecast.hourly == before.hourly && p.forecast.lowest == before.lowest
    @test all(a.values==b.values && a.lower_slope==b.lower_slope for (a,b) in zip(before.distributions,p.forecast.distributions))
    # Simulate revisions after the receipt limit, including the last
    # hour immediately before issue. No revised value may enter.
    h.index[known.index+1:end] .= 25.
    h.dst[known.hour+2:end] .= 25.
    revised = S.forecast_with_onset_priority(m,h,issue;known,workspace=ws)
    @test revised.priority == p.priority && revised.forecast.odds == p.forecast.odds
    delayed = S.forecast_with_onset_priority(m,h,issue+1;known,workspace=ws)
    @test delayed.forecast.ages[3]==11 && delayed.priority==delayed.forecast.odds[1:2,1:7]
    fill!(h.index,NaN)
    missing = S.forecast_with_onset_priority(m,h,issue;workspace=ws)
    @test missing.priority == missing.forecast.odds[1:2,1:7]
    stale = S.known_at(issue;wind_delay=365,index_delay=365,dst_delay_hours=7)
    @test isnothing(S.forecast_with_onset_priority(m,h,issue;known=stale))
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "disables assessment" R.priority_period(2014,2019,:default)
    end
    @test_throws ErrorException R.priority_period(2013,2019,:default)
    @test_throws ErrorException R.priority_period(2014,2019,:adaptive)
end

@testset "Onset denominators, repetitions and lead time" begin
    R = StormResearch
    t = collect(1:30)
    now = zeros(30)
    now[[13,14,27]] .= -50.
    where = R.priority_positions(t,now,-50.)
    @test size(where)==(2,7)
    @test where[:,7]==[6,20]
    @test size(R.priority_positions(t[2:end],now[2:end],-50.),1)==1
    flags = [falses(30) for _ in R.LEADS]
    flags[1][[12,13,16]] .= true
    flags[end][6] = true
    y = zeros(7,30)
    y[1,12:13] .= -50.
    y[7,6] = -50.
    @test R.priority_counts(flags,y,now,-50.,where) ==
          (;hits=3,repeats=1,false_count=1,lead_hours=7,missed=1)
end

include("check_onset_priority.jl")
@testset "Earlier operating points use only complete training negatives" begin
    C = OnsetPriorityCheck
    @test C.cutoff([.9,.8,.7],0)==.9
    @test C.cutoff([.9,.8,.7],2)==.7
    @test_throws ErrorException C.cutoff([.9,.8,.8],2)
    @test_throws ErrorException C.cutoff([.9,.8,.7],3)
    obs = (;t=1:3,fresh=Bool[1,1,0],current=[-50.,-49.,-40.])
    @test C.ready(obs,-50.,true)==[false,true,false]
    @test C.ready(obs,-50.,false)==trues(3)
    withenv("HOLD_SCORES"=>"1") do
        @test_throws "disables assessment" C.check("unused",1;io=devnull)
    end
end

@testset "Onset weight availability and extreme starts" begin
    S = StormResearch.SF
    n = 34*288
    t = 31*1440
    history() = S.StormHistory(DateTime(2013,12),fill(1.,n),fill(-2.,n),fill(5.,n),fill(6.,n),
        fill(400.,n),fill(5.,n),fill(1e5,n),fill(1.,n),fill(-40.,n),0,fill(-40.,n÷12))
    m = S.equation_only_model()
    h = history()
    ws = S.Workspace()
    fill!(ws.inputs.values,NaN32)
    @test S.forecast_if_current(m,h,t-1).time==DateTime(2014)-Minute(1)
    @test_throws "before 2014" S.forecast_with_onset_priority(m,h,t-1;workspace=ws)
    p = S.forecast_with_onset_priority(m,h,t;workspace=ws)
    @test p.forecast.time==DateTime(2014) && p.priority==p.forecast.odds[1:2,1:7]
    for (level,early,latest,cap) in ((-40.,-40.,240.,100.),(-120.,400.,-2500.,-2000.))
        h = history()
        h.index[t÷5-11:t÷5-2] .= early
        h.index[t÷5-1:t÷5] .= latest
        h.dst[t÷60] = level
        known = S.known_at(t;index_delay=0)
        raw = S.storm_level(h,known).level
        @test isfinite(raw) && clamp(raw,-2000.,100.)==cap && raw!=cap
        p = S.forecast_with_onset_priority(m,h,t;known,workspace=ws,widths=fill(15.,8))
        @test p.forecast.level==cap
        @test p.forecast.hourly==S.forecast_if_current(m,h,t;known,widths=fill(15.,8)).hourly
        probs = p.forecast.odds[1:2,1:7]
        expected = level > -50 ? probs : probs./(1 .+ (1 .- probs))
        @test p.priority == expected
    end
end
