# Compare the same forecast with and without delayed-wind consensus.
# The original schedule remains the strict assessment. Other issue times
# can test the rule without counting additional independent storms.
include(joinpath(@__DIR__,"check_wind_gap.jl"))
module DelayCheck
using Dates, Random, Statistics
import ..StormResearch, ..WindGapCheck
const R = StormResearch
const S = R.SF
const START = WindGapCheck.START
const STOP = WindGapCheck.STOP

function verify_points(base,next)
    length(base)==length(next)==8 || error("unexpected point count")
    all(isfinite,base) && all(isfinite,next) || error("nonfinite point")
    all(h->base[h]==next[h],(1,4,5,6,7)) || error("changed an unrelated lead")
    next[8]==min(base[8],minimum(next[1:7])) || error("inconsistent minimum")
    for t in (-30.,-50.,-100.,-150.,-200.,-250.,-300.)
        (base.<=t)==(next.<=t) || error("crossed $t nT")
    end
end

function report(issue,level,old,new,y)
    n = length(issue)
    length(level)==n && size(old)==size(new)==(2,n) && size(y)==(2,n) ||
        error("inconsistent delay comparison")
    n>0 && all(isfinite,level) && all(isfinite,old) && all(isfinite,new) &&
        !any(isinf,y) || error("invalid delay comparison")
    println("Storm starts ",n,", changed ",count(i->old[:,i]!=new[:,i],1:n))
    for hours in ((2,),(3,),(2,3)), subgroup in (:all,:deep_start,:deep_observed)
        key = [(h-1,i) for h in hours for i in 1:n if isfinite(y[h-1,i]) &&
               (subgroup==:all || (subgroup==:deep_start ? level[i]<=-100 : y[h-1,i]<=-100))]
        if isempty(key)
            subgroup==:all && error("no paired targets for $hours")
            println((;hours,subgroup,n=0))
            continue
        end
        errors(point) = [point[j,i]-y[j,i] for (j,i) in key]
        times = [issue[i] for (_,i) in key]
        a,b = errors(old),errors(new)
        result = WindGapCheck.summarize(times,a,b)
        println((;hours,subgroup,result...,mae_change=mean(abs,b)-mean(abs,a)))
    end
end

function original(dir,station,ground)
    options = (station_model=S.load_station_model(station),ground_model=S.load_ground_model(ground),
               station_response=true,dst_lag=true,index_gap=true,plasma_relaxation=true,plasma_partition=true)
    base = R.replay(dir,2014,2019,0,:recovery;options...)
    next = R.replay(dir,2014,2019,0,:recovery;options...,delay_consensus=true)
    for key in (:r,:issue,:kind,:q,:y,:refs,:level,:equation,:driver,:ages,:error_sd,:tail)
        isequal(getproperty(base,key),getproperty(next,key)) || error("changed $key")
    end
    for i in eachindex(base.issue)
        base.point[:,i]==next.point[:,i] && continue
        base.kind[i]==1 && base.level[i]<=-50 || error("changed an unrelated issue")
        verify_points(@view(base.point[:,i]),@view(next.point[:,i]))
    end
    rows = findall(i->base.kind[i]==1 && base.level[i]<=-50,eachindex(base.issue))
    report(base.issue[rows],base.level[rows],base.point[2:3,rows],next.point[2:3,rows],base.y[2:3,rows])
end

# One interruption at every unused five-minute issue with a current
# ground index at or below -50 nT. The draw uses the same duration law
# as table_rows.jl and a separate stream. Selection never uses a target.
function schedule(history,rows)
    history.origin==DateTime(1995) || error("unexpected time origin")
    used = Set(r.issue for r in rows if START<=r.issue<STOP)
    issues,delays = Int[],Int[]
    rng = Xoshiro(0x73957e81)
    for t in START:5:STOP-7*60
        t in used && continue
        k = S.known_at(t)
        level = S.storm_level(history,k).level
        isfinite(level) && Float32(level)<=-50f0 || continue
        lag = 5*(1+round(Int,6exp(rand(rng)*log(96.))))
        push!(issues,t)
        push!(delays,lag)
    end
    !isempty(issues) && allunique(issues) && all(R.within_scope,issues) ||
        error("invalid issue list")
    return issues,delays
end

function reschedule(dir,folder)
    m,_,_ = R.verified_package(dir,folder)
    h = R.stored_history()
    rows = R.table_rows()
    R.verify_issue_rows(rows)
    issues,delays = schedule(h,rows)
    n = length(issues)
    level = Vector{Float64}(undef,n)
    old = zeros(2,n)
    new = similar(old)
    run = S.WindRun(m.equation,h)
    ws = S.Workspace()
    for (i,t) in pairs(issues)
        known = S.known_at(t;wind_delay=delays[i])
        params = (;known,wind_run=run,workspace=ws)
        a = S.forecast_if_current(m,h,t;params...)
        b = S.forecast_if_current(m,h,t;params...,delay_consensus=true)
        (isnothing(a) || isnothing(b)) && error("missing current forecast")
        Float32(a.level)<=-50f0 || error("ground level changed before issue")
        for k in (:level,:low,:median,:high,:odds,:equation,:driver,:ages)
            isequal(getproperty(a,k),getproperty(b,k)) || error("changed $k at minute $t")
        end
        verify_points([a.hourly;a.lowest],[b.hourly;b.lowest])
        level[i] = Float32(a.level)
        old[:,i] = a.hourly[2:3]
        new[:,i] = b.hourly[2:3]
        if i%2000==0
            println("Checked $i of $n issues")
            flush(stdout)
        end
    end
    y = Float64[Float32(S.rolling_hour(h,t+60k;least=10)) for k in 2:3,t in issues]
    println("Rescheduled archive issues, missing hourly targets ",count(isnan,y))
    report(issues,level,old,new,y)
end

function check(name,station,ground,folder=nothing)
    R.allow_post2019() && error("delay comparison requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    R.verify_replay_files(dir)
    s = R.masks_for(dir)
    R.held(s.spec) && error("use a chronological fit")
    trained = findall(s.train)
    !isempty(trained) && all(i->s.issue[i]+420<=START,trained) ||
        error("expected training through 2013 or earlier")
    println("Original archive schedule")
    original(dir,station,ground)
    flush(stdout)
    isnothing(folder) || reschedule(dir,folder)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (3,4) || error("expected a run name, station file, ground file and optional model folder")
    DelayCheck.check(ARGS...)
end
