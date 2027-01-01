# Development comparison using the same chronology and error summaries
# as the delayed-wind study. Keep the original and shifted schedules apart.
include(joinpath(@__DIR__,"check_delay_consensus.jl"))
module InjectionCheck
using Dates, Random, Statistics
import ..StormResearch, ..DelayCheck
const R = StormResearch
const S = R.SF
const START = DelayCheck.START
const STOP = DelayCheck.STOP
const LEVELS = (-30.,-50.,-100.,-150.,-200.,-250.,-300.)

function verify_points(a,b)
    length(a)==length(b)==8 || error("unexpected forecast size")
    all(isfinite,a) && all(isfinite,b) || error("invalid forecast")
    all(i->a[i]==b[i],(1,4,5,6,7)) || error("changed a different hour")
    all(b.<=a) && b[8]==min(a[8],minimum(b[1:7])) || error("invalid minimum")
    all(x->(a[8]<=x)==(b[8]<=x),LEVELS) || error("changed the warning class")
end

function report(issue,level,old,new,y)
    DelayCheck.report(issue,level,old,new,y)
    weeks = unique(fld(issue[i]-START,7*1440) for i in eachindex(issue) if old[:,i]!=new[:,i])
    println("Weeks with changes ",length(weeks))
    for x in LEVELS
        added = findall((new.<=x).&(old.>x))
        isempty(added) && continue
        hits = count(i->y[i]<=x,added)
        misses = count(i->y[i]>x,added)
        println((;threshold=x,hourly_entries=length(added),hits,false_alarms=misses,
                 unverified=length(added)-hits-misses))
    end
end

function original(dir,station,ground)
    args = (station_model=S.load_station_model(station),ground_model=S.load_ground_model(ground),
            station_response=true,dst_lag=true,index_gap=true,plasma_relaxation=true,
            plasma_partition=true,delay_consensus=true)
    a = R.replay(dir,2014,2019,0,:recovery;args...)
    b = R.replay(dir,2014,2019,0,:recovery;args...,plasma_injection=true)
    for key in (:r,:issue,:kind,:q,:y,:refs,:level,:equation,:driver,:ages,:error_sd,:tail)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    for i in eachindex(a.issue)
        a.point[:,i]==b.point[:,i] && continue
        a.kind[i]==2 && a.level[i]<=-150 || error("changed an unrelated issue")
        verify_points(@view(a.point[:,i]),@view(b.point[:,i]))
    end
    for (cutoff,age) in ((Inf,0),(-50.,0),(-50.,1800),(-150.,1800))
        rows = findall(i->a.kind[i]==2 && a.level[i]<=cutoff && a.ages[i][2]>age,
                       eachindex(a.issue))
        println("Original schedule, starting level at or below ",cutoff,
                ", plasma age above ",age," minutes")
        isempty(rows) && (println("No starts"); continue)
        report(a.issue[rows],a.level[rows],a.point[2:3,rows],b.point[2:3,rows],a.y[2:3,rows])
    end
end

# Reschedule all remaining severe starts. The last two delays probe
# the shorter side of the age cutoff. A missing sample can make the
# age of the latest measurement larger than the configured delay.
function schedule(h,rows)
    h.origin==DateTime(1995) || error("unexpected time origin")
    used = Set(r.issue for r in rows if START<=r.issue<STOP)
    issues = Int[]
    for t in START:5:STOP-420
        t in used && continue
        level = S.storm_level(h,S.known_at(t)).level
        isfinite(level) && Float32(level)<=-150f0 && push!(issues,t)
    end
    !isempty(issues) && allunique(issues) && all(R.within_scope,issues) ||
        error("invalid issue list")
    return issues
end

function reschedule(dir,folder)
    m,_,_ = R.verified_package(dir,folder)
    h = R.stored_history()
    rows = R.table_rows()
    R.verify_issue_rows(rows)
    issues = schedule(h,rows)
    n = length(issues)
    run = S.WindRun(m.equation,h)
    ws = S.Workspace()
    rng = Xoshiro(0x507399a7)
    level = zeros(n)
    old = zeros(2,n)
    new = similar(old)
    for lag in (:draw,1805,2880,5760,1440,1800)
        println("Plasma delay in minutes ",lag)
        for (j,t) in pairs(issues)
            delay = lag==:draw ? 5*rand(rng,361:1152) : lag
            known = S.known_at(t;plasma_delay=delay)
            args = (;known,wind_run=run,workspace=ws,plasma_recovery=true,
                    plasma_relaxation=true,plasma_partition=true)
            a = S.forecast_if_current(m,h,t;args...)
            b = S.forecast_if_current(m,h,t;args...,plasma_injection=true)
            (isnothing(a) || isnothing(b)) && error("missing current forecast")
            Float32(a.level)<=-150f0 && a.ages[2]>=delay || error("invalid paired start")
            for k in (:level,:low,:median,:high,:odds,:equation,:driver,:ages)
                isequal(getproperty(a,k),getproperty(b,k)) || error("changed $k at minute $t")
            end
            verify_points([a.hourly;a.lowest],[b.hourly;b.lowest])
            level[j] = Float32(a.level)
            old[:,j] = a.hourly[2:3]
            new[:,j] = b.hourly[2:3]
        end
        y = Float64[Float32(S.rolling_hour(h,t+60k;least=10)) for k in 2:3,t in issues]
        println("Missing hourly targets ",count(isnan,y))
        report(issues,level,old,new,y)
        flush(stdout)
    end
end
function check(name,station,ground,folder=nothing)
    R.allow_post2019() && error("plasma comparison requires a sealed assessment")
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
    InjectionCheck.check(ARGS...)
end
