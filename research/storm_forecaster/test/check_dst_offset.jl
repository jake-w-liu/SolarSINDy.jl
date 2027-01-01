# Assess a delayed Dst release on the stored schedule and a second
# schedule selected using only measurements available at issue time.
include(joinpath(@__DIR__,"check_silence_alignment.jl"))
module OffsetCheck
using Dates, Random
import ..StormResearch, ..SilenceCheck
const R = StormResearch
const S = R.SF
const START = SilenceCheck.START
const STOP = SilenceCheck.STOP

function points(a,b,level,ages,sd,driver)
    SilenceCheck.points(a,b)
    a[4:7]==b[4:7] || error("changed a late lead")
    maximum(abs.(a-b))<=5+1.e-10 || error("change exceeds 5 nT")
    a==b && return
    120<=ages[4]<420 && maximum(ages[1:3])<=10 && iszero(sd) &&
        Float32(level)<=-50 || error("changed an ineligible forecast")
    Float32(driver)>.5 && any(b[1:3].>a[1:3]) && error("raised Dst during injection")
end

function original(dir,view)
    a = R.replay(dir,2014,2019,view,:default)
    b = R.replay(dir,2014,2019,view,:default;dst_offset=true)
    for key in (:r,:issue,:kind,:q,:y,:refs,:last_level,:level,:ages,:equation,:driver,:error_sd,:tail)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    p = findall(==(Int(R.TableRows.dst_late)),a.kind)
    for j in eachindex(a.r)
        points(@view(a.point[:,j]),@view(b.point[:,j]),a.level[j],a.ages[j],
               a.error_sd[j],a.driver[j])
    end
    SilenceCheck.report(a.issue[p],a.level[p],a.point[1:7,p],b.point[1:7,p],a.y[:,p])
end

function schedule(h,rows)
    rng = Xoshiro(0x3952700c)
    excluded = Set(r.issue for r in rows if r.kind==R.TableRows.dst_late)
    times = Int[]
    limits = S.KnownUntil[]
    for q in START:60:STOP-420, minute in (0,30)
        t = q+minute
        !(t in excluded) && t+420<=STOP && R.within_scope(t) || continue
        lag = rand(rng,2:6)
        k = S.known_at(t)
        known = S.KnownUntil(k.field,k.plasma,k.index,k.hour-lag)
        # Screen on current measurements, never on the future minimum.
        S.storm_level(h,known).level<=-40 || continue
        push!(times,t)
        push!(limits,known)
    end
    !isempty(times) && allunique(times) || error("invalid schedule")
    return times,limits
end

function additional(dir,folder)
    model = first(R.verified_package(dir,folder))
    h = R.stored_history()
    h.origin==DateTime(1995) || error("unexpected time origin")
    rows = R.table_rows()
    R.verify_issue_rows(rows)
    times,limits = schedule(h,rows)
    run = S.WindRun(model.equation,h)
    ws = S.Workspace()
    n = length(times)
    level = zeros(n)
    old = zeros(7,n)
    new = similar(old)
    for (i,t) in pairs(times)
        kw = (;known=limits[i],wind_run=run,workspace=ws)
        a = S.forecast(model,h,t;kw...)
        b = S.forecast(model,h,t;kw...,dst_offset=true)
        for key in (:time,:level,:low,:median,:high,:odds,:equation,:driver,:driving,:ages)
            isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key at issue $i")
        end
        s = S.prepare!(ws,h,model.equation,run,t,limits[i])
        points([a.hourly;a.lowest],[b.hourly;b.lowest],a.level,a.ages,s.known.level_error,s.now.driver)
        level[i] = Float32(a.level)
        old[:,i] = a.hourly
        new[:,i] = b.hourly
        if i%1000==0
            println("Checked $i of $n starts")
            flush(stdout)
        end
    end
    # Complete the forecasts before constructing any evaluation target.
    y = Float64[S.rolling_hour(h,t+60k;least=10) for k in 1:7,t in times]
    SilenceCheck.report(times,level,old,new,y)
end

function check(name,view,folder)
    R.allow_post2019() && error("Dst offset requires a sealed assessment")
    view in (0,1) || error("expected archive view 0 or received view 1")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    R.verify_replay_files(dir)
    s = R.masks_for(dir)
    R.held(s.spec) && error("use a chronological fit")
    train = findall(s.train)
    !isempty(train) && all(i->s.issue[i]+420<=START,train) || error("expected training through 2013")
    println("Original schedule, view ",view)
    original(dir,view)
    if view==0
        println("Additional archive schedule")
        flush(stdout)
        additional(dir,folder)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("expected a run name, a view and a storm model directory")
    OffsetCheck.check(ARGS[1],parse(Int,ARGS[2]),ARGS[3])
end
