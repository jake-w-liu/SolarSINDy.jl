# Compare hour five and hour six while retaining unchanged forecasts.
# The separate schedule reuses the same storms at other issue times.
include(joinpath(@__DIR__,"check_wind_gap.jl"))
module IndexTrendCheck
using Dates, Statistics
import ..StormResearch, ..WindGapCheck
const R = StormResearch
const S = R.SF
const START = WindGapCheck.START
const STOP = WindGapCheck.STOP

function points(a,b)
    length(a)==length(b)==8 && all(isfinite,a) && all(isfinite,b) || error("invalid points")
    all(k->a[k]==b[k],(1,2,3,4,7)) || error("changed an unrelated hour")
    b[8]==min(a[8],minimum(b[1:7])) || error("inconsistent minimum")
    for t in (-30.,-50.,-100.,-150.,-200.,-250.,-300.)
        (a.<=t)==(b.<=t) || error("threshold crossed at $t nT")
    end
end

function report(issue,level,old,new,y)
    n = length(issue)
    length(level)==n && n>0 && size(old)==size(new)==size(y)==(2,n) ||
        error("inconsistent forecast arrays")
    all(isfinite,level) && all(isfinite,old) && all(isfinite,new) && !any(isinf,y) ||
        error("invalid forecast or target")
    println("Starts ",n,", changed ",count(i->old[:,i]!=new[:,i],1:n),
            ", missing targets ",count(isnan,y))
    for leads in ((5,),(6,),(5,6)), group in (:all,:deep_start,:deep_observed)
        pairs = [(i,h-4) for h in leads for i in 1:n if isfinite(y[h-4,i]) &&
                 (group==:all || (group==:deep_start ? level[i]<=-100 : y[h-4,i]<=-100))]
        if isempty(pairs)
            group==:all && error("no targets for $leads")
            println((;leads,group,n=0))
            continue
        end
        times = [issue[i] for (i,_) in pairs]
        errors(x) = [x[j,i]-y[j,i] for (i,j) in pairs]
        a,b = errors(old),errors(new)
        r = WindGapCheck.summarize(times,a,b)
        println((;leads,group,r...,mae_change=mean(abs,b)-mean(abs,a)))
    end
end

function original(dir,view)
    a = R.replay(dir,2014,2019,view,:recovery;index_gap=true)
    b = R.replay(dir,2014,2019,view,:recovery;index_gap=true,index_trend=true)
    for k in (:r,:issue,:kind,:q,:y,:refs,:last_level,:level,:ages,:equation,:driver,:error_sd,:tail)
        isequal(getproperty(a,k),getproperty(b,k)) || error("changed $k")
    end
    for i in eachindex(b.r)
        a.point[:,i]==b.point[:,i] && continue
        a.kind[i]==4 && a.level[i]<=-50 || error("changed an unrelated issue")
        points(@view(a.point[:,i]),@view(b.point[:,i]))
    end
    rows = R.outage_groups(a)["minute index lost"]
    for cell in (:all,:start,:observed), h in 5:6
        i = R.comparison_rows(a,rows,h,cell)
        if isempty(i)
            println((;cell,h,n=0))
            continue
        end
        rmse(x) = sqrt(mean(abs2,x-a.y[h,i]))
        best = minimum(rmse,(a.last_level[i],eachrow(a.refs[h,:,i])...))
        println((;cell,h,n=length(i),before=rmse(a.point[h,i]),after=rmse(b.point[h,i]),best))
    end
    starts = filter(i->a.level[i]<=-50,rows)
    report(a.issue[starts],a.level[starts],a.point[5:6,starts],b.point[5:6,starts],a.y[5:6,starts])
end

# Give both views the same last settled hour. The received estimates
# with later timestamps cannot supply the initial Dst for these rows.
function row(t,view)
    k = S.known_at(t)
    hour = fld(t-R.FINAL_AFTER_MIN,60)
    known = S.KnownUntil(k.field,k.plasma,S.NO_DATA,hour)
    r = R.TableRow(t,R.TableRows.index_lost,Int8(view),known,t,0,0)
    R.final_hour(r)==hour || error("inconsistent hourly cutoff")
    return r
end

function reschedule(dir,view,folder)
    model,_,_ = R.verified_package(dir,folder)
    h = R.stored_history()
    h.origin==DateTime(1995) || error("unexpected time origin")
    e = view==1 ? R.read_estimates() : nothing
    received = view==1 ? R.received_history(h,e) : nothing
    reader = view==1 ? R.ReceivedView(received,e) : nothing
    data(r) = view==1 ? R.seen_by!(reader,r) : h
    run = S.WindRun(model.equation,view==1 ? received.late : h)
    ws = S.Workspace()
    rows = R.table_rows()
    R.verify_issue_rows(rows)
    used = Set(r.issue for r in rows if START<=r.issue<STOP)
    skipped = 0
    times = Int[]
    for t in START:5:STOP-420
        t in used && continue
        R.within_scope(t) || error("invalid calendar")
        if view==1 && !R.same_dst_version(R.EPOCH+Minute(t),R.EPOCH+Minute(t+419))
            skipped += 1
            continue
        end
        r = row(t,view)
        state = S.prepare!(ws,data(r),model.equation,run,t,r.known)
        ages = S.elapsed_minutes(t,state.known)
        S.index_gap_start(state.level,ages) && push!(times,t)
    end
    n = length(times)
    n>0 && allunique(times) || error("invalid issue list")
    println("Other eligible starts ",n,", skipped version changes ",skipped)
    level = zeros(n)
    old = zeros(2,n)
    new = zeros(2,n)
    for (i,t) in pairs(times)
        r = row(t,view)
        input = data(r)
        kw = (known=r.known,wind_run=run,workspace=ws,index_gap=true)
        a = S.forecast_if_current(model,input,t;kw...)
        b = S.forecast_if_current(model,input,t;kw...,index_trend=true)
        (isnothing(a) || isnothing(b)) && error("missing forecast")
        S.index_gap_start(a.level,a.ages) || error("changed eligibility")
        for k in (:level,:low,:median,:high,:odds,:equation,:driver,:ages)
            isequal(getproperty(a,k),getproperty(b,k)) || error("changed $k at minute $t")
        end
        points([a.hourly;a.lowest],[b.hourly;b.lowest])
        level[i] = Float32(a.level)
        old[:,i] = a.hourly[5:6]
        new[:,i] = b.hourly[5:6]
        if i%2000==0
            println("Checked $i of $n starts")
            flush(stdout)
        end
    end
    # Use the historical display version for scoring, separate from
    # the time-limited input history above. Read it after forecasting.
    shown = view==1 ? R.shown_dst(h) : nothing
    early = view==1 ? R.StormHistory(h,shown.early) : h
    late = view==1 ? R.StormHistory(h,shown.late) : h
    hist(t) = R.is_early(h,t) ? early : late
    y = Float64[Float32(S.rolling_hour(hist(t),t+60k;least=10)) for k in 5:6,t in times]
    report(times,level,old,new,y)
end

function check(name,view,folder=nothing)
    R.allow_post2019() && error("index trend requires a sealed assessment")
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
    flush(stdout)
    isnothing(folder) || reschedule(dir,view,folder)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (2,3) || error("expected a run name, a view and an optional model folder")
    IndexTrendCheck.check(ARGS[1],parse(Int,ARGS[2]),ARGS[3:end]...)
end
