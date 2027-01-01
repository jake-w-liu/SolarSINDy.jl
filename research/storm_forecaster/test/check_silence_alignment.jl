# Rebuild simultaneous interruptions without using the evaluation
# targets to select issue times. Keep unchanged forecasts in the score.
include(joinpath(@__DIR__,"check_wind_gap.jl"))
module SilenceCheck
using Dates, Random, Statistics
import ..StormResearch, ..WindGapCheck
const R = StormResearch
const S = R.SF
const START = WindGapCheck.START
const STOP = WindGapCheck.STOP

function points(a,b)
    length(a)==length(b)==8 && all(isfinite,a) && all(isfinite,b) || error("invalid points")
    b[8]==min(a[8],minimum(b[1:7])) || error("inconsistent minimum")
    maximum(abs.(a-b))<=10+1.e-10 || error("change exceeds 10 nT")
    for t in (-30.,-50.,-100.,-150.,-200.,-250.,-300.)
        (a.<=t)==(b.<=t) || error("threshold crossed at $t nT")
    end
end

function report(issue,level,old,new,y)
    n = length(issue)
    n>0 && n==length(level) && size(old)==size(new)==size(y)==(7,n) ||
        error("inconsistent forecast arrays")
    all(isfinite,level) && all(isfinite,old) && all(isfinite,new) && !any(isinf,y) ||
        error("invalid forecast or target")
    println("Starts ",n,", changed ",count(i->old[:,i]!=new[:,i],1:n),
            ", missing targets ",count(isnan,y))
    for group in (:all,:storm,:intense,:observed), lead in 0:7
        hs = lead==0 ? (1:7) : (lead:lead)
        pairs = [(i,h) for i in 1:n for h in hs if isfinite(y[h,i]) &&
                   (group==:all || group==:storm && level[i]<=-50 ||
                    group==:intense && level[i]<=-100 || group==:observed && y[h,i]<=-100)]
        if isempty(pairs)
            println((;group,lead,n=0))
            continue
        end
        a = [old[h,i]-y[h,i] for (i,h) in pairs]
        b = [new[h,i]-y[h,i] for (i,h) in pairs]
        delta = mean(abs,b)-mean(abs,a)
        result = WindGapCheck.summarize([issue[i] for (i,h) in pairs],a,b)
        println((;group,lead,mae_change=delta,result...))
    end
end

function original(dir,view,folder)
    a = R.replay(dir,2014,2019,view,:default)
    b = R.replay(dir,2014,2019,view,:default;silence_model=folder)
    for key in (:r,:issue,:kind,:q,:y,:refs,:last_level,:level,:ages,:equation,:driver,:error_sd,:tail)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    raw = R.table_rows()
    interrupted = Int[]
    for (j,i) in pairs(a.r)
        row = raw[i]
        joint = a.kind[j]==6 && row.moment<a.issue[j] &&
                row.known.field==row.known.plasma && 5row.known.field==row.moment-5
        joint && push!(interrupted,j)
        a.point[:,j]==b.point[:,j] && continue
        joint && a.level[j]>-100 || error("changed an unrelated issue")
        points(@view(a.point[:,j]),@view(b.point[:,j]))
    end
    p = interrupted
    report(a.issue[p],a.level[p],a.point[1:7,p],b.point[1:7,p],a.y[:,p])
end

# One alternative issue per eleven hours, cycling through UTC. Exclude
# all original issue times. No verification observation enters this loop.
function schedule(rows,view)
    blocked = Set(r.issue for r in rows if START<=r.issue<STOP)
    rng = Xoshiro(0x73ae2094)
    cases = R.TableRow[]
    for r in rows
        r.view==view && r.kind==R.TableRows.none &&
            START<=r.issue<STOP-420 && mod(r.issue-START,11*60)==0 || continue
        r.moment==r.issue && r.late==0 && r.estimate==0 || error("unexpected contact")
        for steps in shuffle(rng,collect(13:71))
            t = r.issue+5steps
            t in blocked && continue
            t+420<=STOP && R.within_scope(t) || continue
            view==1 && !R.same_dst_version(R.EPOCH+Minute(t),R.EPOCH+Minute(t+419)) && continue
            push!(cases,R.TableRow(t,R.TableRows.dst_and_index_late,r.view,r.known,r.issue,0,0))
            push!(blocked,t)
            break
        end
    end
    !isempty(cases) && allunique(r.issue for r in cases) || error("invalid interruption schedule")
    return cases
end

function additional(dir,view,folder)
    model = first(R.verified_package(dir,folder))
    h = R.stored_history()
    h.origin==DateTime(1995) || error("unexpected time origin")
    e = view==1 ? R.read_estimates() : nothing
    received = view==1 ? R.received_history(h,e) : nothing
    reader = view==1 ? R.ReceivedView(received,e) : nothing
    run = S.WindRun(model.equation,view==1 ? received.late : h)
    ws = S.Workspace()
    R.verify_issue_rows(R.table_rows())
    cases = schedule(view==1 ? R.table_rows(e) : R.table_rows(),view)
    times = [r.issue for r in cases]
    n = length(times)
    level = zeros(n)
    old,new = zeros(7,n),zeros(7,n)
    for (i,r) in pairs(cases)
        data = view==1 ? R.seen_by!(reader,r) : h
        kw = (;known=r.known,workspace=ws,wind_run=run)
        a = S.forecast(model,data,r.issue;kw...)
        b = S.forecast(model,data,r.issue;kw...,silence_alignment=true)
        for key in (:time,:level,:low,:median,:high,:odds,:equation,:driver,:driving,:ages)
            isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key at issue $i")
        end
        points([a.hourly;a.lowest],[b.hourly;b.lowest])
        level[i] = Float32(a.level)
        old[:,i] = a.hourly
        new[:,i] = b.hourly
        level[i]<=-100 && a.hourly!=b.hourly && error("adjusted an intense start")
        if i%1000==0
            println("Checked $i of $n starts")
            flush(stdout)
        end
    end
    # Only now construct targets. The received view uses the Dst values
    # shown at the time, including the separate early-month version.
    shown = view==1 ? R.shown_dst(h) : nothing
    early = view==1 ? R.StormHistory(h,shown.early) : h
    late = view==1 ? R.StormHistory(h,shown.late) : h
    hist(t) = view==1 && R.is_early(h,t) ? early : late
    y = Float64[Float32(S.rolling_hour(hist(t),t+60k;least=10)) for k in 1:7,t in times]
    report(times,level,old,new,y)
end

function check(name,view,folder)
    R.allow_post2019() && error("silence alignment requires a sealed assessment")
    view in (0,1) || error("expected archive view 0 or received view 1")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    dir = R.checked_run(name)
    R.verify_replay_files(dir)
    s = R.masks_for(dir)
    R.held(s.spec) && error("use a chronological fit")
    train = findall(s.train)
    !isempty(train) && all(i->s.issue[i]+420<=START,train) || error("expected training through 2013")
    println("Original schedule, view ",view)
    original(dir,view,folder)
    flush(stdout)
    println("Additional schedule, view ",view)
    additional(dir,view,folder)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("expected a run name, a view and a storm model directory")
    SilenceCheck.check(ARGS[1],parse(Int,ARGS[2]),ARGS[3])
end
