# Paired development assessment with a separate deterministic outage
# schedule. Hold both the index and the wind to their receipt times.
include(joinpath(@__DIR__,"check_silence_alignment.jl"))
module DeclineCheck
using Dates, Random
import ..StormResearch, ..SilenceCheck
const R = StormResearch
const S = R.SF
const M = R.TableRows
const START = SilenceCheck.START
const STOP = SilenceCheck.STOP
const FIT_END = 1440Dates.value(Date(2007)-Date(1995))

# Reconstruct from held-fold residuals, using no development outcomes.
# Base predictions use interleaved training years through 2013. The three
# decline coefficients use targets ending by the start of 2007.
function coefficients(dir,s,rows)
    names,x = R.features(dir,"",s.n)
    cols = S.ground_decline_columns(names)
    agecols = map(k->R.feature(names,k),R.AGE_NAMES)
    sd = R.feature(names,"level_error")
    point = R.point_array(dir,s.n)
    level = R.column(dir,"level.f32",Float32,s.n)
    y = R.matrix(R.table(),"targets",7,s.n)
    cross = zeros(7,2)
    mass = zeros(2)
    n = zeros(Int,2)
    for i in findall(s.train)
        s.issue[i]+420 <= FIT_END && iszero(x[sd,i]) || continue
        ages = map(k->5Int(x[k,i]),agecols)
        S.ground_decline_start(s.issue[i],rows[i].known,ages,x[sd,i]) || continue
        rate = S.ground_decline_rate(level[i],point[1,i],map(k->x[k,i],cols))
        iszero(rate) && continue
        v = s.view[i]+1
        n[v] += 1
        mass[v] += rate^2
        for h in 1:7
            cross[h,v] += rate*(Float64(y[h,i])-point[h,i])
        end
    end
    all(>(0),mass) || error("no ground decline training examples in one view")
    slopes = [cross[h,v]/(S.ground_decline_response(h)*mass[v]) for h in 1:7,v in 1:2]
    all(isfinite,slopes) || error("invalid fitted slope")
    shared = accumulate(min,clamp.(vec(minimum(slopes;dims=2)),0.,1.))
    expected = [collect(S.GROUND_DECLINE_WEIGHTS);zeros(4)]
    println((;n,slopes,shared))
    maximum(abs.(shared.-expected))<=1.e-10 ||
        error("weights differ from the measured-wind training run")
    return shared
end

function check_pair(a,b)
    SilenceCheck.points(a,b)
    all(b.<=a) && a[4:7]==b[4:7] && maximum(a.-b)<=2.92 ||
        error("unexpected ground decline correction")
end

function report(label,issue,level,prior,current,y)
    println(label)
    SilenceCheck.report(issue,level,prior,current,y)
    changed = findall(i->prior[:,i]!=current[:,i],eachindex(issue))
    isempty(changed) && return
    println("Changed forecasts only")
    SilenceCheck.report(issue[changed],level[changed],prior[:,changed],current[:,changed],y[:,changed])
end

function by_kind(label,kinds,issue,level,prior,current,y)
    report(label,issue,level,prior,current,y)
    for k in (M.wind_late,M.plasma_lost,M.wind_lost)
        rows = findall(==(Int(k)),kinds)
        isempty(rows) && error("no issued forecasts for $k")
        println("Issued ",k)
        SilenceCheck.report(issue[rows],level[rows],prior[:,rows],current[:,rows],y[:,rows])
    end
end

function original(dir,v,folder,gap,opts)
    replay(on) = R.replay(dir,2014,2019,v,:recovery;opts...,silence_model=folder,
                          wind_gap=gap,ground_decline=on)
    a,b = replay(false),replay(true)
    for key in (:r,:issue,:kind,:y,:q,:refs,:last_level,:level,:ages,:range_sd,:error_sd,
                :equation,:lag_slopes,:lag_inputs,:tail,:gap_checksum)
        isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
    end
    wind = findall(k->k in 1:3,a.kind)
    for j in eachindex(a.r)
        p,q = view(a.point,:,j),view(b.point,:,j)
        check_pair(p,q)
        p==q || a.kind[j] in 1:3 || error("changed a non-wind interruption")
    end
    report("Original wind interruptions",a.issue[wind],a.level[wind],
           a.point[1:7,wind],b.point[1:7,wind],a.y[:,wind])
    take = filter(i->R.available_at_issue(a.ages[i],a.error_sd[i]),wind)
    println("Original schedule, issued ",length(take),", withheld ",length(wind)-length(take))
    by_kind("Original issued wind interruptions",a.kind[take],a.issue[take],a.level[take],
            a.point[1:7,take],b.point[1:7,take],a.y[:,take])
end

# Ordinary hours shared by both archives. Exclude every original outage
# time before drawing any new wind delay. The two views use one schedule.
function schedule(rows,v)
    kept = [Dict(r.issue=>r for r in rows if r.view==w && r.kind==M.none &&
                 START<=r.issue<STOP-420 && iszero(mod(r.issue,60))) for w in 0:1]
    used = Set(r.issue for r in rows if START<=r.issue<STOP && r.kind!=M.none)
    times = sort!(collect(setdiff(intersect(keys(kept[1]),keys(kept[2])),used)))
    rng = Xoshiro(0x45781293255)
    cases = R.TableRow[]
    for t in times
        R.within_scope(t) || error("outside development period")
        R.same_dst_version(R.EPOCH+Minute(t),R.EPOCH+Minute(t+419)) || continue
        kind = rand(rng,(M.wind_late,M.plasma_lost,M.wind_lost))
        k = M.known_with_loss(t,kind,rng)
        r = kept[v+1][t]
        r.moment==t && iszero(r.late) && iszero(r.estimate) || error("invalid full hour")
        t-5min(k.field,k.plasma)>=30 || error("not a wind interruption")
        u = S.KnownUntil(k.field,k.plasma,r.known.index,r.known.hour,r.known.level_error)
        push!(cases,R.TableRow(t,kind,r.view,u,t,0,0))
    end
    !isempty(cases) && allunique(r.issue for r in cases) || error("invalid alternative schedule")
    return cases
end

function additional(dir,v,folder,gap,opts)
    R.verified_package(dir,folder)
    model = S.load_storm_model(folder;wind_gap=gap)
    h = R.stored_history()
    h.origin==R.EPOCH || error("unexpected history epoch")
    e = R.read_estimates()
    cases = schedule(R.table_rows(e),v)
    received = v==0 ? nothing : R.received_history(h,e)
    reader = v==0 ? nothing : R.ReceivedView(received,e)
    wind = S.WindRun(model.equation,v==0 ? h : received.late)
    ws = S.Workspace()
    n = length(cases)
    prior,current = zeros(7,n),zeros(7,n)
    level = zeros(n)
    issued = falses(n)
    for (i,r) in pairs(cases)
        history = v==0 ? h : R.seen_by!(reader,r)
        arrival = R.station_forecast_options(e,r,history)
        kw = (;opts...,arrival...,wind_run=wind,workspace=ws,
              plasma_recovery=true,silence_alignment=true)
        a = S.forecast_if_current(model,history,r.issue;kw...)
        b = S.forecast_if_current(model,history,r.issue;kw...,ground_decline=true)
        isnothing(a)==isnothing(b) || error("forecast availability changed")
        isnothing(a) && continue
        issued[i] = true
        check_pair([a.hourly;a.lowest],[b.hourly;b.lowest])
        for key in (:time,:ages,:level,:equation,:low,:median,:high,:driver,:driving,:odds)
            isequal(getproperty(a,key),getproperty(b,key)) || error("changed $key")
        end
        level[i] = Float32(a.level)
        prior[:,i] = a.hourly
        current[:,i] = b.hourly
    end
    # Construct the seven reference outcomes only after all forecasts.
    shown = R.shown_dst(h)
    early = R.StormHistory(h,shown.early)
    late = R.StormHistory(h,shown.late)
    version(t) = v==0 ? h : R.is_early(h,t) ? early : late
    issue = [r.issue for r in cases[issued]]
    y = Float64[Float32(S.rolling_hour(version(t),t+60k;least=10)) for k in 1:7,t in issue]
    println("Alternative schedule, issued ",length(issue),", withheld ",n-length(issue))
    kinds = [Int(r.kind) for r in cases[issued]]
    by_kind("Alternative wind interruptions",kinds,issue,level[issued],prior[:,issued],current[:,issued],y)
end

function check(name,v,folder,gap,station,ground)
    R.allow_post2019() && error("ground decline requires a sealed assessment")
    R.require_assessment(R.FIRST_TEST_HOUR-1)
    v in (0,1) || error("choose archive view 0 or received view 1")
    dir = R.checked_run(name)
    R.verify_replay_files(dir)
    s = R.masks_for(dir)
    R.held(s.spec) && error("use a chronological split")
    train = findall(s.train)
    !isempty(train) && all(i->s.issue[i]+420<=START,train) ||
        error("expected training through 2013")
    raw = R.table_rows()
    R.verify_issue_rows(raw)
    coefficients(dir,s,raw)
    opts = (;station_model=S.load_station_model(station),station_response=true,
            ground_model=v==0 ? S.load_ground_model(ground) : nothing,
            index_gap=true,index_trend=true,plasma_relaxation=v==0,plasma_partition=v==0,
            delay_consensus=true,plasma_injection=true,dst_lag=true,dst_offset=true)
    println("Forecast view ",v)
    original(dir,v,folder,gap,opts)
    flush(stdout)
    additional(dir,v,folder,gap,opts)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==6 || error("expected a run, view, storm folder, wind gap, station and ground files")
    DeclineCheck.check(ARGS[1],parse(Int,ARGS[2]),ARGS[3:end]...)
end
