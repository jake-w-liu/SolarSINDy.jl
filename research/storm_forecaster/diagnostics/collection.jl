# Historical descriptive tables and replay across disjoint test periods.
# julia --project=native diagnostics/collection.jl full FIRST LAST VIEW BASELINES RUN...
# julia --project=native diagnostics/collection.jl outages|watches FIRST LAST VIEW RUN...
if !isdefined(@__MODULE__, :ScoreTables)
    include("comparisons.jl")
end
module RunCollection
using Statistics
import ..ScoreTables as T
import ..StormResearch as R

struct Series{D}
    rows::D
end
Base.getproperty(d::Series,key::Symbol) = getproperty(getfield(d,:rows),key)
Base.propertynames(d::Series) = propertynames(getfield(d,:rows))

# Keep original row IDs and run IDs. The ordinary curves have their own
# (shorter) axis and are sorted on exactly the corresponding full hours.
function combine(parts;hourly=true)
    !isempty(parts) || error("no runs")
    firstpart = first(parts)
    all(p->p.mode==:default && p.view==firstpart.view && p.years==firstpart.years,parts) ||
        error("inconsistent views, modes or periods")
    all(p->hourly ? !isempty(p.full) : length(p.full)<length(p.issue),parts) ||
        error("run without eligible rows")
    issue = reduce(vcat,[p.issue for p in parts])
    ord = sortperm(issue)
    full_issue = reduce(vcat,[p.issue[p.full] for p in parts])
    fullord = sortperm(full_issue)
    ids = reduce(vcat,[fill(j,length(p.r)) for (j,p) in pairs(parts)])[ord]
    vals(k) = reduce(vcat,[getproperty(p,k) for p in parts])[ord]
    mat(k) = reduce(hcat,[getproperty(p,k) for p in parts])[:,ord]
    cube(k) = cat((getproperty(p,k) for p in parts)...;dims=3)[:,:,ord]
    r,kind = vals(:r),vals(:kind)
    allunique(r) && allunique(full_issue) || error("overlapping assessment periods")
    issue = issue[ord]
    full = findall((kind.==0) .& (issue.%60 .==0))
    issue[full]==full_issue[fullord] || error("misaligned ordinary intervals")
    nominal = cat((p.nominal for p in parts)...;dims=3)[:,:,fullord]
    gap = reduce(hcat,[p.gap for p in parts])[:,fullord]
    histories = [(;p.dir,p.s,p.view) for p in parts]
    tail = [p.tail for p in parts][ids]
    data = (;firstpart.dir,firstpart.view,firstpart.mode,firstpart.years,ids,histories,
             issue,r,kind,full,nominal,gap,tail,level=vals(:level),last_level=vals(:last_level),
             ages=vals(:ages),arrived=vals(:arrived),driver=vals(:driver),pressure=vals(:pressure),
             speed=vals(:speed),error_sd=vals(:error_sd),point=mat(:point),equation=mat(:equation),
             refs=cube(:refs),q=cube(:q),y=mat(:y))
    return Series(data)
end

function R.replay_distribution(d::Series,h,i)
    R.SF.ErrorDistribution(R.ZSCORE,d.q[:,h,i],d.tail[i])
end

# The native single-run C4 report uses one training residual distribution.
# Select its counterpart for each run before averaging any losses.
function R.odds_checks(io,d::Series,c,h,y,pick,odds)
    R.check_probability_rows(d,c,h,y,pick,odds)
    errors = map(p->R.past_errors(p,h),d.histories)
    lookup(i) = errors[d.ids[i]]
    idx = d.full[pick]
    annual = c.old[:,:,h,pick]
    s = T.scores(d,h,idx,R.THRESHOLDS,lookup,d.last_level;annual)
    s.truth==y && s.odds==odds[h,pick,:] || error("misaligned scores")
    rivals = d.view==1 ? (4:4) : (2:4)
    better(v) = all(isfinite,v) && v[1]<minimum(v[rivals])
    ranked = s.ranked
    bad = !better(ranked)
    println(io,"C4 $h h CRPS ",ranked)
    for (l,x) in pairs(R.THRESHOLDS)
        if count(<=(x),y)<20
            println(io,"C4 $h h threshold $x not judged, $(count(<=(x),y)) of at least 20 events")
        else
            brier = s.brier_mean[:,l]
            bad |= !better(brier)
            println(io,"C4 $h h threshold $x Brier ",brier)
        end
    end
    w = R.weeks(c.t[pick],500,1)
    T.probability_report(io,w,1:length(y),s,h,R.THRESHOLDS,20)
    severe = findall(<=(-50.),d.view==1 ? d.level[idx] : annual[7,1,:])
    if !isempty(severe)
        println(io,(;h,storm_crps_nt=T.compare(w,severe,s.crps[severe,[1,4]])))
    end
    return Int(bad)
end

function interval_details(io,d,c,h,pick,y,groups,w)
    lo,hi,_ = R.interval_replay(d,h)
    a,b = lo[pick],hi[pick]
    score(l,u) = (u.-l) .+ 20 .* (max.(0.,l.-y).+max.(0.,y.-u))
    own = score(a,b)
    for run in 1:2
        l,u = c.old[2,run,h,pick],c.old[3,run,h,pick]
        other = score(l,u)
        for (group,mask) in groups
            startswith(group,"year ") && continue
            rows = findall(mask .& isfinite.(other))
            length(rows)>=50 || continue
            hits(x,z) = mean(x[rows] .<= y[rows] .<= z[rows])
            width(x,z) = mean(z[rows].-x[rows])
            values = hcat(own[rows],other[rows])
            println(io,(;h,group,run=("A","C")[run],coverage=(hits(a,b),hits(l,u)),
                        width_nt=(width(a,b),width(l,u)),score_nt=T.compare(w,rows,values)))
        end
    end
end

function full(d;folder,io=stdout)
    for p in d.histories
        R.verify_control_inputs(p.dir,d.view,R.STORE,R.SHOWN_STORE)
    end
    c = R.controls(d,folder)
    println(io,"C4 order is forecast, mixture A, mixture C and predicted-wind O'Brien.")
    # Full-hour and range decisions, the hourly pairing and all warning
    # comparisons use the same native routines as the single-run command.
    outcome = R.full_check(d,folder;io)
    println(io,"Additional tables. Scores below do not change the decision.")
    println(io,(;point_columns=("forecast","equation",R.CONTROLS...)))
    for h in R.LEADS
        pick = findall(i->isfinite(d.y[h,d.full[i]]) &&
                       all(isfinite,@view c.grid[i,:,h]),eachindex(c.t))
        idx = d.full[pick]
        y = d.y[h,idx]
        t = c.t[pick]
        start = d.view==1 ? d.level[idx] : c.grid[pick,12,h]
        known,observed = R.conditions(d,idx,start,y,R.calyear.(t))
        other = ["recovered"=>((start.<=-50) .& (y.>start.+5)),
                 "positive"=>y.>=20,"quiet both"=>((start.>-30) .& (y.>-30))]
        groups = [known;observed;other]
        e = hcat(d.point[h,idx],d.equation[h,idx],c.grid[pick,:,h]).-y
        w = R.weeks(t,500,1)
        for (group,mask) in groups
            rows = findall(mask)
            length(rows)>=20 || continue
            scores = T.compare(w,rows,e[rows,:];rms=true)
            best = argmin(k->scores.center[k+2],c.decide)
            stored = argmin(k->scores.center[k+2],6:length(R.CONTROLS))
            println(io,(;h,group,bias_nt=mean(e[rows,1]),best=R.CONTROLS[best],
                        best_stored=R.CONTROLS[stored],rmse_nt=scores))
        end
        interval_details(io,d,c,h,pick,y,groups,w)
    end
    T.lead_report(io,d,c,R.storm_odds(d))
    return outcome
end

function outages(d;io=stdout)
    result = R.outage_check(d;io)
    other = findall((d.kind.!=0) .| (d.issue.%60 .!=0))
    w = R.weeks(d.issue[other].÷60 .- 1,500,1)
    position = zeros(Int,length(d.issue))
    position[other] = eachindex(other)
    for (name,indices) in sort!(collect(R.outage_groups(d));by=first)
        for cell in (:all,:start,:observed), h in R.LEADS
            rows = R.comparison_rows(d,indices,h,cell)
            # This minimum is only for the historical descriptive bootstrap.
            # All smaller failures remain in the native result above.
            length(rows)>=30 || continue
            y = d.y[h,rows]
            ref = hcat(d.last_level[rows],permutedims(d.refs[h,:,rows]))
            best = argmin(k->sum(abs2,ref[:,k].-y),1:5)
            e = hcat(d.point[h,rows],d.equation[h,rows],ref[:,best]).-y
            scores = T.compare(w,position[rows],e;rms=true)
            lo,hi = (clamp.(d.q[k,h,rows],-2000.,100.) for k in (2,6))
            println(io,(;name,cell,h,best=R.CONTROLS[best],covered=count(lo.<=y.<=hi),rmse_nt=scores))
        end
    end
    return result
end

function main(args;io=stdout)
    T.sealed()
    length(args)>=5 && args[1] in ("full","outages","watches") ||
        error("use collection.jl full|outages|watches FIRST LAST VIEW [BASELINES] RUN...")
    stage = args[1]
    first,last,view = parse.(Int,args[2:4])
    1995<=first<=last<=2019 && view in (0,1) || error("invalid development years or view")
    names = args[(stage=="full" ? 6 : 5):end]
    !isempty(names) && allunique(names) || error("expected distinct runs")
    parts = [R.replay(R.checked_run(n),first,last,view,:default) for n in names]
    d = combine(parts;hourly=stage!="outages")
    stage=="full" && return full(d;folder=args[5],io).passed
    stage=="outages" && return outages(d;io).passed
    R.watch_rates(d;io)
    return true
end
end

if abspath(PROGRAM_FILE)==@__FILE__()
    RunCollection.main(ARGS) || exit(1)
end
