# Supplementary comparisons for the sealed 2014–19 trial.
# julia --project=native diagnostics/trial_details.jl clock|adaptive|trial VIEW
# julia --project=native diagnostics/trial_details.jl blocked 1 PAIRS_CSV BASELINES
if !isdefined(@__MODULE__, :ScoreTables)
    include("comparisons.jl")
end
module TrialDetails
using Statistics
import ..StormResearch as R
import ..ScoreTables as T

# The historical paired Brier table used the *original* hourly probabilities
# with the candidate's two band endpoints. Its separate full-hour decision
# used candidate curves throughout. Report both calculations explicitly.
function windows(old,new,burton,x)
    p = R.StormTrial.historical_minimum(old,x)
    current = R.StormTrial.chance(new,burton,x)
    historical = p
    if -200<x<-50
        d = last(new)
        shift = R.SF.quantile_of(d,.5)-minimum(burton)
        cdf(z) = R.SF.probability_below(d,z+shift)
        a,b = cdf(-200.),cdf(-50.)
        left,right = R.StormTrial.historical_minimum(new,-200.),R.StormTrial.historical_minimum(new,-50.)
        alt = b>a ? left + (right-left)*((cdf(x)-a)/(b-a)) : p
        floor = maximum(R.SF.probability_below(old[h],x) for h in 1:7)
        historical = max(floor,clamp(p + (2/3)*(alt-p),left,right))
    end
    return (;original=p,historical,current)
end

function brier(io,d,candidate,now)
    length(now)==length(d.full) || error("unpaired Dst history")
    for x in (-50.,-100.,-200.,-300.)
        n = events = 0
        original = historical = current = 0.
        for (j,i) in pairs(d.full)
            isfinite(now[j]) && now[j]>x && all(isfinite,@view d.y[:,i]) || continue
            curves(a) = [R.replay_distribution(a,h,i) for h in 1:8]
            p = windows(curves(d),curves(candidate),d.refs[:,4,i],x)
            event = minimum(@view d.y[:,i])<=x
            original += (p.original-event)^2
            historical += (p.historical-event)^2
            current += (p.current-event)^2
            events += event
            n += 1
        end
        score(a) = n>0 ? a/n : missing
        println(io,(;before_onset=x,n,events,original=score(original),
                     historical=score(historical),current=score(current)))
    end
end

function comparison(io,d,candidate,now;adaptive=nothing)
    R.aligned_points(d,candidate)
    d.full==candidate.full && d.kind==candidate.kind && isequal(d.y,candidate.y) &&
        d.refs==candidate.refs && d.last_level==candidate.last_level ||
        error("unpaired targets or controls")
    between = findall((d.kind.==0) .& (d.issue.%60 .!=0))
    outage = findall(!iszero,d.kind)
    for (part,indices) in ((:hourly,d.full),(:between,between),(:outage,outage))
        for h in R.LEADS
            rows = R.comparison_rows(d,indices,h,:all)
            isempty(rows) && continue
            e = R.paired_errors(candidate,d.point,h,rows)
            println(io,(;part,h,n=length(rows),R.error_summary(e)...))
        end
        isnothing(adaptive) && continue
        # The historical recovery summary split the ordinary issues into
        # full and between hours before counting unique issue times.
        p = R.aligned_points(d,adaptive)
        rows = [i for i in indices if p[1:7,i]!=candidate.point[1:7,i]]
        t = sort!(unique(d.issue[rows]))
        blocks = isempty(t) ? 0 : 1+count(>(24*60),diff(t))
        a = p[1:7,rows].-d.y[:,rows]
        b = candidate.point[1:7,rows].-d.y[:,rows]
        delta = b.^2 .- a.^2
        println(io,(;recovery=part,changed=length(rows),issues=length(t),blocks,
                    improved=vec(sum(delta.<0;dims=2)),worse=vec(sum(delta.>0;dims=2)),
                    missing=vec(sum(.!isfinite.(delta);dims=2))))
    end
    for (name,indices) in sort!(collect(R.outage_groups(d));by=first)
        startswith(name,"storm level silent") || continue
        rows = R.comparison_rows(d,indices,1,:all)
        isempty(rows) && continue
        y = d.y[1,rows]
        for method in (d,candidate)
            lo,hi = (clamp.(method.q[k,1,rows],-2000.,100.) for k in (2,6))
            score = hi.-lo .+ 20 .* (max.(lo.-y,0.) .+ max.(y.-hi,0.))
            println(io,(;name,mode=method.mode,n=length(y),hits=count(lo.<=y.<=hi),
                         width=mean(hi.-lo),interval_score=mean(score)))
        end
    end
    brier(io,d,candidate,now)
end

function blocked_point(model,minute,scenario,h,level,trial,alternatives)
    arrived = minute - (scenario==6 ? 180 : 0)
    k = searchsortedlast(model.ready,arrived)+1
    w = @view model.weights[:,h,scenario,k]
    correction = level<=-50 ? sum(w[j]*(alternatives[j]-trial) for j in 1:4) : 0.
    clamp(trial+correction,-2000.,100.)
end

function paired(io,bytes)
    # Validate the full rectangular grid before using any outcome. Keep
    # this byte snapshot for the subsequent native replay.
    model = R.past_storms(bytes)
    frame = R.CSV.File(bytes;strict=true,ntasks=1)
    println(io,(;groups=length(model.ready),issues=length(frame)÷42))
    totals = zeros(8,7,6)
    for r in frame
        h,j = Int(r.lead_h),Int(r.scenario)
        alternatives = (r.original_nt,r.last_nt,r.obrien_pred_nt,r.burton_pred_nt)
        b = blocked_point(model,r.issue_min,j,h,r.level_nt,r.trial_nt,alternatives)
        values = (r.original_nt,r.trial_nt,b,r.last_nt,r.obrien_nt,r.obrien_pred_nt,
                  r.burton_nt,r.burton_pred_nt)
        for k in eachindex(values)
            totals[k,h,j] += (Float64(values[k])-r.observed_nt)^2
        end
    end
    all(isfinite,totals) || error("invalid squared error")
    for j in 1:6, h in 1:7
        v = sqrt.(totals[:,h,j]./(length(frame)÷42))
        println(io,(;scenario=j,h,original=v[1],trial=v[2],blocked=v[3],best=minimum(v[4:end])))
    end
end

function main(args;io=stdout)
    T.sealed()
    usage = "use clock|adaptive|trial VIEW or blocked 1 PAIRS_CSV BASELINES"
    isempty(args) && error(usage)
    mode = Symbol(args[1])
    blocked = mode==:blocked
    (blocked ? length(args)==4 && args[2]=="1" :
        mode in (:clock,:adaptive,:trial) && length(args)==2 && args[2] in ("0","1")) ||
        error(usage)
    v = parse(Int,args[2])
    dir = R.checked_run("norm")
    R.check_diagnostic(dir,blocked ? :clock : mode,false)
    R.verify_control_inputs(dir,v,R.STORE,R.SHOWN_STORE)
    d = R.replay(dir,2014,2019,v,:default)
    candidate = if blocked
        data = read(args[3])
        paired(io,data)
        R.blocked_replay(data)
    else
        R.replay(dir,2014,2019,v,mode)
    end
    adaptive = mode==:trial ? R.replay(dir,2014,2019,v,:adaptive) : nothing
    now = T.levels(d.issue[d.full].÷60 .- 1,v)
    comparison(io,d,candidate,now;adaptive)
    if blocked
        c = R.controls(d,args[4])
        for limit in (-100,-150)
            rows = [i for (j,i) in pairs(d.full) if d.y[7,i]<=limit && all(isfinite,@view c.grid[j,:,7])]
            R.describe_group(io,candidate,d.point,"full hour <= $limit",7,rows;storms=true)
        end
    end
end
end

abspath(PROGRAM_FILE)==@__FILE__() && TrialDetails.main(ARGS)
