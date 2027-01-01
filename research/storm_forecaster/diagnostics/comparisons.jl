# Shared calculations for the supplementary historical score tables.
# Run the original native checks for the development decisions.
if !isdefined(@__MODULE__, :StormResearch)
    include(joinpath(@__DIR__,"..","storm.jl"))
end
module ScoreTables
using Dates, Statistics
import ..StormResearch as R

function levels(t,v)
    v in (0,1) && !isempty(t) && all(>=(0),t) || error("invalid Dst sample")
    R.require_assessment(maximum(t)+7)
    origin = R.number(R.STORE,"history.bin")
    values = R.column(R.STORE,"10.f64",Float64)[t.-origin.+1]
    if v==1
        early,late = (R.column(R.SHOWN_STORE,name,Float64) for name in R.StationReceipt.shown())
        for (i,h) in pairs(t)
            now = (day(R.EPOCH+Hour(h+1))<=8 ? early : late)[h+1]
            isfinite(now) && isfinite(values[i]) && (values[i]=now)
        end
    end
    return values
end

function sealed()
    R.allow_post2019() && error("the development period must remain sealed")
    R.require_assessment(0)
end

function storms(t)
    !isempty(t) && issorted(t) && allunique(t) || error("expected distinct chronological hours")
    cumsum([1;diff(t).>24])
end

function storm_samples(t)
    wk = storms(t)
    n = last(wk)
    count = zeros(2000,n)
    for (j,take) in enumerate(eachcol(R.draws(n,2000,1))), k in take
        count[j,k] += 1
    end
    return (;wk,count)
end

# One resampled multiplicity per whole week or storm. Omit only resamples
# with no selected rows. Preserve the original sample weights within a block.
function compare(w,rows,values;rms=false)
    n,k = size(values)
    !iszero(n) && k>=2 && length(rows)==n && all(isfinite,values) ||
        error("expected paired finite rows")
    groups = size(w.count,2)
    totals = zeros(groups,k+1)
    for (i,row) in enumerate(rows)
        g = w.wk[row]
        totals[g,1] += 1
        for j in 1:k
            v = values[i,j]
            totals[g,j+1] += rms ? v^2 : v
        end
    end
    result = w.count*totals
    ok = findall(>(0),result[:,1])
    !isempty(ok) && all(isfinite,result) || error("no valid resamples")
    sample = result[ok,2:end]./result[ok,1]
    center = vec(sum(totals[:,2:end];dims=1))./n
    if rms
        sample .= sqrt.(sample)
        center .= sqrt.(center)
    end
    intervals = [quantile!(sample[:,1].-sample[:,j],[.025,.975]) for j in 2:k]
    return (;n,center,intervals)
end

# O'Brien reference residuals. Held-storm reports use level.f32 and
# training reports use persistence.f32, as in the respective original runs.
function errors(f,level,y)
    length(f)==length(level)==length(y) || error("misaligned reference calibration")
    classes = Dict{Int,Vector{Float64}}()
    for j in eachindex(f)
        a,b,c = Float64(f[j]),Float64(level[j]),Float64(y[j])
        all(isfinite,(a,b,c)) || continue
        push!(get!(classes,R.error_class(a,b),Float64[]),c-a)
        push!(get!(classes,-1,Float64[]),c-a)
    end
    haskey(classes,-1) || error("empty reference calibration")
    return Dict(k=>quantile!(v,R.GRID_P) for (k,v) in classes if k==-1 || length(v)>=200)
end

function reliability(probabilities,outcome)
    cuts = [.02,.1,.3,.5,.7,.9]
    bins = [searchsortedlast(cuts,p) for p in probabilities]
    report = NamedTuple[]
    for k in 0:length(cuts)
        use = bins.==k
        n = count(use)
        n>=20 || continue
        push!(report,(;bin=k,n,issued=mean(probabilities[use]),observed=mean(outcome[use])))
    end
    report
end

# Keep the 100 midpoint probabilities for both the prediction and its
# residual reference. Annual mixtures instead use the original Gaussian rule.
function scores(d,h,idx,levels,error_samples,anchor;annual=nothing)
    n = length(idx)
    k = isnothing(annual) ? 2 : 4
    crps = zeros(n,k)
    brier = zeros(n,k,length(levels))
    odds = zeros(n,length(levels))
    # Keep the native order of accumulation in C4 including at exact ties.
    ranked = zeros(k)
    brier_total = zeros(k,length(levels))
    truth = d.y[h,idx]
    all(isfinite,truth) || error("missing verification target")
    for (j,i) in pairs(idx)
        dist = R.replay_distribution(d,h,i)
        f = d.refs[h,2,i]
        obs = error_samples(i)
        sample = get(obs,R.error_class(f,anchor[i]),obs[-1])
        y = truth[j]
        for (l,p) in pairs(R.GRID_P)
            own = R.pinball(y-R.SF.quantile_of(dist,p),p)/length(R.GRID_P)
            other = R.pinball(y-(f+sample[l]),p)/length(R.GRID_P)
            crps[j,1] += own
            crps[j,k] += other
            ranked[1] += own
            ranked[k] += other
        end
        for (l,x) in pairs(levels)
            event = y<=x
            p = R.SF.probability_below(dist,x)
            odds[j,l] = p
            brier[j,1,l] = (p-event)^2
            brier[j,k,l] = (count(v->f+v<=x,sample)/length(sample)-event)^2
            brier_total[1,l] += brier[j,1,l]
            brier_total[k,l] += brier[j,k,l]
        end
        isnothing(annual) && continue
        for run in 1:2
            center,lo,hi = annual[1:3,run,j]
            sd = max(.1,(hi-lo)/(2*1.645))
            crps[j,run+1] = R.crps_normal(center,sd,y)
            ranked[run+1] += crps[j,run+1]
            for (l,x) in pairs(levels)
                brier[j,run+1,l] = (R.normal_cdf((x-center)/sd)-(y<=x))^2
                brier_total[run+1,l] += brier[j,run+1,l]
            end
        end
    end
    return (;truth,crps,brier,odds,ranked=ranked./n,brier_mean=brier_total./n)
end

function probability_report(io,w,rows,s,h,levels,min_events)
    println(io,(;h,crps_nt=compare(w,rows,s.crps)))
    for (l,level) in pairs(levels)
        event = s.truth.<=level
        count(event)>=min_events || continue
        brier = compare(w,rows,1000 .* s.brier[:,:,l])
        calibration = reliability(s.odds[:,l],event)
        println(io,(;h,level,events=count(event),brier_x1000=brier,calibration))
    end
end

# These are retrospective comparisons. The probability cut is chosen using
# evaluation outcomes to match the false count, never for use as an alert.
function lead_report(io,d,c,odds;levels=R.THRESHOLDS[1:2],names=R.CONTROLS)
    t = c.t
    length(t)==length(c.now)==length(d.full) && allunique(t) || error("invalid alert hours")
    w = R.weeks(t,5000,3)
    state = Dict(zip(t,c.now))
    truth = d.y[:,d.full]
    println(io,"Retrospective matched false counts. No operational threshold is estimated.")
    for (l,level) in pairs(levels)
        events = [u for u in t if state[u]<=level && all(k->get(state,u-k,-Inf)>level,1:12)]
        if isempty(events)
            println(io,(;level,events=0))
            continue
        end
        sample = R.draws(length(events),5000,1)
        function lead_stats(a,b)
            delta = vec(mean((a-b)[sample];dims=1))
            return (;lead=mean(a),ref_lead=mean(b),missed=count(iszero,a),ref_missed=count(iszero,b),
                     lead_difference=quantile!(delta,[.025,.975]))
        end
        for (ref,name) in pairs(names), form in (:eligible,:all)
            free = isfinite.(c.now)
            form==:eligible && (free .&= c.now.>level)
            nleads = length(R.LEADS)
            week = zeros(size(w.count,2),nleads+1)
            ours,theirs = Dict{Int,Int}(),Dict{Int,Int}()
            counts = NamedTuple[]
            for (j,h) in pairs(R.LEADS)
                y = truth[h,:]
                f = c.grid[:,ref,h]
                a = R.paired_alerts(odds[h,:,l],f,y,free,level)
                for i in eachindex(t)
                    week[w.wk[i],j] += a.delta[i]
                    a.own[i] && (ours[t[i]+h]=h)
                    a.other[i] && (theirs[t[i]+h]=h)
                end
                stats(x) = (;hits=count(x .& (y.<=level)),false_count=count(x .& (y.>level)),
                             late_false=count(x .& (y.>level) .& (c.now.<=level)))
                push!(counts,(;h,model=stats(a.own),reference=stats(a.other),matched=a.matched))
            end
            advance(flags) = [get(flags,u,0) for u in events]
            by_hour = lead_stats(advance(ours),advance(theirs))
            window = nothing
            if form==:eligible
                low = vec(minimum(c.grid[:,ref,collect(R.LEADS)];dims=2))
                y = vec(minimum(truth;dims=1))
                a = R.paired_alerts(odds[8,:,l],low,y,free,level)
                for i in eachindex(t)
                    week[w.wk[i],end] += a.delta[i]
                end
                function consecutive(flags)
                    active = Set(t[flags])
                    return map(events) do u
                        h = 0
                        while h<7 && u-h-1 in active
                            h += 1
                        end
                        h
                    end
                end
                counts7(f) = (;hits=count(f .& (y.<=level)),false_count=count(f .& (y.>level)))
                window = (;model=counts7(a.own),reference=counts7(a.other),matched=a.matched,
                           lead_stats(consecutive(a.own),consecutive(a.other))...)
            end
            delta = w.count*week
            total = quantile!(vec(sum(delta[:,1:nleads];dims=2)),[.025,.975])
            by_lead = [quantile!(delta[:,j],[.025,.975]) for j in 1:nleads]
            window_diff = isnothing(window) ? nothing : quantile!(delta[:,end],[.025,.975])
            fewer = [r.h for r in counts if r.model.hits<r.reference.hits]
            worse = [R.LEADS[k] for k in eachindex(by_lead) if by_lead[k][2]<0]
            gain = sum(r.model.hits-r.reference.hits for r in counts)
            met = all(r->r.matched,counts) && gain>0 && by_hour.lead>=by_hour.ref_lead
            if form==:eligible
                met &= (total[1]>0 || length(events)<50) && isempty(worse) &&
                       window.matched && window_diff[2]>=0 && window.lead_difference[2]>=0
            end
            println(io,(;level,name,form,events=length(events),counts,by_hour,total,by_lead,
                        window,window_diff,gain,fewer,worse,met))
        end
    end
end
end
