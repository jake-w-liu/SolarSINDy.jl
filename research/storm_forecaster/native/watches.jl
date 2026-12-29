# Hourly watch diagnostics. A confirmed crossing is sufficient for a hit.
# A negative requires all seven observations, including at the end of a run.
const WATCH_LIMITS = (-30., -50., -100., -200.)
const WATCH_PROBS = (.05, .10, .20, .30)

function watch_outcomes(hours, y, limit)
    n = length(hours)
    n>0 && size(y)==(7,n) && issorted(hours) && allunique(hours) &&
        all(t->t isa Integer && 0<=t<=typemax(Int)-7,hours) ||
        error("expected distinct chronological hourly forecasts")
    isfinite(limit) && !any(isinf,y) || error("invalid watch threshold or observation")
    crossed, known = falses(n), falses(n)
    observed = Dict{Int,Bool}()
    for j in eachindex(hours)
        complete = true
        for h in 1:7
            if isnan(y[h,j])
                complete = false
                continue
            end
            hit = y[h,j]<=limit
            crossed[j] |= hit
            get!(observed,hours[j]+h,hit)==hit || error("inconsistent observations for the same hour")
        end
        known[j] = complete || crossed[j]
    end
    # A missing hour in the preceding day cannot count as a quiet hour.
    starts = sort!([t for (t,hit) in observed if hit && all(k->!get(observed,t-k,true),1:24)])
    return (;crossed,known,starts)
end

"Count contiguous alert runs without bridging gaps in the hourly forecast series."
function watch_episodes(hours, on, events)
    length(hours)==length(on)==length(events.known)==length(events.crossed) ||
        error("misaligned watch rows")
    episodes = resolved = hits = 0
    i = 1
    while i<=length(hours)
        if !on[i]
            i += 1
            continue
        end
        episodes += 1
        hit, complete = false, true
        while true
            hit |= events.crossed[i]
            complete &= events.known[i]
            i += 1
            i<=length(hours) && on[i] && hours[i]==hours[i-1]+1 || break
        end
        hits += hit
        resolved += hit || complete
    end
    return (;hours=count(on),known_hours=count(on .& events.known),
            hit_hours=count(on .& events.crossed),episodes,resolved,hits)
end

"Number of consecutive warning hours immediately before each eligible onset, capped at 48."
function watch_leads(hours,on,starts)
    length(hours)==length(on) || error("misaligned watch hours")
    alerts = Dict(zip(hours,on))
    leads = Int[]
    for t in starts
        all(k->haskey(alerts,t-k),1:7) || continue
        h = 0
        while h<48 && get(alerts,t-h-1,false)
            h += 1
        end
        push!(leads,h)
    end
    return leads
end

function watch_rates(d; io=stdout)
    d.mode in (:default,:recovery) || error("watches require default or recovery mode")
    idx = d.full
    !isempty(idx) && all(i->d.kind[i]==0 && d.issue[i]%60==0,idx) || error("expected ordinary full hours")
    hours = d.issue[idx].÷60 .- 1
    require_assessment(maximum(hours)+7)
    y = d.y[:,idx]
    point = min.(d.level[idx],vec(minimum(d.point[:,idx];dims=1)))
    all(isfinite,point) || error("invalid point alert")
    # The replay knots use normal_z. Mixing this with the service's
    # approximate inverse can change a watch exactly on a stored quantile.
    scores = normal_z.(WATCH_PROBS)
    lows = fill(Inf,length(scores),length(idx))
    for (j,i) in pairs(idx), h in 1:8
        dist = replay_distribution(d,h,i)
        for (k,z) in pairs(scores)
            lows[k,j] = min(lows[k,j],SF.quantile_at_score(dist,z))
        end
    end
    all(isfinite,lows) || error("nonfinite watch quantile")
    println(io,(;view=d.view,mode=d.mode,forecasts=length(idx),years=length(idx)/8766))
    for limit in WATCH_LIMITS
        events = watch_outcomes(hours,y,limit)
        level = point .<= limit
        println(io,(;limit,crossings=count(events.crossed),known=count(events.known),unknown=count(.!events.known)))
        for k in 0:length(WATCH_PROBS)
            # Only the additional watch hours count toward its rate. A
            # point warning also counts toward the combined advance time.
            extra = iszero(k) ? level : (.!level .& (lows[k,:] .<= limit))
            rates = watch_episodes(hours,extra,events)
            leads = watch_leads(hours,level .| extra,events.starts)
            threshold = iszero(k) ? :point : WATCH_PROBS[k]
            println(io,(;threshold,rates...,episodes_per_year=8766*rates.episodes/length(idx),
                        storms=length(leads),announced=count(>(0),leads),
                        median_lead_hours=isempty(leads) ? missing : median(leads)))
        end
    end
    return nothing
end
