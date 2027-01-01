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

# A projected crossing can be smaller than every raw minimum-based
# watch at a threshold. Compare the corrected probability. At an
# unchanged quantile, use its stored nT location to distinguish equality
# from an adjacent value despite rounding of the forward normal CDF.
function watch_at(dist, chance, level, p)
    if abs(chance-p) <= 8eps() &&
       chance == maximum(q->SF.probability_below(q,level),dist)
        z = calibration_score(p)
        return any(q->SF.quantile_at_score(q,z)<=level,dist)
    end
    return chance >= p
end

function watch_rates(d; io=stdout)
    d.mode in (:default,:recovery) || error("watches require default or recovery mode")
    hasproperty(d,:kind) || error("expected ordinary full hours")
    idx = d.full
    hours = ordinary_hours(d)
    y = d.y[:,idx]
    all(isfinite,view(d.level,idx)) && all(isfinite,view(d.point,:,idx)) ||
        error("invalid point alert")
    point = min.(d.level[idx],vec(minimum(d.point[:,idx];dims=1)))
    # Catch a contradiction at any threshold before emitting a partial report.
    outcomes = map(limit->watch_outcomes(hours,y,limit),WATCH_LIMITS)
    watch = falses(length(idx),length(WATCH_PROBS),length(WATCH_LIMITS))
    for (j,i) in pairs(idx)
        dist = [replay_distribution(d,h,i) for h in 1:8]
        grid = SF.crossing_grid(dist)
        for (l,x) in pairs(WATCH_LIMITS)
            chance = SF.crossing_probability(dist,grid,x)
            0 <= chance <= 1 || error("invalid watch probability")
            for (k,p) in pairs(WATCH_PROBS)
                watch[j,k,l] = watch_at(dist,chance,x,p)
            end
        end
    end
    println(io,(;view=d.view,mode=d.mode,forecasts=length(idx),years=length(idx)/8766))
    for (l,limit) in pairs(WATCH_LIMITS)
        events = outcomes[l]
        level = point .<= limit
        println(io,(;limit,crossings=count(events.crossed),known=count(events.known),unknown=count(.!events.known)))
        for k in 0:length(WATCH_PROBS)
            # Only the additional watch hours count toward its rate. A
            # point warning also counts toward the combined advance time.
            extra = iszero(k) ? level : (.!level .& view(watch,:,k,l))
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
