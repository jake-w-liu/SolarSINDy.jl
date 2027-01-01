# Diagnostics for point warnings in the original outage groups.
# They do not select forecasts, alter probabilities or remove a loss.
const WARNING_LIMITS = (-30.,-50.,-100.,-150.,-200.,-250.,-300.)

function warning_counts(d,rows,leads,limit)
    hits = misses = false_alarms = quiet = unavailable = 0
    for i in rows, h in leads
        x,y = d.point[h,i],d.y[h,i]
        isfinite(x) && !isinf(y) || error("invalid point warning pair")
        if isnan(y)
            unavailable += 1
        elseif y<=limit
            x<=limit ? (hits+=1) : (misses+=1)
        else
            x<=limit ? (false_alarms+=1) : (quiet+=1)
        end
    end
    n = hits+misses+false_alarms+quiet
    ratio(a,b) = b==0 ? missing : a/b
    detection = ratio(hits,hits+misses)
    false_alarm_ratio = ratio(false_alarms,hits+false_alarms)
    threat_score = ratio(hits,hits+misses+false_alarms)
    true_skill = detection-ratio(false_alarms,quiet+false_alarms)
    return (;n,unavailable,hits,misses,false_alarms,quiet,
            detection,false_alarm_ratio,threat_score,true_skill)
end

# Retaining all indicators x <= t puts the forecast in an interval.
# Project y onto its closure. At an open endpoint the infimum need
# not be attainable. Either way, a strictly worse bound proves that
# the reference cannot be matched while keeping those indicators.
function warning_projection(x,y,limits)
    lo = -Inf
    hi = Inf
    for t in limits
        if x<=t
            hi = min(hi,t)
        else
            lo = max(lo,t)
        end
    end
    return clamp(y,lo,hi)
end

function warning_bound(d,h,rows,limits,ref,best)
    projected = [warning_projection(d.point[h,i],d.y[h,i],limits) for i in rows]
    y = d.y[h,rows]
    bound = score_rmse(projected,y)
    # Check the separation on the exact inputs even when the two
    # displayed bounds round to the same number.
    if bound>=best || score_order(projected,ref,y,bound,best)>0
        return bound,score_squares(projected,y)>score_squares(ref,y)
    end
    return bound,false
end

function warning_limits(d,groups,leads,io)
    losses = blocked = storm_blocked = 0
    for name in sort!(collect(keys(groups)))
        startswith(name,"quarter") && continue
        for h in leads, cell in (:all,:start,:observed)
            rows = comparison_rows(d,groups[name],h,cell)
            isempty(rows) && continue
            (;best,ref,order) = outage_comparison(d,h,rows)
            order>0 || continue
            losses += 1
            lower,locked = warning_bound(d,h,rows,WARNING_LIMITS,ref,best)
            locked || continue
            blocked += 1
            storm,strict = warning_bound(d,h,rows,SF.STORM_LEVELS_NT,ref,best)
            storm_blocked += strict
            println(io,(;group=name,lead=h,cell,n=length(rows),best,
                        warning_bound=lower,storm_bound=storm,storm_blocked=strict))
        end
    end
    return (;losses,blocked,storm_blocked)
end

"Report threshold decisions on all outage starts and bounds for the original strict comparisons."
function outage_warnings(d;io=stdout)
    # This retains the original checks, including empty groups, coverage
    # and comparisons for subhourly issue times.
    original = outage_check(d;io,all_leads=true)
    println(io,"Point warnings by outage and lead. Lead zero pools all seven leads.")
    for kind in 0:length(LOSS_NAMES)
        rows = kind==0 ? findall(!iszero,d.kind) : findall(==(kind),d.kind)
        label = kind==0 ? "all outages" : LOSS_NAMES[kind]
        for lead in 0:7, limit in WARNING_LIMITS
            leads = lead==0 ? (1:7) : (lead:lead)
            counts = warning_counts(d,rows,leads,limit)
            println(io,(;outage=label,lead,limit,counts...))
        end
    end
    println(io,"Strict losses that require a change of warning class")
    groups = outage_groups(d)
    study = warning_limits(d,groups,LEADS,devnull)
    service = warning_limits(d,groups,1:7,io)
    service.losses==original.small_lost+original.large_lost ||
        error("warning report and strict outage losses disagree")
    println(io,(;study,service))
    return (;original,study,service,passed=original.passed)
end
