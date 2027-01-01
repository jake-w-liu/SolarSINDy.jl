# Each simulated outage is a separate issue. A watch concerns the
# minimum of the seven hours, regardless of the hour of the crossing.
function outage_watch_table(d, rows)
    n = length(rows)
    levels, thresholds = length(WARNING_LIMITS), length(WATCH_PROBS)
    chance = Matrix{Float64}(undef,n,levels)
    on = falses(n,levels,thresholds)
    issued = falses(n)
    complete = falses(n)
    hourly, lowest, observed = (Vector{Float64}(undef,n) for _ in 1:3)
    for (j,i) in pairs(rows)
        issued[j] = available_at_issue(d.ages[i],d.error_sd[i])
        hourly[j] = minimum(view(d.point,1:7,i))
        lowest[j] = min(hourly[j],d.point[8,i])
        y = view(d.y,:,i)
        complete[j] = all(isfinite,y)
        observed[j] = minimum(Iterators.filter(isfinite,y);init=Inf)
        dist = [replay_distribution(d,h,i) for h in 1:8]
        grid = SF.crossing_grid(dist)
        for (l,limit) in pairs(WARNING_LIMITS)
            p = SF.crossing_probability(dist,grid,limit)
            0<=p<=1 || error("invalid crossing probability")
            chance[j,l] = p
            for (k,threshold) in pairs(WATCH_PROBS)
                on[j,l,k] = watch_at(dist,p,limit,threshold)
            end
        end
    end
    return (;chance,on,issued,complete,hourly,lowest,observed,
            level=d.level[rows],kind=d.kind[rows])
end

function crossing_counts(on, observed, known)
    hits = count(on .& observed)
    misses = count(observed) - hits
    false_alarms = count(on .& known) - hits
    quiet = count(known) - hits - misses - false_alarms
    unknown_alerts = count(on) - hits - false_alarms
    return (;hits,misses,false_alarms,quiet,unknown_alerts)
end

function outage_crossings(table, rows, l)
    limit = WARNING_LIMITS[l]
    observed = table.observed[rows] .<= limit
    complete = table.complete[rows]
    # A crossing resolves the event even with missing observations.
    # Treating an incomplete negative as quiet would reward missed data.
    known = complete .| observed
    hourly = table.hourly[rows] .<= limit
    lowest = table.lowest[rows] .<= limit
    point = lowest .| (table.level[rows] .<= limit)
    probabilities = table.chance[rows,l]
    n = length(rows)
    resolved = count(known)
    withheld = n - count(table.issued[rows])
    events = count(observed)
    # Compare probability forecasts on complete windows only. Including
    # incomplete windows only when positive would bias this score.
    m = count(complete)
    expected = sum(probabilities[complete])
    brier = iszero(m) ? missing : mean(abs2,probabilities[complete] .- observed[complete])
    summary = (;n,withheld,resolved,unknown=n-resolved,events,complete=m,
               complete_events=count(complete .& observed),expected,brier)
    counts(x) = crossing_counts(x,observed,known)
    fixed = (;hourly=counts(hourly),lowest=counts(lowest),point=counts(point))
    by_probability = map(eachindex(WATCH_PROBS)) do k
        watch = table.on[rows,l,k]
        (;threshold=WATCH_PROBS[k],watch=counts(watch),combined=counts(point .| watch))
    end
    return (;summary,fixed,by_probability)
end

"Compare seven-hour point alerts and probability watches on simulated outages."
function outage_watches(d; io=stdout)
    require_outage_assessment(d)
    d.mode in (:default,:recovery) || error("outage watches require default or recovery mode")
    d.error_sd isa AbstractVector && axes(d.error_sd)==axes(d.issue) ||
        error("misaligned outage uncertainties")
    # A late failure while reconstructing a distribution or determining
    # availability must not leave an apparently complete strict score.
    scores = IOBuffer()
    original = outage_check(d;io=scores,all_leads=true)
    table = outage_watch_table(d,findall(!iszero,d.kind))
    write(io,take!(scores))
    println(io,"Crossings in any of the seven hours after issue")
    for kind in 0:length(LOSS_NAMES)
        label = kind==0 ? "all outages" : LOSS_NAMES[kind]
        group = kind==0 ? collect(eachindex(table.kind)) : findall(==(kind),table.kind)
        for (l,limit) in pairs(WARNING_LIMITS), population in (:all,:issued), start in (:any,:above)
            rows = filter(group) do i
                (population===:all || table.issued[i]) && (start===:any || table.level[i]>limit)
            end
            report = outage_crossings(table,rows,l)
            println(io,(;outage=label,limit,population,start,report.summary...))
            for (rule,counts) in pairs(report.fixed)
                println(io,(;rule,counts...))
            end
            for r in report.by_probability
                println(io,(;rule=:watch,r.threshold,r.watch...))
                println(io,(;rule=:combined,r.threshold,r.combined...))
            end
        end
    end
    return (;original,passed=original.passed)
end
