# Development ranking only. Keep the probability checks and service
# products independent of these retrospective operating points.
function priority_period(firstyear,lastyear,mode)
    allow_post2019() && error("onset priority requires a sealed assessment")
    2014 <= firstyear <= lastyear <= 2019 && mode in (:default,:recovery) ||
        error("use the 2014–2019 development period with default or recovery")
    require_assessment(24Dates.value(Date(lastyear+1)-Date(1995))-1)
end

function priority_scores(raw,level,ages,names,x,rows)
    n = length(rows)
    length(level)==length(ages)==size(raw,2)==n && size(raw,1) in (7,8) && size(raw,3)>=2 ||
        error("inconsistent onset priority arrays")
    cols = SF.onset_columns(names)
    score = copy(raw[:,:,1:2])
    for (i,r) in pairs(rows)
        weights = SF.onset_weights(level[i],view(x,:,r),cols,ages[i])
        for h in 1:7
            score[h,i,1],score[h,i,2] = SF.onset_pair(raw[h,i,1],raw[h,i,2],weights)
        end
    end
    # Row eight retains the original seven-hour probability in warning_checks.
    return score
end

function priority_positions(t,now,limit)
    index = Dict(k=>i for (i,k) in pairs(t))
    length(index)==length(t)==length(now) && issorted(t) || error("invalid priority hours")
    events = [k for (i,k) in pairs(t) if now[i]<=limit &&
              all(h -> haskey(index,k-h) && now[index[k-h]]>limit,1:12)]
    return [index[k-h] for k in events, h in 1:7]
end

# Count low-hour predictions, repetitions, false predictions and maximum
# warning time. Every qualifying onset stays in the denominator, with
# zero lead for a miss. Missing paired forecasts remain unavailable.
function priority_counts(flags,y,now,x,positions)
    hits = repeats = false_count = 0
    lead = zeros(Int,size(positions,1))
    for (j,h) in pairs(LEADS)
        selected = flags[j]
        for i in eachindex(selected)
            selected[i] || continue
            if y[h,i]<=x
                hits += 1
                repeats += now[i]<=x
            else
                false_count += 1
            end
        end
        for e in eachindex(lead)
            selected[positions[e,h]] && (lead[e]=h)
        end
    end
    return (;hits,repeats,false_count,lead_hours=sum(lead),missed=count(iszero,lead))
end

function priority_report(d,folder; io=stdout)
    priority_period(first(d.years),last(d.years),d.mode)
    held(d.s.spec) && error("onset priority requires a chronological split")
    calyear(last(d.s.spec["train"])+HORIZON)<2014 || error("expected training targets through 2013")
    c = controls(d,folder)
    raw = storm_odds(d)
    names,x = features(d.dir,"",d.s.n)
    rows = d.full
    rank = priority_scores(raw,d.level[rows],d.ages[rows],names,x,d.r[rows])
    y = d.y[:,rows]
    println(io,"Original probability comparison")
    warning_checks(io,d,c,raw)
    # Use the identical official evaluator for the paired experiment.
    report = IOBuffer()
    warning_checks(report,d,c,rank)
    println(io,"Experimental priorities. Matched cutoffs use evaluation outcomes and are benchmarks only.")
    for line in eachline(seekstart(report))
        println(io,"priority ",line)
    end
    for (l,limit) in pairs(THRESHOLDS[1:2])
        positions = priority_positions(c.t,c.now,limit)
        for form in (:eligible,:all), (k,control) in pairs(CONTROLS)
            free = isfinite.(c.now)
            form==:eligible && (free .&= c.now .> limit)
            paired(a,h) = paired_alerts(a[h,:,l],c.grid[:,k,h],y[h,:],free,limit)
            orig = [paired(raw,h) for h in LEADS]
            test = [paired(rank,h) for h in LEADS]
            matched = all(r->r.matched,orig) && all(r->r.matched,test)
            stats(flags) = priority_counts(flags,y,c.now,limit,positions)
            reference = stats([r.other for r in orig])
            original = stats([r.own for r in orig])
            priority = stats([r.own for r in test])
            deciding = form==:eligible && k in c.decide
            println(io,(;form,control,limit,deciding,events=size(positions,1),matched,reference,original,priority))
        end
    end
    return nothing
end
