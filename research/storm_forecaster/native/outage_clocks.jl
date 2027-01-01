# The historical grouping uses the ages of the latest good measurements.
# Those ages cannot identify which feeds were deliberately withheld.
# Recover the assigned clocks from the original row generator instead.
function interruption(row,issue,arrival,ages,view)
    row.issue==issue && row.view==view && row.kind==TableRows.dst_and_index_late &&
        row.moment==arrival || error("interruption row does not match its issue and receipt")
    delta = issue-arrival
    5<=delta<=1380 && delta%5==0 || error("invalid interruption duration")
    old = SF.known_at(arrival)
    current = SF.known_at(issue)
    wind(k) = (k.field,k.plasma)
    joint = wind(row.known)==wind(old)
    joint || wind(row.known)==wind(current) || error("inconsistent simulated wind cutoff")
    !joint || delta<=360 || error("all-feed cutoff exceeds six hours")
    row.known.index==old.index && row.known.hour==old.hour || error("inconsistent simulated ground cutoff")
    f,p,i,d = ages
    # A Dst label denotes the start of an hour. Its age runs from
    # the end of that hour. No hour can end after the last receipt.
    newest = 60 * fld(arrival,60)
    min(f,p) >= (joint ? delta+5 : 5) && i >= delta+5 && d>=issue-newest ||
        error("replay includes data newer than the assigned cutoff")
    d==5 * SF.AGE_LIMIT_BINS || (issue-d)%60==0 ||
        error("Dst age does not identify an hourly observation")
    return (;joint,delta,age=min(i,d),wind_gap=min(f,p)>5)
end

function interruption_groups(d,rows)
    n = length(d.issue)
    length(d.r)==length(d.kind)==length(d.arrived)==length(d.ages)==n ||
        error("incomplete interruption metadata")
    allunique(d.r) || error("duplicate interruption row")
    original = Dict{String,Vector{Int}}()
    byage = Dict{String,Vector{Int}}()
    bydelay = Dict{String,Vector{Int}}()
    comparison = zeros(Int,2,2)
    for j in eachindex(d.r)
        i = d.r[j]
        1<=i<=length(rows) || error("interruption row outside schedule")
        row = rows[i]
        row.issue==d.issue[j] && Int(row.kind)==d.kind[j] && row.view==d.view ||
            error("replay rows differ from the outage schedule")
        gap = row.kind==TableRows.dst_and_index_late
        if gap
            a = interruption(row,d.issue[j],d.arrived[j],d.ages[j],d.view)
        end
        groups_for!(original,d.kind[j],d.issue[j],d.arrived[j],d.ages[j],d.view,j)
        gap || continue
        comparison[1+a.joint,1+a.wind_gap] += 1
        label = a.joint ? "wind and ground withheld" : "only ground withheld"
        for (groups,clock,t) in ((byage,"ground age",a.age),(bydelay,"delay",a.delta))
            top = first(m for m in (60,180,360,720,1440) if t<=m)
            push!(get!(Vector{Int},groups,"$label, $clock through $top min"),j)
        end
    end
    # Keep every other group and the parent group for these rows.
    for (label,indices) in original
        (startswith(label,"storm level silent through ") ||
         startswith(label,"all data silent through ")) && continue
        byage[label] = bydelay[label] = indices
    end
    return (;comparison,byage,bydelay)
end

# Recover the service's issue decision from saved five-minute ages.
# level_error is recorded only when the minute index is on the Dst
# scale. A plasma reading by itself does not make an issue current.
function available_at_issue(ages, level_error)
    length(ages)==4 && all(t -> 0 <= t <= 5 * SF.AGE_LIMIT_BINS && t%5==0,ages) ||
        error("invalid saved sensor ages")
    isnan(level_error) || 0 <= level_error < Inf || error("invalid saved index uncertainty")
    field, _, index, dst = ages
    limit = SF.CURRENT_LIMIT_MINUTES
    return min(field,dst)<=limit || (index<=limit && isfinite(level_error))
end

function service_counts(d;io=stdout)
    n = length(d.issue)
    n == length(d.ages) == length(d.kind) == length(d.error_sd) &&
        all(t->t isa Integer && t>=0 && t%5==0,d.issue) ||
        error("expected aligned five-minute replay rows")
    total = zeros(Int,length(LOSS_NAMES)+1)
    withheld = zero(total)
    for i in eachindex(d.issue)
        k = d.kind[i]
        k isa Integer && 0 <= k <= length(LOSS_NAMES) || error("invalid outage type")
        group = Int(k)+1
        total[group] += 1
        withheld[group] += !available_at_issue(d.ages[i],d.error_sd[i])
    end
    println(io,"Service availability by issue, including withheld cases in all scores")
    for (j,label) in enumerate(("ordinary",LOSS_NAMES...))
        println(io,label," ",(;issued=total[j]-withheld[j],withheld=withheld[j],total=total[j]))
    end
    return (;total,withheld)
end

function outage_clocks(d;io=stdout,all_leads=false)
    require_outage_assessment(d)
    summary = interruption_groups(d,table_rows())
    a = summary.comparison
    println(io,"Ground cutoff only, wind current or delayed ",(a[1,1],a[1,2]))
    println(io,"All feeds cut off, wind current or delayed ",(a[2,1],a[2,2]))
    println(io,"Original groups by ground age and gaps in measured wind")
    original = outage_check(d;io,all_leads)
    println(io,"Supplementary groups by assigned cutoff and ground age")
    byage = score_outage_groups(d,summary.byage;io,all_leads)
    println(io,"Supplementary groups by assigned cutoff and imposed delay")
    bydelay = score_outage_groups(d,summary.bydelay;io,all_leads)
    availability = service_counts(d;io)
    return (;original,byage,bydelay,summary.comparison,availability,
             passed=original.passed && byage.passed && bydelay.passed)
end
