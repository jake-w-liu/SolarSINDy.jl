const LEADS = (1,2,3,4,6,7)
const AGE_NAMES = ("field_age","plasma_age","index_age","dst_age")
const LOSS_NAMES = ("wind late","plasma lost","wind lost","minute index lost","hourly Dst late",
                    "Dst and index late","no storm index")

# The saved forecasts of a run with their targets, references and data ages.
# `:default` is the only mode. Commands and reports name it.
function replay(dir, firstyear, lastyear, view, mode=:default)
    view in (0,1) && mode===:default && 1995 <= firstyear <= lastyear <= 9998 || error("invalid assessment request")
    last = 24Dates.value(Date(lastyear+1)-Date(1995))-1
    require_assessment(last)
    verify_replay_files(dir)
    s = masks_for(dir)
    z = read_ranges(dir,s)
    pos = findall(j -> begin
        i = z["rows"][j]+1
        s.view[i]==view && s.years[i]>=firstyear && s.final[i]<=last
    end, eachindex(z["rows"]))
    isempty(pos) && error("no assessment rows")
    sort!(pos; by=j -> s.issue[z["rows"][j]+1])
    r = z["rows"][pos] .+ 1
    issue, kind = s.issue[r], s.kind[r]
    full = findall((kind .== 0) .& (issue .% 60 .== 0))
    allunique(issue[full]) || error("duplicate ordinary hour")
    # The table writer marks delayed pages as outages. Only ordinary
    # hours with a current receipt may update the controller at issue.
    arrived = s.arrived[r]
    all(i->arrived[i]==issue[i],full) || error("wrong receipt clock on an ordinary hour")
    names, x = features(dir,"",s.n)
    input(k) = Float64.(x[feature(names,k),r])
    level = Float64.(column(dir,"level.f32",Float32,s.n)[r])
    last_level = Float64.(column(dir,"persistence.f32",Float32,s.n)[r])
    refs = reshape(Float64.(matrix(dir,"references",28,s.n)[:,r]),7,4,:)
    equation = Float64.(matrix(dir,"base",8,s.n)[1:7,r])
    point = point_array(dir,s.n)[:,r]
    y = Float64.(matrix(table(),"targets",7,s.n)[:,r])
    q = permutedims(Float64.(z["q"][pos,:,:]),(3,2,1))
    all(t -> all(isfinite,t),(level,last_level,refs,equation,point,q)) &&
        !any(isinf,y) || error("missing forecast or reference, or infinite target")
    bins = map(input, AGE_NAMES)
    all(v -> all(x->isinteger(x) && 0<=x<=SF.AGE_LIMIT_BINS,v),bins) || error("invalid sensor age")
    ages = [ntuple(k->5Int(bins[k][i]),4) for i in eachindex(r)]
    driver, error_sd = input("driver_now"), input("level_error")
    speed, pressure = input("v_60b"), input("p_max180")
    # A missing index has no stated error. An infinite stated error would
    # otherwise expand the scored interval to both physical limits.
    optional(x) = isnan(x) || 0<=x<Inf
    all(optional,error_sd) || error("invalid starting standard error")
    all(v->0<=v<Inf,driver) || error("invalid current driver")
    all(optional,speed) && all(optional,pressure) || error("invalid speed or pressure")
    offsets = Dict(t=>i for (i,t) in pairs(z["replay_rows"]))
    ord = [offsets[r[j]-1] for j in full]
    nominal = permutedims(z["nominal_nt"][ord,:,:],(3,2,1))
    gap = permutedims(z["gap_nt"][ord,:])
    (; dir, s, r, issue, kind, view, arrived, level, last_level, refs, equation, point, y, q,
       full, ages, error_sd, driver, speed, pressure, nominal,
       gap, tail=Float64(z["tail"]), mode, years=firstyear:lastyear)
end

# Several runs, for example one for each test year, have tails of their own.
tail_of(d,i) = d.tail isa AbstractVector ? d.tail[i] : d.tail
replay_distribution(d,h,i) = SF.ErrorDistribution(ZSCORE,d.q[:,h,i],tail_of(d,i))

"""
    join_replays(parts; hourly=true)

Several replays of one view and period as one series in the order of time, for a
test in which every year has a model of its own. Their rows must not overlap.
The slow correction of the ranges then goes on from one run to the next, as it
does in the service when a new model is installed. `ids` tells the run of a row,
and `histories` holds what the runs need for the past errors of a reference.
"""
function join_replays(parts;hourly=true)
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
    return (;firstpart.dir,firstpart.view,firstpart.mode,firstpart.years,ids,histories,
             issue,r,kind,full,nominal,gap,tail,level=vals(:level),last_level=vals(:last_level),
             ages=vals(:ages),arrived=vals(:arrived),driver=vals(:driver),pressure=vals(:pressure),
             speed=vals(:speed),error_sd=vals(:error_sd),point=mat(:point),equation=mat(:equation),
             refs=cube(:refs),q=cube(:q),y=mat(:y))
end

function interval_replay(d,h;step=.01)
    n = length(d.full)
    lo, hi, width = zeros(n), zeros(n), zeros(n)
    next = 1
    state = 0.
    for (j,i) in pairs(d.full)
        while next < j
            prev = d.full[next]
            due = d.issue[prev]+(h-1)*60+(d.view==1 ? FINAL_AFTER_MIN : 60)
            due <= d.issue[i] || break
            target = d.y[h,prev]
            if isfinite(target) && feedback_available(d.issue[prev],h,d.view)
                missed = !(lo[next] <= target <= hi[next])
                state = clamp(state + step*(missed-.10),-.5,.9)
            end
            next += 1
        end
        width[j] = exp(state)
        # Match the service. Repair the nominal gaps first, then stretch
        # the repaired curve about its median with the live width.
        y = copy(@view d.nominal[:,h,j])
        for k in 2:7
            y[k] = max(y[k], y[k-1]+d.gap[h,j])
        end
        if width[j]!=1
            middle = y[4]
            y .= middle .+ width[j] .* (y .- middle)
        end
        sd = d.error_sd[i]
        extra = isnan(sd) ? 0. : max(sd^2-SF.LEVEL_ERROR_LEARNED_NT^2,0.)
        w = sqrt(1+extra*(2calibration_score(.95)/(y[6]-y[2]))^2)
        low,high = y[4]+w*(y[2]-y[4]),y[4]+w*(y[6]-y[4])
        lo[j],hi[j] = clamp(low,-2000.,100.),clamp(high,-2000.,100.)
        lo[j] <= hi[j] || error("invalid corrected interval")
    end
    return lo,hi,width
end

function groups_for!(groups, k, issue, arrived, ages, view, i)
    view in (0,1) && k in 0:7 && 0<=arrived<=issue && issue%5==arrived%5==0 ||
        error("invalid view, outage type or arrival")
    length(ages)==4 && all(t->0<=t<=5 * SF.AGE_LIMIT_BINS && t%5==0,ages) ||
        error("invalid outage sensor age")
    add(name) = push!(get!(Vector{Int},groups,name),i)
    f,p,ix,dst = ages
    if k == 0
        minute = issue%60
        minute == 0 && return
        quarter = minute <= 10 ? 1 : minute <= 25 ? 2 : minute <= 40 ? 3 : 4
        add("quarter $quarter")
        return
    end
    name = LOSS_NAMES[k]
    # The station estimate and the public Dst page have different clocks.
    # A current estimate is legitimate even when the page is hours late.
    delay = view==1 ? issue-arrived : 60fld(dst,60)
    if k == 5
        delay > 0 && delay%60==0 || error("expected an hourly Dst delay")
    elseif k in (1,2,6)
        age = k==1 ? f : k==2 ? p : min(ix,dst)
        0 < age <= (k==6 ? 1440 : 12000) || error("age outside the scored groups for $name")
    end
    add(name)
    function age_group(label,t,edges)
        0 < t <= last(edges) || error("age outside the scored groups for $label")
        top = first(v for v in edges if t <= v)
        add("$label through $top min")
    end
    if k in (1,2)
        age_group(name,k==1 ? f : p,(90,210,480,960,1800,12000))
    elseif k == 5
        add("$name $delay min")
    elseif k == 6
        label = min(f,p)>5 ? "all data silent" : "storm level silent"
        age_group(label,min(ix,dst),(60,180,360,720,1440))
    end
end

function outage_comparison(d,h,rows)
    y = d.y[h,rows]
    point = d.point[h,rows]
    ref = d.last_level[rows]
    best = score_rmse(ref,y)
    for k in 1:4
        candidate = d.refs[h,k,rows]
        value = score_rmse(candidate,y)
        if score_order(candidate,ref,y,value,best)<0
            ref,best = candidate,value
        end
    end
    model = score_rmse(point,y)
    order = score_order(point,ref,y,model,best)
    return (;model,best,ref,order)
end

function weekly_loss(d,h,rows)
    labels = (d.issue[rows] .÷ 60 .- 1) .÷ 168
    weeks = unique(labels)
    length(weeks)==1 && return :single
    for week in weeks
        r = rows[labels .!= week]
        outage_comparison(d,h,r).order<=0 && return :reverses
    end
    return :persists
end

function outage_groups(d)
    groups = Dict{String,Vector{Int}}()
    for i in eachindex(d.issue)
        groups_for!(groups,d.kind[i],d.issue[i],d.arrived[i],d.ages[i],d.view,i)
    end
    return groups
end

function comparison_rows(d, indices, h, cell)
    filter(indices) do i
        isfinite(d.y[h,i]) && (cell==:all || (cell==:start ? d.level[i]<=-50 : d.y[h,i]<=-100))
    end
end

# Ordinary rows and simulated interruptions can share a clock. Repeating
# one scenario at one clock would instead give that observation extra weight.
function check_outage_keys(issue,kind)
    issue isa AbstractVector && kind isa AbstractVector && axes(issue)==axes(kind) ||
        error("misaligned outage keys")
    seen = Set{Tuple{Int,Int}}()
    for i in eachindex(issue)
        t, k = issue[i], kind[i]
        t isa Integer && 60<=t<=typemax(Int) && t%5==0 ||
            error("expected aligned five-minute outage issues")
        k isa Integer && !(k isa Bool) && 0<=k<=length(LOSS_NAMES) ||
            error("invalid outage type")
        key = (Int(t),Int(k))
        key in seen && error("duplicate outage row at minute $t for type $k")
        push!(seen,key)
    end
    return nothing
end

# A simulated interruption changes the predictors. It cannot change the
# observations, including missing values, at the same issue in one view.
function check_outage_observations(issue,y)
    first = Dict{Int,Int}()
    for i in eachindex(issue)
        j = get!(first,issue[i],i)
        j==i && continue
        for h in axes(y,1)
            a,b = y[h,i],y[h,j]
            a==b || (isnan(a) && isnan(b)) ||
                error("inconsistent outage observations at minute $(issue[i]) for lead $h")
        end
    end
end

# Direct callers can retain a replay after assessment is put on hold.
# Inspect every issue. A fractional last lead can use the next clock hour.
require_outage_assessment(d) =
    require_assessment(maximum(last_target_hour,d.issue;init=-1))

# A cell with fewer cases than this cannot show which of five references is the
# best one. C2 uses the same number. All smaller cells of a lead are joined: each
# case that lies in one of them counts once, and the joined cases decide together.
const DECIDING_CASES = 50

"Score the six study leads by default, or every hourly service forecast with all_leads=true."
function outage_check(d; io=stdout, all_leads::Bool=false)
    # A late numerical failure invalidates the entire comparison.
    report = IOBuffer()
    summary = write_outage_groups(d,report,all_leads)
    write(io,take!(report))
    return summary
end

function write_outage_groups(d,io,all_leads)
    require_outage_assessment(d)
    leads = all_leads ? (1:SF.FORECAST_HOURS) : LEADS
    nrows = length(d.issue)
    check_outage_keys(d.issue,d.kind)
    d.view isa Integer && !(d.view isa Bool) && d.view in (0,1) || error("invalid outage view")
    all(x->x isa AbstractVector && axes(x)==axes(d.issue),(d.ages,d.arrived,d.level,d.last_level)) &&
        size(d.point)==(8,nrows) && size(d.y)==(7,nrows) && size(d.refs)==(7,4,nrows) &&
        size(d.q)==(7,8,nrows) || error("misaligned outage rows")
    all(x->all(isfinite,x),(d.level,d.last_level,d.refs,d.point,d.q)) &&
        !any(isinf,d.y) || error("invalid outage predictions, controls or targets")
    for j in 1:nrows, h in 1:8, k in 1:6
        d.q[k,h,j]<d.q[k+1,h,j] || error("unordered outage quantiles")
    end
    check_outage_observations(d.issue,d.y)
    groups = outage_groups(d)
    all_leads && println(io,"Outage checks for all ",SF.FORECAST_HOURS," service hours")
    stability = Dict(:single=>0,:reverses=>0,:persists=>0)
    small = large = small_lost = large_lost = joined_lost = coverage = missing = quarters = 0
    joined = Dict(h=>BitSet() for h in leads)
    allnames = union(keys(groups),LOSS_NAMES,["quarter $k" for k in 1:4])
    for name in sort!(collect(allnames))
        quarter = startswith(name,"quarter")
        indices = get(groups,name,Int[])
        for h in leads, cell in (quarter ? (:all,) : (:all,:start,:observed))
            rows = comparison_rows(d,indices,h,cell)
            n = length(rows)
            if n == 0
                if cell==:all && (quarter || name in LOSS_NAMES)
                    missing += 1
                    println(io,"missing comparison ",(name,h))
                end
                continue
            end
            (;model,best,order) = outage_comparison(d,h,rows)
            lost = quarter ? order>=0 : order>0
            hits = count(i -> clamp(d.q[2,h,i],-2000,100) <= d.y[h,i] <= clamp(d.q[6,h,i],-2000,100), rows)
            if quarter
                quarters += lost || !(85n<=100hits<=95n)
            else
                if n < DECIDING_CASES
                    small += 1
                    union!(joined[h],rows)
                    if lost
                        small_lost += 1
                        stability[weekly_loss(d,h,rows)] += 1
                    end
                else
                    large += 1
                    large_lost += lost
                end
                coverage += n>=200 && 100hits<85n
            end
            @printf(io,"%s %s %dh n=%d RMSE %.7f best %.7f hits=%d%s\n",name,cell,h,n,model,best,hits,
                    lost ? " LOSS" : "")
        end
    end
    for h in leads
        rows = collect(joined[h])
        isempty(rows) && continue
        (;model,best,order) = outage_comparison(d,h,rows)
        decides = length(rows) >= DECIDING_CASES
        lost = decides && order>0
        joined_lost += lost
        @printf(io,"smaller cells joined %dh n=%d RMSE %.7f best %.7f%s\n",h,length(rows),model,best,
                lost ? " LOSS" : decides ? "" : " too few to decide")
    end
    loss = findall(!iszero,d.kind)
    valid = filter(i->isfinite(d.y[7,i]),loss)
    score7 = isempty(valid) ? NaN : score_rmse(d.point[7,valid],d.y[7,valid])
    passed = iszero(large_lost+joined_lost+coverage+missing+quarters)
    summary = (; view=d.view,mode=d.mode,issues=length(loss),score7,small_lost,small,large_lost,large,joined_lost,coverage,missing,quarters,stability,passed)
    println(io,summary)
    return summary
end
