# Selection diagnostics for the sealed development trial. The decision still
# comes from full_check and outage_check, including all overlapping groups.
function paired_errors(d, original, h, rows)
    e = vcat(original[h,rows]', d.point[h,rows]', d.last_level[rows]', d.refs[h,:,rows])
    e .-= d.y[h,rows]'
    all(isfinite,e) && !isempty(rows) || error("missing paired errors at lead $h")
    return e
end

function error_summary(e)
    rms = sqrt.(vec(mean(abs2,e;dims=2)))
    return (; original=rms[1], trial=rms[2], best=minimum(@view rms[3:end]))
end

"Resample whole groups, counting every row and reselecting the best reference each time."
function group_sensitivity(e, labels; samples=10000)
    ndims(e)==2 && size(e,1)>=3 && size(e,2)==length(labels) && all(isfinite,e) ||
        error("expected paired finite errors and one group per column")
    ids = sort!(unique(labels))
    n = length(ids)
    n>=2 || error("at least two groups are needed")
    sums, sizes = zeros(size(e,1),n), zeros(Int,n)
    for i in eachindex(labels)
        k = searchsortedfirst(ids,labels[i])
        sizes[k] += 1
        sums[:,k] .+= abs2.(@view e[:,i])
    end
    all(isfinite,sums) || error("nonfinite squared errors")
    function difference!(total, groups)
        fill!(total,0.)
        count = 0
        for g in groups
            count += sizes[g]
            total .+= @view sums[:,g]
        end
        sqrt(total[2]/count) - sqrt(minimum(@view total[3:end])/count)
    end
    work = zeros(size(sums,1))
    omit = [difference!(work,(j for j in 1:n if j!=i)) for i in 1:n]
    take = draws(n,samples,3)
    reps = [difference!(work,indices) for indices in eachcol(take)]
    return (; omit, interval=quantile!(reps,[.025,.975]))
end

function describe_group(io, d, original, name, h, indices; storms=false)
    rows = comparison_rows(d,indices,h,:all)
    e = paired_errors(d,original,h,rows)
    t = d.issue[rows] .÷ 60 .- 1
    issorted(t) || error("issues must be in time order")
    labels = storms ? cumsum(vcat(false,diff(t) .> 24)) : t .÷ 168
    r = group_sensitivity(e,labels)
    println(io,(; name,h,n=length(rows),error_summary(e)...,groups=length(r.omit),
                 losses=count(>(0),r.omit),interval=r.interval))
end

function sparse_groups(io,d,original,groups)
    require_outage_assessment(d)
    bins = (1:1,2:5,6:10,11:29)
    counts = zeros(Int,3,length(bins))
    unique_pairs = [Set{Tuple{Int,Int}}() for _ in bins]
    stability = zeros(Int,3,3)
    for (name,indices) in groups
        startswith(name,"quarter") && continue
        for h in LEADS, (j,cell) in pairs((:all,:start,:observed))
            rows = comparison_rows(d,indices,h,cell)
            1<=length(rows)<30 || continue
            k = only(i for i in eachindex(bins) if length(rows) in bins[i])
            scores = error_summary(paired_errors(d,original,h,rows))
            counts[:,k] .+= (1,scores.original>scores.best,scores.trial>scores.best)
            union!(unique_pairs[k], ((i,h) for i in rows))
            if scores.trial>scores.best
                outcome = weekly_loss(d,h,rows)
                stability[findfirst(==(outcome),(:single,:reverses,:persists)),j] += 1
            end
        end
    end
    for (k,bin) in pairs(bins)
        println(io,(;bin,groups=counts[1,k],original_losses=counts[2,k],
                    trial_losses=counts[3,k],unique_pairs=length(unique_pairs[k])))
    end
    for (i,outcome) in pairs((:single,:reverses,:persists))
        println(io,(;outcome,all=stability[i,1],start=stability[i,2],observed=stability[i,3]))
    end
    return (;counts,stability)
end

function aligned_points(d, other)
    d.r==other.r && d.issue==other.issue && d.view==other.view || error("unpaired forecasts")
    return other.point
end

function recovery_counts(io,d,adaptive)
    for outage in (false,true)
        rows = [i for i in eachindex(d.issue) if (d.kind[i]!=0)==outage &&
                view(adaptive,1:7,i)!=view(d.point,1:7,i)]
        times = sort!(unique(d.issue[rows]))
        blocks = isempty(times) ? 0 : 1+count(>(24*60),diff(times))
        a = abs.(adaptive[1:7,rows] .- d.y[:,rows])
        b = abs.(d.point[1:7,rows] .- d.y[:,rows])
        println(io,(;outage,changed=length(rows),issues=length(times),blocks,
                    improved=vec(sum(b.<a;dims=2)),worse=vec(sum(b.>a;dims=2)),
                    missing=vec(sum(isnan.(a);dims=2))))
    end
end

function driving_check(io,d,original,label,h,indices)
    for limit in (-100,-150)
        rows = [i for i in indices if d.y[h,i]<=limit]
        isempty(rows) && continue
        e = paired_errors(d,original,h,rows)
        alt = copy(e[2,:])
        for (j,i) in pairs(rows)
            if d.error_sd[i]>0 && d.driver[i]>=2 && d.level[i]>-100 && max(d.ages[i][1:2]...)<=10
                alt[j] += ((h-1)/24)*(d.refs[h,4,i]-d.refs[h,2,i])
            end
        end
        println(io,(;label,h,limit,n=length(rows),error_summary(e)...,alternative=sqrt(mean(abs2,alt))))
    end
end

function pressure_check(io,d,previous,indices)
    y = @view d.y[7,:]
    t = d.issue .÷ 60 .- 1
    for (label,select) in (("2014-16",i->calyear(t[i])<2017),("2017-19",i->calyear(t[i])>=2017),
                           ("recovery",i->d.level[i]<=-50 && y[i]>d.level[i]+5),
                           ("severe",i->y[i]<=-100),("intense",i->y[i]<=-150))
        rows = [i for i in indices if isfinite(y[i]) && select(i)]
        for changed in (false,true)
            use = changed ? filter(i->previous[7,i]!=d.point[7,i],rows) : rows
            isempty(use) && continue
            s = error_summary(paired_errors(d,previous,7,use))
            println(io,(;label,changed,n=length(use),previous=s.original,trial=s.trial))
        end
    end
    describe_group(io,d,previous,"previous vs trial below -150",7,
                   filter(i->y[i]<=-150,indices);storms=true)
end

function delay_check(io,d,previous)
    aligned_points(d,previous)
    for (name,indices) in sort!(collect(outage_groups(d));by=first)
        startswith(name,"hourly Dst late") || continue
        rows = comparison_rows(d,indices,1,:all)
        isempty(rows) && error("no finite targets for $name")
        y = d.y[1,rows]
        for result in (previous,d)
            lo,hi = (clamp.(result.q[k,1,rows],-2000.,100.) for k in (2,6))
            score = hi-lo+20 .* (max.(lo-y,0.)+max.(y-hi,0.))
            println(io,(;name,mode=result.mode,n=length(y),hits=count(lo .<= y .<= hi),
                        rmse=sqrt(mean(abs2,result.point[1,rows]-y)),width=mean(hi-lo),score=mean(score)))
        end
    end
end

function warning_weights(io,d,now)
    t = d.issue[d.full] .÷ 60 .- 1
    history = Dict(zip(t,now))
    limit = -100.
    events = [h for h in t if history[h]<=limit && all(k->get(history,h-k,-Inf)>limit,1:12)]
    isempty(events) && error("no qualifying onsets")
    function advance(mask)
        active = Set(t[mask])
        map(events) do h
            n = 0
            while n<7 && h-n-1 in active
                n += 1
            end
            n
        end
    end
    other = vec(minimum(d.refs[collect(LEADS),4,d.full];dims=1))
    y = vec(minimum(d.y[:,d.full];dims=1))
    eligible = (now.>limit) .& isfinite.(now)
    weights = (0.,.25,.5,2/3,.75,1.)
    p = zeros(length(t),length(weights))
    for (j,i) in pairs(d.full)
        dist = [replay_distribution(d,k,i) for k in 1:8]
        for (k,weight) in pairs(weights)
            p[j,k] = StormTrial.chance(dist,d.refs[:,4,i],limit;weight)
        end
    end
    for (k,weight) in pairs(weights)
        a = paired_alerts(p[:,k],other,y,eligible,limit)
        a.matched || error("cannot match false alarm counts at weight $weight")
        us,them = advance(a.own),advance(a.other)
        change = us-them
        println(io,(;weight,alarms=count(a.own .& (y.>limit)),hits=count(a.own .& (y.<=limit)),
                    other_hits=count(a.other .& (y.<=limit)),hours=sum(us),other_hours=sum(them),
                    shorter=count(<(0),sum(change).-change),onsets=length(events)))
    end
end

function check_diagnostic(dir,mode,holdout)
    allow_post2019() && error("development diagnostics require a sealed assessment")
    require_assessment(FIRST_TEST_HOUR-1)
    mode in (:clock,:adaptive,:trial) || error("use clock, adaptive or trial")
    held(specification(dir)) == holdout || error("wrong split for this diagnostic")
end

"Repeat the development checks with received inputs and the original decision rules."
function sensitivity(dir,mode,folder; io=stdout)
    check_diagnostic(dir,mode,false)
    study(view,choice;use_clock=true) = replay(dir,2014,2019,view,choice;use_clock)
    d = study(1,mode)
    original = point_array(dir,d.s.n)[:,d.r]
    mode==:trial && recovery_counts(io,d,aligned_points(d,study(1,:adaptive)))
    ordinary = controls(d,folder)
    for h in (6,7)
        rows = [i for (j,i) in pairs(d.full) if all(isfinite,@view ordinary.grid[j,:,h])]
        if mode!=:clock && h==7
            pressure_check(io,d,aligned_points(d,study(1,:clock)),rows)
        end
        describe_group(io,d,original,"severe on the hour",h,
                       filter(i->d.y[h,i]<=-100,rows);storms=true)
        driving_check(io,d,original,"hourly",h,rows)
    end
    between = findall(i->d.kind[i]==0 && d.issue[i]%60!=0,eachindex(d.issue))
    severe = filter(i->d.y[7,i]<=-100,between)
    describe_group(io,d,original,"severe between hours",7,severe;storms=true)
    driving_check(io,d,original,"between",7,between)
    clean = study(1,mode;use_clock=false)
    aligned_points(d,clean)
    describe_group(io,clean,original,"severe between hours without clock",7,severe;storms=true)
    groups = outage_groups(d)
    describe_group(io,d,original,"late wind",1,groups["wind late through 1800 min"])
    for (name,h) in (("wind lost",1),("minute index lost",6))
        describe_group(io,d,original,name,h,filter(i->d.level[i]<=-50,groups[name]))
    end
    sparse_groups(io,d,original,groups)
    archive = study(0,:default)
    if mode!=:clock
        delay_check(io,study(0,:adaptive),study(0,:clock))
    end
    t = archive.issue[archive.full] .÷ 60 .- 1
    first = number(STORE,"history.bin")
    now = column(STORE,"10.f64",Float64)[t .- first .+ 1]
    warning_weights(io,archive,now)
    return nothing
end

"Test one excluded-storm fit. Keep both input histories and all seven leads."
function exclusion_errors(dir,mode; io=stdout)
    check_diagnostic(dir,mode,true)
    for view in (0,1)
        d = replay(dir,1995,2019,view,mode)
        original = point_array(dir,d.s.n)[:,d.r]
        for h in 1:7
            rows = comparison_rows(d,d.full,h,:all)
            e = paired_errors(d,original,h,rows)
            println(io,(;fit=basename(dir),view,h,n=length(rows),error_summary(e)...))
        end
    end
    return nothing
end
