# Annual checks from the refit protocol. Evaluate missingness before filtering.
function field_direction(m,stop)
    first = stop-YEAR
    turn = fill(NaN,365)
    agreement = similar(turn)
    by,bz = (between(s,first,stop) for s in (m.ace.by,m.ace.bz))
    real = complex.(bz,by)
    function hourly(series)
        slice = between(series,first+.75,stop+.75)
        [validmean(@view(slice[12i+1:min(length(slice),12i+12)])) for i in 0:YEAR-1]
    end
    omni = complex.(hourly(m.five.bz),hourly(m.five.by))
    for i in 1:365
        cross,aa,bb,count = 0im,0.,0.,0
        for j in 24max(i-2,0)+1:24min(i+1,365)
            a,b = real[j],omni[j]
            isfinite(a) && isfinite(b) || continue
            cross += a*conj(b)
            aa += abs2(a)
            bb += abs2(b)
            count += 1
        end
        agreement[i] = NaN
        count>=18 && aa*bb>0 || continue
        turn[i] = rad2deg(angle(cross))
        agreement[i] = abs(cross)/max(sqrt(aa*bb),1e-9)
    end
    days = first:24:stop-24
    listed(t) = any(a-24<=t<=b for (a,b) in MASKED)
    wrong = Int[]
    for i in eachindex(turn)
        listed(days[i]) && continue
        nearby = [turn[j] for j in max(i-13,1):min(i+13,365) if !listed(days[j]) && isfinite(turn[j])]
        if abs(turn[i])>40 || (length(nearby)>=9 && abs(median(nearby))>20) || agreement[i]<.5
            push!(wrong,i)
        end
    end
    good = filter(isfinite,agreement)
    return (isempty(good) ? NaN : median(good)), Date.(C.datetime.(days[wrong]))
end

function check_data!(issues,prepared,date)
    (;m,cat,data) = prepared
    stop = hours(date)
    check(ok,msg) = ok || push!(issues,msg)
    for y in 2010:year(date-Day(1))
        a,b = hours(Date(y)),min(hours(Date(y+1)),stop)
        sym = between(m.symh,a,b)
        hourly = validmean.(eachcol(reshape(sym,60,:)))
        dst = between(m.hourly.dst,a,b)
        keep = isfinite.(hourly) .& isfinite.(dst)
        x,r = dst[keep],hourly[keep]
        check(length(x)>2 && cor(x,r)>=.8 && .7<=cov(x,r)/var(x)<=1.15 && abs(mean(r.-x))<=10,
              "SYM-H and Dst fail the annual comparison in $y")
    end
    check(all(isfinite(w.depth) for rows in data for w in rows),"one or more outcomes missing")
    start = unique(c.start for w in data.daily for c in w.clouds)
    now = count(t->stop-YEAR<=t<stop,start)
    before = count(t->stop-2YEAR<=t<stop-YEAR,start)
    check(before>0 && now>=.15before,"too few daily CMEs")
    for d in months(Date(2010,6),date)
        events = @view cat.order[searchsortedfirst(cat.times,hours(d)):searchsortedfirst(cat.times,hours(d+Month(1)))-1]
        check(!isempty(events), "no CME with an analysis in $d")
        check(length(events)<=10 || any(e->!isempty(e.runs),events),"missing simulations in $d")
    end
    checked = 0
    for last in stop:-YEAR:hours("2010-12-01")+YEAR-120
        a = last-YEAR
        label = Date(C.datetime(a))
        rows = filter(w->a<=w.opens<last,data.random)
        if isempty(rows)
            push!(issues,"empty year from $label")
            continue
        end
        for (k,lo,hi) in ((:field,2.5,9.),(:speed,320.,560.),(:ions,-1.3,1.5))
            v = [w.state[k] for w in rows if isfinite(w.state[k])]
            check(!isempty(v) && lo<=median(v)<=hi,"$k annual median outside range from $label")
        end
        for k in (:t,:opens,:closes,:season,:recurrence,:in_progress,keys(rows[1].state)...)
            k==:storm_share && continue
            n = count(w->!isfinite(haskey(w.state,k) ? w.state[k] : getfield(w,k)),rows)
            check(n<=.1length(rows),"$k missing too often from $label")
        end
        events = @view cat.order[searchsortedfirst(cat.times,a):searchsortedfirst(cat.times,last)-1]
        travel = [e.cones[end].speed*(simulated(e.runs[end])-C.hours(e.start))*3600/AU for e in events if
                  !isempty(e.runs) && isfinite(simulated(e.runs[end]))]
        if length(travel)>=30
            checked += 1
            check(.75<=median(travel)<=1.35 && 12<=median([e.cones[end].half_angle for e in events])<=38,
                  "implausible travel or widths from $label")
        end
    end
    check(checked>0,"insufficient simulated arrivals")
    usual,bad = field_direction(m,stop)
    check(usual>=.85 && isempty(bad),"field direction disagreement, median $usual, dates $bad")
end

strong(t) = Cloud(t+6,t+6,1500.,30.,0.,60.,true,true,false,t-40,40.,false)
function check_physics!(issues,p,rows)
    longer,extra = Inf,Inf
    isempty(rows) && error("no recent random windows")
    for w in rows
        a = odds(p,design(w))
        all(x->0<=x<=1,a) && issorted(a;rev=true) || error("invalid odds in recent windows")
        change(b,c) = minimum(odds(p,design(Window(w.t,w.opens,b,w.depth,w.season,w.recurrence,w.in_progress,
                                                   w.state,c,w.issue,w.id,w.start))).-a)
        longer = min(longer,change(w.closes+6,w.clouds))
        extra = min(extra,change(w.closes,[w.clouds;strong(w.opens)]))
    end
    longer > -1e-4 || push!(issues,"odds fell when extending a window by six hours")
    extra >= -1e-12 || push!(issues,"odds fell when adding a strong CME")
    base = ((3.,10.,20.,40.),(300.,450.,700.),(0.,2.,10.),(0.,50.,150.))
    steps = (1.:60.,250.:25.:1200.,0.:40.,-20.:10.:400.)
    for i in 1:4
        worst = 0.
        controls = Base.setindex(base,(0.,),i)
        for x in Iterators.product(controls...),c in (Cloud[],[strong(0.)])
            peak = ntuple(_->0.,7)
            for value in steps[i]
                field,speed,south,dst = Base.setindex(x,value,i)
                state = WindState((dst,.03,6.,field,speed,south*speed/1000,-.6))
                d = C.decaying_storm(dst,state.electric,0.,24.)
                w = Window(0.,0.,24.,NaN,0.,10.,d,state,c,"","",NaN)
                a = odds(p,design(w))
                peak = max.(peak,a)
                worst = max(worst,maximum(peak.-a))
            end
        end
        worst<=.03 || push!(issues,"probabilities fell by $worst on input $i")
    end
end

function last_year(data,stop,used,blind)
    times,own,other,ref = (Float64[] for _ in 1:4)
    for k in (:realtime,:daily),issue in ISSUES[k]
        rows = filter(w->w.opens>=stop-YEAR && w.issue==issue && isfinite(w.depth),data[k])
        !isempty(rows) || error("missing $k $issue windows in last year")
        base = shares(data[k],issue,stop-YEAR)
        losses = zeros(3,length(rows))
        for (i,w) in pairs(rows)
            d = design(w)
            truth = w.depth .> DEPTHS
            for (j,s) in pairs((odds(blind,d),odds(used,d),base))
                losses[j,i] = sum(abs2,s.-truth)
            end
            push!(times,w.opens)
        end
        denom = sum(losses[3,:])
        denom>0 || error("last-year reference error is zero")
        for (a,v) in zip((own,other,ref),eachrow(losses))
            append!(a,v./denom)
        end
        @printf("%s %s, %d windows, ranked skill %.3f%%\n",String(k),issue,length(rows),100(1-sum(losses[1,:])/denom))
    end
    block_score(times,own,other,ref)
end
function seen_until(path)
    text = TOML.parsefile(path)["note"]
    found = match(r"windows of \S+ to (\d{4}-\d\d)",text)
    isnothing(found) && error("unknown training cutoff of model in use")
    Date(found[1]*"-01")+Month(1)
end
function refit(prepared,date,served)
    stop = hours(date)
    stop>=CHOICES+YEAR || error("annual check needs a full year after 2022")
    used = parameters(served)
    seen = hours(seen_until(served))
    seen<=stop || error("served model already includes later windows")
    model_fallback(prepared.m,stop)
    issues = String[]
    check_data!(issues,prepared,date)
    for problem in issues
        println("FAILED ",problem)
    end
    isempty(issues) || error("annual data checks failed")
    data = prepared.data
    first = fit(training(data,CHOICES))
    info = fit(training(data,stop);start=first.p)
    free = active("2.1")
    step = maximum(abs.((info.p-used)[free]./info.se[free]))
    println("distance to minimum ",info.distance,", largest parameter change ",step," standard errors")
    step<=4 || push!(issues,"parameter change above four standard errors")
    check_physics!(issues,info.p,filter(w->w.opens>=stop-YEAR,data.random))
    blind = fit(training(data,stop-YEAR);start=first.p)
    score = last_year(data,stop,used,blind.p)
    println("last year ",score)
    score.skill>0 || push!(issues,"ranked skill failed against past average")
    if seen<=stop-YEAR+24
        score.gain > -.5 || score.gain_interval[2]>=0 || push!(issues,"decline against the served model")
    else
        println("The served fit saw this year. Its comparison is descriptive only.")
    end
    isempty(issues) || error(join(issues,", "))
    info
end
