# Read the two earlier operational forecasts directly from their annual CSVs.
# The historical baselines have their own zero level. Apply the same shift
# to every method in one run, and require all years before scoring.
const OLD_COLUMNS = (:superlearner_e,:superlearner_e_lo_nt,:superlearner_e_hi_nt,
                     :static_stack,:direct_gbm,:t1r_analog,:persistence,:climatology,:burton,:obrien)
const CONTROLS = ("last","OBrien","OBrien predicted","Burton","Burton predicted",
                  "mixture A","mixture C","stack","trees A","trees C","analog","persistence",
                  "climatology","Burton hourly","OBrien hourly")

function utc_hour(x)
    # DateTime fills absent fields with January, day one and midnight.
    # An incomplete annual label must not acquire a different issue hour.
    stamp = chopsuffix(String(x),"Z")
    occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}(?::[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?)?\z",stamp) ||
        error("expected a complete UTC date and hour")
    t = DateTime(stamp)
    h,rem = divrem(Dates.value(t-EPOCH),3600000)
    iszero(rem) || error("expected whole UTC hours")
    h
end

# The archive script writes checksums from each run's operational directory.
# An older CSV-only export has no such file. Never open a path from the list.
function annual_checksums(run)
    path = joinpath(run,"SHA256SUMS")
    ispath(path) || islink(path) || return nothing
    isfile(path) || error("invalid annual checksum file $path")
    hashes = Dict{String,String}()
    open(path) do io
        for line in eachline(io)
            isempty(line) && continue
            record = match(r"^([0-9a-fA-F]{64}) [ *](.+)$",line)
            isnothing(record) && error("invalid annual checksum record in $path")
            key = chopprefix(replace(record[2],'\\'=>'/'),"./")
            haskey(hashes,key) && error("duplicate annual checksum for $key in $path")
            hashes[key] = lowercase(record[1])
        end
    end
    return hashes
end

function annual_source(file,hashes)
    bytes = read(file)
    if !isnothing(hashes)
        key = "superlearner_rolling/"*basename(file)
        haskey(hashes,key) || error("missing annual checksum for $file")
        bytes2hex(sha256(bytes))==hashes[key] || error("changed annual baseline $file")
    end
    # CSV assigns suffixes to duplicate column names. Read the original
    # header as a record before selecting any forecast by name.
    header = CSV.File(bytes;header=false,limit=1,types=String,strict=true,ntasks=1)
    length(header)==1 || error("missing annual header in $file")
    row = first(header)
    allunique(skipmissing([row[k] for k in propertynames(header)])) ||
        error("duplicate annual column name in $file")
    return bytes  # Parse the same bytes checked above.
end

function older_forecasts(folder,years,t)
    old = fill(NaN,10,2,7,length(t))
    done = falses(2,7,length(t))
    index = Dict(hour=>i for (i,hour) in pairs(t))
    names = ("A","C")
    checksums = map(name->annual_checksums(joinpath(folder,name)),names)
    for (b,name) in pairs(names), y in years
        file = joinpath(folder,name,"operational","superlearner_rolling","learn_year_$y.csv")
        isfile(file) || error("missing full-hour baseline $file")
        fields = [:issue_time_utc,:model_step_hours,OLD_COLUMNS...]
        types = Dict{Symbol,Type}(k=>Float64 for k in OLD_COLUMNS)
        types[:issue_time_utc] = String
        types[:model_step_hours] = Int
        source = annual_source(file,checksums[b])
        rows = CSV.File(source; select=fields, types, ntasks=1, strict=true)
        present = Set{Int}()
        for row in rows
            h = row.model_step_hours
            h in LEADS || continue
            hour = utc_hour(row.issue_time_utc)
            calyear(hour)==y || error("issue $(row.issue_time_utc) outside year $y in $file")
            j = get(index,hour,0)
            j == 0 && continue
            push!(present,h)
            # A repeated export may contain the same row twice. Its order
            # must never decide the control or which forecast pairs survive.
            for (k,column) in pairs(OLD_COLUMNS)
                value = coalesce(row[column],NaN)
                isinf(value) && error("infinite $column at $(row.issue_time_utc), lead $h in $file")
                if done[b,h,j]
                    prior = old[k,b,h,j]
                    prior==value || (isnan(prior) && isnan(value)) ||
                        error("conflicting $column at $(row.issue_time_utc), lead $h in $file")
                else
                    old[k,b,h,j] = value
                end
            end
            done[b,h,j] = true
        end
        all(in(present),LEADS) || error("missing baseline lead in $file")
    end
    return old
end

# Each export predicts a change from its own last Dst. An issue or its
# one-hour lead can be present in only one of the two exports.
function align_baselines!(old,now)
    for j in eachindex(now), b in axes(old,2)
        forecasts = @view old[:,b,:,j]
        any(isfinite,forecasts) || continue
        isfinite(now[j]) || error("missing scored start level at hour index $j")
        start = NaN
        for h in LEADS
            level = forecasts[7,h]   # persistence
            isfinite(level) || continue
            isfinite(start) && start!=level &&
                error("conflicting persistence levels for run $b at hour index $j")
            start = level
        end
        isfinite(start) || error("missing persistence level for run $b at hour index $j")
        forecasts .+= now[j]-start
    end
    return old
end

# An hour labels the *beginning* of the last completed Dst reading.
# A seven-hour comparison therefore uses data through hour t + 7.
# Validate retained replays too, before indexing or printing scores.
function check_assessment_hours(t)
    t isa AbstractVector && !isempty(t) && all(u->u isa Integer && !(u isa Bool) && 0<=u<=typemax(Int)-7,t) &&
        issorted(t) && allunique(t) || error("expected distinct chronological hourly forecasts")
    require_assessment(Int(last(t))+7)
    return nothing
end

function ordinary_hours(d)
    idx = d.full
    isempty(idx) && error("empty full-hour assessment")
    valid_indices(idx,length(d.issue)) || error("invalid full-hour rows")
    issue = d.issue[idx]
    all(t->t isa Integer && 60<=t<=typemax(Int) && t%60==0,issue) &&
        (!hasproperty(d,:kind) || (axes(d.issue)==axes(d.kind) && all(i->iszero(d.kind[i]),idx))) ||
        error("expected ordinary full hours")
    t = Int.(issue) .÷ 60 .- 1
    check_assessment_hours(t)
    return t
end

function valid_indices(rows,n)
    return rows isa AbstractVector && !isempty(rows) && allunique(rows) &&
        all(i->i isa Integer && !(i isa Bool) && 1<=i<=n,rows)
end

function check_control_hours(d,c)
    if hasproperty(d,:issue)
        ordinary_hours(d)==c.t || error("control hours differ from the replay")
    else
        check_assessment_hours(c.t)
        length(c.t)==length(d.full) && valid_indices(d.full,size(d.y,2)) ||
            error("misaligned control hours")
    end
    return nothing
end

# The runs behind a series: one, or the yearly ones of `join_replays`.
runs_of(d) = hasproperty(d,:histories) ? d.histories : (d,)

function controls(d,folder)
    t = ordinary_hours(d)
    for run in runs_of(d)
        verify_control_inputs(run.dir,d.view,STORE,SHOWN_STORE)
    end
    old = older_forecasts(folder,d.years,t)
    firsthour = number(STORE,"history.bin")
    now = column(STORE,"10.f64",Float64)[t .- firsthour .+ 1]
    if d.view == 1
        early,late = (column(SHOWN_STORE,name,Float64) for name in SHOWN_FILES)
        for i in eachindex(t)
            v = (day(EPOCH+Hour(t[i]+1))<=8 ? early : late)[t[i]+1]
            isfinite(v) && isfinite(now[i]) && (now[i]=v)
        end
    end
    align_baselines!(old,now)
    choices = ((1,1),(1,2),(4,1),(5,1),(5,2),(6,1),(7,1),(8,1),(9,1),(10,1))
    grid = fill(NaN,length(t),length(CONTROLS),7)
    for h in LEADS
        grid[:,1,h] = d.last_level[d.full]
        grid[:,2:5,h] = permutedims(d.refs[h,:,d.full])
        for (j,(k,b)) in pairs(choices)
            grid[:,j+5,h] = old[k,b,h,:]
        end
    end
    return (;t,now,old,grid,decide=1:(d.view==1 ? 5 : length(CONTROLS)))
end

# Week bootstrap. The low and high 32-bit words are consumed in sequence,
# using multiply-and-reject sampling to avoid a remainder bias.
function draws(n,samples,seed)
    0 < n < 2^31 && samples>0 || error("invalid resampling size")
    state, increment = STREAMS[seed]
    minword = mod(1<<32,n)
    result = zeros(Int,n,samples)
    i = 0
    while i < length(result)
        state = state*0x2360ed051fc65da44385df649fccf645 + increment
        word = bitrotate((state ⊻ (state>>64)) % UInt64,-Int(state>>122))
        for u in (word & 0xffffffff,word >> 32)
            v = u*n
            (v & 0xffffffff) < minword && continue
            i += 1
            result[i] = (v>>32)+1
            i == length(result) && break
        end
    end
    return result
end
function weeks(t,B,seed)
    group = t .÷ 168
    ids = sort!(unique(group))
    wk = searchsortedfirst.(Ref(ids),group)
    n = length(ids)
    count = zeros(B,n)
    take = draws(n,B,seed)
    for j in 1:B, i in 1:n
        count[j,take[i,j]] += 1
    end
    return (;wk,count)
end
function conditions(d,idx,start,y,yr)
    driver = d.driver[idx]
    known = ["all"=>trues(length(y)), "quiet"=>start .> -30,
             "moderate"=>(-50 .< start .<= -30),"below50"=>start .<= -50,
             "below100"=>start .<= -100,"below200"=>start .<= -200,"high"=>start .>= 20,
             "driver2"=>driver .>= 2,"driver5"=>driver .>= 5,"driver10"=>driver .>= 10,
             "recovery"=>((start .<= -50) .& (driver .< .5)),
             "speed"=>d.speed[idx] .>= 600,"pressure"=>d.pressure[idx] .>= sqrt(10)]
    for yr0 in unique(yr)
        push!(known,"year $yr0"=>(yr .== yr0))
    end
    observed = ["reached $k"=>(y .<= k) for k in (-50,-100,-150,-200)]
    push!(observed,"fall20"=>(score_difference.(y,start) .<= -20),"fall40"=>(score_difference.(y,start) .<= -40),
          "onset"=>((start .> -30) .& (y .<= -50)))
    return known,observed
end

function check_groups(groups,n)
    all(g->last(g) isa AbstractVector{Bool} && length(last(g))==n,groups) ||
        error("misaligned score groups")
    return nothing
end

function point_checks(io, h, y, point, refs, groups, t)
    check_assessment_hours(t)
    nrows = length(t)
    y isa AbstractVector && point isa AbstractVector && refs isa AbstractMatrix &&
        nrows==length(y)==length(point)==size(refs,1) && size(refs,2)>0 ||
        error("misaligned point comparison")
    all(v->all(isfinite,v),(point,refs,y)) || error("invalid point comparison")
    check_groups(groups,nrows)
    any(g->count(last(g))>=50,groups) || error("no eligible point comparison")
    w = weeks(t,500,1)
    errors = hcat(abs2.(score_difference.(point,y)),abs2.(score_difference.(refs,y)))
    all(isfinite,errors) || error("nonfinite point comparison")
    report = IOBuffer()
    bad = 0
    for (name,mask) in groups
        n = count(mask)
        n >= 50 || continue
        idx = findall(mask)
        mse = vec(mean(errors[idx,:];dims=1))
        all(isfinite,mse) || error("nonfinite point comparison")
        p = view(point,idx)
        observed_y = view(y,idx)
        ok = all(axes(refs,2)) do j
            score_order(p,view(refs,idx,j),observed_y,sqrt(mse[1]),sqrt(mse[j+1]))<=0
        end
        if n >= 1000
            data = zeros(size(w.count,2),size(errors,2)+1)
            for i in idx
                data[w.wk[i],1] += 1
                data[w.wk[i],2:end] .+= @view errors[i,:]
            end
            samples = w.count*data
            observed = findall(>(0),samples[:,1])
            if isempty(observed)
                ok = false
            else
                rms = sqrt.(samples[observed,2:end] ./ samples[observed,1])
                for j in 2:size(rms,2)
                    upper = quantile(rms[:,1]-rms[:,j],.975)
                    scale = max(maximum(view(rms,:,1)),maximum(view(rms,:,j)))
                    ok &= upper_negative(upper,scale,p,view(refs,idx,j-1),observed_y,w,idx,observed)
                end
            end
        end
        bad += !ok
        @printf(report,"C2 %dh %s n=%d RMSE %.6f best %.6f %s\n",h,name,n,sqrt(mse[1]),
                sqrt(minimum(mse[2:end])),ok ? "pass" : "FAIL")
    end
    write(io,take!(report))
    return bad
end

# Point, interval and probability scores may use a different set of
# complete hours at each lead. A target must belong to its picked hour.
function check_targets(d,c,h,y,pick)
    check_control_hours(d,c)
    h isa Integer && !(h isa Bool) && 1<=h<=7 && size(d.y,1)==7 &&
        valid_indices(pick,length(c.t)) && issorted(pick) && y isa AbstractVector &&
        length(y)==length(pick) && all(isfinite,y) &&
        y==view(d.y,h,d.full[pick]) || error("misaligned forecast targets")
    return nothing
end

function ordered_interval(lo,hi,n)
    lo isa AbstractVector && hi isa AbstractVector && length(lo)==length(hi)==n &&
        all(isfinite,lo) && all(isfinite,hi) && all(lo .<= hi) ||
        error("invalid forecast interval")
    return nothing
end

# All terms of the 90% interval score are nonnegative. For a close
# comparison the common divisor cancels, so sum the original bounds
# and misses exactly before deciding strict improvement.
function interval_sum(lo,hi,y)
    total = zero(Rational{BigInt})
    for i in eachindex(y)
        a,b,t = Rational{BigInt}(lo[i]),Rational{BigInt}(hi[i]),Rational{BigInt}(y[i])
        total += (b-a) + 20max(a-t,t-b,0)
    end
    return total
end

function range_checks(io,d,c,h,y,pick,known)
    check_targets(d,c,h,y,pick)
    check_groups(known,length(y))
    lo,hi,_ = interval_replay(d,h)
    ordered_interval(lo,hi,length(c.t))
    a,b = lo[pick],hi[pick]
    report = IOBuffer()
    hits = a .<= y .<= b
    bad = !(88length(y)<=100count(hits)<=92length(y))
    for (name,mask) in known
        if count(mask)>=200 && 100count(hits .& mask)<85count(mask)
            println(report,"C5 low coverage $name at $h")
            bad=true
        end
    end
    function interval(l,u)
        value = mean(score_difference.(u,l) .+ 20 .* (max.(0.,score_difference.(l,y)) .+
                                                      max.(0.,score_difference.(y,u))))
        isfinite(value) || error("nonfinite interval comparison")
        return value
    end
    score = interval(a,b)
    # The stored mixtures were made from archive data. In the received view
    # their scores are printed for comparison and do not decide.
    for run in 1:2
        l,u = c.old[2,run,h,pick], c.old[3,run,h,pick]
        if d.view==1
            println(report,"C5 $h h interval score ",score," mixture ",("A","C")[run]," ",
                    all(l .<= u) && all(isfinite,l) && all(isfinite,u) ? interval(l,u) : NaN," (not deciding)")
            continue
        end
        if !all(l .<= u) || !all(isfinite,l) || !all(isfinite,u)
            bad = true
            continue
        end
        reference = interval(l,u)
        margin = 8*(length(y)+6)*eps(max(score,reference))
        if abs(score-reference)<=margin
            bad |= interval_sum(a,b,y)>=interval_sum(l,u,y)
        else
            bad |= score>=reference
        end
    end
    println(report,"C5 $h h ",(;coverage=mean(hits),score,passed=!bad))
    write(io,take!(report))
    return Int(bad)
end

const GRID_P = ((0:99) .+ .5) ./ 100
const ZSCORE = calibration_score.(PROBS)
const THRESHOLDS = (-50.,-100.,-200.)
error_class(f,l) = 10count(x->l>=x,(-100,-50,-30,0)) + count(x->score_difference(f,l)>=x,(-30,-10,0,10))

function past_errors(d,h)
    n = d.s.n
    refs = matrix(d.dir,"references",28,n)
    last = column(d.dir,"persistence.f32",Float32,n)
    truth = matrix(table(),"targets",7,n)
    classes = Dict{Int,Vector{Float64}}()
    for i in eachindex(d.s.train)
        d.s.train[i] && d.s.issue[i]%60==0 && d.s.kind[i]==0 && d.s.view[i]==d.view || continue
        f,l,y = Float64(refs[7+h,i]), Float64(last[i]), Float64(truth[h,i])
        all(isfinite,(f,l,y)) || continue
        push!(get!(Vector{Float64},classes,error_class(f,l)),y-f)
        push!(get!(Vector{Float64},classes,-1),y-f)
    end
    haskey(classes,-1) || error("no training errors for the reference")
    return Dict(k=>quantile!(v,GRID_P) for (k,v) in classes if k == -1 || length(v)>=200)
end

function crps_normal(center,sd,y)
    z = score_difference(y,center)/sd
    return sd*(z*(2normal_cdf(z)-1)+sqrt(2/pi)*exp(-.5z*z)-1/sqrt(pi))
end
pinball(e,p) = 2*(e>=0 ? p : p-1)*e

function check_probability_rows(d,c,h,y,pick,odds)
    check_targets(d,c,h,y,pick)
    size(odds)==(8,length(c.t),length(THRESHOLDS)) &&
        all(p->0<=p<=1,odds) || error("invalid forecast probabilities")
    return nothing
end

function odds_checks(io,d,c,h,y,pick,odds)
    check_probability_rows(d,c,h,y,pick,odds)
    for r in pick, k in 1:2
        l,u = c.old[2,k,h,r],c.old[3,k,h,r]
        if !isfinite(l) || !isfinite(u) || l>u || !isfinite(score_difference(u,l))
            println(io,"C4 $h h invalid reference interval")
            return 1
        end
        if !isfinite(c.old[1,k,h,r])
            println(io,"C4 $h h invalid reference center")
            return 1
        end
    end
    # The equation gets its past errors from the training years of the run with which it is compared.
    errors = [past_errors(run,h) for run in runs_of(d)]
    ranked = zeros(4)
    brier = zeros(4,3)
    # Retain the reference probabilities for a strict comparison before
    # rounding. Subtracting 1 can erase an entire small probability.
    reference = Array{Float64}(undef,length(pick),3,3)
    for (j,r) in pairs(pick)
        i = d.full[r]
        dist = replay_distribution(d,h,i)
        target = y[j]
        f = d.refs[h,2,i]
        known = length(errors)==1 ? only(errors) : errors[d.ids[i]]
        obs = get(known,error_class(f,d.last_level[i]),known[-1])
        for (k,p) in pairs(GRID_P)
            ranked[1] += pinball(target-SF.quantile_of(dist,p),p)/length(GRID_P)
            ranked[4] += pinball(target-(f+obs[k]),p)/length(GRID_P)
        end
        for (l,x) in pairs(THRESHOLDS)
            event = target<=x
            reference[j,3,l] = count(v->f+v<=x,obs)/length(obs)
            brier[1,l] += score_difference(odds[h,r,l],event)^2
            brier[4,l] += (reference[j,3,l]-event)^2
        end
        for k in 1:2
            sd = max(.1,score_difference(c.old[3,k,h,r],c.old[2,k,h,r])/(2*1.645))
            center = c.old[1,k,h,r]
            ranked[k+1] += crps_normal(center,sd,target)
            for (l,x) in pairs(THRESHOLDS)
                reference[j,k,l] = normal_cdf(score_difference(x,center)/sd)
                brier[k+1,l] += (reference[j,k,l]-(target<=x))^2
            end
        end
    end
    ranked ./= length(y)
    brier ./= length(y)
    # Received data: only the equation with its past errors had the same data.
    rivals = d.view==1 ? (4:4) : (2:4)
    bad = !all(isfinite,ranked) || !(ranked[1]<minimum(ranked[rivals]))
    println(io,"C4 $h h CRPS ",ranked)
    for (l,x) in pairs(THRESHOLDS)
        events = count(<=(x),y)
        if events < 20
            println(io,"C4 $h h threshold $x not judged, $events of at least 20 events")
        else
            outcomes = Float64.(y .<= x)
            model = view(odds,h,pick,l)
            bad |= !all(isfinite,brier[:,l]) || any(k->score_order(model,view(reference,:,k,l),
                outcomes,sqrt(brier[1,l]),sqrt(brier[k+1,l]))>=0,rivals .- 1)
            println(io,"C4 $h h threshold $x Brier ",brier[:,l])
        end
    end
    return Int(bad)
end

function storm_odds(d)
    odds = zeros(8,length(d.full),3)
    for (j,i) in pairs(d.full)
        distributions = [replay_distribution(d,h,i) for h in 1:8]
        grid = distributions isa Vector{SF.ErrorDistribution} ? SF.crossing_grid(distributions) : nothing
        for (l,x) in pairs(THRESHOLDS)
            for h in 1:7
                odds[h,j,l] = SF.probability_below(distributions[h],x)
            end
            odds[8,j,l] = if isnothing(grid)
                SF.chance_of_lowest(distributions,x)
            else
                SF.crossing_probability(distributions,grid,x)
            end
            hourly = @view odds[1:7,j,l]
            maximum(hourly) <= odds[8,j,l] <= min(1.0,sum(hourly)) || error("invalid window probability")
            if l > 1
                inc = odds[8,j,l-1] - odds[8,j,l]
                total = sum(h->odds[h,j,l-1]-odds[h,j,l],1:7)
                0 <= inc <= total + 32eps() || error("inconsistent crossing increments")
            end
        end
    end
    return odds
end

function paired_alerts(odds, forecast, target, free, x)
    all(v->v isa AbstractVector && axes(v)==axes(odds),(odds,forecast,target,free)) ||
        error("misaligned warning pairs")
    all(p->0<=p<=1,odds) || error("invalid warning probability")
    isfinite(x) && !any(isinf,target) && !any(isinf,forecast) || error("invalid warning level")
    paired = free .& isfinite.(forecast) .& isfinite.(target)
    event = target .<= x
    other = paired .& (forecast .<= x)
    quiet = paired .& .!event
    n = count(other .& quiet)
    scores = sort(odds[quiet]; rev=true)
    cut = n<length(scores) ? scores[n+1] : -Inf
    own = paired .& (odds .> cut)
    delta = Int.(own .& event) .- Int.(other .& event)
    # Zero false warnings on two empty samples cannot establish a match.
    pairs = count(paired)
    return (;own,other,delta,pairs,matched=pairs>0 && count(own .& quiet)==n)
end

function warning_checks(io,d,c,odds)
    check_control_hours(d,c)
    valid_indices(c.decide,length(CONTROLS)) || error("invalid warning controls")
    c.now isa AbstractVector && length(c.now)==length(c.t) && size(d.y,1)==7 &&
        !any(isinf,c.now) && !any(isinf,view(d.y,:,d.full)) || error("invalid warning observations")
    if !isnothing(odds)
        ndims(c.grid)==3 && size(c.grid,1)==length(c.t) && size(c.grid,2)>=maximum(c.decide) &&
            size(c.grid,3)==7 && !any(isinf,view(c.grid,:,c.decide,:)) ||
            error("invalid warning control grid")
        ndims(odds)==3 && size(odds,1)==8 && size(odds,2)==length(c.t) && size(odds,3)>=2 &&
            all(p->0<=p<=1,odds) || error("invalid warning probabilities")
    end
    bad = 0
    w = weeks(c.t,5000,3)
    times = Dict(zip(c.t,c.now))
    truth = d.y[:,d.full]
    thresholds = THRESHOLDS[1:2]
    onsets = map(thresholds) do x
        [t for t in c.t if times[t]<=x && all(k->get(times,t-k,-Inf)>x,1:12)]
    end
    isnothing(odds) && any(!isempty,onsets) && error("missing warning probabilities")
    for (l,x) in pairs(thresholds)
        events = onsets[l]
        if isempty(events)
            println(io,"C3 no qualifying storms for $x")
            bad += length(c.decide)
            continue
        end
        eligible = isfinite.(c.now) .& (c.now .> x)
        resample = draws(length(events),5000,1)
        for ref in c.decide
            hits,paired = zeros(size(w.count,2),length(LEADS)+1),true
            a,b = Dict{Int,Int}(),Dict{Int,Int}()
            for (j,h) in pairs(LEADS)
                row = paired_alerts(odds[h,:,l],c.grid[:,ref,h],truth[h,:],eligible,x)
                row.pairs==0 && println(io,"C3 no eligible pairs at $h h for $(CONTROLS[ref]) and $x")
                paired &= row.matched
                for i in eachindex(c.t)
                    hits[w.wk[i],j] += row.delta[i]
                    row.own[i] && (a[c.t[i]+h] = h)
                    row.other[i] && (b[c.t[i]+h] = h)
                end
            end
            lead = sum(get(a,t,0)-get(b,t,0) for t in events)
            low = vec(minimum(c.grid[:,ref,collect(LEADS)];dims=2))
            window = paired_alerts(odds[8,:,l], low, vec(minimum(truth;dims=1)), eligible,x)
            window.pairs==0 && println(io,"C3 no eligible seven-hour windows for $(CONTROLS[ref]) and $x")
            for i in eachindex(c.t)
                hits[w.wk[i],end] += window.delta[i]
            end
            function advance(flag)
                alert = Set(c.t[flag])
                return map(events) do t
                    h = 0
                    while h<7 && (t-h-1) in alert
                        h += 1
                    end
                    h
                end
            end
            delta = advance(window.own)-advance(window.other)
            weekly = w.count*hits
            total = sum(@view hits[:,1:end-1])
            lower = quantile(vec(sum(@view(weekly[:,1:end-1]);dims=2)),.025)
            ok = paired && total>0 && (lower>0 || length(events)<50) && lead>=0 &&
                 all(j->quantile(weekly[:,j],.975)>=0, eachindex(LEADS)) &&
                 window.matched && quantile(weekly[:,end],.975)>=0 &&
                 quantile(vec(mean(delta[resample]; dims=1)),.975)>=0
            bad += !ok
            println(io,"C3 ",(x,CONTROLS[ref],length(events),total,lead,ok))
        end
    end
    return bad
end

function full_check(d, folder; io=stdout)
    report = IOBuffer()
    c = controls(d,folder)
    odds = storm_odds(d)
    c2 = c4 = c5 = 0
    for h in LEADS
        pick = findall(i->isfinite(d.y[h,d.full[i]]) && all(isfinite,@view c.grid[i,:,h]),eachindex(c.t))
        yr = calyear.(c.t[pick])
        length(pick)>=50 && all(in(Set(yr)),d.years) || error("missing paired years or too few rows at lead $h")
        idx = d.full[pick]
        y = d.y[h,idx]
        start = d.view==1 ? d.level[idx] : c.grid[pick,12,h]
        known,observed = conditions(d,idx,start,y,yr)
        c2 += point_checks(report,h,y,d.point[h,idx],c.grid[pick,c.decide,h],vcat(known,observed),c.t[pick])
        c5 += range_checks(report,d,c,h,y,pick,known)
        c4 += odds_checks(report,d,c,h,y,pick,odds)
    end
    c3 = warning_checks(report,d,c,odds)
    outcome = (; c2,c3,c4,c5,passed=iszero(c2+c3+c4+c5))
    println(report,outcome)
    write(io,take!(report))
    return outcome
end
