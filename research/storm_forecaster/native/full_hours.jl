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

function controls(d,folder)
    t = d.issue[d.full] .÷ 60 .- 1
    isempty(t) && error("empty full-hour assessment")
    require_assessment(maximum(t)+7)
    verify_control_inputs(d.dir,d.view,STORE,SHOWN_STORE)
    old = older_forecasts(folder,d.years,t)
    firsthour = number(STORE,"history.bin")
    now = column(STORE,"10.f64",Float64)[t .- firsthour .+ 1]
    if d.view == 1
        early,late = (column(SHOWN_STORE,name,Float64) for name in StationReceipt.shown())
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
    push!(observed,"fall20"=>(y .- start .<= -20),"fall40"=>(y .- start .<= -40),
          "onset"=>((start .> -30) .& (y .<= -50)))
    return known,observed
end

function point_checks(io, h, y, point, refs, groups, t)
    w = weeks(t,500,1)
    errors = (hcat(point,refs) .- y).^2
    bad = 0
    for (name,mask) in groups
        n = count(mask)
        n >= 50 || continue
        mse = vec(mean(errors[mask,:];dims=1))
        ok = mse[1] <= minimum(@view mse[2:end])
        if n >= 1000
            data = zeros(size(w.count,2),size(errors,2)+1)
            for i in findall(mask)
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
                    ok &= isfinite(upper) && upper<0
                end
            end
        end
        bad += !ok
        @printf(io,"C2 %dh %s n=%d RMSE %.6f best %.6f %s\n",h,name,n,sqrt(mse[1]),
                sqrt(minimum(mse[2:end])),ok ? "pass" : "FAIL")
    end
    return bad
end

function range_checks(io,d,c,h,y,pick,known)
    lo,hi,_ = interval_replay(d,h)
    a,b = lo[pick],hi[pick]
    hits = a .<= y .<= b
    bad = !(88length(y)<=100count(hits)<=92length(y))
    for (name,mask) in known
        if count(mask)>=200 && 100count(hits .& mask)<85count(mask)
            println(io,"C5 low coverage $name at $h")
            bad=true
        end
    end
    interval(l,u) = mean((u .- l) .+ 20 .* (max.(0.,l .- y) .+ max.(0.,y .- u)))
    score = interval(a,b)
    for run in 1:2
        l,u = c.old[2,run,h,pick], c.old[3,run,h,pick]
        bad |= !all(l .<= u) || !all(isfinite,l) || !all(isfinite,u) || !(score<interval(l,u))
    end
    println(io,"C5 $h h ",(;coverage=mean(hits),score,passed=!bad))
    return Int(bad)
end

const GRID_P = ((0:99) .+ .5) ./ 100
const ZSCORE = calibration_score.(PROBS)
const THRESHOLDS = (-50.,-100.,-200.)
error_class(f,l) = 10count(x->l>=x,(-100,-50,-30,0)) + count(x->f-l>=x,(-30,-10,0,10))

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
    z = (y-center)/sd
    return sd*(z*(2normal_cdf(z)-1)+sqrt(2/pi)*exp(-.5z*z)-1/sqrt(pi))
end
pinball(e,p) = 2*(e>=0 ? p : p-1)*e

function odds_checks(io,d,c,h,y,pick,odds)
    errors = past_errors(d,h)
    ranked = zeros(4)
    brier = zeros(4,3)
    for (j,r) in pairs(pick)
        i = d.full[r]
        dist = replay_distribution(d,h,i)
        target = y[j]
        f = d.refs[h,2,i]
        obs = get(errors,error_class(f,d.last_level[i]),errors[-1])
        for (k,p) in pairs(GRID_P)
            ranked[1] += pinball(target-SF.quantile_of(dist,p),p)/length(GRID_P)
            ranked[4] += pinball(target-(f+obs[k]),p)/length(GRID_P)
        end
        for (l,x) in pairs(THRESHOLDS)
            event = target<=x
            brier[1,l] += (odds[h,r,l]-event)^2
            brier[4,l] += (count(v->f+v<=x,obs)/length(obs)-event)^2
        end
        for k in 1:2
            sd = max(.1,(c.old[3,k,h,r]-c.old[2,k,h,r])/(2*1.645))
            center = c.old[1,k,h,r]
            ranked[k+1] += crps_normal(center,sd,target)
            for (l,x) in pairs(THRESHOLDS)
                brier[k+1,l] += (normal_cdf((x-center)/sd)-(target<=x))^2
            end
        end
    end
    ranked ./= length(y)
    brier ./= length(y)
    bad = !all(isfinite,ranked) || !(ranked[1]<minimum(ranked[2:4]))
    println(io,"C4 $h h CRPS ",ranked)
    for (l,x) in pairs(THRESHOLDS)
        events = count(<=(x),y)
        if events < 20
            bad |= l<=2
        else
            bad |= !all(isfinite,brier[:,l]) || !(brier[1,l]<minimum(brier[2:4,l]))
            println(io,"C4 $h h threshold $x Brier ",brier[:,l])
        end
    end
    return Int(bad)
end

function storm_odds(d)
    odds = zeros(8,length(d.full),3)
    for (j,i) in pairs(d.full)
        distributions = [replay_distribution(d,h,i) for h in 1:8]
        historic = d.mode in (:clock,:adaptive,:trial,:blocked)
        grid = !historic && distributions isa Vector{SF.ErrorDistribution} ?
            SF.crossing_grid(distributions) : nothing
        for (l,x) in pairs(THRESHOLDS)
            for h in 1:7
                odds[h,j,l] = SF.probability_below(distributions[h],x)
            end
            odds[8,j,l] = if historic
                StormTrial.chance(distributions,d.refs[:,4,i],x)
            elseif isnothing(grid)
                SF.chance_of_lowest(distributions,x)
            else
                SF.crossing_probability(distributions,grid,x)
            end
            hourly = @view odds[1:7,j,l]
            limit = historic ? 1.0 : min(1.0,sum(hourly))
            maximum(hourly) <= odds[8,j,l] <= limit || error("invalid window probability")
            if !historic && l > 1
                inc = odds[8,j,l-1] - odds[8,j,l]
                total = sum(h->odds[h,j,l-1]-odds[h,j,l],1:7)
                0 <= inc <= total + 32eps() || error("inconsistent crossing increments")
            end
        end
    end
    return odds
end

function paired_alerts(odds, forecast, target, free, x)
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
    bad = 0
    w = weeks(c.t,5000,3)
    times = Dict(zip(c.t,c.now))
    truth = d.y[:,d.full]
    for (l,x) in pairs(THRESHOLDS[1:2])
        events = [t for t in c.t if times[t]<=x && all(k->get(times,t-k,-Inf)>x,1:12)]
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
        c2 += point_checks(io,h,y,d.point[h,idx],c.grid[pick,c.decide,h],vcat(known,observed),c.t[pick])
        c5 += range_checks(io,d,c,h,y,pick,known)
        c4 += odds_checks(io,d,c,h,y,pick,odds)
    end
    c3 = warning_checks(io,d,c,odds)
    outcome = (; c2,c3,c4,c5,passed=iszero(c2+c3+c4+c5))
    println(io,outcome)
    return outcome
end
