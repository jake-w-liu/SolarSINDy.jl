const LEADS = (1,2,3,4,6,7)
const MODES = (:default, :recovery, :clock, :adaptive, :trial)
const AGE_NAMES = ("field_age","plasma_age","index_age","dst_age")
const LOSS_NAMES = ("wind late","plasma lost","wind lost","minute index lost","hourly Dst late",
                    "Dst and index late","no storm index")

# A storm holdout contains separated test periods surrounded by training
# hours. It cannot supply an uninterrupted history of forecast residuals.
clock_history(spec, enabled) = enabled && !held(spec)

# This is a forward replay of a chronological development split. Each
# target is first read after the seven hours and both publication lags
# have elapsed. A version change invalidates a received target for
# feedback, even though it remains available for the score.
function replay_quiet!(point,raw,equation,spread,level,driver,ages,issue,arrived,full,y,v)
    q = SF.QuietHistory()
    next = 1
    for i in eachindex(issue)
        t = issue[i]
        while next<=length(full) && issue[full[next]]+540<=t
            j = full[next]
            origin = EPOCH+Minute(issue[j])
            for k in 1:7
                feedback_available(issue[j],k,v) && isfinite(y[k,j]) || continue
                SF.record_quiet!(q,origin,k,raw[k,j],y[k,j],origin+Hour(9))
            end
            next += 1
        end
        shifts = SF.quiet_shifts(q,EPOCH+Minute(t),ages[i],EPOCH+Minute(arrived[i]))
        SF.quiet_point!(@view(point[:,i]),@view(equation[:,i]),@view(spread[:,i]),
                        level[i],driver[i],ages[i],shifts)
    end
    return nothing
end

# The training archive includes the uncertainty of any available minute
# index. A missing minute feature stays missing even when the hourly
# station start has its own error. Add only the variance above the part
# learned in training, once per target, without modifying the archive.
function station_range_errors!(q,error_sd,ages,ids,rows,e,tail)
    range_sd = copy(error_sd)
    for j in eachindex(ids)
        isnan(error_sd[j]) || continue
        age = ages[j][4]
        age==5SF.AGE_LIMIT_BINS && continue
        r = rows[ids[j]]
        t = r.issue-age
        t%60==0 || error("station start does not end on a whole hour at issue $(r.issue)")
        sd = station_hour_error(e,r,div(t,60)-1)
        isnothing(sd) && continue
        range_sd[j] = sd
        add_station_error!(@view(q[:,:,j]),sd,tail)
    end
    return range_sd
end

function add_station_error!(q,sd,tail)
    extra = sqrt(max(0.,sd^2-SF.LEVEL_ERROR_LEARNED_NT^2))
    iszero(extra) && return q
    for v in eachcol(q)
        d = SF.ErrorDistribution(ZSCORE,v,tail)
        v .= SF.with_added_error(d,extra).values
    end
    return q
end

# Only this option needs the actual five-minute index in both views.
# Authenticate the stores before restoring any issue-time station readings.
function replay_short_decline!(point,dir,v,r,issue,level,ages,sd,travel)
    saved,_ = training_record(dir)
    verify_history_sources(saved;received=v==1)
    h = stored_history()
    h.origin==EPOCH || error("unexpected history epoch")
    estimates = v==1 ? read_estimates() : nothing
    rows = v==1 ? table_rows(estimates) : table_rows()
    verify_issue_rows(rows)
    reader = v==1 ? ReceivedView(received_history(h,estimates),estimates) : nothing
    for (j,i) in pairs(r)
        row = rows[i]
        t = issue[j]
        SF.short_decline_start(t,row.known,ages[j],sd[j],level[j],travel[j]) || continue
        data = v==0 ? h : seen_by!(reader,row)
        known = SF.newest_known(data,row.known,t)
        SF.elapsed_minutes(t,known)==Tuple(ages[j]) &&
            Float32(known.level_error)==Float32(sd[j]) &&
            Float32(SF.storm_level(data,known).level)==Float32(level[j]) ||
            error("ground inputs differ from training at issue $t")
        SF.short_decline_point!(@view(point[:,j]),data,known.index)
    end
    return nothing
end

function replay(dir, firstyear, lastyear, view, mode; use_clock::Bool=true, station_model::Union{Nothing,SF.StationModel}=nothing, plasma_relaxation::Bool=false, dst_lag::Bool=false, station_response::Bool=false, ground_model::Union{Nothing,SF.GroundModel}=nothing, index_gap::Bool=false, plasma_partition::Bool=false, quiet_bias::Bool=false, wind_gap=nothing, delay_consensus::Bool=false, plasma_injection::Bool=false, index_trend::Bool=false, silence_model=nothing, dst_offset::Bool=false, ground_decline::Bool=false, short_decline::Bool=false)
    view in (0,1) && mode in MODES && 1995 <= firstyear <= lastyear <= 9998 || error("invalid assessment request")
    dst_lag && mode in (:adaptive,:trial) && error("these modes already adjust delayed Dst")
    station_response && !(mode in (:default,:recovery)) &&
        error("use station response only with default or recovery")
    index_trend && !index_gap && error("index trend requires the minute-index correction")
    index_trend && firstyear<year(SF.INDEX_TREND_AVAILABLE) &&
        error("index trend is unavailable before 2014 UTC")
    index_gap && !(mode in (:default,:recovery)) &&
        error("use the minute-index correction only with default or recovery")
    plasma_partition && firstyear<year(SF.PLASMA_PARTITION_AVAILABLE) && error("fixed plasma partition shares use training data through 2013")
    plasma_partition && !(plasma_relaxation && view==0 && mode in (:default,:recovery)) &&
        error("plasma partition requires archive default or recovery with plasma relaxation")
    ground = !isnothing(ground_model)
    ground && !(view==0 && mode in (:default,:recovery)) &&
        error("use the ground fit only with archive default or recovery")
    ground && !isnothing(ground_model.activity) && !plasma_relaxation &&
        error("second-hour ground model requires plasma relaxation")
    quiet_bias && !(mode in (:default,:recovery)) &&
        error("quiet feedback requires default or recovery")
    delay_consensus && !(mode in (:default,:recovery)) &&
        error("delay consensus requires default or recovery")
    delay_consensus && firstyear<year(SF.DELAY_CONSENSUS_AVAILABLE) &&
        error("delay consensus is unavailable before 2014 UTC")
    plasma_injection && !(mode in (:default,:recovery)) &&
        error("plasma injection requires default or recovery")
    plasma_injection && firstyear<year(SF.PLASMA_INJECTION_AVAILABLE) &&
        error("plasma injection is unavailable before 2014 UTC")
    (short_decline || ground_decline) && !(mode in (:default,:recovery)) &&
        error("ground decline requires default or recovery")
    (short_decline || ground_decline) && firstyear<year(SF.GROUND_DECLINE_AVAILABLE) &&
        error("ground decline is unavailable before 2014 UTC")
    dst_offset && !(mode in (:default,:recovery)) &&
        error("Dst offset correction requires default or recovery")
    dst_offset && firstyear<year(SF.DST_OFFSET_AVAILABLE) &&
        error("Dst offset correction is unavailable before 2014 UTC")
    align = !isnothing(silence_model)
    align && !(mode in (:default,:recovery)) &&
        error("silence alignment requires default or recovery")
    align && firstyear<year(SF.SILENCE_ALIGNMENT_AVAILABLE) &&
        error("silence alignment is unavailable before 2014 UTC")
    has_gap = !isnothing(wind_gap)
    has_gap && !(mode in (:default,:recovery)) &&
        error("wind gap correction requires default or recovery")
    (short_decline || ground_decline || dst_offset || align || plasma_injection || delay_consensus || has_gap || quiet_bias || ground || mode in (:clock,:adaptive,:trial) || !isnothing(station_model) || plasma_relaxation || dst_lag || station_response || index_gap) && allow_post2019() &&
        error("development trials require a sealed assessment")
    last = 24Dates.value(Date(lastyear+1)-Date(1995))-1
    require_assessment(last)
    verify_replay_files(dir;ground,activity=plasma_partition)
    s = masks_for(dir)
    (short_decline || ground_decline) && held(s.spec) && error("ground decline requires a chronological split")
    dst_offset && held(s.spec) && error("Dst offset correction requires a chronological split")
    align && held(s.spec) && error("silence alignment requires a chronological split")
    index_trend && held(s.spec) && error("index trend requires a chronological split")
    delay_consensus && held(s.spec) && error("delay consensus requires a chronological split")
    plasma_injection && held(s.spec) && error("plasma injection requires a chronological split")
    has_gap && held(s.spec) && error("wind gap replay requires a chronological split")
    ground && held(s.spec) && error("ground replay requires a chronological split")
    plasma_partition && held(s.spec) && error("plasma partition requires a chronological split")
    history = clock_history(s.spec, use_clock)
    quiet_bias && !history && error("quiet feedback requires a chronological split and clock")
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
    initial = has_gap ? copy(point) : nothing
    y = Float64.(matrix(table(),"targets",7,s.n)[:,r])
    q = permutedims(Float64.(z["q"][pos,:,:]),(3,2,1))
    all(t -> all(isfinite,t),(level,last_level,refs,equation,point,q)) &&
        !any(isinf,y) || error("missing forecast or reference, or infinite target")
    bins = map(input, AGE_NAMES)
    all(v -> all(x->isinteger(x) && 0<=x<=SF.AGE_LIMIT_BINS,v),bins) || error("invalid sensor age")
    ages = [ntuple(k->5Int(bins[k][i]),4) for i in eachindex(r)]
    driver, error_sd, change = input("driver_now"), input("level_error"), input("dst_change_1")
    speed, pressure = input("v_60b"), input("p_max180")
    # A missing index has no stated error. An infinite stated error would
    # otherwise expand the scored interval to both physical limits.
    optional(x) = isnan(x) || 0<=x<Inf
    all(optional,error_sd) || error("invalid starting standard error")
    range_sd = if view==1 && StationReceipt.harmonic()
        e = read_estimates()
        rows = table_rows(e)
        verify_issue_rows(rows)
        station_range_errors!(q,error_sd,ages,r,rows,e,z["tail"])
    else
        error_sd
    end
    all(v->0<=v<Inf,driver) || error("invalid current driver")
    all(optional,speed) && all(optional,pressure) || error("invalid speed or pressure")
    sensors = map(input, StormTrial.ADAPTIVE_INPUTS)
    past = Dict{Int,Vector{Float64}}()
    trial_ranges = Dict{Int,Tuple{Int,Float64}}()
    if mode != :default
        for i in eachindex(r)
            start = StormTrial.Start(level[i],driver[i],error_sd[i],ages[i])
            p = @view point[:,i]
            if mode in (:clock,:adaptive,:trial)
                bias = history ? StormTrial.correction(past,issue[i],start,arrived[i],view==1) : zeros(7)
                original = copy(p)
                obrien = refs[:,2,i]
                trial = StormTrial.points(start,original,last_level[i],obrien,bias)
                median = q[4,1,i]
                lag,shift = StormTrial.first_range(start,median,sensors[4][i],sensors[5][i]; adaptive=mode!=:clock)
                if kind[i]==0 && issue[i]%60==0 && (lag!=0 || !iszero(shift))
                    trial_ranges[i] = (lag,shift)
                end
                if mode == :clock
                    p[:] = trial
                    slope = shift/(q[6,1,i]-median)
                    for k in 5:7
                        q[k,1,i] += (q[k,1,i]-median)*slope
                    end
                else
                    data = map(v->v[i],sensors)
                    p[:], q[:,1,i] = StormTrial.adaptive(start,trial,q[:,:,i],obrien,data)
                end
                if history && kind[i]==0 && issue[i]%60==0 && StormTrial.quiet(start)
                    # correction() checks maturity of each target at the query's own arrival cutoff.
                    past[issue[i]÷60] = prior_errors(issue[i],view,@view(y[:,i]),original)
                end
            end
            if mode in (:recovery,:trial)
                SF.plasma_recovery!(p,equation[:,i],level[i],error_sd[i],ages[i],change[i])
            end
        end
    end
    if plasma_relaxation
        for j in eachindex(r)
            if isfinite(error_sd[j]) && SF.use_relaxation(level[j],driver[j],ages[j])
                SF.mix_relaxation!(@view(point[:,j]),@view(refs[:,3,j]))
            end
        end
    end
    if station_response
        for j in eachindex(r)
            if SF.predicted_crossing(@view(point[:,j]),level[j],error_sd[j],ages[j])
                SF.mix_crossing!(@view(point[:,j]),@view(refs[:,2,j]),ages[j])
                continue
            end
            SF.station_driving(level[j],driver[j],error_sd[j],ages[j]) || continue
            weight = SF.station_pressure_weight(sensors[1][j],sensors[2][j],sensors[3][j])
            iszero(weight) && continue
            for h in 5:7
                SF.station_pressure!(@view(point[:,j]),h,weight,q[4,h,j],q[2,h,j])
            end
        end
    end
    if !isnothing(station_model)
        cols = SF.station_columns(names)
        for (j,i) in pairs(r)
            SF.station_point!(@view(point[:,j]),station_model,EPOCH+Minute(issue[j]),
                              level[j],ages[j],@view(x[:,i]),cols; partial=station_response)
        end
    end
    if ground || plasma_partition
        h = stored_history()
    end
    if plasma_partition
        for j in eachindex(r)
            SF.use_partition(level[j],driver[j],error_sd[j],ages[j]) || continue
            field = fld(issue[j]-ages[j][1],5)
            index = fld(issue[j]-ages[j][3],5)
            k = SF.KnownUntil(field,0,index,fld(issue[j],60)-1)
            isfinite(SF.storm_level(h,k).level) || continue
            SF.partition_point!(@view(point[:,j]),h,field,index,level[j],q[2,7,j],refs[7,2,j],ages[j][3])
        end
    end
    if ground
        for j in eachindex(r)
            SF.ground_point!(@view(point[:,j]),ground_model,h,issue[j],level[j],error_sd[j],ages[j];plasma_relaxation)
        end
    end
    if index_gap
        for j in eachindex(r)
            SF.index_gap_point!(@view(point[:,j]),@view(equation[:,j]),level[j],ages[j])
        end
    end
    if index_trend
        err,change = SF.index_trend_columns(names)
        for (j,i) in pairs(r)
            SF.index_trend_point!(@view(point[:,j]),@view(equation[:,j]),
                                  level[j],ages[j],x[err,i],x[change,i])
        end
    end
    if quiet_bias
        raw = matrix(dir,"final",8,s.n)[1:7,r]
        spread = x[[feature(names,"spread_$k") for k in 1:7],r]
        replay_quiet!(point,raw,equation,spread,level,driver,ages,issue,arrived,full,y,view)
    end
    if delay_consensus || plasma_injection || ground_decline
        # Wind cutoffs are in the original issue schedule. Ages alone
        # cannot distinguish a late feed from a naturally missing sample.
        rows = table_rows()
        verify_issue_rows(rows)
    end
    if plasma_injection
        cols = SF.injection_columns(names)
        for (j,i) in pairs(r)
            SF.plasma_injection_start(issue[j],rows[i].known,ages[j],level[j],error_sd[j]) || continue
            last_level[j]==level[j] || error("plasma injection needs the latest ground level")
            SF.plasma_injection!(@view(point[:,j]),@view(refs[:,:,j]),level[j],map(k->x[k,i],cols))
        end
    end
    if delay_consensus
        travel = input("travel")
        cols = map(k->feature(names,k),SF.DELAY_CHANGES)
        for (j,i) in pairs(r)
            SF.delayed_wind(issue[j],rows[i].known,ages[j],level[j],error_sd[j]) || continue
            last_level[j]==level[j] || error("delayed wind needs the latest ground level")
            lag = issue[j]-SF.STEP_MINUTES*rows[i].known.field
            changes = map(k->x[k,i],cols)
            SF.delay_consensus!(@view(point[:,j]),@view(refs[:,:,j]),level[j],
                                 ages[j][1],driver[j],travel[j],lag,changes)
        end
    end
    gap_checksum = if has_gap
        replay_wind_gap!(point,initial,dir,wind_gap,s,names,x,r,issue,level,error_sd,ages)
    end
    if dst_offset
        for j in eachindex(r)
            SF.dst_offset_point!(@view(point[:,j]),level[j],ages[j],error_sd[j],driver[j],
                                 sensors[4][j],sensors[5][j])
        end
    end
    if align
        replay_silence!(point,equation,dir,silence_model,view,r,issue,ages,level,driver,input("travel");
                        plasma_recovery=mode==:recovery,station_model,station_response,ground_model,
                        plasma_relaxation,plasma_partition,dst_lag,dst_offset)
    end
    if ground_decline
        cols = SF.ground_decline_columns(names)
        for (j,i) in pairs(r)
            SF.ground_decline_start(issue[j],rows[i].known,ages[j],error_sd[j]) || continue
            last_level[j]==level[j] || error("ground decline needs the latest ground level")
            SF.ground_decline_point!(@view(point[:,j]),level[j],map(k->x[k,i],cols))
        end
    end
    if short_decline
        replay_short_decline!(point,dir,view,r,issue,level,ages,error_sd,input("travel"))
    end
    # Preserve the original extrapolation of the lowest knot for every
    # adjusted column. Rebuilding the tail from the new 5% value changes odds.
    lag_slopes = Dict{Int,Float64}()
    lag_inputs = Dict{Int,Tuple{Int,Float64,Float64}}()
    if dst_lag
        for i in eachindex(r)
            lag = SF.dst_lag_hours(error_sd[i],ages[i])
            lag == 0 && continue
            raw = SF.ErrorDistribution(ZSCORE,q[:,1,i],z["tail"])
            lag_inputs[i] = (lag,sensors[4][i],sensors[5][i])
            updated = SF.dst_lag_distribution(raw,lag_inputs[i]...)
            updated === raw && continue
            q[:,1,i] = updated.values
            lag_slopes[i] = updated.lower_slope
        end
    end
    offsets = Dict(t=>i for (i,t) in pairs(z["replay_rows"]))
    ord = [offsets[r[j]-1] for j in full]
    nominal = permutedims(z["nominal_nt"][ord,:,:],(3,2,1))
    gap = permutedims(z["gap_nt"][ord,:])
    (; dir, s, r, issue, kind, view, arrived, level, last_level, refs, equation, point, y, q,
       full, ages, error_sd, range_sd, driver, speed, pressure, nominal,
       gap, tail=Float64(z["tail"]), lag_slopes, lag_inputs, trial_ranges, mode, years=firstyear:lastyear, gap_checksum)
end

# Rebuild the earlier issue from the same historical page and absolute
# receipt cutoffs. A full-hour forecast made at a different cutoff could
# contain observations from the interruption.
function replay_silence!(point, equation, dir, folder, view, indices, issue, ages, level,
                         driver, travel; options...)
    model = first(verified_package(dir,folder))
    h = stored_history()
    raw = table_rows()
    verify_issue_rows(raw)
    if view==1
        estimates = read_estimates()
        received = received_history(h,estimates)
        reader = ReceivedView(received,estimates)
        rows = table_rows(estimates)
        wind = SF.WindRun(model.equation,received.late)
    else
        rows = raw
        wind = SF.WindRun(model.equation,h)
    end
    workspace = SF.Workspace()
    for (j,i) in pairs(indices)
        row = rows[i]
        gap = SF.silence_minutes(issue[j],row.known,ages[j],level[j],driver[j],travel[j])
        gap>0 || continue
        before = issue[j]-gap
        EPOCH+Minute(before)>=SF.SILENCE_ALIGNMENT_AVAILABLE || continue
        row.issue==issue[j] && row.view==view && row.moment==before && row.late==0 ||
            error("inconsistent contact time for silence alignment")
        data = view==0 ? h : seen_by!(reader,row)
        prior = SF.forecast(model,data,before;known=row.known,wind_run=wind,workspace,options...)
        SF.align_silence!(@view(point[:,j]),@view(equation[:,j]),prior,gap,level[j],driver[j])
    end
    return nothing
end

function prior_errors(issue,view,y,point)
    return [feedback_available(issue,h,view) ? y[h]-point[h] : NaN for h in 1:7]
end

function replay_distribution(d,h,i)
    left = h==1 && hasproperty(d,:lag_slopes) ? get(d.lag_slopes,i,nothing) : nothing
    return SF.ErrorDistribution(ZSCORE,d.q[:,h,i],d.tail; lower_slope=left)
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
        sd = hasproperty(d,:range_sd) ? d.range_sd[i] : d.error_sd[i]
        extra = isnan(sd) ? 0. : max(sd^2-SF.LEVEL_ERROR_LEARNED_NT^2,0.)
        w = sqrt(1+extra*(2calibration_score(.95)/(y[6]-y[2]))^2)
        if h==1 && hasproperty(d,:lag_inputs) && haskey(d.lag_inputs,i)
            # Recalibrate after applying this issue's range controller. The
            # current width can change eligibility at the lowest knot.
            raw = SF.ErrorDistribution(ZSCORE,y,d.tail)
            revised = SF.dst_lag_distribution(raw,d.lag_inputs[i]...)
            lo[j],hi[j] = clamp(revised.values[2],-2000.,100.),clamp(revised.values[6],-2000.,100.)
        else
            low,high = y[4]+w*(y[2]-y[4]),y[4]+w*(y[6]-y[4])
            # The development trials transform the first hour after station
            # uncertainty. The slow correction must learn from those limits.
            if h==1 && hasproperty(d,:trial_ranges) && haskey(d.trial_ranges,i)
                lag,shift = d.trial_ranges[i]
                if lag>0
                    low = StormTrial.lag_knot(low,y[4],2,lag,shift)
                    high = StormTrial.lag_knot(high,y[4],6,lag,shift)
                else
                    high += shift
                end
            end
            lo[j],hi[j] = clamp(low,-2000.,100.),clamp(high,-2000.,100.)
        end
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

joint_age_label(label) = startswith(label,"storm level silent through ") ||
                         startswith(label,"all data silent through ")

# Clock diagnostics replace only the age split of the joint ground
# interruptions. They must retain the original parents and other controls.
function checked_outage_groups(d,supplement)
    groups = outage_groups(d)
    isnothing(supplement) && return groups
    supplement isa AbstractDict || error("invalid supplementary outage groups")
    for (label,rows) in supplement
        label isa AbstractString && !isempty(label) && rows isa AbstractVector &&
            all(i->i isa Integer && !(i isa Bool) && 1<=i<=length(d.issue),rows) ||
            error("misaligned supplementary outage group")
        allunique(rows) || error("duplicate outage index in group $label")
    end
    for (label,rows) in groups
        joint_age_label(label) && continue
        haskey(supplement,label) && issetequal(rows,supplement[label]) ||
            error("changed outage group $label")
    end
    joint = Int[]
    for (label,rows) in supplement
        haskey(groups,label) && !joint_age_label(label) && continue
        !isempty(rows) && !(label in LOSS_NAMES || startswith(label,"quarter")) ||
            error("invalid additional outage group $label")
        append!(joint,rows)
    end
    sort!(joint)==findall(==(6),d.kind) || error("incomplete or repeated joint outage split")
    return supplement
end

# Direct callers can retain a replay after assessment is put on hold.
# Inspect every issue. A fractional last lead can use the next clock hour.
require_outage_assessment(d) =
    require_assessment(maximum(last_target_hour,d.issue;init=-1))

"Score the six study leads by default, or every hourly service forecast with all_leads=true."
function outage_check(d; io=stdout, all_leads::Bool=false)
    return score_outage_groups(d,nothing;io,all_leads)
end

function score_outage_groups(d,supplement;io=stdout,all_leads::Bool=false)
    # A late numerical failure invalidates the entire comparison.
    report = IOBuffer()
    summary = write_outage_groups(d,supplement,report,all_leads)
    write(io,take!(report))
    return summary
end

function write_outage_groups(d,supplement,io,all_leads)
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
    groups = checked_outage_groups(d,supplement)
    all_leads && println(io,"Outage checks for all ",SF.FORECAST_HOURS," service hours")
    stability = Dict(:single=>0,:reverses=>0,:persists=>0)
    small = large = small_lost = large_lost = coverage = missing = quarters = 0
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
                if n < 30
                    small += 1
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
    loss = findall(!iszero,d.kind)
    valid = filter(i->isfinite(d.y[7,i]),loss)
    score7 = isempty(valid) ? NaN : score_rmse(d.point[7,valid],d.y[7,valid])
    passed = iszero(small_lost+large_lost+coverage+missing+quarters)
    summary = (; view=d.view,mode=d.mode,issues=length(loss),score7,small_lost,small,large_lost,large,coverage,missing,quarters,stability,passed)
    println(io,summary)
    return summary
end
