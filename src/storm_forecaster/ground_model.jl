# Recent ground changes during a long plasma outage. DstGround1 corrects
# the first hour. DstGround2 also estimates a second-hour correction.
const GROUND_LAGS = (1,3,6,12,24,48,168)
const GROUND_BINS = (2,4,6,9,12)

# The upper triangle is stored by column. For a feature vector x, the
# standard error of its fitted change is the norm of upper*x.
struct GroundActivity
    coefficients::NTuple{7,Float64}
    upper::NTuple{28,Float64}
    function GroundActivity(coefficients,upper)
        length(coefficients)==7 && length(upper)==28 ||
            throw(DimensionMismatch("expected 7 coefficients and 28 triangular entries"))
        b,u = Tuple(Float64.(coefficients)),Tuple(Float64.(upper))
        all(isfinite,b) && all(isfinite,u) && all(i->u[i*(i+1)÷2]>0,1:7) ||
            throw(ArgumentError("invalid second-hour ground fit"))
        new(b,u)
    end
end

"Ground fit for long plasma outages. The first eligible issue is in UTC."
struct GroundModel
    available::DateTime
    rows::Int
    coefficients::NTuple{26,Float64}
    activity::Union{Nothing,GroundActivity}
    checksum::String
    function GroundModel(available::DateTime, rows::Integer, coefficients, activity::Union{Nothing,GroundActivity}=nothing)
        26 <= rows <= typemax(Int) || throw(ArgumentError("insufficient ground rows"))
        length(coefficients)==26 || throw(DimensionMismatch("expected 26 ground coefficients"))
        beta = Tuple(Float64.(coefficients))
        all(isfinite,beta) || throw(ArgumentError("nonfinite ground coefficient"))
        new(available,rows,beta,activity,bytes2hex(sha256(ground_record(available,rows,beta,activity))))
    end
end

function ground_record(available,rows,beta,activity=nothing)
    fields = [isnothing(activity) ? "DstGround1" : "DstGround2",string(available),string(rows),join(beta,',')]
    if !isnothing(activity)
        push!(fields,join(activity.coefficients,','),join(activity.upper,','))
    end
    return join(fields,'\n') * "\n"
end

"Read a versioned and checksummed ground fit produced by the Julia trainer."
function load_ground_model(path::AbstractString)
    isfile(path) && 0<filesize(path)<=4096 || throw(ArgumentError("invalid ground file"))
    lines = readlines(path)
    values(i) = parse.(Float64,split(lines[i],','))
    activity = if length(lines)==7 && first(lines)=="DstGround2"
        GroundActivity(values(5),values(6))
    elseif length(lines)==5 && first(lines)=="DstGround1"
        nothing
    else
        throw(ArgumentError("unexpected ground model format"))
    end
    m = GroundModel(DateTime(lines[2]),parse(Int,lines[3]),values(4),activity)
    m.checksum==lines[end] && join(lines[1:end-1],"\n")*"\n"==ground_record(m.available,m.rows,m.coefficients,m.activity) ||
        throw(ArgumentError("ground checksum mismatch"))
    return m
end

# All features are differences in nT. A gap contributes a neutral difference.
# The cap applies to individual contrasts before the regression.
@inline ground_contrast(x) = isfinite(x) ? clamp(x,-35.,35.) : 0.

function ground_features(h::StormHistory, issue, index, hour)
    1 <= index <= min(fld(issue,5),length(h.index)) && hour == fld(issue,60)-1 ||
        throw(ArgumentError("invalid ground measurement cutoffs"))
    frac = mod(issue,60)/60
    offset(lag) = hour_offset(h,hour-lag,index)
    current = offset(0)
    total = 0.
    count = 0
    past = Vector{Float64}(undef,length(GROUND_LAGS))
    k = 1
    for lag in 1:last(GROUND_LAGS)
        d = offset(lag)
        if isfinite(d)
            total += d
            count += 1
        end
        if lag==GROUND_LAGS[k]
            past[k] = count==0 ? NaN : total/count-current
            k += 1
        end
    end
    # Compare the same clock hours on the last one, three and seven days.
    function daily(days,ahead)
        sum_offset = 0.
        n = 0
        for day in 1:days
            d = offset(24day-ahead)
            if isfinite(d)
                sum_offset += d
                n += 1
            end
        end
        return n==0 ? NaN : sum_offset/n
    end
    cycle = map((1,3,7)) do days
        (1-frac)*daily(days,1) + frac*daily(days,2) - daily(days,0)
    end
    # Two-bin means relative to the newest ten minutes and deviations
    # from the line joining those ten minutes to the same time an hour ago.
    series = IndexReadings(h.index)
    avg(lag) = trailing_mean(series,2,lag,0.34,index)
    now = avg(0)
    recent = map(lag->avg(lag)-now,GROUND_BINS)
    bend = ntuple(j->recent[j]-(GROUND_BINS[j]/12)*recent[end],3)
    step = index > 1 ? series[index]-series[index-1] : NaN
    # A fixed-size tuple lets Julia compile the whole correction in advance.
    fields = (ntuple(j->past[j],length(GROUND_LAGS))...,ntuple(j->frac*past[j],4)...,
              cycle...,bend...,map(x->x*frac,bend)...,step,recent...)
    return map(ground_contrast,fields)
end

@inline function use_ground(level, prediction, sd, ages)
    field,plasma,index,dst = ages
    return iszero(sd) && 0<=field<=10 && plasma>1800 && 0<=index<=10 && 0<=dst<60 &&
           -100f0<Float32(level)<=-50f0 && -100f0<Float32(prediction)<Inf
end

# Root mean square of changes over five minutes and one hour. Missing
# pairs carry no weight. All samples end at or before the index cutoff.
function ground_activity(series, index, level, point)
    1 <= index <= length(series) || throw(ArgumentError("invalid ground index cutoff"))
    function rms(n,lag)
        total = 0.
        count = 0
        for j in index:-1:max(index-n+1,lag+1)
            d = series[j]-series[j-lag]
            if isfinite(d)
                total += d*d
                count += 1
            end
        end
        return iszero(count) ? 0. : sqrt(total/count)
    end
    # Normalize the short changes by 3 nT, hourly changes by 12 nT.
    z = ntuple(6) do j
        n = (12,72,288)[mod1(j,3)]
        min(2., j<=3 ? rms(n,1)/3 : rms(n,12)/12)
    end
    activity = (z[1]+z[2]+z[4]+z[5])/4
    recovery = level*expm1(-2/12) - clamp(point-level,-80.,80.)
    return (z...,(activity-1)*recovery)
end

function activity_change(fit::GroundActivity,x)
    mean = sum(i->x[i]*fit.coefficients[i],1:7)
    variance = 0.
    for i in 1:7
        v = 0.
        for j in i:7
            v += x[j]*fit.upper[j*(j-1)÷2+i]
        end
        variance += v*v
    end
    isfinite(mean) && isfinite(variance) || throw(ArgumentError("nonfinite second-hour correction"))
    return sign(mean)*max(0.,abs(mean)-1.96sqrt(variance))
end

changes_storm_class(old,new) = any(limit->(old<=limit)!=(new<=limit),STORM_LEVELS_NT)

function activity_point!(point,fit::GroundActivity,h,index,level)
    old = point[2]
    # Leave a predicted intensification alone until a severe storm is
    # already measured. Preserve every existing alert classification.
    Float32(level)>-100f0 && Float32(old)<Float32(level) && return false
    x = ground_activity(IndexReadings(h.index),index,level,old)
    new = clamp(old+activity_change(fit,x),LOWEST_DST_NT,HIGHEST_DST_NT)
    changes_storm_class(old,new) && return false
    point[2] = new
    point[end] = min(point[end],new)
    return new!=old
end

function ground_point!(point,model::GroundModel,h::StormHistory,issue,level,sd,ages; plasma_relaxation=false)
    h.origin + Minute(issue) >= model.available || throw(ArgumentError("ground fit is unavailable at this issue"))
    length(point)==TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    use_first = use_ground(level,point[1],sd,ages)
    second = !isnothing(model.activity)
    second && !plasma_relaxation && throw(ArgumentError("second-hour ground model requires plasma relaxation"))
    field,plasma,ix,dst = ages
    use_second = second && iszero(sd) && 0<=field<=10 && plasma>1800 && 0<=ix<=10 &&
                 0<=dst<60 && Float32(level)<=-50f0
    use_first || use_second || return false
    index = fld(issue-ages[3],5)
    hour = fld(issue,60)-1
    index>0 || return false
    # Require a measured start on the Dst scale. A carried or reconstructed
    # level can be finite even when the index has no valid anchor.
    isfinite(storm_level(h,KnownUntil(0,0,index,hour)).level) || return false
    changed = use_second && activity_point!(point,model.activity,h,index,level)
    use_first || return changed
    z = ground_features(h,issue,index,hour)
    delta = sum(j->z[j]*model.coefficients[j],eachindex(z))
    isfinite(delta) || throw(ArgumentError("nonfinite ground correction"))
    candidate = clamp(point[1]+delta,LOWEST_DST_NT,HIGHEST_DST_NT)
    # The two-hour file preserves threshold decisions at both leads.
    # Retain the behavior of earlier one-hour files when replaying them.
    second && changes_storm_class(point[1],candidate) && return changed
    point[1] = candidate
    point[end] = min(point[end],point[1])
    return true
end
