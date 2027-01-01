# A fresh ground trend can still reveal an error in the extrapolated
# wind. Here the clock is the receipt cutoff, not the most recent
# finite sample. A missing reading in an up-to-date feed is insufficient.
const GROUND_DECLINE_AVAILABLE = DateTime(2014)
const GROUND_DECLINE_FIELDS = ("index_change_15","index_change_30","index_change_60",
                               "equation_error_1","equation_error_3")
ground_decline_columns(names) = map(k->only(findall(==(k),names)),GROUND_DECLINE_FIELDS)
const GROUND_DECLINE_COLUMNS = Base.OncePerProcess(() -> ground_decline_columns(last(input_name_lists())))

function ground_decline_start(issue,limits::KnownUntil,ages,sd)
    field,plasma,index,dst = ages
    0<=min(field,plasma) && max(field,plasma)>10 && 0<=index<=10 && 0<=dst<60 || return false
    iszero(sd) || supported_station_error(sd) || return false
    return issue>=30 && min(limits.field,limits.plasma)<=fld(issue-30,STEP_MINUTES)
end

# Linear Dst(t) = start + g*t has first hourly mean start + g/2.
# Use three finite differences of the ten-minute index mean, in nT/h.
# The one-hour hindcast error divided by one hour must agree in sign.
function ground_decline_rate(level,first_hour,changes)
    start = Float64(Float32(level))
    isfinite(start) && isfinite(first_hour) && first_hour<start || return 0.
    a,b,c,e1,e3 = map(x->Float64(Float32(x)),changes)
    all(isfinite,(a,b,c,e1,e3)) && max(a,b,c,e1)<0 || return 0.
    short,medium = 4a,2b
    slope = clamp(c,min(short,medium),max(short,medium))
    return clamp(max(e1,slope-2*(first_hour-start)),-30.,0.)
end

# Hourly mean of the solution of u' = exp(-t) - u/7.7, u(0)=0,
# with time in hours. The weights are the common nonnegative part
# of the two historical fits. See test/check_ground_decline.jl.
function ground_decline_response(h)
    integral(tau) = tau*exp(-(h-1)/tau)*(-expm1(-1/tau))
    return (integral(7.7)-integral(1.))/(1-1/7.7)
end
const GROUND_DECLINE_WEIGHTS = (0.27617106452553936,0.08936446424571017,0.0615364539550841)
const GROUND_DECLINE_GAIN = ntuple(h->GROUND_DECLINE_WEIGHTS[h]*ground_decline_response(h),3)

function ground_decline_point!(point,level,changes)
    Base.require_one_based_indexing(point)
    length(point)==TARGET_COUNT && length(changes)==5 ||
        throw(DimensionMismatch("expected eight Dst points and five ground inputs"))
    all(isfinite,point) || throw(ArgumentError("nonfinite Dst estimates"))
    rate = ground_decline_rate(level,point[1],changes)
    iszero(rate) && return false
    moved = false
    for h in eachindex(GROUND_DECLINE_GAIN)
        old = point[h]
        y = oftype(old,clamp(old+rate*GROUND_DECLINE_GAIN[h],LOWEST_DST_NT,HIGHEST_DST_NT))
        (y>=old || changes_warning_class(old,y)) && continue
        point[h] = y
        point[end] = min(point[end],y)
        moved = true
    end
    return moved
end
