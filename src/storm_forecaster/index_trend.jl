# Lost minute index and a delayed hourly Dst. The initial level includes
# the equation's continuation from the newest available observation.
const INDEX_TREND_AVAILABLE = DateTime(2014)
const INDEX_TREND_FIELDS = ("equation_error_1","dst_change_3")
index_trend_columns(names) = map(k->only(findall(==(k),names)),INDEX_TREND_FIELDS)
const INDEX_TREND_COLUMNS = Base.OncePerProcess(() -> index_trend_columns(last(input_name_lists())))

# The most recent hourly observation and a level three hours before
# issue have different clocks. Compare their directions, not magnitudes.
# err is measured minus modeled over the last *observed* hour. change
# includes the estimated continuation up to issue when Dst is delayed.
function index_trend_point!(point,equation,level,ages,err,change)
    length(point)==TARGET_COUNT && length(equation)>=FORECAST_HOURS ||
        throw(DimensionMismatch("expected eight points and seven hourly equation values"))
    index_gap_start(level,ages) || return false
    start = Float64(Float32(level))
    e = Float64(Float32(err))
    d = Float64(Float32(change))
    all(isfinite,point) && all(isfinite,equation) && isfinite(start) && !isinf(e) && !isinf(d) ||
        throw(ArgumentError("invalid inputs for the minute-index trend"))
    # A single hour of passive recovery limits the trend before decay.
    scale = -start/7.7
    drift = e*d>0 ? clamp(d/3,-scale,scale) : 0.
    r(j) = point[j]-equation[j]
    moved = false
    for h in 5:6
        # Neither chord uses the two leads being changed. Both preserve
        # a linear residual while leaving curvature of the equation intact.
        chord(j) = ((7-h)*r(j)+(h-j)*r(7))/(7-j)
        local_fit = chord(4)
        smooth = local_fit + (chord(3)-local_fit)/(h-2)
        # Discount for the age of the observation and the lead to the
        # target midpoint. Hour six already has the index-gap adjustment.
        elapsed = h-0.5+ages[4]/60
        weight = h==5 ? 1. : 0.5
        delta = weight*((smooth-r(h))/2 + drift*exp(-elapsed/7.7)/4)
        old = point[h]
        next = clamp(old+delta,LOWEST_DST_NT,HIGHEST_DST_NT)
        (next==old || changes_warning_class(old,next)) && continue
        point[h] = next
        point[end] = min(point[end],next)
        moved = true
    end
    return moved
end
