# CDF of the minimum of seven hourly values. Let S denote the sum of
# their CDFs, M the largest of them, and C the reported crossing CDF.
# M ≤ C ≤ min(S,1) at each threshold is necessary but insufficient.
# Every new crossing in (x,y] consumes at least one hourly event there.
# Thus C and S-C must both be nondecreasing.

const CROSSING_PROBS = (.01,.05,.25,.5,.75,.95,.99)

struct CrossingKnot
    level::Float64
    mass::Float64       # S
    raw::Float64        # max(M, separately fitted probability)
    chance::Float64     # C
end

# FastTwoSum with directed rounding. Summing seven probabilities to
# nearest can exceed the exact upper bound, even for equal addends.
@inline function add_probability_bound(a::Float64, b::Float64)
    hi, lo = max(a,b), min(a,b)
    total = hi + lo
    return lo < total-hi ? prevfloat(total) : total
end

function crossing_bounds(p)
    largest = total = 0.0
    for k in 1:FORECAST_HOURS
        largest = max(largest,p[k])
        total = add_probability_bound(total,p[k])
    end
    return largest,total
end

function crossing_grid(d)
    length(d) == TARGET_COUNT || throw(DimensionMismatch("expected seven hours and their minimum"))
    # The reporting grid is fixed for an issue. Inserting a caller's
    # query as an extra knot would make different queries incompatible.
    levels = Float64[STORM_LEVELS_NT...]
    for p in CROSSING_PROBS
        z = normal_quantile(p)
        x = minimum(v -> quantile_at_score(v,z),d)
        isfinite(x) && push!(levels,x)
    end
    sort!(levels)
    knots = CrossingKnot[CrossingKnot(-Inf,0.,0.,0.)]
    sizehint!(knots,length(levels)+2)
    for x in levels
        prev = last(knots)
        x == prev.level && continue
        p = ntuple(k -> probability_below(d[k],x),TARGET_COUNT)
        floor, total = crossing_bounds(p)
        # Monotonicity can be lost to rounding at adjacent thresholds.
        total = max(total,prev.mass)
        raw = max(floor,p[end],prev.raw)
        upper = min(total,prev.chance + (total-prev.mass))
        chance = max(floor,min(raw,upper))
        push!(knots,CrossingKnot(x,total,raw,chance))
    end
    push!(knots,CrossingKnot(Inf,Float64(FORECAST_HOURS),1.,1.))
    return knots
end

function crossing_probability(d, knots, x)
    isnan(x) && throw(DomainError(x,"undefined Dst threshold"))
    x == -Inf && return 0.
    j = findfirst(k -> k.level >= x,knots)
    right = knots[j]
    x == right.level && return right.chance
    left = knots[j-1]
    # Interpolate the raw curve in S. Its slope is nonnegative. Where
    # that slope exceeds one, the incremental bound remains active from
    # the left endpoint. The maximum with M also preserves both bounds.
    p = ntuple(k -> probability_below(d[k],x),FORECAST_HOURS)
    floor, total = crossing_bounds(p)
    span = right.mass - left.mass
    iszero(span) && return left.chance
    delta = clamp(total-left.mass,0.,span)
    raw = left.raw + (delta/span)*(right.raw-left.raw)
    upper = min(total,left.chance+delta,right.chance)
    return max(floor,min(upper,raw))
end

chance_of_lowest(d::Vector{ErrorDistribution}, level::Real) =
    crossing_probability(d,crossing_grid(d),level)

# At each reported quantile the earliest of the original eight values
# is a grid point. The corrected quantile lies between that point and
# the earliest hourly quantile. Bracket the inverse on physical limits.
function lowest_limit(d, limits, p, knots=crossing_grid(d))
    hi = minimum(@view limits[1:FORECAST_HOURS])
    lo = limits[TARGET_COUNT]
    lo >= hi && return hi
    # Preserve a stored knot at equality, including roundoff in
    # the forward normal CDF. A binding projection still moves it.
    c = crossing_probability(d,knots,lo)
    c >= p && return lo
    if p-c <= 8eps() && c == maximum(q->probability_below(q,lo),d)
        return lo
    end
    return invert_crossing(d,knots,p,lo,hi)
end

function invert_crossing(d,knots,p,lo,hi)
    for _ in 1:64
        mid = lo + (hi-lo)/2
        (mid == lo || mid == hi) && break
        if crossing_probability(d,knots,mid) < p
            lo = mid
        else
            hi = mid
        end
    end
    return hi
end

# The controller changes the interval of the *reported* minimum. Scaling
# the fitted eighth curve before projection can move its median or even
# narrow the final range after a miss. Hold the hourly laws fixed here.
struct ControlledCrossing
    knots::Vector{CrossingKnot}
    median::Float64
    median_mass::Float64
    widen::Bool
    left::Float64
    right::Float64
end

# Only the fitted component of the range responds to feedback. Preserve
# the independent variance contributed by the starting observation.
function minimum_width(w, d, sd)
    0 < w < Inf || throw(ArgumentError("the minimum needs a positive finite width"))
    (w == 1 || iszero(sd)) && return w
    own = (quantile_of(d,.95)-quantile_of(d,.05))/(2 * normal_quantile(.95))
    total = hypot(own,sd)
    return hypot(w*(own/total),sd/total)
end

# A straight line through the median in S. Its largest possible
# change on either side is 0.45, the distance to a range endpoint.
# Even if the fitted C has rounded to one, a change in an hourly
# probability can therefore still move a widened upper endpoint.
@inline width_line(total,mass) = .5 + (.45/FORECAST_HOURS)*(total-mass)

function controlled_grid(d, w)
    0 < w < Inf || throw(ArgumentError("the minimum needs a positive finite width"))
    knots = crossing_grid(d)
    w == 1 && return knots
    # Work before clipping the reported values to physical limits.
    nominal(p) = lowest_limit(d,quantile_of.(d,p),p,knots)
    m = nominal(.5)
    _, mass = crossing_bounds(ntuple(i -> probability_below(d[i],m),FORECAST_HOURS))
    function adjustment(p)
        x = m + w*(nominal(p)-m)
        isfinite(x) && (p < .5 ? x < m : x > m) ||
            throw(ArgumentError("the requested minimum range cannot be represented"))
        r = crossing_probability(d,knots,x)
        if w > 1
            # Mix with the line through the median to hit p at x.
            # Its value is strictly between .05 and .95 at finite x.
            _, total = crossing_bounds(ntuple(i -> probability_below(d[i],x),FORECAST_HOURS))
            return clamp((p-r)/(width_line(total,mass)-r),0.,1.)
        end
        # Narrowing by a steeper slope in C could exceed the increment
        # of S. Translate each side and enforce the bound from the median.
        return p < .5 ? min(0.,p-r) : max(0.,p-r)
    end
    return ControlledCrossing(knots,m,mass,w>1,adjustment(.05),adjustment(.95))
end

function crossing_probability(d, g::ControlledCrossing, x)
    c = crossing_probability(d,g.knots,x)
    floor, total = crossing_bounds(ntuple(i -> probability_below(d[i],x),FORECAST_HOURS))
    shift = x < g.median ? g.left : g.right
    if g.widen
        line = width_line(total,g.median_mass)
        moved = c + shift*(line-c)
        value = x < g.median ? max(c,moved) : min(c,moved)
    else
        # At the median S-C equals overlap. To its left C must be at
        # least S-overlap, and to its right at most S-overlap. Both
        # bounds and the translated curve have slopes in [0,1] in S.
        bound = total - max(0.,g.median_mass-.5)
        value = x < g.median ? max(c+shift,bound) : min(c+shift,bound)
    end
    return clamp(value,floor,min(1.,total))
end

function lowest_limit(d, limits, p, g::ControlledCrossing)
    p == .5 && return clamp(g.median,LOWEST_DST_NT,HIGHEST_DST_NT)
    lo = LOWEST_DST_NT
    hi = minimum(@view limits[1:FORECAST_HOURS])
    crossing_probability(d,g,lo) >= p && return lo
    return invert_crossing(d,g,p,lo,hi)
end
