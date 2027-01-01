# From a few quantiles to a full distribution of the forecast error, and from there to ranges and odds.

# The published quantile grid belongs to the fitted model. Keep the
# exact normal scores from the Julia 1.13.5, SpecialFunctions 2.9.2
# calibration. Recomputing the outer scores with a different compiler
# can move a tied observation across a decision threshold.
const CALIBRATION_SCORES = (
    (.01,-2.326347874040846), (.05,-1.6448536269514729),
    (.10,-1.2815515655446004), (.20,-0.8416212335729143),
    (.25,-0.6744897501960818), (.30,-0.5244005127080408),
    (.50,-0.0), (.75,0.6744897501960818), (.95,1.6448536269514717),
    (.99,2.326347874040846), (.999,3.090232306167818))

"Standard normal quantile for a probability strictly between zero and one."
function normal_quantile(p::Float64)
    0 < p < 1 || throw(DomainError(p, "a probability between 0 and 1 is needed"))
    for (probability,score) in CALIBRATION_SCORES
        p == probability && return score
    end
    # Acklam's approximation seeds one Newton step. Around the median
    # integrate from zero to preserve small offsets. In the tail invert
    # the log probability, whose derivative is the inverse Mills ratio.
    u = min(p,1-p)
    x = -initial_lower_quantile(u)
    if x < 2
        x += (abs(p-0.5)-central_mass(x)) * sqrt(2pi) * exp(x*x/2)
    else
        r = inverse_mills(x)
        x += (-x*x/2 - log(sqrt(2pi)*r) - log(u))/r
    end
    return p < 0.5 ? -x : x
end

function initial_lower_quantile(p)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < 0.02425
        q = sqrt(-2log(p))
        return evalpoly(q, reverse(c)) / evalpoly(q, (1.0, d[4], d[3], d[2], d[1]))
    end
    q = p - 0.5; r = q * q
    return evalpoly(r, reverse(a)) * q / evalpoly(r, (1.0, b[5], b[4], b[3], b[2], b[1]))
end

function central_mass(x)
    term = x
    total = x
    k = 1
    while abs(term) > 1e-17 * abs(total) && k < 200
        term *= x * x / (2k+1)
        total += term
        k += 1
    end
    return total * exp(-x*x/2)/sqrt(2pi)
end

function inverse_mills(x)
    f = 0.
    for k in (x < 3 ? 128 : 60):-1:1
        f = k / (x+f)
    end
    return x+f
end

"Standard normal distribution function (continued fraction in the tails, series near the centre)."
function normal_probability(z::Real)
    z = Float64(z)
    isnan(z) && return NaN
    x = abs(z)
    # Mills' bound exp(-x²/2)/(x*sqrt(2π)) is below half the
    # smallest positive Float64 at 39. At 38 the tail still spans
    # millions of representable values.
    x >= 39 && return z > 0 ? 1.0 : 0.0
    if x < 2
        upper = 0.5 - central_mass(x)
    else
        r = inverse_mills(x)
        if x >= 37
            # Round into the subnormal range only at the last product.
            # Recover the exponent lost in squaring the argument.
            square = x*x
            residual = fma(x,x,-square)
            root = exp(-square/4)
            upper = root * (root * exp(-residual/2) / (sqrt(2pi)*r))
        else
            upper = exp(-x * x / 2) / sqrt(2pi) / r
        end
    end
    return z > 0 ? 1 - upper : upper
end

"""
    ErrorDistribution(scores, values, tail; lower_slope=nothing)

Distribution given by increasing `values` at the normal scores `scores`. Between the points the value is a
linear function of the normal score. Beyond the outermost points the slope of the outermost interval is
kept and grows by the factor `1 + tail * distance`, so that the tails are heavier than those of a normal
distribution. An explicit `lower_slope` retains the original lower tail when
calibrating the interior quantiles above the unchanged first knot. The
constructor copies both input vectors so the caller can reuse its buffers.
"""
struct ErrorDistribution
    scores::Vector{Float64}
    values::Vector{Float64}
    tail::Float64
    lower_slope::Float64
    function ErrorDistribution(scores, values, tail; lower_slope=nothing)
        s = Vector{Float64}(scores)
        v = Vector{Float64}(values)
        t = Float64(tail)
        length(s) == length(v) >= 2 && isfinite(t) && t >= 0 ||
            throw(ArgumentError("a distribution needs paired quantiles and a finite nonnegative tail"))
        # Check in nT, after the shift and stretch. Positive widths can
        # still round adjacent knots to the same Float64.
        for i in 2:length(s)
            step = s[i] - s[i-1]
            slope = (v[i] - v[i-1]) / step
            0 < step < Inf && 0 < slope < Inf ||
                throw(ArgumentError("distribution knots must increase with finite positive slopes"))
        end
        left = isnothing(lower_slope) ? (v[2]-v[1])/(s[2]-s[1]) : Float64(lower_slope)
        0 < left < Inf || throw(ArgumentError("invalid lower-tail slope"))
        return new(s, v, t, left)
    end
end

"The distribution stretched around its median as if an independent error with the standard deviation `sd` were added."
function with_added_error(d::ErrorDistribution, sd::Real)
    isfinite(sd) && sd >= 0 || throw(ArgumentError("invalid additional standard error"))
    iszero(sd) && return d
    own = (quantile_of(d, 0.95) - quantile_of(d, 0.05)) / (2 * normal_quantile(0.95)); middle = quantile_of(d, 0.5)
    0 < own < Inf || throw(ArgumentError("cannot stretch an unrepresentable uncertainty range"))
    scale = hypot(1., sd / own)
    revised = middle .+ scale .* (d.values .- middle)
    # Keep the original rounding for a tail defined by the first two
    # knots. A separately calibrated tail scales with the same factor
    # as the rest of the curve, independent of those interior values.
    first_slope = (d.values[2]-d.values[1]) / (d.scores[2]-d.scores[1])
    lower_slope = d.lower_slope == first_slope ? nothing : scale * d.lower_slope
    return ErrorDistribution(d.scores, revised, d.tail; lower_slope)
end

"Value that is not exceeded with probability `p`."
quantile_of(d::ErrorDistribution, p::Real) = quantile_at_score(d,normal_quantile(Float64(p)))

# Use the same normal-score convention that produced the knots. In particular,
# a query at an existing knot must reproduce its value for inclusive alerts.
function quantile_at_score(d::ErrorDistribution, z::Float64)
    s = d.scores; v = d.values; n = length(s)
    if z <= s[1]
        w = s[1] - z; return v[1] - d.lower_slope * w * (1 + d.tail * w)
    elseif z >= s[n]
        w = z - s[n]; return v[n] + (v[n] - v[n-1]) / (s[n] - s[n-1]) * w * (1 + d.tail * w)
    end
    # Use numeric order. The trained median is -0.0, and an input
    # grid may store +0.0 at the same knot.
    isnan(z) && return NaN
    k = searchsortedlast(s, z; lt=(<))
    return v[k] + (z - s[k]) / (s[k+1] - s[k]) * (v[k+1] - v[k])
end

"Probability of a value at or below `x`."
function probability_below(d::ErrorDistribution, x::Real)
    s = d.scores; v = d.values; n = length(s)
    # Invert r = w + tail*w^2 without subtracting two nearly equal numbers
    # when the tail is close to linear or x is near an outer quantile.
    function outer(boundary, slope)
        distance = abs(x - boundary)
        r = distance / slope
        if isfinite(r)
            d.tail == 0 && return r
            product = d.tail * r
            isfinite(product) && return r / (0.5 + sqrt(0.25 + product))
        elseif !isfinite(x)
            return r
        end
        # The distance, its ratio to the slope or the product can
        # overflow even when the solution is finite. Express the
        # same root in units of the square root of the distance.
        root = isfinite(distance) ? sqrt(distance) : sqrt(2.) * sqrt(abs(x/2 - boundary/2))
        half = slope / (2root)
        return root / (half + hypot(half, sqrt(slope) * sqrt(d.tail)))
    end
    if x <= v[1]
        return normal_probability(s[1] - outer(v[1], d.lower_slope))
    elseif x >= v[n]
        return normal_probability(s[n] + outer(v[n], (v[n] - v[n-1]) / (s[n] - s[n-1])))
    end
    isnan(x) && return NaN
    k = searchsortedlast(v, x; lt=(<))
    return normal_probability(s[k] + (x - v[k]) / (v[k+1] - v[k]) * (s[k+1] - s[k]))
end
