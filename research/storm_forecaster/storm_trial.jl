# Independent scalar implementation of the development trial. Include after
# StormForecaster.jl. All input ages are in minutes, as in StormForecast.ages.
# No service or state file is changed by this experiment.
module StormTrial
import ..StormForecaster as SF

struct Start
    level::Float64
    driver::Float64
    error::Float64
    ages::NTuple{4,Int}
end

quiet(s::Start) = s.level > -30 && s.driver < 2 && s.error > 0 && s.ages[1] <= 10 && s.ages[3] <= 10

"""
Corrections, in nT, from at most 90 previous days. `past` maps full issue
hours to the seven errors (observation minus original forecast) from quiet
station estimates. Use NaN for unresolved outcomes. Do not include revised
forecasts, between-hour forecasts or artificial outages in this history.
`arrived` is the last page arrival in minutes. A station estimate may be
current even when the page needed to settle past errors is several days old.
"""
function correction(past, minute::Integer, s::Start, arrived::Integer, received::Bool)
    arrived <= minute || throw(ArgumentError("page arrived after the issue"))
    result = zeros(7)
    quiet(s) || return result
    h, m = fldmod(minute, 60)
    for (hour, weight) in ((h, (60-m)/60), (h+1, m/60))
        weight == 0 && continue
        total, count = zeros(7), fill(30, 7)
        for day in 1:90
            residual = get(past, hour-24day, nothing)
            isnothing(residual) && continue
            length(residual) == 7 || throw(DimensionMismatch("expected seven past errors"))
            for j in 1:7
                60*(hour-24day+j-1) + (received ? 125 : 60) <= arrived || continue
                isfinite(residual[j]) || continue
                total[j] += clamp(residual[j], -15., 15.)
                count[j] += 1
            end
        end
        result .+= weight .* total ./ count
    end
    return result
end

"Seven hourly forecasts and their expected minimum, all in nT."
function points(s::Start, base, last, obrien, bias)
    length(base) == 8 && length(obrien) == length(bias) == 7 ||
        throw(DimensionMismatch("expected eight point estimates and seven hourly inputs"))
    all(isfinite, base) && isfinite(last) && all(isfinite, obrien) && all(isfinite, bias) ||
        throw(ArgumentError("nonfinite trial inputs"))
    f, plasma, ix, dst = s.ages
    out = Float64.(base)
    quiet_share = (1 + clamp((base[8]+30)/30, 0., 1.))/2
    out[1:7] .+= quiet_share .* bias
    if f > 420 && ix <= 10 && s.error > 0
        out[1] = (base[1] + last)/2
    end
    wind = s.driver >= 2 && s.error > 0
    lost = ix == 7200 && dst <= 1440 && s.level <= -50
    if max(f, plasma) <= 10 && s.level > -100 && (wind || lost)
        for h in 2:7
            w = (h-1)/(lost && obrien[h] >= s.level ? 24 : 12)
            # Preserve equality at a storm threshold when both forecasts agree.
            out[h] += w*(obrien[h]-base[h])
        end
    end
    clamp!(out, -2000., 100.)
    out[8] = minimum(out)
    return out
end

"Additional margin in nT at the upper 95th percentile of the first hour."
function upper_margin(s::Start, median::Real)
    f, plasma, ix, dst = s.ages
    return 60 < min(ix, dst) <= 1440 && ix < 7200 && min(f, plasma) <= 5 &&
           s.error > 0 && median > -30 ? 1.0 : 0.0
end

const ADAPTIVE_INPUTS = ("p_15", "p_30b", "p_60b", "offset", "mean_offset")
const GRID = (-2.3263478740408408, -1.6448536269514722, -0.6744897501960817, 0.,
               0.6744897501960817, 1.6448536269514722, 2.3263478740408408)

# A positive lag carries a shift of the median. With zero lag, only the
# upper side can change, by the indicated margin at the 95th percentile.
function first_range(s::Start, median, offset, mean_offset; adaptive::Bool)
    _, _, index, dst = s.ages
    hours = fld(dst, 60)
    if adaptive && iszero(s.error) && 0 <= index <= 10 && hours >= 1
        lag = min(hours, 6)
        drift = isfinite(offset) && isfinite(mean_offset) ? (mean_offset-offset)*(lag-1)/10 : 0.
        return lag, drift
    end
    return 0, upper_margin(s, median)
end

function lag_knot(value, median, k, lag, drift)
    width = hypot(value-median, GRID[k]*sqrt(lag))
    return median + drift + sign(GRID[k])*width
end

"""
Apply the optional pressure and late-Dst trial after `points`. Supply the original
seven-by-eight quantile matrix in nT. Return points and the seven first-hour
quantiles, including the original upper margin. Ages are minutes. The three
pressure inputs are means of sqrt(nPa), then two offsets in nT.
"""
function adaptive(s::Start, point, q, obrien, measurements)
    length(point) == 8 && size(q) == (7, 8) && length(obrien) == 7 && length(measurements) == 5 ||
        throw(DimensionMismatch("unexpected adaptive trial dimensions"))
    all(isfinite, point) && all(isfinite, q) && all(isfinite, obrien) &&
        all(>(0), diff(q; dims=1)) || throw(ArgumentError("invalid adaptive trial input"))
    out, first = Float64.(point), Float64.(q[:, 1])
    field, plasma, _, _ = s.ages
    r1, r2, r3, offset, mean_offset = Float64.(measurements)
    lag, shift = first_range(s, q[4, 1], offset, mean_offset; adaptive=true)
    if lag > 0
        for h in 1:7
            share = s.level > -50 ? clamp((-50-out[h])/100, 0., .5) : 0.
            out[h] += share*(obrien[h]-out[h]) + shift*(13-h)/12
            first[h] = lag_knot(q[h, 1], q[4, 1], h, lag, shift)
        end
    elseif !iszero(shift)
        for k in 5:7
            first[k] += shift*(q[k, 1]-q[4, 1])/(q[6, 1]-q[4, 1])
        end
    end
    if s.level <= -50 && s.driver >= 2 && 0 <= field <= 10 && 0 <= plasma <= 10 &&
       (isnan(s.error) || Float32(s.error) <= SF.STATION_PRESSURE_MAX_ERROR_NT) &&
       all(x -> isfinite(x) && x >= 0, (r1, r2, r3))
        pressure = ((r1+r2+2r3)/4)^2
        ref = SF.PRESSURE_REFERENCE_NPA
        weight = (pressure^2-ref^2)/(pressure^2+ref^2)
        for h in 5:7
            scale = (q[4, h]-q[2, h])/GRID[6]
            z = (-100-q[4, h])/scale
            out[h] -= (h-4)/3 * weight * scale * exp(-z*z/2)/sqrt(2pi)
        end
    end
    all(isfinite, out) && all(isfinite, first) && all(>(0), diff(first)) ||
        throw(ArgumentError("invalid adaptive forecast or collapsed quantiles"))
    clamp!(out, SF.LOWEST_DST_NT, SF.HIGHEST_DST_NT)
    out[end] = minimum(out)
    return out, first
end

# Reproduce the original severity-mixture experiment, including its
# one-sided rule for the minimum. Operational forecasts and the default
# and recovery replays bound the chance on both sides.
historical_minimum(d, x) = maximum(v -> SF.probability_below(v,x),d)

"Historical severity mixture with Burton's seven predicted-wind forecasts in nT."
function chance(distributions, burton, x::Real; weight::Real=2/3)
    0 <= weight <= 1 || throw(ArgumentError("invalid probability weight"))
    length(distributions) == 8 && length(burton) == 7 ||
        throw(DimensionMismatch("expected eight distributions and seven Burton forecasts"))
    all(isfinite, burton) && isfinite(x) || throw(ArgumentError("nonfinite trial input"))
    cdf(z) = historical_minimum(distributions,z)
    raw = cdf(x)
    -200 < x < -50 && weight > 0 || return raw
    d = distributions[end]
    shift = SF.quantile_of(d, 0.5) - minimum(burton)
    shifted(z) = SF.probability_below(d, z + shift)
    a, b = shifted(-200.), shifted(-50.)
    b > a || return raw
    mass = (shifted(x)-a)/(b-a)
    lower, upper = cdf(-200.), cdf(-50.)
    physics = lower + mass*(upper-lower)
    floor = maximum(SF.probability_below(distributions[j], x) for j in 1:7)
    # Preserve the original arithmetic for the original development weight.
    mixture = weight == 2/3 ? (raw + 2physics)/3 : raw + weight*(physics-raw)
    return max(floor, clamp(mixture, lower, upper))
end

end
