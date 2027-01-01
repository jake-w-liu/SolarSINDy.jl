# Dst is a lower-tail index. Pair first, then sort once by predicted Dst.
# Every event threshold uses these same pairs.
function _dst_sample(x, label)
    x isa Real && !(x isa Bool) && isfinite(x) && isfinite(Float64(x)) &&
        (iszero(x) || !iszero(Float64(x))) ||
        throw(ArgumentError("$label must be a finite real value in the Float64 range"))
    return x
end

function _dst_pairs(predicted, observed, levels)
    length(predicted) == length(observed) ||
        throw(DimensionMismatch("Dst forecasts and observations must have equal length"))
    levels isa Union{Tuple,AbstractVector} && !isempty(levels) ||
        throw(ArgumentError("provide at least one Dst threshold in nT"))
    limits = [_dst_sample(t, "Dst threshold") for t in levels]
    allunique(_metric_exact.(limits)) || throw(ArgumentError("duplicate Dst threshold"))
    valid = Int[]
    sizehint!(valid, length(predicted))
    binary = all(t -> Float64(t) == t, limits)
    for (i, (x, y)) in enumerate(zip(predicted, observed))
        _dst_sample(x, "Dst forecast")
        (ismissing(y) || (y isa AbstractFloat && isnan(y))) && continue
        _dst_sample(y, "Dst observation")
        binary &= (x == Float64(x) && y == Float64(y))
        push!(valid, i)
    end
    isempty(valid) && throw(ArgumentError("no Dst observations available for verification"))
    # Work by position, including vectors with different index origins.
    copy_pairs(a, f) = [f(a[firstindex(a) + i - 1]) for i in valid]
    convert_value = binary ? Float64 : _metric_exact
    return copy_pairs(predicted, convert_value), copy_pairs(observed, convert_value), limits
end

function _dst_linear_exact(x, y)
    # Re-evaluate cancellations on the original pairs. No rounding mode
    # or BigFloat precision change is needed.
    n = length(x)
    sx = sy = sxy = syy = zero(Rational{BigInt})
    for i in eachindex(x, y)
        a, b = _metric_exact(x[i]), _metric_exact(y[i])
        sx += a
        sy += b
        sxy += a*b
        syy += b*b
    end
    bias = _performance_float((sx - sy) / n)
    denom = n*syy - sy^2
    iszero(denom) && return (;mean_error=bias, intercept=missing, slope=missing)
    slope = (n*sxy - sx*sy) / denom
    return (;mean_error=bias, intercept=_performance_float((sx - slope*sy) / n),
            slope=_performance_float(slope))
end

function _dst_linear(x, y)
    eltype(x) === Float64 || return _dst_linear_exact(x, y)
    # Ordinary least squares, predicted = intercept + slope * observed.
    # Subtract an anchor before centering in the shared metric kernel.
    a, sx = _metric_centered("Dst forecast", x)
    b, sy = _metric_centered("Dst observation", y)
    spread = maximum(abs, b)
    residual = _metric_differences("Dst mean error", x, y)
    bias = _stable_mean(residual)
    scale = maximum(abs, residual)
    if iszero(scale)
        return iszero(spread) ? (;mean_error=0.0, intercept=missing, slope=missing) :
            (;mean_error=0.0, intercept=0.0, slope=1.0)
    end
    tol = sqrt(eps(Float64))
    if abs(bias) <= tol*scale || sx != 1 || sy != 1
        return _dst_linear_exact(x, y)
    end
    iszero(spread) && return (;mean_error=bias, intercept=missing, slope=missing)
    peak = maximum(abs, a)
    iszero(peak) && return (;mean_error=bias, intercept=first(x), slope=0.0)
    a ./= peak
    b ./= spread
    slope = (dot(a, b) / dot(b, b)) * (peak / spread)
    xbar, ybar = _stable_mean(x), _stable_mean(y)
    offset = fma(-slope, ybar, xbar)
    if !isfinite(offset) || !isfinite(slope) ||
            abs(offset) <= tol*max(abs(xbar), abs(slope*ybar)) ||
            abs(slope) <= tol*(peak / spread)
        return _dst_linear_exact(x, y)
    end
    return (;mean_error=bias, intercept=offset, slope)
end

_dst_ratio(num, den) = iszero(den) ? missing : num / den

function _dst_event(x, y, order, level, curves)
    cutoff = eltype(x) === Float64 ? Float64(level) : _metric_exact(level)
    positive = count(<=(cutoff), y)
    negative = length(y) - positive
    hits = alarms = 0
    before_hits = before_alarms = 0
    twice_area = Int128(0)
    roc = curves ? NamedTuple[] : nothing
    point(t, h, f) = (;threshold=t, hits=h, false_alarms=f,
        detection=_dst_ratio(h, positive), false_detection=_dst_ratio(f, negative))
    curves && push!(roc, point(missing, 0, 0))
    i = 1
    while i <= length(order)
        t = x[order[i]]
        first = i
        events = 0
        while i <= length(order) && x[order[i]] == t
            events += y[order[i]] <= cutoff
            i += 1
        end
        non_events = i - first - events
        # Each non-event pairs with every earlier event and half of
        # the equally ranked events. Keep the doubled area integral.
        twice_area += (2 * Int128(before_hits) + events) * non_events
        before_hits += events
        before_alarms += non_events
        if t <= cutoff
            hits, alarms = before_hits, before_alarms
        end
        curves && push!(roc, point(t, before_hits, before_alarms))
    end
    misses, quiet = positive - hits, negative - alarms
    h, m, f, c = Int128.((hits, misses, alarms, quiet))
    cross = h*c - m*f
    return (;level, hits, misses, false_alarms=alarms, correct_negatives=quiet,
        detection=_dst_ratio(h, h+m), false_detection=_dst_ratio(f, f+c),
        false_alarm_ratio=_dst_ratio(f, h+f), frequency_bias=_dst_ratio(h+f, h+m),
        threat_score=_dst_ratio(h, h+m+f), true_skill=_dst_ratio(cross, (h+m)*(f+c)),
        heidke_skill=_dst_ratio(2cross, (h+m)*(m+c)+(h+f)*(f+c)),
        roc_auc=_dst_ratio(twice_area, 2*(h+m)*(f+c)), roc)
end

"""
    dst_verification(predicted, observed; levels=StormForecaster.STORM_LEVELS_NT, curves=false)

Verify paired Dst point forecasts in nT at one lead. Supply one value per
issue in the same order. An observation of `missing` or `NaN` contributes to
`unavailable` and never counts as quiet. All forecasts must be finite, even
where the observation is unavailable. At least one observation is required.

The result reports the valid count `n`, errors, correlation, prediction
efficiency, and the least-squares fit of forecast on observation. The mean
error is forecast minus observation. Undefined statistics are `missing`.
A constant observation series has no identifiable slope or intercept.

Each entry of `events` counts a storm at or below the given level. Detection
is the fraction of events forecast. False detection divides false alarms by
all observed non-events, while the false alarm ratio divides them by all
warnings. Frequency bias is warnings divided by observed events. Thresholds
count individual forecast pairs, so a long storm can contribute many times.

For each fixed observed level, `roc_auc` is the probability that the predicted
Dst for a random event is lower than for a random non-event, with half credit
for ties. With `curves=true`, `roc` starts with no warnings (a missing
threshold), then includes every distinct forecast threshold in ascending
order. The curve is `nothing` by default. Neither rate is imputed when its
denominator is zero. The fit and categorical statistics follow
[Liemohn et al. (2018)](https://doi.org/10.1029/2018SW002067).

# Examples

```jldoctest
julia> v = dst_verification([-110., -80., -60.], [-120., -90., NaN]; levels=(-100.,));

julia> (v.n, v.unavailable, only(v.events).hits, only(v.events).roc_auc)
(2, 1, 1, 1.0)
```
"""
function dst_verification(predicted::AbstractVector, observed::AbstractVector;
                          levels=StormForecaster.STORM_LEVELS_NT, curves::Bool=false)
    x, y, limits = _dst_pairs(predicted, observed, levels)
    order = sortperm(x)
    fit = _dst_linear(x, y)
    r = correlation(x, y)
    pe = prediction_efficiency(x, y)
    events = [_dst_event(x, y, order, t, curves) for t in limits]
    return (;n=length(y), unavailable=length(observed)-length(y), fit...,
        rmse=rmse(x, y), mae=mae(x, y), correlation=isnan(r) ? missing : r,
        prediction_efficiency=isnan(pe) ? missing : pe, events)
end
