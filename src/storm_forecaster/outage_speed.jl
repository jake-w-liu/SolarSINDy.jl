# Short-range bulk speed during a long plasma outage. Never pass the
# estimates back to the storm model as though the spacecraft measured them.
const ROTATION_BINS = 27 * 24 * STEPS_PER_HOUR
const FAST_WIND_KM_S = 600.0
include("outage_wind.jl")

# The five-day reporting cutoff drops the last speed and the history of
# the strongest field since that speed. Continue this estimate only in
# quiet fields, with a weight that falls linearly to zero by day ten.
function extended_speed(window, h, k, now, cutoff, baseline)
    oldest = max(1, now - 2 * AGE_LIMIT_BINS + 1)
    last = min(cutoff, now - AGE_LIMIT_BINS - 1, bin_count(h))
    last >= oldest || return nothing
    speed, lag = last_value(h.v, last, last - oldest)
    isfinite(speed) || return nothing
    bin = last - lag
    age = now - bin
    prior = KnownUntil(k.field, bin, k.index, k.hour)
    fill_window!(window, h, prior)
    warm = trailing_mean(window.speed, 6)
    isfinite(warm) || return nothing
    weight = (2 * AGE_LIMIT_BINS - age) / AGE_LIMIT_BINS
    return (weight * warm + (1 - weight) * baseline, age * STEP_MINUTES)
end

"""
    forecast_outage_speed(h, issue; known=known_at(issue), window=WindWindow(),
                          extended_memory=false, wind_model=nothing, include_pressure=false)

Experimental hourly mean solar-wind speed at L1 in km/s for hours 1–7.
`issue` is a five-minute boundary in minutes since the history origin.
Return `nothing` outside the intended regime. Speed must have been missing
for at least 48 hours, with Bz at most ten minutes old and at least five
total-field measurements in the preceding hour ending at that Bz sample.

`baseline` is the half-hour mean of the existing speed estimates. For each
lead, `hourly` combines it with a six-hour mean ending one 27-day rotation
before the target hour ends. `source` identifies a blend (`:rotation`),
inadequate history (`:insufficient_history`) or a crossing of 600 km/s
(`:threshold`). In the latter two cases the baseline is retained. Ages are
in minutes, with `plasma_age=nothing` when no speed survives the five-day
search. If supplied, reuse `window` only within one task.

With `extended_memory=true` and a recent hourly field below 15 nT, a
speed between five and ten days old can contribute with linearly fading
weight. In that case `plasma_age` gives its age. The baseline stays fixed.
The source is `:extended_rotation` when the previous rotation also
contributes and `:extended_memory` when it is missing. If the extended
estimate changes the 600 km/s class, retain the default estimate and source.

An optional fit from `load_outage_wind_model(path)` uses the magnetic
profile at issue to adjust speed. It requires a complete vector at the
latest Bz, at least four in each of the preceding two half hours, and
54 of 72 over six hours. Missing coverage leaves the original speed
unchanged. `:magnetic` marks each adjusted hour. The added speed change
tapers to zero between 6 and 15 nT and over one training RMSE below
600 km/s. An increase is limited smoothly to the remaining margin.
Over one training RMSE inside either speed limit, the correction also
fades to zero. A raw proposal outside 250–2500 km/s is rejected. The correction preserves the original fast-wind flags. The fit
identity is in `model_checksum`. Before its first UTC issue it is invalid.
This function never loads a model by default or changes a Dst forecast.

Set `include_pressure=true` with a wind model to request hourly
mean dynamic pressure in nPa. `pressure_npa` gives equal weight to
the direct pressure fit and the 2 nPa reference. All seven raw fitted
values must lie in (0, 5000] nPa. `pressure_npa` is `nothing` if the
request is disabled, field coverage fails or a raw value is out of
range. `pressure_source` distinguishes those cases. Pressure is a
separate estimate. It has no effect on the speed calculation.
"""
function forecast_outage_speed(h::StormHistory, issue::Integer;
                               known::KnownUntil=known_at(issue), window::WindWindow=WindWindow(),
                               extended_memory::Bool=false, wind_model::Union{Nothing,OutageWindModel}=nothing,
                               include_pressure::Bool=false)
    include_pressure && isnothing(wind_model) && throw(ArgumentError("pressure requires an outage wind model"))
    check_history_shape(h)
    0 <= issue <= typemax(Int) && issue % STEP_MINUTES == 0 ||
        throw(ArgumentError("issue must be a nonnegative five-minute boundary"))
    now = Int(issue) ÷ STEP_MINUTES
    now <= bin_count(h) + 2 || return nothing
    k = newest_known(h, known, Int(issue))
    k.field != NO_DATA && now - k.field <= 2 || return nothing
    field = hour_mean(h.b, k.field)
    isfinite(field) || return nothing
    k.plasma == NO_DATA || now - k.plasma >= 48 * STEPS_PER_HOUR || return nothing

    fill_window!(window, h, k)
    baseline = trailing_mean(window.speed, 6)
    isfinite(baseline) || return nothing
    # The last usable plasma bin in k can expire during a long outage.
    # Earlier rotations still have to respect the original receipt cutoff.
    cutoff = min(now, known.plasma)
    extended = if extended_memory && k.plasma == NO_DATA && field < 15.0
        extended_speed(window, h, k, now, cutoff, baseline)
    end
    same_class(v) = (v >= FAST_WIND_KM_S) == (baseline >= FAST_WIND_KM_S)
    function estimate(lead, memory)
        stop = now + lead * STEPS_PER_HOUR - ROTATION_BINS
        width = 6 * STEPS_PER_HOUR
        # Keep the target window fixed. The cutoff limits the samples
        # counted within it, even when its last bin has not arrived.
        previous = trailing_mean(h.v, width, 0, 0.6, stop, cutoff)
        if !isnothing(memory)
            warm = first(memory)
            if isfinite(previous)
                blend = clamp(0.75warm + 0.25previous, SPEED_GUESS_RANGE...)
                same_class(blend) && return blend, :extended_rotation
            elseif same_class(warm)
                return warm, :extended_memory
            end
        end
        isfinite(previous) || return baseline, :insufficient_history
        candidate = clamp(0.75baseline + 0.25previous, SPEED_GUESS_RANGE...)
        same_class(candidate) || return baseline, :threshold
        return candidate, :rotation
    end
    values = ntuple(j->estimate(j,extended), FORECAST_HOURS)
    plasma_age = k.plasma == NO_DATA ? nothing : STEP_MINUTES * (now - k.plasma)
    isnothing(extended) || (plasma_age = last(extended))
    result = (; issue=h.origin + Minute(Int(issue)), field_age=STEP_MINUTES * (now - k.field),
            plasma_age, baseline, hourly=map(first, values), source=map(last, values))
    isnothing(wind_model) && return result
    ordinary = isnothing(extended) ? result :
        (;baseline,plasma_age=nothing,hourly=ntuple(j->first(estimate(j,nothing)),FORECAST_HOURS))
    return apply_outage_wind(h,k,field,ordinary,result,wind_model,include_pressure)
end
