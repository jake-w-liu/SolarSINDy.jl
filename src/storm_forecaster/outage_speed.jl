# Short-range bulk speed during a long plasma outage. Never pass the
# estimates back to the storm model as though the spacecraft measured them.
const ROTATION_BINS = 27 * 24 * STEPS_PER_HOUR
const FAST_WIND_KM_S = 600.0

"""
    forecast_outage_speed(h, issue; known=known_at(issue), window=WindWindow())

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
"""
function forecast_outage_speed(h::StormHistory, issue::Integer;
                               known::KnownUntil=known_at(issue), window::WindWindow=WindWindow())
    check_history_shape(h)
    0 <= issue <= typemax(Int) && issue % STEP_MINUTES == 0 ||
        throw(ArgumentError("issue must be a nonnegative five-minute boundary"))
    now = Int(issue) ÷ STEP_MINUTES
    now <= bin_count(h) + 2 || return nothing
    k = newest_known(h, known, Int(issue))
    k.field != NO_DATA && now - k.field <= 2 || return nothing
    isfinite(hour_mean(h.b, k.field)) || return nothing
    k.plasma == NO_DATA || now - k.plasma >= 48 * STEPS_PER_HOUR || return nothing

    fill_window!(window, h, k)
    baseline = trailing_mean(window.speed, 6)
    isfinite(baseline) || return nothing
    # The last usable plasma bin in k can expire during a long outage.
    # Earlier rotations still have to respect the original receipt cutoff.
    cutoff = min(now, known.plasma)
    function estimate(lead)
        stop = now + lead * STEPS_PER_HOUR - ROTATION_BINS
        width = 6 * STEPS_PER_HOUR
        stop <= cutoff || return baseline, :insufficient_history
        previous = trailing_mean(h.v, width, 0, 0.6, stop, cutoff)
        isfinite(previous) || return baseline, :insufficient_history
        candidate = clamp(0.75baseline + 0.25previous, SPEED_GUESS_RANGE...)
        (candidate >= FAST_WIND_KM_S) == (baseline >= FAST_WIND_KM_S) ||
            return baseline, :threshold
        return candidate, :rotation
    end
    values = ntuple(estimate, FORECAST_HOURS)
    plasma_age = k.plasma == NO_DATA ? nothing : STEP_MINUTES * (now - k.plasma)
    return (; issue=h.origin + Minute(Int(issue)), field_age=STEP_MINUTES * (now - k.field),
            plasma_age, baseline, hourly=map(first, values), source=map(last, values))
end
