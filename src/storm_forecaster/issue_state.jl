# Everything the forecaster derives from the history before the learned parts are applied.

const RECENT_RUN_HOURS = (1, 3)

"Working space for one issue; reuse it for many issues, one for each task."
struct Workspace
    window::WindWindow
    runs::CoreRuns
    hours::Vector{Float64}        # predicted driving in the seven hours after the newest measurement [mV/m]
    pressures::Vector{Float64}    # predicted pressure in these hours [nPa]
    back_field::Vector{Float64}
    back_pressure::Vector{Float64}
    second::Vector{Float64}       # index of the second equation in the seven hours and its lowest hour [nT]
    zero::Vector{Float64}         # zero level of the index in the seven hours [nT]
    moments::Matrix{Float64}
    wind_inputs::InputWriter
    inputs::InputWriter
end
Workspace(wind_inputs::InputWriter, inputs::InputWriter) = Workspace(WindWindow(), CoreRuns(), fill(NaN, FORECAST_HOURS), fill(NaN, FORECAST_HOURS), Float64[], Float64[], fill(NaN, FORECAST_HOURS + 1), zeros(FORECAST_HOURS), zeros(5, 6), wind_inputs, inputs)
Workspace() = Workspace(InputWriter(512), InputWriter(512))

struct IssueState
    issue::Int                    # minutes after the origin of the history
    limits::KnownUntil            # what could be known at the time of issue
    known::KnownUntil             # the newest values that exist within these limits
    now::PresentWind
    storm::StormLevel
    level::Float64                # start value [nT]
    zero::ZeroLevel               # zero level of the last two weeks
    slow::Float64                 # slow part of the ring current at the time of issue
    size::Float64                 # V*B of the newest wind [mV/m]
    clock::ClockInputs
end

"""
Runs the equation from `level` over the wind that arrived between `from` and `to` steps before the issue. Where the wind is not known yet
because the newest measurement is too old, it goes back to its ordinary value. Returns the index at the end and the energy input.
"""
function run_recent!(ws::Workspace, q::StormEquation, wind_run::WindRun, limits::KnownUntil, now::PresentWind, zero::ZeroLevel, issue::Int, from::Int, to::Int, level::Union{Float64,Nothing})
    w = ws.window; steps = from - to; resize!(ws.back_field, steps); resize!(ws.back_pressure, steps)
    @inbounds for k in 1:steps
        i = now.first_step - from + k - 1
        if i > WINDOW_BINS
            ws.back_field[k] = continued(:relaxing, now.driver, wind_age(i), NO_PRESSURES); ws.back_pressure[k] = later_pressure(now.pressure, wind_age(i), false, NO_PRESSURES)
        else
            e = i >= 1 ? w.driver[i] : NaN; p = i >= 1 ? w.pressure[i] : NaN
            ws.back_field[k] = isfinite(e) ? e : now.driver; ws.back_pressure[k] = isfinite(p) ? p : now.pressure
        end
    end
    last = min(now.first_step - from - 1, WINDOW_BINS)
    before = last >= 1 ? trailing_mean(w.pressure, 6, 0, 0.34, last) : NaN
    isfinite(before) || (before = now.pressure)
    slow = slow_at(wind_run, limits, fld(issue, 5) - now.travel_steps - from)
    # With no observation the fast current starts at zero. Add the same
    # boundary pressure that run_back subtracts when splitting the level.
    initial = isnothing(level) ? pressure_level(q,before) + slow : level - zero_at(zero, issue - 5from)
    value, energy = run_back(q, ws.back_field, ws.back_pressure, initial, before, slow)
    return value + zero_at(zero, issue - 5to), energy
end

const FRESH_INDEX_STEPS = 2
const CARRY_LIMIT_STEPS = 288

"Steps between the middle of clock hour `hour` and the issue."
steps_since(hour::Integer, issue::Integer) = max(fld(issue - 60hour - 30, 5), 1)

# The hourly mean is centered half an hour before its reporting time.
# Use the same source selection for the point and its error.
function level_source(issue::Integer, known::KnownUntil, storm::StormLevel, has_dst::Bool)
    index_steps = isfinite(storm.level) ? fld(issue, 5) - known.index : typemax(Int)
    index_steps <= FRESH_INDEX_STEPS && return :index, 0
    dst_steps = has_dst ? steps_since(known.hour, issue) : typemax(Int)
    index_steps <= min(dst_steps, CARRY_LIMIT_STEPS) && return :index, index_steps
    return dst_steps <= CARRY_LIMIT_STEPS ? (:dst, dst_steps) : (:wind, CARRY_LIMIT_STEPS)
end

"""
Newest measured level [nT] and the number of steps since then, from the minute-scale index on the Dst scale or the last hourly
Dst, whichever is newer. `(NaN, CARRY_LIMIT_STEPS)` when both are older than one day. An index of the last ten minutes counts
as present.
"""
function newest_level(h::StormHistory, issue::Integer, known::KnownUntil, storm::StormLevel)
    dst = hourly_dst(h, known.hour)
    source, steps = level_source(issue, known, storm, isfinite(dst))
    level = source === :index ? storm.level : source === :dst ? dst : NaN
    return level, steps
end

"""
Start value [nT] for the time of issue. An older level is carried forward by the equation with the wind that has arrived since.
Without any level of the last day the wind of the last day alone gives the start value.
"""
function start_level(ws::Workspace, q::StormEquation, wind_run::WindRun, limits::KnownUntil, now::PresentWind, zero::ZeroLevel, issue::Int, level::Float64, steps::Integer; fitted_inputs::Bool=false)
    steps == 0 && return level
    if !isfinite(level)
        # Existing trees and their replay tables were trained with the pressure
        # at issue. Keep their input convention isolated from the physical fallback.
        level = fitted_inputs ? pressure_level(q, now.pressure) +
            slow_at(wind_run, limits, fld(issue, 5) - now.travel_steps - steps) +
            zero_at(zero, issue - 5steps) : nothing
    end
    return run_recent!(ws, q, wind_run, limits, now, zero, issue, steps, 0, level)[1]
end

"""
    prepare!(workspace, history, equation, wind_run, issue, known; fitted_inputs=true)

Reads the known data for one issue and writes the inputs of the wind continuation. Neither a
measurement nor the end of a gap after the issue or the specified cutoff can enter the forecast.
Table builders use the fitted input convention. The equation-only service sets
`fitted_inputs=false` to start an unobserved ring current at the window boundary.
"""
function prepare!(ws::Workspace, h::StormHistory, q::StormEquation, wind_run::WindRun, issue::Integer, limits::KnownUntil; fitted_inputs::Bool=true)
    check_wind_run(wind_run, h, q)
    issue = Int(issue)
    # Dates converts a minute offset to milliseconds. Reject a time
    # that would wrap the issue or any of the seven target hours.
    stamp = Dates.value(h.origin) + Int128(issue) * 60_000
    Dates.value(typemin(DateTime)) <= stamp <= Dates.value(typemax(DateTime)) - FORECAST_HOURS * 3_600_000 ||
        throw(ArgumentError("the forecast window is outside the DateTime range"))
    # The zero-level regression needs the original cutoffs, including gaps longer
    # than newest_known retains. Bound those cutoffs before looking for any data.
    latest = max(0, fld(issue, 5))
    limits = KnownUntil(clamp(limits.field, 0, latest), clamp(limits.plasma, 0, latest),
                        clamp(limits.index, 0, latest), min(limits.hour, fld(issue, 60) - 1), limits.level_error)
    known = newest_known(h, limits, issue); fill_window!(ws.window, h, known)
    now = PresentWind(ws.window, known, issue); storm = storm_level(h, known)
    measured, steps = newest_level(h, issue, known, storm)
    # Without a usable start, age the quiet baseline from issue throughout
    # the outage. The five-day reporting cutoff must not reset the window.
    anchor = !fitted_inputs && !isfinite(measured) ? fld(issue, 60) - 1 : known.hour
    zero = zero_level!(ws.moments, h, wind_run, limits, anchor)
    level = start_level(ws, q, wind_run, limits, now, zero, issue, measured, steps; fitted_inputs)
    clock = ClockInputs(h.origin + Minute(issue))
    ws.wind_inputs.count = 0
    size = wind_inputs!(ws.wind_inputs, ws.window, clock)
    return IssueState(issue, limits, known, now, storm, level, zero, slow_at(wind_run, limits, fld(issue, 5) - now.travel_steps), size, clock)
end

"Ages in five-minute steps: of the newest field, plasma and index values and of the last hourly Dst, counted from the end of its hour."
function data_ages(issue::Integer, k::KnownUntil)
    age(j) = j == NO_DATA ? AGE_LIMIT_BINS : fld(issue, 5) - j
    return age(k.field), age(k.plasma), age(k.index), k.hour == NO_HOUR ? AGE_LIMIT_BINS : fld(issue, 5) - 12 * (k.hour + 1)
end

"Elapsed minutes for display, including partial bins. Keep the missing-stream marker intact."
function elapsed_minutes(issue::Integer, k::KnownUntil)
    age(j) = j == NO_DATA ? 5AGE_LIMIT_BINS : issue - 5j
    dst = k.hour == NO_HOUR ? 5AGE_LIMIT_BINS : issue - 60*(k.hour+1)
    return age(k.field), age(k.plasma), age(k.index), dst
end

"""
Newest measured index minus the value that the equation gives when it starts `hours` hours before it, and the energy input
of this run. Uses the minute-scale index or, without it, the hourly Dst.
"""
function recent_misfit(ws::Workspace, h::StormHistory, q::StormEquation, wind_run::WindRun, s::IssueState, hours::Int)
    k = s.known; to = fld(s.issue, 5) - k.index
    if isfinite(s.storm.level) && to <= CARRY_LIMIT_STEPS
        earlier = storm_level(h, KnownUntil(k.field, k.plasma, k.index - 12hours, k.hour - hours, k.level_error)).level
        isfinite(earlier) || return NaN, NaN
        value, energy = run_recent!(ws, q, wind_run, s.limits, s.now, s.zero, s.issue, 12hours + to, to, earlier)
        return s.storm.level - value, energy
    end
    k.hour == NO_HOUR && return NaN, NaN
    dst = hourly_dst(h, k.hour); earlier = hourly_dst(h, k.hour - hours); to = steps_since(k.hour, s.issue)
    isfinite(earlier) && to <= CARRY_LIMIT_STEPS || return NaN, NaN
    value, energy = run_recent!(ws, q, wind_run, s.limits, s.now, s.zero, s.issue, 12hours + to, to, earlier)
    return dst - value, energy
end

"""
    main_inputs!(workspace, history, equation, wind_run, state, spread)

Runs the equation with the continuations of the wind (`workspace.hours` and `workspace.pressures` hold the predicted driving and
pressure, `spread` the distribution of the driving or `nothing`) and the second equation (result in `workspace.second`), and writes the
inputs of the corrections. Returns the runs.
"""
function main_inputs!(ws::Workspace, h::StormHistory, q::StormEquation, wind_run::WindRun, s::IssueState, spread::Union{Nothing,WindSpread}=nothing, curve::HourlyCurve=Midpoints)
    present = zero_at(s.zero, s.issue); for k in 1:FORECAST_HOURS; ws.zero[k] = zero_at(s.zero, s.issue + 60k - 30); end
    run_core!(ws.runs, q, ws.window, s.now, s.level - present, s.slow, ws.hours, spread, s.size, ws.pressures, ws.zero, curve)
    run_second!(ws.second, ws.window, s.now, s.level - present, ws.zero)
    o = ws.inputs; o.count = 0
    index_inputs!(o, h, s.storm, s.level, present, s.issue, s.known)
    for hours in RECENT_RUN_HOURS
        misfit, energy = recent_misfit(ws, h, q, wind_run, s, hours)
        put!(o, misfit, "equation_error_", hours); put!(o, energy, "energy_", hours)
    end
    driver_inputs!(o, ws.window, s.now.first_step, s.now.travel_minutes)
    clock_inputs!(o, s.clock)
    field_age, plasma_age, index_age, dst_age = data_ages(s.issue, s.known)
    put!(o, field_age, "field_age"); put!(o, plasma_age, "plasma_age"); put!(o, index_age, "index_age"); put!(o, dst_age, "dst_age")
    put!(o, isfinite(s.storm.level) ? s.known.level_error : NaN, "level_error")
    put!(o, s.now.driver, "driver_now"); put!(o, s.size, "vb_now")
    for (c, kind) in enumerate(CONTINUATIONS), hour in 1:FORECAST_HOURS
        put!(o, ws.runs.hourly[hour, c] - s.level, "run_", kind, "_", hour)
    end
    put!(o, ws.runs.base[end] - s.level, "run_lowest")
    for k in 1:FORECAST_HOURS; put!(o, ws.runs.spread[k], "spread_", k); end
    put!(o, ws.runs.spread[end], "spread_lowest")
    for k in 1:FORECAST_HOURS; put!(o, ws.hours[k], "driver_", k); end
    for k in 1:FORECAST_HOURS; put!(o, ws.hours[k] / max(s.now.driver, 0.3), "driver_ratio_", k); end
    put!(o, present, "zero_level"); put!(o, s.zero.hours, "zero_hours")
    for k in 1:FORECAST_HOURS; put!(o, ws.zero[k] - present, "zero_change_", k); end
    return ws.runs
end
