# Runs of the storm equation from the time of issue with the measured wind and several continuations.

const FORECAST_STEPS = STEPS_PER_HOUR * FORECAST_HOURS
const SLOW_MEMORY_BINS = 20 * 288
const PRESSURE_RELAXATION_MIN = 600.0
const FIELD_RELAXATION_MIN = 360.0
const LATE_RELAXATION_MIN = 600.0              # of driving and pressure beyond the seven predicted hours (research/storm_forecaster/diagnostics/later_wind.jl)
const CONTINUATIONS = (:predicted, :relaxing, :held, :none)
const NO_PRESSURES = fill(NaN, FORECAST_HOURS)
const NO_ZERO = zeros(FORECAST_HOURS)

"Wind for the slow part, bin after bin. Missing values are held for a short time and then become those of ordinary wind."
mutable struct SlowWind
    keeper::SpeedKeeper
    field::Float64
    field_age::Int
    pressure::Float64
    pressure_age::Int
end
SlowWind() = SlowWind(SpeedKeeper(), NaN, FIELD_FILL_BINS, NaN, PRESSURE_FILL_BINS)

# A restart of the slow current must preserve the uninterrupted speed
# estimate, even when the last measurement is too old to display. Keep
# one last speed bin and one peak of the rolling field means per day, so
# an outage that spans years does not require rereading every sample.
const SPEED_DAY_BINS = 24 * STEPS_PER_HOUR
struct SpeedDay
    last_speed::Int
    peak::Float64
end

function speed_days(h::StormHistory)
    days = Vector{SpeedDay}(undef, bin_count(h) ÷ SPEED_DAY_BINS)
    last = 0
    for d in eachindex(days)
        peak = 0.
        for i in (d-1)*SPEED_DAY_BINS+1:d*SPEED_DAY_BINS
            isfinite(h.v[i]) && (last = i)
            b = hour_mean(h.b,i)
            isfinite(b) && (peak = max(peak,b))
        end
        days[d] = SpeedDay(last, peak)
    end
    return days
end

function slow_keeper(h::StormHistory, days::Vector{SpeedDay}, j::Int, field::Int, plasma::Int)
    # Read complete days only within the respective receipt cutoff.
    stop = clamp(plasma,0,j)
    d = stop ÷ SPEED_DAY_BINS
    last = d == 0 ? 0 : days[d].last_speed
    for i in stop:-1:d*SPEED_DAY_BINS+1
        if isfinite(h.v[i])
            last = i
            break
        end
    end
    peak = 0.
    i = last + 1
    last_field = clamp(field,0,j)
    # A trailing hour can still have enough samples for a mean for a
    # few bins past the last field. Handle both partial days directly.
    while i <= min(j,last_field+STEPS_PER_HOUR-1)
        if (i-1) % SPEED_DAY_BINS == 0 && i+SPEED_DAY_BINS-1 <= last_field
            peak = max(peak,days[(i-1)÷SPEED_DAY_BINS+1].peak)
            i += SPEED_DAY_BINS
        else
            b = hour_mean(h.b,i,last_field)
            isfinite(b) && (peak = max(peak,b))
            i += 1
        end
    end
    return last == 0 ? SpeedKeeper(NaN,SPEED_MEMORY_BINS+j,peak) : SpeedKeeper(h.v[last],j-last,peak)
end

"State at the end of bin `j` when the field is known up to bin `field` and the plasma up to bin `plasma`."
function SlowWind(h::StormHistory, j::Int, field::Int, plasma::Int, days::Vector{SpeedDay}=speed_days(h))
    bz, bz_age = last_value(h.bz, min(j, field), FIELD_FILL_BINS); p, p_age = last_value(h.p, min(j, plasma), PRESSURE_FILL_BINS)
    return SlowWind(slow_keeper(h, days, j, field, plasma), bz, bz_age + max(j - field, 0), p, p_age + max(j - plasma, 0))
end

"Driving [mV/m] and pressure [nPa] in bin `j`, from the field up to bin `field` and the plasma up to bin `plasma`."
@inline function next!(w::SlowWind, h::StormHistory, j::Int, field::Int, plasma::Int)
    @inbounds begin
        v = j <= plasma ? h.v[j] : NaN; bz = j <= field ? h.bz[j] : NaN; p = j <= plasma ? h.p[j] : NaN
    end
    speed = keep!(w.keeper, v, isfinite(v) ? NaN : hour_mean(h.b, j, field))
    if isfinite(bz); w.field = bz; w.field_age = 0; else; w.field_age += 1; end
    if isfinite(p); w.pressure = p; w.pressure_age = 0; else; w.pressure_age += 1; end
    driver = w.field_age <= FIELD_FILL_BINS && isfinite(w.field) ? speed * max(-w.field, 0.0) * 1e-3 : QUIET_FIELD_MV_M
    return driver, w.pressure_age <= PRESSURE_FILL_BINS && isfinite(w.pressure) ? w.pressure : QUIET_PRESSURE_NPA
end

"Slow part at the end of the next step."
@inline function slow_step(q::StormEquation, y::Float64, driver::Float64, pressure::Float64)
    source = q.slow_share * injection(q, driver, pressure)
    q.integration == :analytic && return first(analytic_step(y, source, q.slow_decay))
    return y + STEP_HOURS * (source - y / q.slow_decay)
end

const DRIVEN_TRAVEL_STEPS = 10                 # usual time from L1 to Earth
const MEASURED_MEMORY_STEPS = 120.0

# A clock hour is complete at Earth when the wind driving its last
# step has arrived. Its last L1 measurement predates that step.
driven_hour_count(bins) = (bins + DRIVEN_TRAVEL_STEPS) ÷ STEPS_PER_HOUR

wind_revisions(h::StormHistory) = (h.bz.revision, h.b.revision, h.v.revision, h.p.revision)

"""
    WindRun(equation, history)

What the wind of the whole history alone gives, without any measured index; prepared once for many issues. `value` is the slow
part of the ring current at the end of every step, `driven` the hourly index of the equation [nT] and `measured` the share of measured
wind in the ten hours or so before. Keep the wind arrays unchanged for the
lifetime of the run. Rebuild it after updating wind measurements.
"""
struct WindRun
    equation::StormEquation
    history::StormHistory
    value::Vector{Float64}
    decay::Float64
    driven::Vector{Float64}
    measured::Vector{Float64}
    revisions::NTuple{4,UInt64}
    speed_days::Vector{SpeedDay}
end
WindRun(q, h, value, decay, driven, measured, revisions=wind_revisions(h)) =
    WindRun(q, h, value, decay, driven, measured, revisions, speed_days(h))
function WindRun(q::StormEquation, h::StormHistory)
    check_history_shape(h)
    driver, pressure = slow_wind(h); value = slow_values(q, driver, pressure)
    return WindRun(q, h, value, slow_multiplier(q), driven_hours(q, h, driver, pressure, value)...)
end

@inline function check_wind_column(a::WindSeries, b::WindSeries, key::Symbol)
    a === b || isequal(a, b) ||
        throw(ArgumentError("wind run has incompatible $key measurements"))
    return nothing
end

"Check the four wind series used by the cached calculation. Dst and index editions may differ."
function check_wind_run(run::WindRun, h::StormHistory, q::StormEquation)
    source = run.history
    check_history_shape(h)
    wind_revisions(source) == run.revisions ||
        throw(ArgumentError("wind measurements changed in place, rebuild the wind run"))
    n = bin_count(h)
    run.equation == q || throw(ArgumentError("wind run uses a different storm equation"))
    source.origin == h.origin && length(run.value) == n &&
        length(run.driven) == length(run.measured) == driven_hour_count(n) &&
        length(run.speed_days) == n ÷ SPEED_DAY_BINS ||
        throw(ArgumentError("wind run uses a different time axis or has incomplete arrays"))
    # Repeated forecasts normally share these arrays. Also accept exact
    # copies, including missing measurements in the same bins.
    # Use fixed fields so the check does not allocate a boxed history for each lookup.
    check_wind_column(source.bz, h.bz, :bz)
    check_wind_column(source.b, h.b, :b)
    check_wind_column(source.v, h.v, :v)
    check_wind_column(source.p, h.p, :p)
    return nothing
end

"Hourly means of the index from the wind alone and the share of measured wind; the wind of a step reaches Earth `DRIVEN_TRAVEL_STEPS` steps later."
function driven_hours(q::StormEquation, h::StormHistory, driver::Vector{Float64}, pressure::Vector{Float64}, slow::Vector{Float64})
    hours = driven_hour_count(length(driver)); index = zeros(hours); measured = zeros(hours); x = 0.0; y = 0.0; share = 0.0
    @inbounds for t in 1:hours
        for j in STEPS_PER_HOUR*(t-1)+1-DRIVEN_TRAVEL_STEPS:STEPS_PER_HOUR*t-DRIVEN_TRAVEL_STEPS
            j >= 1 || (index[t] += pressure_level(q, QUIET_PRESSURE_NPA) / STEPS_PER_HOUR; continue)
            xn, _, average = storm_step(q, x, y, driver[j], injection(q, driver[j], pressure[j]))
            share += ((isfinite(h.bz[j]) && isfinite(h.v[j])) - share) / MEASURED_MEMORY_STEPS
            index[t] += (average + pressure_level(q, pressure[j])) / STEPS_PER_HOUR
            x = xn; y = slow[j]
        end
        measured[t] = share
    end
    return index, measured
end

"Driving and pressure of the slow part for all bins of the history."
function slow_wind(h::StormHistory)
    n = bin_count(h); driver = Vector{Float64}(undef, n); pressure = Vector{Float64}(undef, n); w = SlowWind()
    for j in 1:n; driver[j], pressure[j] = next!(w, h, j, n, n); end
    return driver, pressure
end
"Slow part at the end of every bin for a run that begins with zero before the first one."
function slow_values(q::StormEquation, driver::Vector{Float64}, pressure::Vector{Float64})
    value = similar(driver); y = 0.0
    for j in eachindex(driver, pressure); y = slow_step(q, y, driver[j], pressure[j]); value[j] = y; end
    return value
end
"Slow part at the end of bin `j` for a run that began with zero at the end of bin `first`."
@inline slow_since(value::Vector{Float64}, decay::Float64, first::Int, j::Int) = first < 1 ? value[j] : value[j] - decay^(j - first) * value[first]

"""
    slow_at(slow, limits, j)

Slow part at the end of bin `j` for a run that began with zero 20 days earlier. Wind later than `limits` is not used: from
there on the run continues as over missing data, so that a stream that has ended and one whose data are missing give the same value.
"""
function slow_at(s::WindRun, limits::KnownUntil, j::Integer)
    j <= 0 && return 0.0
    # A history may end several hours before issue. Stop taking
    # measurements there, but continue the equation through bin j.
    field = clamp(limits.field, 0, length(s.value))
    plasma = clamp(limits.plasma, 0, length(s.value))
    first = j - SLOW_MEMORY_BINS; known = min(field, plasma, j); start = max(known, first, 0)
    y = start == max(first, 0) ? 0.0 : slow_since(s.value, s.decay, first, start)
    start == j && return y
    w = start == 0 ? SlowWind() : SlowWind(s.history, start, field, plasma, s.speed_days)
    for i in start+1:j; y = slow_step(s.equation, y, next!(w, s.history, i, field, plasma)...); end
    return y
end

"""
    CoreRuns

Working space for the runs of one issue. `hourly[h, c]` is the mean index in forecast hour `h` with the
continuation `CONTINUATIONS[c]`. The first continuation, the predicted wind, is the mean over the runs with the drawn
winds; `base` holds its seven hours and the lowest of the seven hours, `spread` the standard deviation of the runs
(NaN without drawn winds).
"""
struct CoreRuns
    field::Vector{Float64}
    pressure::Vector{Float64}
    hourly::Matrix{Float64}
    column::Vector{Float64}
    base::Vector{Float64}
    spread::Vector{Float64}
    winds::Matrix{Float64}        # wind, hour: mean driving
    burst::Matrix{Int}            # wind, hour: class of the structure within the hour
    many::Matrix{Float64}         # wind, hour: mean index; last column: its lowest hour
    step::Vector{Float64}         # driving of every wind in the present step
    fast::Vector{Float64}
    slow::Vector{Float64}
end
CoreRuns() = CoreRuns(zeros(FORECAST_STEPS), zeros(FORECAST_STEPS), zeros(FORECAST_HOURS, length(CONTINUATIONS)), zeros(FORECAST_HOURS), zeros(FORECAST_HOURS + 1), fill(NaN, FORECAST_HOURS + 1),
                      zeros(WIND_COUNT, FORECAST_HOURS), zeros(Int, WIND_COUNT, FORECAST_HOURS), zeros(WIND_COUNT, FORECAST_HOURS + 1), zeros(WIND_COUNT), zeros(WIND_COUNT), zeros(WIND_COUNT))

"Present driving [mV/m] and pressure [nPa] from the newest measurements."
struct PresentWind
    driver::Float64
    pressure::Float64
    arriving_pressure::Float64
    travel_steps::Int
    travel_minutes::Float64
    first_step::Int           # window element that reaches Earth in the first step after the issue
end

@inline function recent_driver(w::WindWindow)
    driver = trailing_mean(w.driver, 6)
    return isfinite(driver) ? driver : trailing_mean(w.driver, 36)
end

function PresentWind(w::WindWindow, known::KnownUntil, issue::Int)
    driver = recent_driver(w)
    isfinite(driver) || (driver = QUIET_FIELD_MV_M)
    pressure = measured_pressure(w); isfinite(pressure) || (pressure = QUIET_PRESSURE_NPA)
    minutes = travel_time(w); steps = round(Int, minutes / STEP_MINUTES)
    first_step = WINDOW_BINS + (fld(issue, 5) + 1 - steps) - known.field
    # pressure at the magnetopause at the time of issue; with an old wind it has relaxed since the newest measurement
    last = first_step - 1
    arriving = 1 <= last <= WINDOW_BINS ? trailing_mean(w.pressure, 6, 0, 0.34, last) : NaN
    isfinite(arriving) || (arriving = last > WINDOW_BINS ? relaxed(pressure, wind_age(last), QUIET_PRESSURE_NPA, PRESSURE_RELAXATION_MIN) : pressure)
    return PresentWind(driver, pressure, arriving, steps, minutes, first_step)
end

"Minutes between the newest measurement and window element `i`, which lies after it."
@inline wind_age(i::Int) = (i - WINDOW_BINS) * Float64(STEP_MINUTES)
"Value that goes from `now` back to its ordinary value `quiet`."
@inline relaxed(now::Float64, minutes::Float64, quiet::Float64, time::Float64) = quiet + (now - quiet) * exp(-minutes / time)

# A fitted correction sees the outputs of this interpolation. Preserve
# the original numerical rule only for models trained with that rule.
@enum HourlyCurve::UInt8 OriginalCurve Midpoints

@inline function original_hours(now::Float64, minutes::Float64, hours, quiet::Float64)
    0 <= minutes < Inf || throw(ArgumentError("expected finite nonnegative minutes"))
    length(hours)==FORECAST_HOURS && firstindex(hours)==1 ||
        throw(DimensionMismatch("expected seven hourly means"))
    minutes < 30 && return now + (minutes / 30) * (hours[1] - now)
    a = min((minutes - 30) / 60, FORECAST_HOURS - 1 - 1e-3); k = floor(Int, a)
    value = hours[k+1] + (a - k) * (hours[k+2] - hours[k+1])
    return minutes <= 60FORECAST_HOURS ? value : relaxed(value, minutes - 60FORECAST_HOURS, quiet, LATE_RELAXATION_MIN)
end

@inline function interpolate_hours(curve::HourlyCurve, now, minutes, hours, quiet)
    curve==OriginalCurve && return original_hours(now, minutes, hours, quiet)
    return through_hours(now, minutes, hours, quiet)
end

"""
Interpolate from the newest measurement through the predicted hourly means at
30, 90, …, 390 minutes. Hold the final mean until the end of hour seven, then
relax toward `quiet`. At a knot only the value at that time is required.
"""
@inline function through_hours(now::Float64, minutes::Float64, hours, quiet::Float64)
    0 <= minutes < Inf || throw(ArgumentError("expected finite nonnegative minutes"))
    length(hours)==FORECAST_HOURS && firstindex(hours)==1 ||
        throw(DimensionMismatch("expected seven hourly means"))
    iszero(minutes) && return now
    minutes < 30 && return now + (minutes / 30) * (hours[1] - now)
    if minutes >= 60FORECAST_HOURS - 30
        final = Float64(hours[FORECAST_HOURS])
        return minutes <= 60FORECAST_HOURS ? final :
            relaxed(final, minutes - 60FORECAST_HOURS, quiet, LATE_RELAXATION_MIN)
    end
    a = (minutes - 30) / 60
    k = floor(Int, a)
    left = Float64(hours[k+1])
    a == k && return left
    return left + (a - k) * (hours[k+2] - left)
end

"Driving [mV/m] `minutes` after the newest measurement for the continuation `kind`; `hours` are the predicted hourly means."
@inline function continued(kind::Symbol, now::Float64, minutes::Float64, hours, curve::HourlyCurve=Midpoints)
    kind === :none && return 0.0
    kind === :held && return now
    kind === :relaxing && return relaxed(now, minutes, QUIET_FIELD_MV_M, FIELD_RELAXATION_MIN)
    return interpolate_hours(curve, now, minutes, hours, QUIET_FIELD_MV_M)
end

"Pressure [nPa] `minutes` after the newest measurement: through the predicted hourly means, or back to its ordinary value when there are none."
@inline later_pressure(now::Float64, minutes::Float64, predicted::Bool, pressures, curve::HourlyCurve=Midpoints) =
    predicted ? interpolate_hours(curve, now, minutes, pressures, QUIET_PRESSURE_NPA) : relaxed(now, minutes, QUIET_PRESSURE_NPA, PRESSURE_RELAXATION_MIN)

"Factor for the winds drawn for the seventh hour when the time lies beyond it: a strong driving, whose predicted mean is `last`, goes back to the ordinary value. A weaker one stays."
@inline late_factor(last::Float64, minutes::Float64) =
    minutes <= 60FORECAST_HOURS || last <= QUIET_FIELD_MV_M ? 1.0 : relaxed(last, minutes - 60FORECAST_HOURS, QUIET_FIELD_MV_M, LATE_RELAXATION_MIN) / last

"One step of the equation for all drawn winds; `share` is the weight of the step in the mean of its hour."
function step_winds!(r::CoreRuns, q::StormEquation, hour::Int, factor::Float64, base::Float64, share::Float64)
    @inbounds @simd ivdep for j in 1:WIND_COUNT
        e = r.step[j]; x = r.fast[j]; y = r.slow[j]; rate = input_rate(q, e) * factor
        xn, yn, average = storm_step(q, x, y, e, rate)
        r.many[j, hour] += share * (average + base)
        r.fast[j] = xn; r.slow[j] = yn
    end
    return nothing
end

# A plain sum can move the mean of 64 identical winds by one or more ulps.
# Center both passes so their spread is exactly zero and a real small spread survives.
@inline function wind_moments(column)
    origin = first(column)
    shift = sum(x -> x - origin, column) / length(column)
    variance = sum(x -> abs2((x - origin) - shift), column) / length(column)
    return origin + shift, sqrt(variance)
end

"""
    run_winds!(runs, equation, now, level, slow, spread, hours, size, zero)

Runs the equation for every wind drawn around the predicted means `hours` and stores the mean and the spread of the runs. Until the
newest measurement all winds are the measured one, which `runs.field` and `runs.pressure` already hold. In the first half hour after it
the driving moves from its present value to that of the drawn wind. When the wind is old, some steps lie beyond the seven predicted hours; there the winds of the
seventh hour go on and fade. `zero` is added to the hourly values.
"""
function run_winds!(r::CoreRuns, q::StormEquation, now::PresentWind, level::Float64, slow::Float64, s::WindSpread, hours::AbstractVector{Float64}, size::Float64, zero::AbstractVector{Float64})
    draw_winds!(r.winds, s, hours, size); fill!(r.many, 0.0)
    x, y = split_level(q, level, now.arriving_pressure, slow); fill!(r.fast, x); fill!(r.slow, y)
    for i in eachindex(r.winds, r.burst); r.burst[i] = max(searchsortedlast(s.edges, r.winds[i] / size), 1); end
    @inbounds for k in 1:FORECAST_STEPS
        n = now.first_step + k - 1 - WINDOW_BINS                          # steps after the newest measurement
        if n <= 0
            fill!(r.step, r.field[k])
        else
            hour = min((n - 1) ÷ STEPS_PER_HOUR + 1, FORECAST_HOURS); part = (n - 1) % STEPS_PER_HOUR + 1; old = n <= JOIN_STEPS ? 1 - (n - 0.5) / JOIN_STEPS : 0.0
            factor = late_factor(hours[FORECAST_HOURS], n * Float64(STEP_MINUTES))
            for j in 1:WIND_COUNT
                e = r.winds[j, hour] * s.bursts[part, r.burst[j, hour]] * factor; r.step[j] = e + old * (now.driver - e)
            end
        end
        p = r.pressure[k]; step_winds!(r, q, (k - 1) ÷ STEPS_PER_HOUR + 1, pressure_factor(q, p), pressure_level(q, p), 1 / STEPS_PER_HOUR)
    end
    low = FORECAST_HOURS + 1
    @inbounds for h in 1:FORECAST_HOURS, j in 1:WIND_COUNT; r.many[j, h] += zero[h]; end
    @inbounds for j in 1:WIND_COUNT; r.many[j, low] = minimum(view(r.many, j, 1:FORECAST_HOURS)); end
    @inbounds for h in 1:low
        r.base[h], r.spread[h] = wind_moments(view(r.many, :, h))
        h < low && (r.hourly[h, 1] = r.base[h])
    end
    return r
end

# Hourly means when the wind fit can run. Otherwise evaluate the
# three-hour relaxation at the midpoint of each wind hour.
@inline function driving_knots(now::PresentWind, hours)
    return ntuple(FORECAST_HOURS) do k
        isfinite(hours[k]) ? hours[k] :
            QUIET_FIELD_MV_M + (now.driver - QUIET_FIELD_MV_M) * exp(-(60k - 30) / 180)
    end
end

"""
    run_core!(runs, equation, window, now, level, slow, hours, spread, size, pressures, zero)

Runs the storm equation from `level` for the next seven hours, once for each continuation of the wind. `level` is counted from the zero
level of the index, and `zero` holds this zero level for each of the seven hours.
`hours` holds the predicted mean driving in the seven hours after the newest measurement; missing values
are replaced by a relaxation from the present value. With all seven means, the spread of the wind and V*B (`size`)
the predicted wind stands for many drawn ones; see [`WindSpread`](@ref). `pressures` holds the predicted mean pressure in the same
seven hours; with missing values the pressure relaxes to its ordinary value.
"""
function run_core!(r::CoreRuns, q::StormEquation, w::WindWindow, now::PresentWind, level::Float64, slow::Float64, hours::AbstractVector{Float64}, spread::Union{Nothing,WindSpread}=nothing, size::Float64=NaN, pressures::AbstractVector{Float64}=NO_PRESSURES, zero::AbstractVector{Float64}=NO_ZERO, curve::HourlyCurve=Midpoints)
    predicted = all(isfinite, pressures)
    filled = driving_knots(now, hours)
    drawn = spread !== nothing && isfinite(size) && size > 0 && all(isfinite, hours); fill!(r.spread, NaN)
    for (c, kind) in enumerate(CONTINUATIONS)
        @inbounds for k in 1:FORECAST_STEPS
            i = now.first_step + k - 1
            if i <= WINDOW_BINS
                e = i >= 1 ? w.driver[i] : NaN; p = i >= 1 ? w.pressure[i] : NaN
                r.field[k] = isfinite(e) ? e : now.driver
                r.pressure[k] = isfinite(p) ? p : now.pressure
            else
                minutes = wind_age(i)
                r.field[k] = continued(kind, now.driver, minutes, filled, curve)
                r.pressure[k] = later_pressure(now.pressure, minutes, predicted, pressures, curve)
            end
        end
        c == 1 && drawn && (run_winds!(r, q, now, level, slow, spread, hours, size, zero); continue)
        run_storm!(r.column, q, r.field, r.pressure, level, now.arriving_pressure, slow); r.column .+= zero
        @inbounds for h in 1:FORECAST_HOURS; r.hourly[h, c] = r.column[h]; end
        if c == 1
            for h in 1:FORECAST_HOURS; r.base[h] = r.column[h]; end
            r.base[end] = minimum(r.column)
        end
    end
    return r
end
