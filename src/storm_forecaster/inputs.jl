# Inputs of the learned parts of the forecaster for one time of issue.

"Collects input values in a fixed order. With `names` it also records what each value is."
mutable struct InputWriter
    values::Vector{Float32}
    names::Union{Nothing,Vector{String}}
    count::Int
end
InputWriter(n::Integer) = InputWriter(Vector{Float32}(undef, n), nothing, 0)
naming_writer() = InputWriter(Vector{Float32}(undef, 4096), String[], 0)
@inline function put!(w::InputWriter, value::Real, name...)
    w.count += 1
    @inbounds w.values[w.count] = Float32(value)
    w.names === nothing || push!(w.names, string(name...))
    return nothing
end

"Storm level and recent geomagnetic history at a time of issue."
struct StormLevel
    level::Float64          # index just before the issue on the Dst scale [nT]
    offset::Float64         # Dst minus the minute-scale index in the last finished hour
    mean_offset::Float64    # the same over up to six hours
end

"""
Mean of the minute-scale index over a clock hour, from the bins up to `newest`. The last value stands in for up to three bins
at the end of the hour that are not known yet.
"""
@inline function index_hour_mean(h::StormHistory, hour::Integer, newest::Integer)
    0 <= hour < cld(length(h.index), 12) || return NaN
    last = 12 * (Int(hour) + 1); known = min(last, Int(newest), length(h.index))
    total = 0.0; count = 0; newest_value = NaN
    @inbounds for j in max(last - 11, 1):known
        x = IndexReadings(h.index)[j]
        if isfinite(x); total += x; count += 1; newest_value = x; end
    end
    count >= 5 || return NaN
    if 0 < last - known <= 3; total += (last - known) * newest_value; count += last - known; end
    return total / count
end

"""
Dst minus the minute-scale index in clock hour `hour`, from the index up to bin `newest`. A difference larger than any of 1995 to 2026 shows
that one of the two is wrong; it counts as missing.
"""
@inline function hour_offset(h::StormHistory, hour::Integer, newest::Integer=length(h.index))
    mean_index = index_hour_mean(h, hour, newest); offset = hourly_dst(h, hour) - mean_index
    return abs(offset) <= 60 + 0.3 * abs(mean_index) ? offset : NaN
end

"""
    storm_level(history, known)

Level of the index just before the issue on the Dst scale: the mean of the last ten minutes of the
minute-scale index plus its offset to Dst in the last finished hour. `level` is `NaN` without the
minute-scale index.
"""
function storm_level(h::StormHistory, known::KnownUntil)
    known.index == NO_DATA && return StormLevel(NaN, NaN, NaN)
    offset = hour_offset(h, known.hour, known.index); total = 0.0; count = 0
    for k in 0:5
        d = hour_offset(h, known.hour - k, known.index)
        if isfinite(d); total += d; count += 1; end
    end
    mean_offset = count > 0 ? total / count : NaN
    isfinite(offset) || (offset = mean_offset)
    now = known.index > length(h.index) ? NaN : trailing_mean(IndexReadings(h.index), 2, 0, 0.34, known.index)
    return StormLevel(now + offset, offset, mean_offset)
end

"""
    rolling_hour(history, minute; newest_index, newest_hour)

Mean Dst over the 60 minutes that end at `minute`. For a clock hour this is the hourly value itself.
Otherwise it is the mean of the minute-scale index plus the offset between Dst and the index,
interpolated between the centres of the clock hours. Only bins up to `newest_index` and hours up to
`newest_hour` are used; after `newest_hour` the last known offset is kept.
"""
function rolling_hour(h::StormHistory, minute::Integer; newest_index::Integer=length(h.index),
                      newest_hour::Integer=typemax(Int) ÷ 120, least::Integer=5)
    # The first partial hour begins before bin one. Unsigned
    # subtraction would wrap and turn observed bins into an empty range.
    minute = Int(minute)
    newest_index, newest_hour = Int(newest_index), Int(newest_hour)
    before = fld(minute, 60) - 1                       # clock hour that ends at or before `minute`
    least > 0 || throw(ArgumentError("least must be positive"))
    if mod(minute, 60) == 0 && before <= newest_hour
        d = hourly_dst(h, before)
        isfinite(d) && return d
    end
    part = mod(minute, 60) / 60                        # share of the hour that lies in the next clock hour
    last = fld(minute, 5); total = 0.0; count = 0
    @inbounds for j in max(last - 11, 1):min(last, newest_index, length(h.index))
        x = IndexReadings(h.index)[j]
        if isfinite(x); total += x; count += 1; end
    end
    if count >= least
        first_offset = before <= newest_hour ? hour_offset(h, before, newest_index) : NaN
        next_offset = part > 0 && before + 1 <= newest_hour ? hour_offset(h, before + 1, newest_index) : NaN
        offset = isfinite(first_offset) && isfinite(next_offset) ? (1 - part) * first_offset + part * next_offset :
            isfinite(first_offset) ? first_offset : next_offset
        if !isfinite(offset)
            for k in 1:24
                offset = hour_offset(h, min(before, newest_hour) - k + 1, newest_index); isfinite(offset) && break
            end
        end
        isfinite(offset) && return total / count + offset
    end
    # without the minute-scale index the hourly values are interpolated
    d1 = before <= newest_hour ? hourly_dst(h, before) : NaN
    d2 = part > 0 && before + 1 <= newest_hour ? hourly_dst(h, before + 1) : NaN
    return isfinite(d2) ? (isfinite(d1) ? (1 - part) * d1 + part * d2 : NaN) : d1
end

const TRAVEL_SPEED_BINS = 36

"Speed used for the travel time from L1 to the bow shock, and the travel time in minutes."
function travel_time(w::WindWindow)
    v = trailing_mean(w.v, 6); isfinite(v) || (v = trailing_mean(w.v, TRAVEL_SPEED_BINS)); isfinite(v) || (v = w.speed[end])
    return (L1_DISTANCE_RE - BOW_SHOCK_DISTANCE_RE) * EARTH_RADIUS_KM / v / 60
end

const RATIO_WINDOWS = ((3, 0), (3, 3), (6, 6), (12, 12), (24, 24), (48, 48), (96, 96), (192, 192))

"""
    wind_inputs!(writer, window, clock)

Inputs of the wind continuation. Fields are divided by the present field strength and speeds by the
present speed, so that a model that has learned the direction of the field can be applied to stronger
wind than it has seen. Returns the size `V*B` [mV/m] that belongs to them.
"""
function wind_inputs!(o::InputWriter, w::WindWindow, clock)
    b = trailing_mean(w.b, 6); isfinite(b) || (b = trailing_mean(w.b, 36))
    v = trailing_mean(w.speed, 6)
    size = v * b * 1e-3
    put!(o, b, "b_now"); put!(o, v, "v_now"); put!(o, size, "vb_now")
    for (width, skip) in RATIO_WINDOWS
        put!(o, trailing_mean(w.bz, width, skip) / b, "bz_ratio_", width, "_", skip)
        put!(o, trailing_mean(w.by, width, skip) / b, "by_ratio_", width, "_", skip)
        put!(o, trailing_mean(w.bx, width, skip) / b, "bx_ratio_", width, "_", skip)
        put!(o, trailing_mean(w.b, width, skip) / b, "b_ratio_", width, "_", skip)
        put!(o, trailing_mean(w.v, width, skip) / v, "v_ratio_", width, "_", skip)
        put!(o, trailing_mean(w.log_n, width, skip), "log_n_", width, "_", skip)
        put!(o, trailing_mean(w.log_t, width, skip), "log_t_", width, "_", skip)
        put!(o, trailing_mean(w.driver, width, skip) / size, "driver_ratio_", width, "_", skip)
    end
    for width in (6, 12, 24, 72, 144)
        put!(o, trailing_sd(w.bz, width) / b, "bz_sd_ratio_", width)
        put!(o, trailing_sd(w.by, width) / b, "by_sd_ratio_", width)
        put!(o, trailing_sd(w.b, width) / b, "b_sd_ratio_", width)
    end
    for width in (12, 36, 72)
        put!(o, trailing_extrema(w.bz, width)[1] / b, "bz_min_ratio_", width)
        put!(o, trailing_extrema(w.b, width)[2] / b, "b_max_ratio_", width)
    end
    put!(o, trailing_mean(w.cold, 12), "cold_12"); put!(o, trailing_mean(w.cold, 72), "cold_72")
    put!(o, trailing_mean(w.beta, 12), "beta_12"); put!(o, trailing_mean(w.beta, 72), "beta_72")
    put!(o, southward_run(w), "southward_run"); put!(o, trailing_mean(w.v, 288), "v_day"); put!(o, trailing_extrema(w.v, 288)[2], "v_day_max")
    put!(o, trailing_extrema(w.root_p, 36)[2], "root_p_max_36")
    clock_inputs!(o, clock)
    put!(o, measured_pressure(w), "p_now")
    return size
end

"Mean dynamic pressure [nPa] of the newest hour of wind; NaN when it was not measured."
measured_pressure(w::WindWindow) = trailing_mean(w.pressure, 12)

"Number of five-minute bins for which Bz has been southward without interruption (at most one day)."
function southward_run(w::WindWindow)
    run = 0
    @inbounds for i in WINDOW_BINS:-1:1
        (isfinite(w.bz[i]) && w.bz[i] < 0 && run < 288) || break
        run += 1
    end
    return run
end

"Time of day, season and the resulting tilt of the magnetic axis towards the Sun."
struct ClockInputs
    day_sin::Float64
    day_cos::Float64
    year_sin::Float64
    year_cos::Float64
    half_sin::Float64
    half_cos::Float64
    tilt::Float64
end
function ClockInputs(time::DateTime)
    hours = (Dates.value(time - DateTime(1995)) / 3_600_000)
    ut = mod(hours, 24.0); day = mod((hours - 1) / 24, 365.2425); y = 2pi * day / 365.2425
    declination = 23.44 * sin(2pi * (day - 80) / 365.2425)
    return ClockInputs(sin(2pi * ut / 24), cos(2pi * ut / 24), sin(y), cos(y), sin(2y), cos(2y),
                       declination + 9.7 * cos(2pi * (ut - 16.7) / 24))
end
function clock_inputs!(o::InputWriter, c::ClockInputs)
    put!(o, c.day_sin, "day_sin"); put!(o, c.day_cos, "day_cos"); put!(o, c.year_sin, "year_sin"); put!(o, c.year_cos, "year_cos")
    put!(o, c.half_sin, "half_year_sin"); put!(o, c.half_cos, "half_year_cos"); put!(o, c.tilt, "tilt")
end

const INDEX_HOURS_BACK = (1, 2, 3, 4, 6, 9, 12, 18, 24, 48)

function issue_hour(h::StormHistory, issue::Int, known::KnownUntil, back::Int)
    return rolling_hour(h, issue - 60back; newest_index=known.index, newest_hour=known.hour)
end

function current_dst(h::StormHistory, issue::Int, known::KnownUntil, level::Float64)
    d = issue_hour(h, issue, known, 0)
    return isfinite(d) ? d : level
end

"Inputs that describe the storm index up to the time of issue. The two that tell its depth, `level` and `dst_0`, are counted from the `zero` level."
function index_inputs!(o::InputWriter, h::StormHistory, s::StormLevel, level::Float64, zero::Float64, issue::Int, known::KnownUntil)
    last = known.index
    past(k) = issue_hour(h, issue, known, k)
    d0 = current_dst(h, issue, known, level)
    put!(o, level - zero, "level"); put!(o, level - d0, "level_minus_dst"); put!(o, d0 - zero, "dst_0")
    put!(o, s.offset, "offset"); put!(o, s.mean_offset, "mean_offset")
    now = trailing_mean(IndexReadings(h.index), 2, 0, 0.34, last)
    for back in (3, 6, 12); put!(o, now - trailing_mean(IndexReadings(h.index), 2, back, 0.34, last), "index_change_", 5back); end
    put!(o, trailing_sd(IndexReadings(h.index), 12, last), "index_sd_60")
    low = d0
    for k in 1:12
        d = past(k)
        k in INDEX_HOURS_BACK && put!(o, d0 - d, "dst_change_", k)
        d < low && (low = d)
        k == 5 && put!(o, low - d0, "dst_min_6")
        k == 11 && put!(o, low - d0, "dst_min_12")
    end
    for k in (18, 24, 48); put!(o, d0 - past(k), "dst_change_", k); end
    lowest = Inf; total = 0.0; count = 0
    for k in 0:167
        d = hourly_dst(h, known.hour - k)
        if isfinite(d); lowest = min(lowest, d); total += d; count += 1; end
        k + 1 in (24, 48, 72, 120) && put!(o, min(lowest, low) - d0, "dst_min_", k + 1)
        k + 1 in (24, 72, 168) && put!(o, count > 0 ? total / count - d0 : NaN, "dst_mean_", k + 1)
    end
    return nothing
end

const WINDOW_NAMES = ("bz", "v", "n", "p", "b", "vbs", "nw", "by")

"Inputs that describe the wind at L1 up to the newest measurement and the part of it that has reached Earth."
function driver_inputs!(o::InputWriter, w::WindWindow, first_step::Int, travel::Float64)
    series = (w.bz, w.v, w.log_n, w.root_p, w.b, w.vbs, w.coupling, w.by)
    for (name, a) in zip(WINDOW_NAMES, series)
        put!(o, trailing_mean(a, 3), name, "_15"); put!(o, trailing_mean(a, 3, 3), name, "_30b"); put!(o, trailing_mean(a, 6, 6), name, "_60b")
        put!(o, trailing_mean(a, 12, 12), name, "_120b"); put!(o, trailing_mean(a, 24, 24), name, "_240b")
    end
    for (name, a) in (("vbs", w.vbs), ("nw", w.coupling), ("bz", w.bz), ("v", w.v), ("b", w.b), ("p", w.root_p))
        put!(o, trailing_mean(a, 48, 48), name, "_m8"); put!(o, trailing_mean(a, 288), name, "_m24")
    end
    for (name, a) in (("cold", w.cold), ("beta", w.beta), ("bx", w.bx)); put!(o, trailing_mean(a, 12), name, "_60"); put!(o, trailing_mean(a, 72), name, "_360"); end
    for (name, a) in (("bz", w.bz), ("b", w.b), ("v", w.v), ("by", w.by), ("n", w.log_n)); put!(o, trailing_sd(a, 12), name, "_sd60"); put!(o, trailing_sd(a, 72), name, "_sd360"); end
    low, high = trailing_extrema(w.bz, 12); put!(o, low, "bz_min60"); put!(o, high, "bz_max60")
    put!(o, trailing_extrema(w.bz, 72)[1], "bz_min360"); put!(o, trailing_extrema(w.b, 72)[2], "b_max360")
    put!(o, trailing_extrema(w.root_p, 36)[2], "p_max180"); put!(o, trailing_extrema(w.v, 288)[2], "v_max1440")
    put!(o, southward_run(w), "southward_run"); put!(o, travel, "travel")
    # wind in arrival time: element first_step + k of the window reaches Earth in step k after the issue
    ahead = 0
    @inbounds for k in 0:23
        i = first_step + k
        i <= WINDOW_BINS && i >= 1 && isfinite(w.vbs[i]) && (ahead += 1)
    end
    put!(o, ahead, "steps_ahead")
    for (name, a) in (("vbs", w.vbs), ("bz", w.bz), ("p", w.root_p), ("nw", w.coupling))
        for (lo, hi) in ((-36, -24), (-24, -12), (-12, -6), (-6, 0), (0, 3), (3, 6), (6, 9), (9, 12), (12, 16))
            total = 0.0; count = 0
            @inbounds for k in lo:hi-1
                i = first_step + k
                if 1 <= i <= WINDOW_BINS && isfinite(a[i]); total += a[i]; count += 1; end
            end
            put!(o, count > 0 ? total / count : NaN, name, "_a", 5lo)
        end
    end
    return nothing
end
