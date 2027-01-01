# Histories of the solar wind at L1 and of the storm index on a regular five-minute axis, and the
# part of them that is known at a time of issue.

const EARTH_RADIUS_KM = 6371.2
const L1_DISTANCE_RE = 235.0
const BOW_SHOCK_DISTANCE_RE = 14.0
const QUIET_FIELD_MV_M = 0.35
const QUIET_PRESSURE_NPA = 2.0
const TYPICAL_SPEED_KM_S = 420.0

"""
Smallest and largest believable value of `bx`, `by`, `bz`, `b`, `v`, `n`, `t`, `p` and the storm index.
The fastest solar wind measured at 1 AU moved at about 2200 km/s and the strongest field was about 110 nT.
The limits leave room for storms several times larger than those of the space age.
"""
const VALID_RANGE = (FIELD_COMPONENT_RANGE, FIELD_COMPONENT_RANGE, FIELD_COMPONENT_RANGE,
                     FIELD_MAGNITUDE_RANGE, (150.0, 5000.0),
                     (0.0, 1000.0), (100.0, 1e9), (0.0, PRESSURE_MAXIMUM_NPA), (-3000.0, 500.0))
@inline valid_value(x, limits) = isfinite(x) && limits[1] <= x <= limits[2] ? Float64(x) : NaN
valid_values(x, limits) = Float64[valid_value(a, limits) for a in x]

# The four columns used by WindRun can be shared by several editions of
# an index. Check revisions in constant time, even on decades of history.
mutable struct WindSeries <: AbstractVector{Float64}
    const data::Vector{Float64}
    const limits::NTuple{2,Float64}
    revision::UInt64
    WindSeries(data::Vector{Float64}, limits) = new(data, limits, 0)
end
Base.size(a::WindSeries) = size(a.data)
Base.IndexStyle(::Type{WindSeries}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::WindSeries, i::Int) = a.data[i]
Base.@propagate_inbounds function Base.setindex!(a::WindSeries, value, i::Int)
    a.data[i] = valid_value(value, a.limits)
    a.revision += UInt64(1)
    return a
end
Base.copy(a::WindSeries) = copy(a.data)
Base.write(io::IO, a::WindSeries) = write(io, a.data)

"""
    StormHistory

Five-minute means of the solar wind at L1 and of a minute-scale storm index, together with hourly Dst.
Bin `j` holds the mean over the minutes `(5(j-1), 5j]` after `origin`, counted at the time of
measurement, so that it is complete `5j` minutes after `origin`. `dst[k]` belongs to the hour that begins
`first_hour + k - 1` hours after `origin`. Missing values are `NaN`.

Units: field in nT (GSM), speed in km/s, density in cm^-3, temperature in K, pressure in nPa, index and
Dst in nT. Values outside the physical range of `VALID_RANGE` count as missing.
The wind columns `bz`, `b`, `v` and `p` are fixed-length vectors that track edits.
Writing one of those measurements applies its physical limits and invalidates
wind runs shared with other index editions. The other columns are ordinary
vectors. Their limits are applied again when the forecast reads them.
Finish all updates before forecasting. Use `copy` to get an independent plain vector.
"""
struct StormHistory
    origin::DateTime
    bx::Vector{Float64}
    by::Vector{Float64}
    bz::WindSeries
    b::WindSeries
    v::WindSeries
    n::Vector{Float64}
    t::Vector{Float64}
    p::WindSeries
    index::Vector{Float64}
    first_hour::Int
    dst::Vector{Float64}
    function StormHistory(origin::DateTime, bx, by, bz, b, v, n, t, p, index, first_hour::Integer, dst)
        series = map(valid_values, (bx, by, bz, b, v, n, t, p, index), VALID_RANGE)
        all(length(s) == length(series[1]) for s in series) ||
            throw(DimensionMismatch("the five-minute series differ in length"))
        minute(origin) == 0 && second(origin) == 0 && millisecond(origin) == 0 ||
            throw(ArgumentError("the origin of a history must be a full hour"))
        x, y, z, field, speed, density, temp, pressure, level = series
        return new(origin, x, y, WindSeries(z, VALID_RANGE[3]), WindSeries(field, VALID_RANGE[4]),
                   WindSeries(speed, VALID_RANGE[5]), density, temp, WindSeries(pressure, VALID_RANGE[8]),
                   level, Int(first_hour), valid_values(dst, VALID_RANGE[end]))
    end
    "Replace hourly values, sharing the wind. Use copy_index=true before revising the minute index."
    StormHistory(h::StormHistory, dst::AbstractVector; copy_index::Bool=false) =
        new(h.origin, h.bx, h.by, h.bz, h.b, h.v, h.n, h.t, h.p, copy_index ? copy(h.index) : h.index,
            h.first_hour, valid_values(dst, VALID_RANGE[end]))
end

# An index edition is a mutable vector shared by the real-time replay.
# Check only the samples read by a forecast, without copying the history.
struct IndexReadings <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(a::IndexReadings) = size(a.data)
Base.IndexStyle(::Type{IndexReadings}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::IndexReadings, i::Int) = valid_value(a.data[i], VALID_RANGE[9])

"Number of five-minute bins of a history."
bin_count(h::StormHistory) = length(h.bz)

function check_history_shape(h::StormHistory)
    length(h.bx) == length(h.by) == bin_count(h) == length(h.b) == length(h.v) ==
        length(h.n) == length(h.t) == length(h.p) == length(h.index) ||
        throw(DimensionMismatch("the five-minute series differ in length"))
    return nothing
end

"Minutes from the origin of the history to `time`."
minutes_after(h::StormHistory, time::DateTime) = Int(fld(Dates.value(time - h.origin), 60_000))

"Dst of the hour that begins `hour` hours after the origin; `NaN` when it is not in the history."
@inline function hourly_dst(h::StormHistory, hour::Integer)
    # A negative first hour is valid when the hourly series starts
    # before the wind. Compare in signed offsets even for unsigned input.
    typemin(Int) <= hour <= typemax(Int) || return NaN
    offset = Int128(Int(hour)) - h.first_hour
    return 0 <= offset < length(h.dst) ? valid_value(h.dst[Int(offset)+1], VALID_RANGE[end]) : NaN
end

"""
    KnownUntil(field, plasma, index, hour, level_error=0.0)

What is known at a time of issue. `field`, `plasma` and `index` are the numbers of the newest five-minute
bins with magnetic field, plasma and storm-index data. `hour` is the last hour (after the origin) with a
known Dst value. `level_error` is the standard error [nT] of the newest index on the Dst scale: zero for the
values of the archive, about 1 to 5 nT for real-time estimates from a few stations.
"""
struct KnownUntil
    field::Int
    plasma::Int
    index::Int
    hour::Int
    level_error::Float64
    function KnownUntil(field::Integer, plasma::Integer, index::Integer, hour::Integer, level_error::Real)
        sd = Float64(level_error)
        isfinite(sd) && sd >= 0 || throw(ArgumentError("level_error must be a finite, nonnegative standard error in nT"))
        return new(field, plasma, index, hour, sd)
    end
end
KnownUntil(field::Integer, plasma::Integer, index::Integer, hour::Integer) = KnownUntil(field, plasma, index, hour, 0.0)

"""
    known_at(issue_minute; wind_delay=5, index_delay=5)

Data known at `issue_minute` when wind and index arrive with the given delays in minutes and Dst is known
for every finished hour.
"""
function known_at(issue::Integer; wind_delay::Integer=5, plasma_delay::Integer=wind_delay,
                  index_delay::Integer=5, dst_delay_hours::Integer=0, level_error::Real=0.0)
    typemin(Int) <= issue <= typemax(Int) || throw(ArgumentError("issue must fit in an Int"))
    all(d -> 0 <= d <= typemax(Int), (wind_delay, plasma_delay, index_delay, dst_delay_hours)) ||
        throw(ArgumentError("observation delays must fit in a nonnegative Int"))
    # A delay can reach before the origin. Unsigned subtraction would
    # wrap that cutoff into the future and admit unreceived observations.
    t = Int(issue)
    bin(delay) = fld(Base.checked_sub(t, Int(delay)), STEP_MINUTES)
    hour = Base.checked_sub(fld(t, 60) - 1, Int(dst_delay_hours))
    return KnownUntil(bin(wind_delay), bin(plasma_delay), bin(index_delay), hour, level_error)
end

const AGE_LIMIT_BINS = 5 * 288
const FIELD_AGE_LIMIT_BINS = 2 * 288
const NO_DATA = 0            # bin number of a lost stream
const NO_HOUR = -1_000_000   # hour number when no Dst value is known

"""
    newest_known(history, known, issue)

The limits of `known` moved back to the newest values that exist. A stream that has stopped looks the same
whether its data are missing in the history or were cut off by `known`. A stream counts as lost (`NO_DATA`,
`NO_HOUR`) when its newest value is older than five days, for the magnetic field two days.
"""
function newest_known(h::StormHistory, k::KnownUntil, issue::Integer)
    issue = Int(issue)
    now = fld(issue, 5)
    function back(a, j, limit)
        j = min(j, length(a), now); j < 1 && return NO_DATA
        x, age = last_value(a, j, limit)
        return isfinite(x) && now - j + age <= limit ? j - age : NO_DATA
    end
    hour = NO_HOUR
    for t in min(k.hour, fld(issue, 60) - 1):-1:fld(issue, 60)-AGE_LIMIT_BINS÷12
        if isfinite(hourly_dst(h, t)); hour = t; break; end
    end
    return KnownUntil(back(h.bz, k.field, FIELD_AGE_LIMIT_BINS), back(h.v, k.plasma, AGE_LIMIT_BINS), back(IndexReadings(h.index), k.index, AGE_LIMIT_BINS), hour, k.level_error)
end

const WINDOW_BINS = 384

"""
    WindWindow

The last 32 hours of wind before the newest magnetic-field measurement, with the derived quantities the
forecaster uses. Data that are not known at the time of issue never enter. One window is reused for
many issues.
"""
struct WindWindow
    bx::Vector{Float64}
    by::Vector{Float64}
    bz::Vector{Float64}
    b::Vector{Float64}
    v::Vector{Float64}
    log_n::Vector{Float64}
    log_t::Vector{Float64}
    root_p::Vector{Float64}
    speed::Vector{Float64}          # speed with gaps filled by the last known value
    vbs::Vector{Float64}            # V*Bs [mV/m] from measured values only
    driver::Vector{Float64}         # V*Bs with filled speed and short gaps of Bz closed
    pressure::Vector{Float64}       # dynamic pressure with gaps of up to two hours closed
    beta::Vector{Float64}
    cold::Vector{Float64}           # log of the temperature relative to that expected from the speed
    coupling::Vector{Float64}       # Newell coupling
end
WindWindow() = WindWindow((fill(NaN, WINDOW_BINS) for _ in 1:15)...)

const PRESSURE_FILL_BINS = 24
const FIELD_FILL_BINS = 6
const SPEED_MEMORY_BINS = 5 * 288

# Speed during times without plasma data. The last measured speed fades towards the typical one. A strong field
# measured in the meantime shows that a shock or an ejection has arrived, which moves faster than the wind before.
# Fitted to 1995-2013 without 2003, with data removed at random times; 24 hours after the last plasma data the error
# in fields above 25 nT falls from 246 to 94 km/s in 2014-2026.
const SPEED_FADE_H = 60.0
const SPEED_FIELD_TIME_H = 12.0
const SPEED_PER_FIELD = 8.4        # km/s for each nT of the strongest hourly field above the quiet one
const SPEED_FIELD_QUIET_NT = 6.0
const SPEED_FIELD_SETTLE = 26.0    # km/s
const SPEED_GUESS_RANGE = (250.0, 2500.0)

"Last measured speed, the time since then in bins and the strongest hourly mean field since then."
mutable struct SpeedKeeper
    speed::Float64
    age::Int
    strongest::Float64
end
SpeedKeeper() = SpeedKeeper(NaN, SPEED_MEMORY_BINS, 0.0)

"Takes the next bin with the speed `v` and the mean field `b` of the last hour; returns the speed to be used."
@inline function keep!(k::SpeedKeeper, v::Float64, b::Float64)
    if isfinite(v)
        k.speed = v; k.age = 0; k.strongest = 0.0
        return v
    end
    k.age += 1
    isfinite(b) && (k.strongest = max(k.strongest, b))
    hours = k.age / STEPS_PER_HOUR
    kept = isfinite(k.speed) ? (k.speed - TYPICAL_SPEED_KM_S) * exp(-hours / SPEED_FADE_H) : 0.0
    grown = (1 - exp(-hours / SPEED_FIELD_TIME_H)) * (SPEED_PER_FIELD * max(k.strongest - SPEED_FIELD_QUIET_NT, 0.0) - SPEED_FIELD_SETTLE)
    return clamp(TYPICAL_SPEED_KM_S + kept + grown, SPEED_GUESS_RANGE...)
end

"Mean of `a` over the hour that ends with bin `j`, from the bins up to `known`; `NaN` with fewer than five values."
@inline hour_mean(a::AbstractVector{Float64}, j::Int, known::Int=j) = trailing_mean(a, STEPS_PER_HOUR, 0, 0.34, j, known)

"The keeper as it stands at the end of bin `j`, from the plasma up to bin `plasma` and the field up to bin `field` of the last five days."
function speed_keeper(h, j::Int, plasma::Int, field::Int=j)
    speed, age = last_value(h.v, min(j, plasma), SPEED_MEMORY_BINS)
    k = SpeedKeeper(speed, isfinite(speed) ? 0 : SPEED_MEMORY_BINS, 0.0); isfinite(speed) || return k
    for i in min(j, plasma)-age+1:j; keep!(k, NaN, hour_mean(h.b, i, field)); end
    return k
end

"Most recent finite value of `a` at or before bin `j`, looking back at most `limit` bins, and its age."
@inline function last_value(a::AbstractVector{Float64}, j::Int, limit::Int)
    @inbounds for age in 0:limit
        k = j - age
        k < 1 && break
        k <= length(a) && isfinite(a[k]) && return a[k], age
    end
    return NaN, limit + 1
end

"""
    fill_window!(w, history, known)

Copies the known wind into `w`. Element `WINDOW_BINS` is the newest bin with magnetic-field data.
"""
function fill_window!(w::WindWindow, h::StormHistory, known::KnownUntil)
    newest = known.field; plasma = min(known.plasma, newest); first = newest - WINDOW_BINS
    keeper = speed_keeper(h, min(first, bin_count(h)), plasma)
    field, field_age = last_value(h.bz, first, FIELD_FILL_BINS)
    press, press_age = last_value(h.p, min(first, plasma), PRESSURE_FILL_BINS)
    press_age += max(first - plasma, 0)          # the age counts from the bin before the window
    inside(j) = 1 <= j <= bin_count(h)
    @inbounds for i in 1:WINDOW_BINS
        j = first + i; has_field = inside(j); has_plasma = has_field && j <= plasma
        bx = has_field ? valid_value(h.bx[j], VALID_RANGE[1]) : NaN
        by = has_field ? valid_value(h.by[j], VALID_RANGE[2]) : NaN
        bz = has_field ? h.bz[j] : NaN; b = has_field ? h.b[j] : NaN
        v = has_plasma ? h.v[j] : NaN; p = has_plasma ? h.p[j] : NaN
        n = has_plasma ? valid_value(h.n[j], VALID_RANGE[6]) : NaN
        t = has_plasma ? valid_value(h.t[j], VALID_RANGE[7]) : NaN
        w.b[i] = b
        filled = keep!(keeper, v, isfinite(v) ? NaN : hour_mean(h.b, min(j, bin_count(h))))
        if isfinite(bz); field = bz; field_age = 0; else; field_age += 1; end
        if isfinite(p); press = p; press_age = 0; else; press_age += 1; end
        w.bx[i] = bx; w.by[i] = by; w.bz[i] = bz; w.v[i] = v
        w.log_n[i] = isfinite(n) ? log(max(n, 0.05)) : NaN
        w.log_t[i] = isfinite(t) ? log(max(t, 1e3)) : NaN
        w.root_p[i] = isfinite(p) ? sqrt(max(p, 0.0)) : NaN
        w.speed[i] = filled
        w.vbs[i] = isfinite(v) && isfinite(bz) ? v * max(-bz, 0.0) * 1e-3 : NaN
        w.driver[i] = field_age <= FIELD_FILL_BINS && isfinite(field) ? filled * max(-field, 0.0) * 1e-3 : NaN
        w.pressure[i] = press_age <= PRESSURE_FILL_BINS && isfinite(press) ? press : NaN
        if isfinite(v) && isfinite(t)
            expected = (v < 500 ? (0.031 * v - 5.1)^2 : 0.51 * v - 142) * 1e3
            w.cold[i] = log(max(t, 1e3) / max(expected, 1e3))
        else
            w.cold[i] = NaN
        end
        w.beta[i] = isfinite(t) && isfinite(n) && isfinite(b) ?
            log(max((t * 4.16e-5 + 5.34) * n / max(b, 0.3)^2, 1e-3)) : NaN
        if isfinite(v) && isfinite(by) && isfinite(bz)
            transverse = hypot(by, bz)
            w.coupling[i] = v^(4 / 3) * transverse^(2 / 3) * abs(sin(atan(abs(by), bz) / 2))^(8 / 3) * 1e-3
        else
            w.coupling[i] = NaN
        end
    end
    return w
end

"""
Mean of the `width` values that end `skip` values before the end `last`; `NaN` when fewer than `share` of them are known.
Values after element `known` are not used.
"""
@inline function trailing_mean(a::AbstractVector{Float64}, width::Int, skip::Int=0, share::Float64=0.34, last::Int=length(a), known::Int=length(a))
    hi = last - skip; lo = max(hi - width + 1, 1); total = 0.0; count = 0
    @inbounds for i in lo:min(hi, known, length(a))
        x = a[i]
        if isfinite(x); total += x; count += 1; end
    end
    return count >= max(1.0, share * width) ? total / count : NaN
end

"Standard deviation over the last `width` values."
@inline function trailing_sd(a::AbstractVector{Float64}, width::Int, last::Int=length(a))
    total = 0.0; square = 0.0; count = 0
    @inbounds for i in max(last - width + 1, 1):min(last, length(a))
        x = a[i]
        if isfinite(x); total += x; square += x * x; count += 1; end
    end
    count >= max(2.0, 0.34 * width) || return NaN
    m = total / count
    return sqrt(max(square / count - m * m, 0.0))
end

"Smallest and largest known value among the last `width` values."
@inline function trailing_extrema(a::AbstractVector{Float64}, width::Int, last::Int=length(a))
    low = Inf; high = -Inf
    @inbounds for i in max(last - width + 1, 1):min(last, length(a))
        x = a[i]
        if isfinite(x); low = min(low, x); high = max(high, x); end
    end
    return low == Inf ? (NaN, NaN) : (low, high)
end
