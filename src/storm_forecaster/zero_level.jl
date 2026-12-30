# Zero level of the index: what it shows without any storm.
#
# Dst is counted from quiet days. The level of these days changes from month to month, in the values that are shown in real time by
# about 6 nT rms and in some months by 30 nT, and it depends on the hour of the day. The difference between the index and the value that
# the wind alone gives with the storm equation shows this level. A weighted regression of the differences of the last two weeks on a
# constant and two daily waves estimates it. The storm equation then runs relative to this level, so that a start value too high or too low
# for the season is not taken for a storm that decays.

const ZERO_HOURS = 14 * 24
const ZERO_MEMORY_HOURS = 120.0
const ZERO_DEPTH_NT = 30.0                 # hours at this depth below the zero level count half, those of deep storms hardly at all
const ZERO_RIDGE_HOURS = (15.0, 30.0)      # hours of data that a level of zero is worth: for the constant and for the daily waves

"1, cos a, sin a, cos 2a and sin 2a for a minute of the day."
@inline daily_waves(minute::Real) = (a = 2pi * minute / 1440; (1.0, cos(a), sin(a), cos(2a), sin(2a)))
const HOUR_WAVES = ntuple(h -> daily_waves(60h - 30), 24)
const NO_WAVES = (0.0, 0.0, 0.0, 0.0, 0.0)

"Zero level as a function of the time of day; `hours` is the weight of the hours it comes from, `midnight` the minute of the day at the origin of the history."
struct ZeroLevel
    waves::NTuple{5,Float64}
    hours::Float64
    midnight::Int
end

"Zero level [nT] at `minute` of the history."
@inline zero_at(z::ZeroLevel, minute::Real) = sum(z.waves .* daily_waves(mod(minute + z.midnight, 1440)))

"""
    zero_level!(m, history, run, limits, hour)

Zero level from two weeks ending at `hour`, using only Dst and wind within `limits`. `m` is a 5 x 6 matrix to work in. Hours after
the last measured wind do not count. The regression is made twice: the second time the depth of each hour, and with it its weight, is
counted from the level that the first one gave.
"""
zero_level!(m::Matrix{Float64}, h::StormHistory, run::WindRun, limits::KnownUntil, hour::Integer) =
    zero_level!(m, h, run, limits, hour, zero_level!(m, h, run, limits, hour, ZeroLevel(NO_WAVES, 0.0, 0)))
function zero_level!(m::Matrix{Float64}, h::StormHistory, run::WindRun, limits::KnownUntil, hour::Integer, first::ZeroLevel)
    fill!(m, 0.0); total = 0.0; midnight = 60 * Dates.hour(h.origin)
    start = max(hour - ZERO_HOURS + 1, 0)
    last = min(hour, limits.hour, length(run.driven) - 1)
    if start <= last
        # A delayed Dst anchor shifts the whole fit back. The earliest
        # eligible wind bin is the end of its first hour minus travel.
        # A failed search has no timestamp and cannot support a fit.
        oldest = (Int(start) + 1) * STEPS_PER_HOUR - DRIVEN_TRAVEL_STEPS
        function newest(a, limit)
            j = min(limit, length(a))
            j < oldest && return NO_DATA
            value, age = last_value(a, j, j - oldest)
            return isfinite(value) ? j - age : NO_DATA
        end
        wind = min(newest(h.bz, limits.field), newest(h.v, limits.plasma))
        last = min(last, fld(wind + DRIVEN_TRAVEL_STEPS, STEPS_PER_HOUR) - 1)
    end
    @inbounds for t in start:last
        dst = hourly_dst(h, t); isfinite(dst) || continue
        driven = run.driven[t+1]; f = HOUR_WAVES[mod(t + midnight ÷ 60, 24)+1]
        w = run.measured[t+1]^2 * exp((t - hour) / ZERO_MEMORY_HOURS) / (1 + (min(dst - sum(first.waves .* f), driven, 0.0) / ZERO_DEPTH_NT)^2); total += w
        for i in 1:5
            a = w * f[i]; m[i, 6] += a * (dst - driven)
            for j in i:5; m[i, j] += a * f[j]; end
        end
    end
    for i in 1:5; m[i, i] += ZERO_RIDGE_HOURS[i == 1 ? 1 : 2]; for j in 1:i-1; m[i, j] = m[j, i]; end; end
    return ZeroLevel(solve_five!(m), total, midnight)
end

"Solution of five linear equations with a positive definite matrix; the sixth column holds the right side."
function solve_five!(m::Matrix{Float64})
    @inbounds for c in 1:4, r in c+1:5
        f = m[r, c] / m[c, c]
        for k in c+1:6; m[r, k] -= f * m[c, k]; end
    end
    e = m[5, 6] / m[5, 5]; d = (m[4, 6] - m[4, 5] * e) / m[4, 4]; c = (m[3, 6] - m[3, 4] * d - m[3, 5] * e) / m[3, 3]
    b = (m[2, 6] - m[2, 3] * c - m[2, 4] * d - m[2, 5] * e) / m[2, 2]
    return ((m[1, 6] - m[1, 2] * b - m[1, 3] * c - m[1, 4] * d - m[1, 5] * e) / m[1, 1], b, c, d, e)
end
