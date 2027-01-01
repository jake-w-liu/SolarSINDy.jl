# The storm equation of O'Brien and McPherron (2000) as a second opinion in deep storms.
#
#   dD*/dt = -4.4 (E - 0.49) - D*/tau,    tau = 2.40 exp(9.74 / (4.69 + E)) h,    D* = D - 7.26 sqrt(P) + 11
#
# with E = V*Bs in mV/m, no input below 0.49 mV/m, and P in nPa. It starts from the same level and sees the same measured wind as
# the storm equation of this forecaster; after the newest measurement the wind relaxes to its ordinary value. The forecaster's own
# equation reacts more strongly to the driving and has the smaller errors where the wind is known. Several hours ahead the
# wind must be guessed, and in deep storms a weighted mean of both forecasts is then better than either.

@inline function second_step(x::Float64, e::Float64)
    tau = 2.40 * exp(9.74 / (4.69 + e)); equilibrium = e > 0.49 ? -4.4 * (e - 0.49) * tau : 0.0
    return equilibrium + (x - equilibrium) * exp(-STEP_HOURS / tau)
end
@inline second_pressure_term(p::Float64) = 7.26 * sqrt(p) - 11.0

# Both optional reference forecasts start at a fresh ground index. If
# all measured wind has arrived, references.jl uses the last measured
# half hour for the initial pressure correction, then relaxes the wind.
@inline function reference_start_pressure(w::WindWindow, now::PresentWind)
    now.first_step - 1 <= WINDOW_BINS && return now.arriving_pressure
    p = trailing_mean(w.pressure, 6)
    return isfinite(p) ? p : now.pressure
end

"Writes the index [nT] that the second equation gives for the seven forecast hours, and their lowest value, to `out`. `level` is counted from the zero level `zero` of each hour."
function run_second!(out::Vector{Float64}, w::WindWindow, now::PresentWind, level::Float64,
                     zero::AbstractVector{Float64}=NO_ZERO; driving=nothing, curve::HourlyCurve=Midpoints)
    length(out)==FORECAST_HOURS+1 && length(zero)==FORECAST_HOURS ||
        throw(DimensionMismatch("expected seven hours and their minimum"))
    if !isnothing(driving)
        length(driving)==FORECAST_HOURS && all(x -> 0 <= x < Inf, driving) ||
            throw(ArgumentError("expected seven finite nonnegative drivers"))
    end
    # The standard run is a trained input and uses pressure at issue time.
    p0 = isnothing(driving) ? now.arriving_pressure : reference_start_pressure(w, now)
    x = level - second_pressure_term(p0); fill!(out, 0.0)
    @inbounds for k in 1:FORECAST_STEPS
        i = now.first_step + k - 1
        if i <= WINDOW_BINS
            e = i >= 1 ? w.driver[i] : NaN; p = i >= 1 ? w.pressure[i] : NaN
            isfinite(e) || (e = now.driver); isfinite(p) || (p = now.pressure)
        else
            minutes = wind_age(i)
            e = isnothing(driving) ? continued(:relaxing, now.driver, minutes, NO_PRESSURES) :
                                      continued(:predicted, now.driver, minutes, driving, curve)
            p = later_pressure(now.pressure, minutes, false, NO_PRESSURES)
        end
        x = second_step(x, e); out[(k - 1) ÷ STEPS_PER_HOUR + 1] += (x + second_pressure_term(p)) / STEPS_PER_HOUR
    end
    for h in 1:FORECAST_HOURS; out[h] += zero[h]; end
    out[end] = minimum(view(out, 1:FORECAST_HOURS))
    return out
end

# The ground index is current, but its hourly anchor is delayed. Only a
# predicted crossing can trigger a blend. No future observation enters.
@inline function predicted_crossing(point, level, sd, ages)
    _, _, index, dst = ages
    return iszero(sd) && 0 <= index <= 10 && dst >= 60 && Float32(level) > -50f0 &&
           any(k -> point[k] < -50., 1:FORECAST_HOURS)
end

function mix_crossing!(point, reference, ages=nothing)
    length(point)==FORECAST_HOURS+1 && length(reference)>=FORECAST_HOURS ||
        throw(DimensionMismatch("expected seven hours and their minimum"))
    all(isfinite,point) && all(isfinite,reference) || throw(ArgumentError("nonfinite storm forecast"))
    # The speed window ends at the newest field measurement. A complete
    # gap removes the second-hour benefit in the joint-delay experiments.
    speed_gap = !isnothing(ages) && ages[2] - ages[1] >= STEP_MINUTES * TRAVEL_SPEED_BINS
    for k in 1:FORECAST_HOURS
        k == 2 && speed_gap && continue
        share = clamp((-50-point[k])/100, 0., .5)
        point[k] = clamp(point[k] + share*(reference[k]-point[k]), LOWEST_DST_NT, HIGHEST_DST_NT)
        point[end] = min(point[end],point[k])
    end
    return point
end

"""
    SecondOpinion(slope, start, limit, known)

Weight of the second equation in the forecasts of the seven hours. There are two reasons for a weight, and the larger one counts. The present
level is counted from the zero level.

  - A deep storm: the weight is zero while the level is above `start` [nT] and grows in proportion to the depth below it. 100 nT below
    `start` the weight for the seventh hour is `slope`.
  - A storm beyond the training: `known` [nT] is the level to which the training goes down often enough, in 40 different hours. Below it the trees
    have hardly seen an example, and the weight for the seventh hour grows to `limit` over the next 50 nT.

Both weights fall evenly to zero for the first hour, whose wind has mostly been measured. No weight exceeds `limit`.

The forecast of the lowest value gets no share, because a share made its errors larger. It still follows the hours: it is never
above the smallest of them.
"""
struct SecondOpinion
    slope::Float64
    start::Float64
    limit::Float64
    known::Float64
    function SecondOpinion(slope, start, limit, known)
        all(isfinite, (slope, start, limit, known)) && slope >= 0 && start <= 0 && 0 <= limit <= 1 && known <= 0 || throw(ArgumentError("the weight of the second equation is not described correctly"))
        return new(slope, start, limit, known)
    end
end
const BEYOND_TRAINING_NT = 50.0                          # over this depth below `known` the weight grows to its limit

"Weight of the second equation for a forecast `hour` at the present `level` [nT], counted from the zero level."
@inline function opinion_weight(o::SecondOpinion, hour::Int, level::Float64)
    part = (hour - 1) / (FORECAST_HOURS - 1)
    return max(min(o.slope * part * max(o.start - level, 0.0) / 100, o.limit), o.limit * part * clamp((o.known - level) / BEYOND_TRAINING_NT, 0.0, 1.0))
end
