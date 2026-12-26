# Two-part ring-current equation in steps of five minutes.
#
# The pressure-corrected index D* = Dst - b*sqrt(P) + c0 is the sum of a fast and a slow part.
# Both receive energy from the southward electric field E = V*Bs [mV/m]:
#
#   Q(E, P)  = -a * x / sqrt(1 + (x/Es)^2) * (P / 3 nPa)^p,     x = max(E - E0, 0)      [nT/h]
#   d(fast)/dt = (1 - f) * Q - fast / tau(E),   tau(E) = tau_min + tau_extra / (1 + E / E_tau)  [h]
#   d(slow)/dt =      f  * Q - slow / tau_slow
#
# tau_min and Es are set as limits and are not free in the fit. With a free tau_min the fit finds decay times
# that are far too short for driving stronger than that of the storms it has seen.

const STEP_MINUTES = 5
const STEPS_PER_HOUR = 60 ÷ STEP_MINUTES
const STEP_HOURS = STEP_MINUTES / 60
const PRESSURE_REFERENCE_NPA = 3.0
const PRESSURE_MINIMUM_NPA = 0.3

"""
    StormEquation

Coefficients of the two-part ring-current equation. Fields and units: `pressure_term` b [nT/sqrt(nPa)],
`offset` c0 [nT], `efficiency` a [nT/h per mV/m], `threshold` E0 [mV/m], `decay_extra` tau_extra [h],
`decay_field` E_tau [mV/m], `saturation` Es [mV/m], `pressure_power` p, `slow_share` f,
`slow_decay` tau_slow [h], `decay_floor` tau_min [h].
"""
struct StormEquation
    pressure_term::Float64
    offset::Float64
    efficiency::Float64
    threshold::Float64
    decay_extra::Float64
    decay_field::Float64
    saturation::Float64
    pressure_power::Float64
    slow_share::Float64
    slow_decay::Float64
    decay_floor::Float64
    function StormEquation(values::Vararg{Real,11})
        q = new(Float64.(values)...)
        all(k -> isfinite(getfield(q, k)), 1:11) || throw(ArgumentError("coefficients of the storm equation must be finite"))
        q.efficiency > 0 && q.threshold >= 0 && q.decay_extra >= 0 && q.decay_field > 0 && q.saturation > 0 &&
            0 <= q.slow_share < 1 && q.slow_decay > 0 && q.decay_floor > 0 ||
            throw(ArgumentError("coefficients of the storm equation are outside their physical range"))
        return q
    end
end

"Rate of energy input [nT/h] for the electric field `e` [mV/m] at the reference pressure."
@inline function input_rate(q::StormEquation, e::Float64)
    x = max(e - q.threshold, 0.0)
    return -q.efficiency * x / sqrt(1 + (x / q.saturation)^2)
end

"Factor of the energy input for the pressure `p` [nPa]."
@inline pressure_factor(q::StormEquation, p::Float64) =
    (max(p, PRESSURE_MINIMUM_NPA) / PRESSURE_REFERENCE_NPA)^q.pressure_power

"Rate of energy input [nT/h] for the electric field `e` [mV/m] and the pressure `p` [nPa]."
@inline injection(q::StormEquation, e::Float64, p::Float64) =
    e <= q.threshold ? 0.0 : input_rate(q, e) * pressure_factor(q, p)

"Decay time of the fast part [h] for the electric field `e` [mV/m]."
@inline fast_decay(q::StormEquation, e::Float64) =
    q.decay_floor + q.decay_extra / (1 + e / q.decay_field)

"Part of the index that belongs to the magnetopause currents and the quiet level [nT]."
@inline pressure_level(q::StormEquation, p::Float64) = q.pressure_term * sqrt(max(p, 0.0)) - q.offset

"""
    split_level(equation, level, pressure, slow)

Splits a measured index level into the fast and the slow part. The slow part is limited to the
range between zero and the whole pressure-corrected level.
"""
@inline function split_level(q::StormEquation, level::Float64, pressure::Float64, slow::Float64)
    total = level - pressure_level(q, pressure)
    y = total >= 0 ? 0.0 : clamp(slow, total, 0.0)
    return total - y, y
end

"""
    run_storm!(hourly, equation, field, pressure, level, start_pressure, slow)

Steps the equation forward from the measured `level` [nT] and writes the mean index of each hour to
`hourly`. `field` and `pressure` hold one value for each five-minute step. Returns the index at the end
of the last step.
"""
function run_storm!(hourly::AbstractVector{Float64}, q::StormEquation, field::AbstractVector,
                    pressure::AbstractVector, level::Float64, start_pressure::Float64, slow::Float64)
    steps = STEPS_PER_HOUR * length(hourly)
    length(field) >= steps && length(pressure) >= steps ||
        throw(DimensionMismatch("the drivers end before the last forecast hour"))
    fill!(hourly, 0.0)
    x, y = split_level(q, level, start_pressure, slow)
    last_level = level
    @inbounds for k in 1:steps
        e = Float64(field[k]); p = Float64(pressure[k])
        rate = injection(q, e, p)
        xn = x + STEP_HOURS * ((1 - q.slow_share) * rate - x / fast_decay(q, e))
        yn = y + STEP_HOURS * (q.slow_share * rate - y / q.slow_decay)
        base = pressure_level(q, p)
        hourly[(k - 1) ÷ STEPS_PER_HOUR + 1] += (0.5 * (x + xn + y + yn) + base) / STEPS_PER_HOUR
        x = xn; y = yn; last_level = x + y + base
    end
    return last_level
end

"""
    run_back(equation, field, pressure, level, start_pressure, slow)

Runs the equation over wind that has already arrived. Returns the index at the end and the energy input
summed over the run [nT]. The difference between the measured index and this value is the recent error
of the equation.
"""
function run_back(q::StormEquation, field::AbstractVector, pressure::AbstractVector,
                  level::Float64, start_pressure::Float64, slow::Float64)
    x, y = split_level(q, level, start_pressure, slow); total = 0.0; p = start_pressure
    @inbounds for k in eachindex(field, pressure)
        e = Float64(field[k]); p = Float64(pressure[k]); rate = injection(q, e, p)
        x += STEP_HOURS * ((1 - q.slow_share) * rate - x / fast_decay(q, e))
        y += STEP_HOURS * (q.slow_share * rate - y / q.slow_decay)
        total += STEP_HOURS * rate
    end
    return x + y + pressure_level(q, p), total
end
