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
const PRESSURE_MAXIMUM_NPA = 5000.0

"""
    StormEquation(values...; integration=:auto)

Coefficients of the two-part ring-current equation. Fields and units: `pressure_term` b [nT/sqrt(nPa)],
`offset` c0 [nT], `efficiency` a [nT/h per mV/m], `threshold` E0 [mV/m], `decay_extra` tau_extra [h],
`decay_field` E_tau [mV/m], `saturation` Es [mV/m], `pressure_power` p, `slow_share` f,
`slow_decay` tau_slow [h], `decay_floor` tau_min [h].

The original fits use five-minute Euler steps with the mean of the two endpoints.
`:analytic` integrates both the state and its mean exactly for constant field and pressure
in each bin. `:auto` preserves the fitted scheme except for a decay time shorter than one
step, where it uses `:analytic`. Explicit `:euler` rejects these short time constants.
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
    integration::Symbol
    function StormEquation(values::Vararg{Real,11}; integration::Symbol=:auto)
        p = Float64.(values)
        all(isfinite, p) || throw(ArgumentError("coefficients of the storm equation must be finite"))
        integration in (:auto, :euler, :analytic) || throw(ArgumentError("unknown integration method"))
        # A free Euler decay multiplies the state by (1 - Δ/τ). A negative
        # multiplier reverses the sign of the current even with no forcing.
        stiff = min(p[10], p[11]) < STEP_HOURS
        stiff && integration == :euler && throw(ArgumentError("decay time shorter than an Euler step"))
        method = integration == :auto ? (stiff ? :analytic : :euler) : integration
        q = new(p..., method)
        q.efficiency > 0 && q.threshold >= 0 && q.decay_extra >= 0 && q.decay_field > 0 && q.saturation > 0 &&
            0 <= q.slow_share < 1 && q.slow_decay > 0 && q.decay_floor > 0 ||
            throw(ArgumentError("coefficients of the storm equation are outside their physical range"))
        # All forcings are bounded by efficiency × saturation × pressure
        # factor. Also bound the equilibria and the correction to the index
        # before the forecast computes second moments of the drawn winds.
        decay = max(q.slow_decay, q.decay_floor + q.decay_extra)
        forcing = q.efficiency * q.saturation
        factor = max(pressure_factor(q, PRESSURE_MINIMUM_NPA), pressure_factor(q, PRESSURE_MAXIMUM_NPA))
        base = abs(q.offset) + abs(q.pressure_term) * sqrt(PRESSURE_MAXIMUM_NPA)
        bound = base + max(1., decay) * forcing * factor
        isfinite(factor) && isfinite(decay) && bound < sqrt(floatmax(Float64)) / 4 ||
            throw(ArgumentError("coefficients overflow the range of the storm equation"))
        return q
    end
end

"Rate of energy input [nT/h] for the electric field `e` [mV/m] at the reference pressure."
@inline function input_rate(q::StormEquation, e::Float64)
    x = max(e - q.threshold, 0.0)
    u = x / q.saturation
    # Dividing by x before squaring retains the finite saturation limit
    # even for fields whose square would overflow.
    if u > sqrt(floatmax(Float64)) / 2 || !isfinite(q.efficiency * x)
        return -(q.efficiency * q.saturation) / sqrt(1 + (q.saturation / x)^2)
    end
    return -q.efficiency * x / sqrt(1 + u^2)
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

# For a constant source s on one bin, dx/dt = s - x/τ. With z=Δ/τ,
# end = x exp(-z) + Δ s ϕ₁ and mean = x ϕ₁ + Δ s ϕ₂ where
# ϕ₁=(1-exp(-z))/z and ϕ₂=(1-ϕ₁)/z. Expand ϕ₂ near zero to avoid
# cancellation. In particular the τ→∞ mean of the added current is Δs/2.
@inline function analytic_step(x::Float64, source::Float64, tau::Float64)
    z = STEP_HOURS / tau
    if isinf(z)
        # An extremely short positive lifetime can overflow Δ/τ.
        # Its equilibrium can still be representable.
        equilibrium = tau * source
        return equilibrium, muladd(tau / STEP_HOURS, x, equilibrium)
    elseif z < 0.125
        b = evalpoly(-z, (1/2, 1/6, 1/24, 1/120, 1/720, 1/5040, 1/40320, 1/362880, 1/3628800, 1/39916800))
        a = muladd(-z, b, 1.0)
        decay = muladd(-z, a, 1.0)
    else
        decay = exp(-z)
        a = (1.0 - decay) / z
        b = (1.0 - a) / z
    end
    impulse = STEP_HOURS * source
    return muladd(decay, x, a * impulse), muladd(a, x, b * impulse)
end

@inline function storm_step(q::StormEquation, x::Float64, y::Float64, e::Float64, rate::Float64)
    fast = (1 - q.slow_share) * rate
    slow = q.slow_share * rate
    tau = fast_decay(q, e)
    if q.integration == :analytic
        xn, u = analytic_step(x, fast, tau)
        yn, v = analytic_step(y, slow, q.slow_decay)
        return xn, yn, u + v
    end
    xn = x + STEP_HOURS * (fast - x / tau)
    yn = y + STEP_HOURS * (slow - y / q.slow_decay)
    return xn, yn, 0.5 * (x + xn + y + yn)
end

@inline slow_multiplier(q::StormEquation) = q.integration == :analytic ?
    first(analytic_step(1.0, 0.0, q.slow_decay)) : 1 - STEP_HOURS / q.slow_decay

"""
    run_storm!(hourly, equation, field, pressure, level, start_pressure, slow)

Steps the equation forward from the measured `level` [nT] and writes the mean index of each hour to
`hourly`. `field` and `pressure` hold one value for each five-minute step. Returns the index at the end
of the last step.
"""
function run_storm!(hourly::AbstractVector{Float64}, q::StormEquation, field::AbstractVector,
                    pressure::AbstractVector, level::Float64, start_pressure::Float64, slow::Float64)
    Base.require_one_based_indexing(hourly, field, pressure)
    steps = Base.checked_mul(STEPS_PER_HOUR, length(hourly))
    length(field) >= steps && length(pressure) >= steps ||
        throw(DimensionMismatch("the drivers end before the last forecast hour"))
    (Base.mightalias(hourly, field) || Base.mightalias(hourly, pressure)) &&
        throw(ArgumentError("forecast output must be separate from the drivers"))
    fill!(hourly, 0.0)
    x, y = split_level(q, level, start_pressure, slow)
    last_level = level
    @inbounds for k in 1:steps
        e = Float64(field[k]); p = Float64(pressure[k])
        rate = injection(q, e, p)
        xn, yn, average = storm_step(q, x, y, e, rate)
        base = pressure_level(q, p)
        hourly[(k - 1) ÷ STEPS_PER_HOUR + 1] += (average + base) / STEPS_PER_HOUR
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
        x, y, _ = storm_step(q, x, y, e, rate)
        total += STEP_HOURS * rate
    end
    return x + y + pressure_level(q, p), total
end
