# Slow correction of the range width in live use.

const RANGE_STEP = 0.01
const RANGE_MISS_SHARE = 0.10
const RANGE_LIMITS = (-0.5, 0.9)

"""
    RangeControl()

Adjusts the central 90% ranges in live use. For each target a miss adds
`RANGE_STEP * 0.9` to the log width and a hit subtracts `RANGE_STEP * 0.1`.
The mean step is zero at a miss rate of one in ten. The log width stays in
`[-0.5,0.9]`. For fixed hourly distributions, the eighth factor preserves
the median of the minimum. Its endpoints move only as far as the hourly
probabilities allow. An increase can therefore leave a bound unchanged.
"""
struct RangeControl
    log_width::Vector{Float64}
    function RangeControl(log_width::AbstractVector{<:Real}=zeros(TARGET_COUNT))
        length(log_width) == TARGET_COUNT && all(isfinite, log_width) || throw(ArgumentError("$TARGET_COUNT finite values are needed"))
        return new(clamp.(Float64.(log_width), RANGE_LIMITS...))
    end
end

"Factors for the keyword `widths` of [`forecast`](@ref)."
range_widths(c::RangeControl) = exp.(c.log_width)

"""
    learn!(control, target, low, high, outcome)

Takes in the outcome of one past forecast for `target` (1 to 7: the forecast hour, 8: the lowest hour). Call it once for each
target and hour, when the outcome is known. A missing outcome changes nothing.
"""
function learn!(c::RangeControl, target::Integer, low::Real, high::Real, outcome::Real)
    isfinite(outcome) && isfinite(low) && isfinite(high) || return c
    low <= high || throw(ArgumentError("the lower bound exceeds the upper bound"))
    missed = !(low <= outcome <= high)
    c.log_width[target] = clamp(c.log_width[target] + RANGE_STEP * (missed - RANGE_MISS_SHARE), RANGE_LIMITS...)
    return c
end
