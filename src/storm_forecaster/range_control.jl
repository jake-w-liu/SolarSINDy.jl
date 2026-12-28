# Slow correction of the range width in live use.

const RANGE_STEP = 0.01
const RANGE_MISS_SHARE = 0.10
const RANGE_LIMITS = (-0.5, 0.9)

"""
    RangeControl()

Keeps the 90% ranges honest in live use. For each of the eight targets the logarithm of the width grows by
`RANGE_STEP * 0.9` when an outcome lies outside its range and shrinks by `RANGE_STEP * 0.1` when it lies inside, so that it
stays where one outcome in ten is missed.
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
