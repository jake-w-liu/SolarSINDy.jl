# Estimate the offset between SYM-H and hourly Dst from the same
# available measurements as storm_level. Never use a later Dst release.
const DST_OFFSET_AVAILABLE = DateTime(2014)

function dst_offset_change(level, ages, error_sd, driver, offset, mean_offset)
    field, plasma, index, dst = ages
    0 <= min(field,plasma,index) && max(field,plasma,index)<=10 || return 0.
    120<=dst<420 && iszero(error_sd) || return 0.
    # Match the precision of the recorded inputs in a replay. In
    # particular, the threshold decisions cannot depend on extra digits
    # available only during a direct forecast.
    start, electric = Float32(level), Float32(driver)
    -Inf<start<=-50f0 && 0<=electric<Inf || return 0.
    a, b = Float64(Float32(offset)), Float64(Float32(mean_offset))
    isfinite(a) && isfinite(b) || return 0.
    # Mix one quarter of the six-hour average into the last offset.
    # Do not infer recovery from an old baseline during active injection.
    correction = clamp((b-a)/4,-5.,5.)
    return electric>.5f0 ? min(0.,correction) : correction
end

function dst_offset_point!(point, level, ages, error_sd, driver, offset, mean_offset)
    length(point)==TARGET_COUNT ||
        throw(DimensionMismatch("expected seven Dst estimates and the minimum"))
    Base.require_one_based_indexing(point)
    delta = dst_offset_change(level,ages,error_sd,driver,offset,mean_offset)
    iszero(delta) && return false
    all(isfinite,point) || throw(ArgumentError("nonfinite Dst estimates"))
    moved = false
    for h in 1:3
        old = point[h]
        y = clamp(old+delta,LOWEST_DST_NT,HIGHEST_DST_NT)
        (old==y || changes_warning_class(old,y)) && continue
        point[h] = y
        point[end] = min(point[end],y)
        moved = true
    end
    return moved
end
