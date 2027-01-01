# A simultaneous interruption of all feeds. The service normally
# receives a completed wind bin with a five-minute delay. Recover the
# last contact from that cutoff, never from the age of a valid sample.
const SILENCE_ALIGNMENT_AVAILABLE = DateTime(2014)

function silence_minutes(issue, limits::KnownUntil, ages, level, driver, travel)
    0 < limits.index <= limits.field == limits.plasma || return 0
    # Bound the multiplication even for raw, untrimmed receipt cutoffs.
    0 <= issue && limits.field < fld(issue,STEP_MINUTES) || return 0
    contact = STEP_MINUTES*(limits.field+1)
    gap = issue-contact
    60 <= gap <= CURRENT_LIMIT_MINUTES || return 0
    limits.hour < fld(contact,60) || return 0
    field, _, index, dst = ages
    # Bz was current at last contact and the minute index was at most
    # ten minutes old. No newer ground information is present.
    field == gap+STEP_MINUTES && field <= index <= gap+10 &&
        min(index,dst)>60 || return 0
    # Round decision inputs as in the stored replay. Require driving
    # above the Burton threshold and at least one transit time of silence.
    -100f0 < Float32(level) < Inf && .5f0 < Float32(driver) < Inf &&
        0 < Float32(travel) <= gap || return 0
    return gap
end

# The seven entries are means of successive hours. A fractional shift
# weights the two overlapping hours by the length of the intersection.
@inline function aligned_hour(values, minutes)
    h, rest = divrem(minutes,60)
    left = values[h]
    return iszero(rest) ? left : left + (values[h+1]-left)*(rest/60)
end

function align_silence!(point, equation, previous, gap::Integer, level, driver)
    60 <= gap <= CURRENT_LIMIT_MINUTES ||
        throw(ArgumentError("silence alignment needs a delay of one to six hours"))
    length(point)==TARGET_COUNT && length(equation)==length(previous.equation)==
        length(previous.hourly)==FORECAST_HOURS ||
        throw(DimensionMismatch("expected seven-hour forecasts and a minimum"))
    Base.require_one_based_indexing(point,equation,previous.equation,previous.hourly)
    isfinite(level) && 0<=driver<Inf && isfinite(previous.level) &&
        all(isfinite,point) && all(isfinite,equation) &&
        all(isfinite,previous.equation) && all(isfinite,previous.hourly) ||
        throw(ArgumentError("nonfinite silence alignment input"))
    start, present = Float32(previous.level), Float32(level)
    min(start,present)>-100f0 || return false
    # Screen for a storm onset with the constant-lifetime Burton
    # approximation. Hold the wind fixed for one hour, without adding
    # pressure changes. This screen never supplies a forecast value.
    equilibrium = -7.7 * 5.4 * max(Float64(Float32(driver))-.5,0.)
    falling = present<start && equilibrium<present
    projected = Float64(present) + (equilibrium-present)*(-expm1(-1/7.7))
    onset = falling && present > -50f0 && projected <= -50
    deepening = falling && present <= -50f0
    # Compute every change from the unchanged points. In the tail, all
    # leads use the same final overlap. Updating it in place would move
    # the reference for later leads.
    last = 60FORECAST_HOURS-gap
    candidate = ntuple(FORECAST_HOURS) do h
        t = min(60h,last)
        oldtime = t+gap
        fit = aligned_hour(previous.hourly,oldtime)-aligned_hour(point,t)
        physics = aligned_hour(previous.equation,oldtime)-aligned_hour(equation,t)
        # At the last overlap continue only the discrepancy, letting
        # it decay with the constant 7.7 h ring-current lifetime.
        change = (fit+physics)/2
        # An earlier, quieter forecast may mask a new onset. During
        # continued injection do not extrapolate an upward adjustment
        # past the shared interval, even when both estimates agree.
        if (onset || (deepening && t<60h)) && change>0
            change = 0.
        end
        difference = change * exp((t-60h)/(60*7.7))
        old = point[h]
        next = clamp(old+clamp(difference/2,-10.,10.),LOWEST_DST_NT,HIGHEST_DST_NT)
        return changes_warning_class(old,next) ? old : next
    end
    moved = false
    for h in 1:FORECAST_HOURS
        point[h]==candidate[h] && continue
        point[h] = candidate[h]
        point[end] = min(point[end],candidate[h])
        moved = true
    end
    return moved
end
