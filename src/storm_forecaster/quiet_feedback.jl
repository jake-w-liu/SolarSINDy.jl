# Slow residuals in quiet conditions. This belongs to a single model and
# receipt sequence. An hour is identified by its forecast issue, not the
# arrival date of a delayed observation or the target date.
const QUIET_WINDOW = 60
const QUIET_DELAY = 26
const QUIET_DAYS = QUIET_WINDOW + QUIET_DELAY + 2
const QUIET_LIMITS = (-50.,-100.,-150.,-200.,-300.)
const HourlyResiduals = NTuple{FORECAST_HOURS,Float64}

mutable struct QuietHistory
    through::DateTime
    latest_late::DateTime
    days::Vector{Int}
    totals::Matrix{Float64}
    hours::Matrix{UInt32}
end

QuietHistory() = QuietHistory(typemin(DateTime),typemin(DateTime),fill(typemin(Int),QUIET_DAYS),
    zeros(FORECAST_HOURS,QUIET_DAYS),zeros(UInt32,FORECAST_HOURS,QUIET_DAYS))

Base.copy(q::QuietHistory) = QuietHistory(q.through,q.latest_late,copy(q.days),copy(q.totals),copy(q.hours))

# A request is local to a single forecast. It exposes the unadjusted fit
# to the receipt queue without modifying a previously committed history.
mutable struct QuietRequest
    history::QuietHistory
    cutoff::Union{Nothing,DateTime}
    raw::Union{Nothing,HourlyResiduals}
    shifts::Union{Nothing,HourlyResiduals}
end

# A simulated Dst page can lag behind a current station estimate.
# A summary already containing a late observation unavailable at that
# cutoff cannot be reused. Ordinary nine-hour updates are excluded by
# the complete-day boundary in quiet_window.
function require_quiet_cutoff(q::QuietHistory,cutoff::DateTime)
    cutoff>=q.latest_late || throw(ArgumentError("late observation after the requested cutoff"))
    return nothing
end

function QuietRequest(q::QuietHistory,cutoff::Union{Nothing,DateTime}=nothing)
    isnothing(cutoff) || require_quiet_cutoff(q,cutoff)
    return QuietRequest(q,cutoff,nothing,nothing)
end

# A second update for the same issue and lead must never count twice.
# The archive has completed hours. Quick-look receipts must also pass
# their own stricter publication delay and screening at the source.
function record_quiet!(q::QuietHistory, issue::DateTime, lead::Int, point::Real,
                       actual::Real, received::DateTime)
    1<=lead<=FORECAST_HOURS && floor(issue,Hour)==issue ||
        throw(ArgumentError("expected a full-hour issue and a forecast lead"))
    received>=q.through && received>=issue+Hour(lead) ||
        throw(ArgumentError("out-of-order feedback or incomplete target"))
    p,y = Float64(point),Float64(actual)
    isfinite(p) && isfinite(y) || throw(ArgumentError("nonfinite point or feedback"))
    day = Dates.value(Date(issue))
    day > Dates.value(Date(received))-QUIET_DAYS ||
        throw(ArgumentError("feedback older than the retained history"))
    j = mod1(day,QUIET_DAYS)
    if q.days[j]!=day
        q.days[j] = day
        fill!(view(q.totals,:,j),0.)
        fill!(view(q.hours,:,j),0x00000000)
    end
    bit = UInt32(1)<<hour(issue)
    iszero(q.hours[lead,j] & bit) || throw(ArgumentError("duplicate hourly feedback"))
    q.hours[lead,j] |= bit
    limit = 18sqrt(lead)
    q.totals[lead,j] += clamp(y-p,-limit,limit)
    q.through = received
    received>issue+Hour(9) && (q.latest_late = received)
    return nothing
end

# At most 60 complete issue days from the current UTC year. The shortest
# separation is five days plus nine hours for the seven targets to settle.
# At the age cap the duration is unknown. Leave room for the longer
# interruptions of the two wind streams or of the ground measurements.
function quiet_window(issue::DateTime, ages, arrived::DateTime=issue)
    arrived<=issue || throw(ArgumentError("future observation cutoff"))
    f,b,m,h = ages
    delay = max(f,b)>=5AGE_LIMIT_BINS ? QUIET_DELAY : max(m,h)>=5AGE_LIMIT_BINS ? 11 : 5
    stop = Dates.value(Date(min(issue-Day(delay),arrived)-Hour(9)))
    start = max(Dates.value(Date(year(issue))),stop-QUIET_WINDOW)
    if stop>start && start<=Dates.value(Date(issue))-QUIET_DAYS
        throw(ArgumentError("observation cutoff exceeds retained history"))
    end
    return start,stop
end

function quiet_shifts(q::QuietHistory, issue::DateTime, ages, arrived::DateTime=issue)
    issue>=q.through || throw(ArgumentError("future quiet feedback"))
    require_quiet_cutoff(q,arrived)
    start,stop = quiet_window(issue,ages,arrived)
    return ntuple(FORECAST_HOURS) do k
        total = 0.
        n = 0
        for day in start:stop-1
            j = mod1(day,QUIET_DAYS)
            q.days[j]==day || continue
            total += q.totals[k,j]
            n += count_ones(q.hours[k,j])
        end
        # Shrink the clipped mean toward zero with the weight of 21 days.
        bound = 2.5sqrt(k)
        clamp(total/(n+504),-bound,bound)
    end
end

# Correct only the hourly means, leaving quantiles, odds and all storm
# threshold decisions alone. Disagreement with the physical model lowers
# the weight, as do stale data and a large spread among wind scenarios.
function quiet_point!(point, equation, spread, level, driver, ages, shifts::HourlyResiduals)
    low = min(level,minimum(view(point,1:FORECAST_HOURS)))
    calm = clamp((low+50)/20,0.,1.) * clamp(1. - driver/2,0.,1.)
    iszero(calm) && return nothing
    f,_,m,h = ages
    wind = exp(-max(0,f-5)/60)
    ground = exp(-max(0,min(m,h)-5)/60)
    for k in 1:FORECAST_HOURS
        old = point[k]
        width = Float64(spread[k])
        noise = (old-equation[k])^2 + (isfinite(width) ? width^2 : 0.)
        precision = calm/(1+noise/(12.25k))
        weight = precision*(wind+ground-wind*ground)
        revised = clamp(old+weight*shifts[k],LOWEST_DST_NT,HIGHEST_DST_NT)
        if all(t->(old<=t)==(revised<=t),QUIET_LIMITS)
            point[k] = revised
        end
    end
    point[end] = min(point[end],minimum(view(point,1:FORECAST_HOURS)))
    return nothing
end
