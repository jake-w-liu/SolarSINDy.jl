# One forecast from the stores: storm level from the ground stations, wind at L1, forecast of the next seven hours.
# The steps are the same as for the training data of the received view (research/storm_forecaster).

const STEP = Minute(5)
const MINUTES_LATE = Dict("HON" => 2, "SJG" => 2, "GUA" => 2, "TUC" => 2, "KAK" => 12, "GUI" => 12, "HYB" => 12)     # usual delay of the station minutes
const DST4_LATE = 3.75, 10                    # the index arrives in blocks of ten minutes
const FINAL_AFTER_MIN = 125                   # age at which the quick-look value of an hour stays as it is, from the beginning of the hour
const START_FIELDS = 14                       # twelve five-minute means of the index, the estimate of Dst and its standard error
const START_DAYS = 5                          # days of start values that a forecast uses
const STATION_DAYS = DstNow.HISTORY_DAYS + START_DAYS + 1       # days of station minutes, with the present one
const KEEP_START = Hour(24)                   # age up to which the last start value is used after the stations have fallen silent
const LONGEST_SILENCE = Hour(6)               # beyond it even the first hour of a forecast begins more than six hours after the newest measurement, and the later ones lie beyond the longest step of the method

"Start value from the ground stations: index means from the beginning of `hour` on, the Dst of this hour with its standard error, the stations, and the time at which it was `made`."
const StartValue = @NamedTuple{hour::DateTime, index::Vector{Float64}, value::Float64, sd::Float64, stations::Vector{String}, dst4::Bool, newest::DateTime, faulty::Vector{String}, made::DateTime}

struct Stores
    wind::DayStore
    stations::DayStore
    start::DayStore                           # what the stations gave at the end of each hour
    positions::DayStore                       # distance and latitude of the spacecraft in each hour
    quick::DstNow.QuickLookStore
    last_start::Base.RefValue{Union{StartValue,Nothing}}
end
Stores() = Stores(DayStore(WIND_FIELDS, 1440), DayStore(1, 1440), DayStore(START_FIELDS, 24), DayStore(2, 24), DstNow.QuickLookStore(), Ref{Union{StartValue,Nothing}}(nothing))

first_day(now::DateTime) = Date(now) - Day(HISTORY_DAYS - 1)

"""
Name of the series of a station that is used at `moment`: the kind of its data that has arrived in the last three hours. When both have, it is the
one that reaches back over the last five days, because a new series says nothing before its base value is known; otherwise the usual kind.
"""
function kind_in_use(stations::DayStore, name, moment::DateTime)
    name in keys(INTERMAGNET_KINDS) || return name
    first = Date(moment) - Day(5); last = Dates.value(moment - DateTime(first)) ÷ 60_000; other = second_kind(name)
    minutes(kind) = (x = series(stations, kind, 1, first, 6); (count(isfinite, view(x, last-179:last)), count(isfinite, view(x, 1:last))))
    (now, days), (now_other, days_other) = minutes(name), minutes(other)
    2now < now_other && return other
    return 2now_other >= now > 0 && 2days < days_other ? other : name
end

"""
Start value from the ground stations at `moment`: index means from the beginning of the last finished hour on, the Dst of this
hour and its standard error; `nothing` without an estimate. `faulty` names the stations that other stations or the quick-look values refute. With `as_usual` only the data are used that arrive by `moment` with the usual delays, for
hours in the past.
"""
function start_value(s::Stores, p::DstNow.Parameters, moment::DateTime; as_usual::Bool=false, received_by::DateTime=as_usual ? typemax(DateTime) : moment + ISSUE_DELAY)
    first = Date(moment) - Day(DstNow.HISTORY_DAYS); origin = DateTime(first); days = DstNow.HISTORY_DAYS + 1; now = Dates.value(moment - origin) / 60_000; n = floor(Int, now) + 1
    minutes(name, last) = (x = series(s.stations, name, 1, first, days); x[max(last, 0)+1:end] .= NaN; x[1:n])
    names = [name for name in STATIONS if name in p.stations]
    raw = [minutes(kind_in_use(s.stations, name, moment), as_usual ? floor(Int, now) - MINUTES_LATE[name] : n) for name in names]
    any(x -> any(isfinite, view(x, max(n - 60, 1):n)), raw) || return nothing          # nothing from the last hour: no estimate is possible
    observed = DstNow.clean_station.(raw)
    dst4 = DstNow.clean_dst4(minutes(DST4, as_usual ? DST4_LATE[2] * floor(Int, (now - DST4_LATE[1]) / DST4_LATE[2]) : n))
    hour = Int[]; value = Float64[]; age = Float64[]
    for (time, (v, seen)) in s.quick.values
        origin <= time < moment && receipt_time(s.quick, time) <= received_by || continue
        old = Dates.value((as_usual ? moment : min(seen, moment)) - time) / 60_000; (as_usual ? old >= FINAL_AFTER_MIN : old > 0) || continue
        push!(hour, Dates.value(time - origin) ÷ 3_600_000); push!(value, v); push!(age, old)
    end
    order = sortperm(hour); any(isfinite, dst4) || (dst4 = nothing)
    r = DstNow.nowcast(p, now, names, observed, dst4, hour[order], value[order], age[order])
    r.status == "ok" && isfinite(r.last.value) && isfinite(r.last.sd) || return nothing
    begins = 60 * (floor(Int, now) ÷ 60) - 60; index = fill(NaN, 24)
    for b in 1:24
        known = [r.index_dst[k] for m in begins+5(b-1):begins+5b-1 for k in m - r.minutes[1] + 1 if 1 <= k <= length(r.index_dst) && isfinite(r.index_dst[k])]
        length(known) >= 2 && (index[b] = sum(known) / length(known))
    end
    faulty = sort!([name == "DST4" ? "Dst4" : name for (name, chance) in r.faulty if chance > 0.5])
    return StartValue((floor(moment, Hour) - Hour(1), index, r.last.value, r.last.sd, r.stations, isfinite(r.dst4_age), origin + Minute(r.newest_minute), faulty, moment))
end

"Fills the hours of the last days for which no start value was kept, for example after a pause of the service."
function fill_start_values!(s::Stores, p::DstNow.Parameters, now::DateTime; days::Integer=START_DAYS, received_by::DateTime=now + ISSUE_DELAY)
    missing_ = [ends for ends in floor(now, Hour) .- Hour.(0:24days-1) if !any(isfinite, step_values(s.start, "start", ends - Hour(1)))]
    found = Vector{Any}(nothing, length(missing_)); next = Threads.Atomic{Int}(1)
    @sync for _ in 1:min(Threads.nthreads(), length(missing_))
        Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= length(missing_); found[i] = start_value(s, p, missing_[i]; as_usual=true, received_by); end
    end
    done = filter(!isnothing, found); foreach(r -> keep_start_value!(s, r), done)
    return length(done)
end
keep_start_value!(s::Stores, r) = store!(s.start, "start", r.hour, (r.index[1:12]..., r.value, r.sd))

"""
First day since which the live feed has been collected without a break. The days before a start or a long pause are filled from daily files that exist for ACE alone,
so the numbers of values say nothing about the other spacecraft there.
"""
function collected_since(wind::DayStore, today::Date)
    live(d, k) = (isfinite(d[3, k]) || isfinite(d[WIND_FIELDS, k])) && !(d[WIND_FIELDS, k] in DAILY_RECORD); day = today
    collected(day) = any(name -> haskey(wind.days, (name, day)) && any(k -> live(wind.days[(name, day)], k), 1:wind.steps), names_of(wind))
    while collected(day - Day(1)); day -= Day(1); end
    return day
end

"""
Five-minute wind at L1 from all spacecraft with the checks, the density scale and the choice between them. The field of ACE is turned back by the angle that follows its orbit. Every value is judged as it stood at its time, without the hour after it, because
the forecaster was trained with such a record. `in_doubt` names spacecraft whose field contradicts the direction of the one in use.
"""
function wind_series(s::Stores, now::DateTime)
    first = first_day(now); names = names_of(s.wind); isempty(names) && return nothing, names
    parts = map(names) do name
        r = sensor_records(s.wind, name, first, HISTORY_DAYS); m = SF.checked_means(r; restore_confirmed=false, temperature_scale=get(SF.TEMPERATURE_SCALE, name, 1.0), speed_scale=get(SF.SPEED_SCALE, name, 1.0))
        name == "ACE" && SF.turn_back!(m.by, m.bz, SF.ace_turn.(latitudes(s.positions, name, first, HISTORY_DAYS)))
        medians = SF.flux_medians(m.v, m.n; usual=get(SF.USUAL_MEDIAN_FLUX, name, NaN))
        merge(m, (; n=SF.calibrated_density.(m.v, m.n, medians))), medians
    end
    series = Base.first.(parts)
    # The first day of a new installation can be partial. Earlier daily files
    # contain ACE alone, so count only complete days of the live feeds.
    first_bin(day) = 288 * (Dates.value(collected_since(s.wind, day) - first) + 1) + 1
    # The training record makes the choice of spacecraft again at midnight.
    # A source that qualifies today must not replace yesterday's measurements.
    function choices(k)
        lastbin = 288k
        since = first_bin(first + Day(k - 1))
        readings = [map(x -> view(x, 1:lastbin), a) for a in series]
        density_misfits = [SF.density_misfit(p[2][lastbin]) for p in parts]
        # For fixed names these are the only daily decisions in merge_spacecraft.
        field = SF.settled([a.bz for a in readings]; since)
        plasma = SF.settled([a.v for a in readings]; since)
        density = density_misfits .> SF.LARGEST_DENSITY_MISFIT
        return (; readings, since, density_misfits, eligible=(field, plasma, density))
    end
    function combine(plan)
        (; readings, since, density_misfits) = plan
        return SF.merge_spacecraft(names, readings; since, density_misfits, look_ahead=false)
    end
    # Without look-ahead, one merge also gives all previous bins for which
    # the same spacecraft qualified. Recompute only at a change of eligibility.
    plan = choices(HISTORY_DAYS)
    m = earlier = combine(plan)
    for k in HISTORY_DAYS-1:-1:1
        previous = choices(k)
        if previous.eligible != plan.eligible
            earlier = combine(previous)
            plan = previous
        end
        earlier === m && continue
        bins = 288(k-1)+1:288k
        for name in (:bx, :by, :bz, :b, :v, :n, :t, :field_from, :plasma_from, :density_from)
            getfield(m, name)[bins] .= view(getfield(earlier, name), bins)
        end
        m.turned[bins, :] .= view(earlier.turned, bins, :)
    end
    return merge(m, (; in_doubt=names[SF.unconfirmed_direction(series, m.field_from)])), names
end

"""
    storm_history(stores, issue, start)

History of the forecaster for the time of issue and what of it is known. `start` is the result of [`start_value`](@ref) or [`kept_start`](@ref), or `nothing`. A start value
that was made earlier gives the storm level of its time; once its hour or a later one has a final quick-look value, that value counts.
"""
function storm_history(s::Stores, issue::DateTime, start; received_by::DateTime=issue + ISSUE_DELAY)
    origin = DateTime(first_day(issue)); wind, names = wind_series(s, issue); bins = 288HISTORY_DAYS; hours = 24HISTORY_DAYS; empty_series() = fill(NaN, bins)
    wind === nothing && (wind = (; (k => empty_series() for k in (:bx, :by, :bz, :b, :v, :n, :t))..., (k => zeros(Int, bins) for k in (:field_from, :plasma_from, :density_from))..., turned=falses(bins, 0), doubtful=Bool[], field_order=Int[], plasma_order=Int[], field_used=Int[], contradiction=0, in_doubt=String[]))
    place(time) = Dates.value(time - origin) ÷ 3_600_000                             # hours after the origin
    index = empty_series(); dst = fill(NaN, hours); last = place(floor(issue, Hour)) - 1; newest_value = SF.NO_HOUR
    for t in 0:last
        kept = step_values(s.start, "start", origin + Hour(t)); index[12t+1:12t+12] .= view(kept, 1:12); dst[t+1] = kept[13]
        value = final_value(s.quick, origin + Hour(t), issue; received_by)
        if isfinite(value); dst[t+1] = value; newest_value = t; end
    end
    m = Dates.value(issue - origin) ÷ 60_000; wind_known = fld(m - 5, 5)
    if start === nothing
        known = SF.KnownUntil(wind_known, wind_known, SF.NO_DATA, newest_value)
    else
        # Training examples and the on-disk start store both use Float32.
        # Give the trees exactly the same inputs before and after a restart.
        t = place(start.hour)
        j = 12t+1:min(12t + 24, bins)
        index[j] .= Float32.(view(start.index, 1:length(j)))
        newest_value < t && (dst[t+1] = Float32(start.value))
        seen = Dates.value(start.made - origin) ÷ 60_000
        known = SF.KnownUntil(wind_known, wind_known, min(wind_known, fld(seen - 5, 5)), max(t, newest_value), Float32(start.sd))
    end
    h = SF.StormHistory(origin, wind.bx, wind.by, wind.bz, wind.b, wind.v, wind.n, wind.t, SF.dynamic_pressure.(wind.n, wind.v), index, 0, dst)
    return (; history=h, issue=m, known, wind, names)
end

"""
The last start value from the time before the stations fell silent, or `nothing` when it is older than $(Dates.value(KEEP_START)) hours. After a restart it is that of the last full hour in the store.
A forecast that begins two or three hours earlier, at the newest final quick-look value, misses the storm that has begun meanwhile.
"""
function kept_start(s::Stores, issue::DateTime)
    r = s.last_start[]
    if r === nothing || r.made > issue                                          # a restart, or the clock was set back
        r = nothing
        for ends in floor(issue, Hour) .- Hour.(0:Dates.value(KEEP_START))
            x = step_values(s.start, "start", ends - Hour(1)); isfinite(x[13]) || continue
            r = StartValue((ends - Hour(1), vcat(x[1:12], fill(NaN, 12)), x[13], x[14], String[], false, ends, String[], ends)); break
        end
    end
    return r !== nothing && issue - r.made <= KEEP_START ? r : nothing
end

"Minutes between the newest measurement from which a forecast can start, the magnetic field at L1 or the storm level, and the time of issue."
silence(newest::SF.KnownUntil, issue::Integer) = issue - max(5newest.field, 5newest.index, 60(newest.hour + 1))

"""
The forecast for `issue`, a time on a five-minute mark, together with the data it was made from. `forecast` is `nothing` when neither the magnetic field at L1 nor the storm level
is known from the last $(Dates.value(LONGEST_SILENCE)) hours.
"""
function make_forecast(model::SF.StormModel, p::DstNow.Parameters, s::Stores, issue::DateTime; widths=ones(SF.TARGET_COUNT), received_by::DateTime=issue + ISSUE_DELAY)
    issue == floor(issue, STEP) || throw(ArgumentError("forecasts are issued on five-minute marks"))
    start = start_value(s, p, issue; received_by)
    if start === nothing; start = kept_start(s, issue)
    else; s.last_start[] = start; minute(issue) == 0 && keep_start_value!(s, start); end
    data = storm_history(s, issue, start; received_by); newest = SF.newest_known(data.history, data.known, data.issue)
    forecast = Minute(silence(newest, data.issue)) <= LONGEST_SILENCE ? SF.forecast(model, data.history, data.issue; known=data.known, widths) : nothing
    return (; forecast, start, data, newest)
end
