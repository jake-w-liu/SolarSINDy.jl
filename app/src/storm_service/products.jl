# What the service publishes: one JSON file for the newest forecast, one for the state of the sources, and a log of all forecasts.

const PRODUCT_VERSION = 1
const VALID_FOR = Minute(15)                  # after this time without a newer forecast the product is out of date

level_key(x) = string(round(Int, x))

# ---- storm classes and the alert level -----------------------------------------------------------------------------------
const CLASS_BORDERS_NT = (-30.0, -50.0, -100.0, -200.0)
const CLASS_NAMES = ("quiet", "minor storm", "moderate storm", "intense storm", "extreme storm")
const ALERT_HOLD = Minute(60)
const WATCH_CLASSES = 2:4                     # from a moderate storm on
const WATCH_CHANCE = 0.2

"Storm class of a Dst value, 0 to 4: the number of borders that it reaches."
storm_class(dst::Real) = count(>=(dst), CLASS_BORDERS_NT)
"Chance that the lowest of the seven hours reaches a storm class."
class_chance(f, class) = f.odds[findfirst(==(CLASS_BORDERS_NT[class]), SF.STORM_LEVELS_NT), SF.TARGET_COUNT]

"""
Alert level from the forecasts of the last $(Dates.value(ALERT_HOLD)) minutes. It rises at once and falls when no forecast of this time has reached it, so that
small changes from one forecast to the next do not switch it on and off. The watch is the highest storm class to which one of these forecasts gave
at least the chance `watch_chance` for the next seven hours. `recent` holds for each forecast the time of issue, the lowest value (present
level or forecast) and the chances of the classes $WATCH_CLASSES.
"""
mutable struct AlertLevel
    const watch_chance::Float64
    const recent::Vector{Tuple{DateTime,Float64,NTuple{3,Float64}}}
    level::Int
    since::DateTime
    function AlertLevel(watch_chance::Real=WATCH_CHANCE, recent=[], level::Integer=0, since::DateTime=NEVER)
        0 < watch_chance < 1 || throw(ArgumentError("the chance from which a watch is given must lie between 0 and 1"))
        return new(watch_chance, recent, level, since)
    end
end

"Adds a forecast and returns the alert as it is published; `nothing` without any forecast of the last hour. Forecasts from before the clock was set back count as issued now."
function raise!(a::AlertLevel, issue::DateTime, f)
    map!(x -> (min(x[1], issue), x[2], x[3]), a.recent, a.recent); a.since = min(a.since, issue)
    filter!(x -> issue - x[1] < ALERT_HOLD, a.recent); begins = isempty(a.recent)
    f === nothing || push!(a.recent, (issue, min(f.level, f.lowest), Tuple(class_chance(f, c) for c in WATCH_CLASSES))); isempty(a.recent) && return nothing
    lowest = minimum(x[2] for x in a.recent); level = storm_class(lowest); chance(class) = maximum(x[3][class-first(WATCH_CLASSES)+1] for x in a.recent)
    watch = maximum((class for class in WATCH_CLASSES if chance(class) >= a.watch_chance); init=level)
    (level != a.level || begins) && (a.level = level; a.since = issue)
    return (level=level, name=CLASS_NAMES[level+1], since=iso(a.since), lowest_nt=tenth(lowest), hold_minutes=Dates.value(ALERT_HOLD), watch_from_chance=a.watch_chance,
            watch_level=watch, watch_name=CLASS_NAMES[watch+1], watch_chance=watch > level ? round(chance(watch), digits=3) : nothing, watch_nt=watch > level ? CLASS_BORDERS_NT[watch] : nothing)
end

# ---- the last days, for the picture of the course ------------------------------------------------------------------------
const RECENT_HOURS = 48
const EARLIER_TARGET = 3

"Storm level of the last days in steps of five minutes, the quick-look values, and what the forecasts of the full hours gave for their third hour."
function recent_days(made, quick::DstNow.QuickLookStore, past, comparisons, issue::DateTime; received_by::DateTime=issue + ISSUE_DELAY)
    h = made.data.history; last = made.data.issue ÷ 5; first = max(last - 12RECENT_HOURS + 1, 1); begins = issue - Hour(RECENT_HOURS); start(issued) = issued + Hour(EARLIER_TARGET - 1)
    earlier = Dict{DateTime,NTuple{3,Float64}}(start(c.issued) => (c.value, c.low, c.high) for c in comparisons if c.target == EARLIER_TARGET)
    for f in values(past); earlier[start(f.issued)] = (f.value[EARLIER_TARGET], f.low[EARLIER_TARGET], f.high[EARLIER_TARGET]); end
    hours = floor(begins, Hour):Hour(1):issue-Second(1)
    return (index=(from=iso(h.origin + Minute(5(first - 1))), step_minutes=5, values=tenth.(view(h.index, first:last))),
            quick_look=[(from=iso(t), value=quick.values[t][1], final=isfinite(final_value(quick, t, issue; received_by))) for t in hours if haskey(quick.values, t) && receipt_time(quick, t) <= received_by],
            third_hour_forecasts=[(from=iso(t), value=tenth(earlier[t][1]), low=tenth(earlier[t][2]), high=tenth(earlier[t][3])) for t in hours if haskey(earlier, t)])
end

# ---- the forecast --------------------------------------------------------------------------------------------------------
odds_at(f::SF.StormForecast, target) = Dict(level_key(level) => round(f.odds[i, target], digits=3) for (i, level) in enumerate(SF.STORM_LEVELS_NT))
data_age(minutes, limit) = minutes >= limit ? nothing : minutes

# From 2016 to 2026 the fields of ACE and DSCOVR contradicted each other for half an hour or longer during 0.03% of the time, apart from days on which one of them was known to be turned.
const CONTRADICTION_BINS = 6
"Texts for the operator about everything that makes this forecast weaker than usual."
function remarks(made, problems)
    f = made.forecast; out = copy(problems)
    f === nothing && return push!(out, "Neither the magnetic field at L1 nor the storm level is known from the last $(Dates.value(LONGEST_SILENCE)) hours. There is no forecast.")
    limit = 5SF.AGE_LIMIT_BINS; field, plasma, index, dst = f.ages
    describe(minutes) = minutes < 120 ? "$minutes minutes" : "$(round(Int, minutes / 60)) hours"
    if field >= limit; push!(out, "No magnetic field from L1. The forecast assumes ordinary wind.")
    elseif field > 20; push!(out, "The newest magnetic field from L1 is $(describe(field)) old."); end
    if plasma >= limit; push!(out, "No plasma data from L1. The speed is estimated.")
    elseif plasma > 30; push!(out, "The newest plasma data from L1 are $(describe(plasma)) old. The speed is estimated from the field strength."); end
    plasma > 30 && any(made.data.wind.doubtful) && push!(out, "The speed at $(join(made.data.names[made.data.wind.doubtful], " and ")) is not used because it contradicted the last trusted one.")
    w = made.data.wind; j = findlast(>(0), w.field_from)
    isempty(w.in_doubt) || field >= limit || push!(out, "The magnetic field at $(join(w.in_doubt, " and ")) points in another direction than at $(made.data.names[w.field_from[j]]), and no third spacecraft shows which one is right. The forecast uses $(made.data.names[w.field_from[j]]).")
    w.contradiction >= CONTRADICTION_BINS && field < limit && push!(out, "The magnetic fields at $(join(made.data.names[sort(w.field_used)], ", ", " and ")) have contradicted each other for $(describe(5w.contradiction)), and nothing shows which one is right. The forecast uses their mean.")
    if made.start === nothing; push!(out, index >= limit && dst >= limit ? "No data from the ground. The storm level is estimated from the wind." : "No estimate from the ground stations. The last final quick-look value of Dst is carried forward.")
    elseif is_old(made); push!(out, "No estimate from the ground stations since $(Dates.format(made.start.made, dateformat"d u HH:MM")) UTC. The storm level of that time is carried forward.")
    elseif made.start.sd > 6; push!(out, "The present storm level is uncertain by $(round(Int, 1.645 * made.start.sd)) nT or more."); end
    if made.start !== nothing && !is_old(made) && !isempty(made.start.faulty)
        push!(out, "The data of $(join(made.start.faulty, ", ", " and ")) are probably wrong and were left out, because other stations or the quick-look values contradict them.")
    end
    return out
end

"Whether the start value of a forecast was made at an earlier time of issue, because the stations have been silent since."
is_old(made) = made.start !== nothing && made.start.made < made.data.history.origin + Minute(made.data.issue)

"The forecast as it is published. `made` is the result of `make_forecast`."
function forecast_product(made, issue::DateTime, now::DateTime; problems=String[], score=nothing, identity="", alert=nothing, recent=nothing)
    f = made.forecast; notes = remarks(made, problems)
    head = (product="storm forecast", version=PRODUCT_VERSION, issued=iso(issue), created=iso(now), valid_until=iso(issue + VALID_FOR), index="Dst on the scale of the quick-look values", unit="nT", model=identity, remarks=notes)
    f === nothing && return (; head..., status="no forecast", alert)
    w = made.data.wind; j = made.newest.field; source(from) = j < 1 || from[j] == 0 ? nothing : from[j] == SF.SEVERAL_SPACECRAFT ? "mean of several" : made.data.names[from[j]]; at(a) = j >= 1 && isfinite(a[j]) ? a[j] : NaN
    hour(k) = (hour=k, from=iso(issue + Hour(k - 1)), to=iso(issue + Hour(k)), value=tenth(f.hourly[k]), low=tenth(f.low[k]), median=tenth(f.median[k]), high=tenth(f.high[k]), odds=odds_at(f, k))
    e = SF.TARGET_COUNT
    return (; head..., status=isempty(notes) ? "normal" : "reduced data", alert,
        now=(value=tenth(f.level), standard_error=made.start === nothing || is_old(made) ? nothing : tenth(made.start.sd), stations=made.start === nothing || is_old(made) ? String[] : made.start.stations),
        hours=[hour(k) for k in 1:SF.FORECAST_HOURS],
        lowest_of_seven_hours=(value=tenth(f.lowest), low=tenth(f.low[e]), median=tenth(f.median[e]), high=tenth(f.high[e]), odds=odds_at(f, e)),
        equation_alone=tenth.(f.equation),
        wind=(measured=j >= 1 ? iso(made.data.history.origin + Minute(5j)) : nothing, field_from=source(w.field_from), plasma_from=source(w.plasma_from), density_from=source(w.density_from),
              bz_nt=tenth(at(w.bz)), field_nt=tenth(at(w.b)), speed_km_s=tenth(at(w.v)), density_per_cm3=tenth(at(w.n)), next_hours_mv_m=tenth.(f.driver)),
        minutes_since_newest=(field=data_age(f.ages[1], 5SF.AGE_LIMIT_BINS), plasma=data_age(f.ages[2], 5SF.AGE_LIMIT_BINS), index=data_age(f.ages[3], 5SF.AGE_LIMIT_BINS), end_of_known_dst_hour=data_age(f.ages[4], 5SF.AGE_LIMIT_BINS)),
        score_of_last_days=score, recent)
end

publish(path, product) = replace_file(io -> JSON.json(io, product), path)

"State of the service and of its sources."
source_state(s::Source, now) = (name=s.name, last_answer=s.received == NEVER ? nothing : iso(s.received), newest_value=s.newest == NEVER ? nothing : iso(s.newest), failures_since=s.failures, problem=s.problem)

const LOG_HEADER = "issued,level_nt," * join(("h$(k)_nt,h$(k)_low_nt,h$(k)_high_nt" for k in 1:SF.FORECAST_HOURS), ',') * ",lowest_nt,lowest_low_nt,lowest_high_nt,odds_50,odds_100,odds_200,odds_300,field_age_min,plasma_age_min,index_age_min"
"First entry of the last line of a log, the time of issue."
last_logged(path) = open(io -> (seek(io, max(filesize(path) - 4000, 0)); first(split(last(split(rstrip(read(io, String)), '\n')), ','))), path)

"Adds a forecast to the log of its month, unless the last line is for the same time. A time that stands there twice was repeated after the clock had been set back; the later line counts."
function append_log(folder, f::SF.StormForecast)
    path = joinpath(folder, "forecasts_$(Dates.format(f.time, dateformat"yyyy-mm")).csv"); isfile(path) && last_logged(path) == string(f.time) && return path
    e = SF.TARGET_COUNT; r1(x) = round(x, digits=1)
    values = Any[f.time, r1(f.level)]; for k in 1:SF.FORECAST_HOURS; push!(values, r1(f.hourly[k]), r1(f.low[k]), r1(f.high[k])); end
    push!(values, r1(f.lowest), r1(f.low[e]), r1(f.high[e]), round.(f.odds[:, e], digits=4)..., f.ages[1:3]...)
    return append_lines(path, [join(values, ',')]; header=LOG_HEADER)
end
