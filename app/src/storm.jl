# storm.jl — the products of the storm service for the page, the API and the alerts.
#
# The storm service (app/storm_service.jl) writes a storm forecast for seven hours and limits for the ground field of the next
# thirty minutes every five minutes, and an outlook for three days every half hour, each as one JSON file. This file reads and
# checks them. While the storm forecast is valid it is the main forecast of the page and of the alerts. Otherwise the hourly
# forecast of the monitor takes its place, and the page says so.
#
# Config: SOLARSINDY_STORM_DIR, folder of the storm service (default: var/storm_service of the package).
# Uses parse_dt, jdt and THREAT_LABELS of forecast_api.jl and ground_stations of network.jl.

const STORM_HOURS = 7
const OUTLOOK_DAYS = 3
const OUTLOOK_LEVELS = ("-50", "-100", "-200", "-300")
const GROUND_LEVELS = (18, 42, 66, 90)         # nT/min, the bands of the ground reading
const STORM_FILE_LIMIT = 1_048_576
const STORM_CLOCK_TOLERANCE = Minute(5)
const STORM_IN_USE = Hour(24)          # a service without a product for longer is not in use

storm_folder() = (folder = strip(get(ENV, "SOLARSINDY_STORM_DIR", "")); isempty(folder) ? joinpath(PKG_ROOT, "var", "storm_service") : String(folder))

"A JSON file of the storm service; `nothing` when there is none."
function read_storm_file(folder::AbstractString, name::AbstractString)
    path = joinpath(folder, name)
    isfile(path) || return nothing
    filesize(path) <= STORM_FILE_LIMIT || error("$name is too large")
    p = JSON.parse(read(path, String))
    p isa JSON.Object || error("$name does not hold an object")
    return p
end

_number(x) = x isa Real && !(x isa Bool) && isfinite(x)
_storm_time(t) = parse_dt(t) isa DateTime
_storm_numbers(xs) = xs isa AbstractVector && all(x -> x === nothing || _number(x), xs)
_storm_texts(xs) = xs isa AbstractVector && all(x -> x isa AbstractString, xs)
_storm_level(k) = k isa Integer && !(k isa Bool) && 0 <= k <= 4

function check_storm_header(p, product, lifetime)
    p.product == product && p.version === 1 || error("unknown kind of product")
    issued, expires = parse_dt(p.issued), parse_dt(p.valid_until)
    issued isa DateTime && expires isa DateTime && issued <= expires <= issued + lifetime || error("invalid validity period")
    _storm_texts(p.remarks) || error("invalid remarks")
    p.status == "no forecast" && return
    p.status in ("normal", "reduced data") && p.model isa AbstractString || error("unknown forecast status")
end

function check_storm_odds(odds)
    chances = [odds[level] for level in OUTLOOK_LEVELS]
    all(x -> _number(x) && 0 <= x <= 1, chances) && issorted(chances; rev=true) || error("the chances do not agree with each other")
end

"Throws unless `p` is a forecast of the known form whose numbers agree with each other."
function check_storm_forecast(p)
    check_storm_header(p, "storm forecast", Minute(15))
    p.status == "no forecast" && return p
    p.hours isa AbstractVector && length(p.hours) == STORM_HOURS || error("wrong number of hours")
    for (k, h) in enumerate(p.hours)
        h.hour == k && parse_dt(h.to) == parse_dt(h.from) + Hour(1) && (k == 1 || h.from == p.hours[k-1].to) || error("invalid forecast hour")
    end
    for h in (p.hours..., p.lowest_of_seven_hours)
        all(_number, (h.value, h.low, h.median, h.high)) && h.low <= h.median <= h.high || error("a range is not in order")
        check_storm_odds(h.odds)
    end
    a = p.alert
    _storm_level(a.level) && _storm_level(a.watch_level) && a.level <= a.watch_level && _number(a.lowest_nt) || error("no alert level")
    parse_dt(a.since) <= parse_dt(p.issued) && a.hold_minutes == 60 || error("invalid alert time")
    a.watch_level == a.level || _number(a.watch_nt) && _number(a.watch_chance) && 0 <= a.watch_chance <= 1 || error("a watch without its chance")
    _number(p.now.value) && (p.now.standard_error === nothing || _number(p.now.standard_error) && p.now.standard_error >= 0) && _storm_texts(p.now.stations) || error("no present level")
    w = p.wind
    (w.measured === nothing || _storm_time(w.measured)) && all(x -> x === nothing || _number(x), (w.bz_nt, w.speed_km_s, w.density_per_cm3)) || error("invalid wind data")
    r = p.recent
    _storm_time(r.index.from) && r.index.step_minutes == 5 && _storm_numbers(r.index.values) || error("invalid storm history")
    for xs in (r.quick_look, r.third_hour_forecasts)
        xs isa AbstractVector && all(x -> _storm_time(x.from) && _number(x.value), xs) || error("invalid hourly history")
    end
    p.score_of_last_days === nothing || p.score_of_last_days isa AbstractVector || error("invalid forecast scores")
    return p
end

"Throws unless `p` is an outlook of the known form whose numbers agree with each other."
function check_storm_outlook(p)
    check_storm_header(p, "storm outlook", Hour(3))
    times(list...) = all(t -> parse_dt(t) isa DateTime, list) || error("a time cannot be read")
    function window(w)
        times(w.from, w.to); all(_number, (w.low, w.median, w.high)) && w.low <= w.median <= w.high || error("a range is not in order")
        parse_dt(w.from) < parse_dt(w.to) || error("empty outlook window")
        check_storm_odds(w.odds)
    end
    p.catalogue_newest === nothing || times(p.catalogue_newest)
    p.days isa AbstractVector && length(p.days) == OUTLOOK_DAYS && p.cmes isa AbstractVector || error("invalid outlook lists")
    foreach(window, p.days)
    for c in p.cmes
        c.id isa AbstractString && all(_number, (c.speed_km_s, c.degrees_inside_cone, c.chance_to_reach_earth)) && 0 <= c.chance_to_reach_earth <= 1 || error("a CME is not described")
        times(c.first_sight, c.arrival.expected, c.arrival.earliest, c.arrival.latest); window(c.window)
    end
    valid(n) = times(n.issued, n.from, n.to) && _storm_level(n.class) && n.class in 3:4 &&
        parse_dt(n.issued) <= parse_dt(p.issued) && parse_dt(n.from) < parse_dt(n.to) && _number(n.chance) && 0 <= n.chance <= 1
    n = p.notice
    n === nothing || valid(n) && n.hold_hours == 6 && n.name isa AbstractString && n.level_nt == (n.class == 3 ? -100 : -200) || error("invalid outlook notice")
    all(valid, get(p, :held_notices, ())) || error("invalid held notices")
    return p
end

"Throws unless `p` is a forecast of the ground field of the known form whose numbers agree with each other."
function check_ground_forecast(p)
    check_storm_header(p, "ground rate forecast", Minute(30))
    times(list...) = all(t -> parse_dt(t) isa DateTime, list) || error("a time cannot be read")
    known(list) = all(x -> x === nothing || _number(x), list) || error("a rate is not a number")
    p.status == "no forecast" && return p
    times(p.from, p.to, p.picture.from)
    parse_dt(p.from) == parse_dt(p.issued) && parse_dt(p.to) == parse_dt(p.from) + Minute(30) && parse_dt(p.valid_until) <= parse_dt(p.to) || error("invalid ground window")
    Tuple(p.levels) == GROUND_LEVELS && p.picture.step_minutes == 5 && p.stations isa AbstractVector && !isempty(p.stations) || error("unknown levels or no station")
    allunique(s.station for s in p.stations) || error("repeated ground station")
    for s in p.stations
        s.station isa AbstractString && s.name isa AbstractString && all(_number, (s.last_30_minutes, s.median, s.limit90, s.limit95, s.limit99)) && 0 <= s.median <= s.limit90 <= s.limit95 <= s.limit99 || error("a limit is not in order")
        chances = [s.chances[string(level)] for level in GROUND_LEVELS]
        _storm_numbers(s.five_minute_maxima) && !isempty(s.five_minute_maxima) || error("invalid rate history")
        all(x -> _number(x) && 0 <= x <= 1, chances) && issorted(chances; rev=true) && s.expected_level in (0, GROUND_LEVELS...) || error("the chances do not agree with each other")
    end
    for e in p.picture.earlier_limits; times(e.from, e.to); known(values(e.limit90)); end
    return p
end

_guarded(f, otherwise) = try f() catch e; e isa InterruptException ? rethrow() : otherwise end

"""
    product_state(folder, file, check, name, made, reference) -> (; available, reason, age_minutes, in_use, product)

Newest product `name` of the storm service in `folder`. `available` means that it can be used now; otherwise `reason` says why not. A
product that is out of date is returned with `available = false`, a damaged file without any product. `in_use` tells whether the service has
written this product within the last day. If there is no valid one now, that is a failure and not a choice of the operator.
"""
function product_state(folder::AbstractString, file, check, name, made, reference::DateTime)
    written = unix2datetime(mtime(joinpath(folder, file)))                                 # the only time that a damaged file has; 1970 without a file
    state(reason; available=false, age_minutes=nothing, product=nothing) =
        (; available, reason, age_minutes, in_use=something(age_minutes, (reference - written) / Minute(1)) <= STORM_IN_USE / Minute(1), product)
    p = _guarded(() -> read_storm_file(folder, file), :damaged)
    p === nothing && return state("The storm service has not made $made yet.")
    p === :damaged || _guarded(() -> (check(p); true), false) || (p = :damaged)
    p === :damaged && return state("The file of the $name is damaged.")
    issued = parse_dt(p.issued); age_minutes = round((reference - issued) / Minute(1); digits=1)
    issued - reference > STORM_CLOCK_TOLERANCE && return state("The time of issue of the $name lies in the future."; age_minutes)
    p.status == "no forecast" && return state("The storm service has no data to make $made."; age_minutes, product=p)
    reference > parse_dt(p.valid_until) && return state("The newest $name is out of date."; age_minutes, product=p)
    return state(""; available=true, age_minutes, product=p)
end
service_state(folder) = _guarded(() -> read_storm_file(folder, "service_status.json"), nothing)

"""
    storm_state(; folder, reference) -> (; available, reason, age_minutes, in_use, forecast, service)

Newest forecast of the storm service for the next seven hours, see [`product_state`](@ref), and the state of the service.
"""
function storm_state(; folder::AbstractString=storm_folder(), reference::DateTime=now(UTC))
    s = product_state(folder, "storm_forecast.json", check_storm_forecast, "storm forecast", "a forecast", reference)
    service = service_state(folder)
    # A recent successful issue remains evidence of use when the product file goes missing.
    previous = _guarded(() -> parse_dt(service.last_issue), missing)
    in_use = s.in_use || previous isa DateTime && abs(reference - previous) <= STORM_IN_USE
    reason = in_use && !s.available && s.product === nothing && !isfile(joinpath(folder, "storm_forecast.json")) ?
        "The latest storm forecast file is missing." : s.reason
    return (; s.available, reason, s.age_minutes, in_use, forecast=s.product, service)
end

"""
    outlook_state(; folder, reference) -> (; available, reason, age_minutes, in_use, outlook)

Newest outlook of the storm service for the next three days, see [`product_state`](@ref).
"""
function outlook_state(; folder::AbstractString=storm_folder(), reference::DateTime=now(UTC))
    s = product_state(folder, "storm_outlook.json", check_storm_outlook, "outlook", "an outlook", reference)
    problem = s.available ? "" : _guarded(() -> String(service_state(folder).outlook_problem), "")
    outlook = s.product
    if s.available && outlook.notice !== nothing
        n = outlook.notice
        # A notice held from an earlier outlook may expire before the outlook itself.
        active(x) = reference < min(parse_dt(x.to), parse_dt(x.issued) + Hour(n.hold_hours))
        if !active(n)
            kept = nothing
            for x in get(outlook, :held_notices, ())
                active(x) && (kept === nothing || x.class >= kept.class) || continue
                kept = (; pairs(x)..., name=lowercase(THREAT_LABELS[x.class+1]), level_nt=x.class == 3 ? -100 : -200, hold_hours=n.hold_hours)
            end
            outlook = (; pairs(outlook)..., notice=kept)
        end
    end
    return (; s.available, reason=isempty(problem) ? s.reason : problem, s.age_minutes, s.in_use, outlook)
end

"""
    outlook_notice(state) -> (; level, class, label, reason) or nothing

Notice of an intense or extreme storm on one of the next three days, from the outlook of [`outlook_state`](@ref). Its `level` for the alert state lies two steps
below that of an expected storm of the same class, one step below a watch for the next seven hours. Without a notice level and class are 0. The answer is
`nothing` when the outlook has failed, because a notice may then be in force.
"""
function outlook_notice(state)
    state.available || !state.in_use || return nothing
    n = state.available ? state.outlook.notice : nothing; n === nothing && return (level=0, class=0, label="", reason="")
    label = THREAT_LABELS[n.class+1]; day(t) = Dates.format(parse_dt(t), dateformat"d u, HH:MM") * " UTC"
    return (level=Int(n.class) - 2, class=Int(n.class), label=label, reason="a chance of $(_chance(n.chance)) that Dst falls to $(_nt(n.level_nt)) or lower between $(day(n.from)) and $(day(n.to)) ($(lowercase(label)))" * (n.issued == state.outlook.issued ? "" : ", from the outlook of $(day(n.issued))"))
end

"""
    ground_state(; folder, reference, stations) -> (; available, reason, age_minutes, in_use, station, forecast)

Newest limits of the storm service for the ground field of the next thirty minutes, see [`product_state`](@ref). `station` is the first one of
the list `stations` that has a forecast. Its forecast counts for the alerts.
"""
function ground_state(; folder::AbstractString=storm_folder(), reference::DateTime=now(UTC), stations=ground_stations())
    s = product_state(folder, "ground_forecast.json", check_ground_forecast, "ground forecast", "a ground forecast", reference)
    problem = s.available ? "" : _guarded(() -> String(service_state(folder).ground_problem), "")
    covered = s.available ? Set(String(x.station) for x in s.product.stations) : Set{String}(); k = findfirst(in(covered), stations)
    return (; s.available, reason=isempty(problem) ? s.reason : problem, s.age_minutes, s.in_use, station=k === nothing ? nothing : String(stations[k]), forecast=s.product)
end

"""
    ground_warning(state) -> (; level, class, reason) or nothing

What the forecast of [`ground_state`](@ref) says about the station of the facility: `class` is the highest band that the largest rate of the next thirty minutes is
expected to reach, 0 for none. In the alert state it counts one step less than a measured rate of the same band, but at least one. The answer is
`nothing` when there should be a forecast and there is none, because the field may then be disturbed.
"""
function ground_warning(state)
    state.available || !state.in_use || return nothing
    state.available || return (level=0, class=0, reason="")
    state.station === nothing && return nothing
    s = only(x for x in state.forecast.stations if x.station == state.station); class = something(findfirst(==(s.expected_level), GROUND_LEVELS), 0)
    class == 0 && return (level=0, class=0, reason="")
    return (level=max(class - 1, 1), class=class, reason="a chance of $(_chance(s.chances[string(s.expected_level)])) that ground dB/dt at $(s.name) passes $(s.expected_level) nT/min before $(Dates.format(parse_dt(state.forecast.to), dateformat"HH:MM")) UTC")
end

_nt(x) = string(round(Int, x)) * " nT"
# The service publishes thousandths. Round the displayed percentage once, with half a percent rounded up as in storm.js.
_chance(p) = p < 0.01 ? "less than 1%" : p > 0.99 ? "more than 99%" : string((round(Int, 1000p) + 5) ÷ 10) * "%"

"The fields of `build_status` that the banner, the alerts and the webhook use, from the forecast of the storm service."
function storm_status(state)
    state.available || return (available=false, message=state.reason, age_minutes=state.age_minutes, in_use=state.in_use)
    p = state.forecast; a = p.alert; label, watch_label = THREAT_LABELS[a.level+1], THREAT_LABELS[a.watch_level+1]; watch = a.watch_level > a.level; lowest = p.lowest_of_seven_hours
    return (generated_utc=jdt(now(UTC)), available=true, stale=false, expired=false, age_hours=round(state.age_minutes / 60; digits=2), forecast_issue_utc=p.issued,
        latest_observation=(dst_nt=p.now.value, standard_error_nt=p.now.standard_error, time_utc=p.issued), latest_solar_wind_utc=p.wind.measured,
        threat=(level=a.level, label=label, since_utc=a.since, watch=watch, watch_level=a.watch_level, watch_label=watch_label,
            watch_priority=max(a.level, a.watch_level - 1),                    # a possible storm counts one step less than an expected one
            point_min_dst_nt=a.lowest_nt, interval_lower_edge_min_dst_nt=lowest.low, newest_lowest_dst_nt=lowest.value,
            basis="highest level of the forecasts of the last $(a.hold_minutes) minutes",
            reason="Dst of $(_nt(a.lowest_nt)) now or within $STORM_HOURS hours ($(lowercase(label)))",
            watch_reason=watch ? "a chance of $(_chance(a.watch_chance)) that Dst falls to $(_nt(a.watch_nt)) or lower within $STORM_HOURS hours ($(lowercase(watch_label)))" : ""),
        lead_time=(forecast_horizon_hours=float(STORM_HOURS),), status=p.status, remarks=p.remarks, served_product="storm forecaster", served_model_version=p.model)
end

"""
The status for the banner and the alerts: from the storm service while its forecast is valid, otherwise from the hourly monitor. If the storm service is in use and
has failed, `lost` says so, because the hourly forecast knows less and its quiet is no all-clear.
"""
primary_status(earlier, storm) = storm.available ? storm : !get(storm, :in_use, false) ? earlier :
    merge(earlier, (lost="the storm service gives no forecast: " * lowercasefirst(rstrip(storm.message, '.')),))

"""
    hourly_status(log_path) -> (; status, table)

Status and table of the hourly forecast. A record that cannot be read gives an empty table and a status without a forecast that is marked
`unreadable`, so that a damaged record of the hourly monitor cannot silence the storm service.
"""
function hourly_status(log_path::AbstractString)
    table = _alert_log(log_path)                       # never an older copy: it could end an alert that the damaged record still holds
    log_parse_state(log_path).readable && return (; status=build_status(table), table)
    failure = _LOG_PARSE_FAILURE[]; id = Symbol("hourly_record_", hash(failure === nothing ? log_path : failure.key))          # one line in the log for each damaged file
    @warn "the record of the hourly forecast cannot be read" maxlog=1 _id=id
    table = DataFrame()
    return (; status=merge(build_status(table), (unreadable=true, message="The record of the hourly forecast cannot be read.")), table)
end
