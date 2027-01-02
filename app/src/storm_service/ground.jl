# Limits for the rate of change of the ground field during the next thirty minutes at 14 observatories of the USGS. This rate drives currents in
# power lines and other long conductors, and it can be high for minutes while the storm index Dst hardly moves.
#
# The part runs after the storm forecast of each cycle, which never waits for it. The solar wind comes from the store of the storm forecast.

const GROUND_FILE = "ground_forecast.json"
const GROUND_VERSION = 1
const GROUND_HISTORY = 1560                    # minutes of data that a forecast uses
const GROUND_WINDOW = Minute(30)
const GROUND_DAYS = 3                          # days of station minutes that are kept
const GROUND_LEVELS = (18, 42, 66, 90)         # nT/min
const GROUND_RECENT = Minute(30)               # a station without a value of this time gets no forecast
const GROUND_LATE = Minute(10)                 # the newest minute is usually two to four minutes old
const FEW_STATIONS, OLD_WIND = 7, 30           # with fewer stations and without wind of the last minutes the limits are too low in storms
const FIELD_SILENT = 20                        # minutes after which the field is taken from another spacecraft
const SPEED_SILENT, WIND_MEMORY = 60, 180      # minutes without a speed, and the minutes of which at least half need a field value, before the operator is told
# A sensor or a feed that hangs repeats its last value, and the forecast then shows a quiet field in the middle of a storm. In the data of 2025 and 2026 no auroral station repeats
# its values for 5 minutes, and the longest run at another station has 11 minutes. In 12 million minutes of ACE the field repeats for at most 14 minutes.
const STANDS_STILL = (auroral=5, middle=15, low=15)
const GROUND_SCORE_DAYS = 7
const GROUND_PICTURE = Hour(6)
const USGS_AT_ONCE = 6                         # requests to the USGS at the same time
const FIELD_UNIT = 0.01                        # nT; whole numbers of this unit are exact in the store, and the model has learned from data with this resolution
const GROUND_NAMES = Dict("BRW" => "Barrow", "DED" => "Deadhorse", "CMO" => "College", "SIT" => "Sitka", "SHU" => "Shumagin", "NEW" => "Newport", "BOU" => "Boulder", "FRD" => "Fredericksburg",
    "FRN" => "Fresno", "TUC" => "Tucson", "BSL" => "Stennis", "GUA" => "Guam", "HON" => "Honolulu", "SJG" => "San Juan")
const REGIONS = (auroral="auroral zone", middle="middle latitudes", low="low latitudes")

"One forecast for one station. `chances` belong to `GROUND_LEVELS`, `alert` is the highest level [nT/min] that is to be expected (0 for none), `weak` marks a forecast without wind and with few stations."
const GroundForecast = @NamedTuple{station::String, issued::DateTime, median::Float64, limit90::Float64, limit95::Float64, limit99::Float64, chances::NTuple{4,Float64}, alert::Int, recent::Float64, ground_age::Int, wind_age::Int, shock::Bool, weak::Bool}

"State of this part. Without a model there is no ground forecast, and `problem` says why."
mutable struct GroundPart
    const model::Union{GroundRate.Forecaster,Nothing}
    const identity::String
    problem::String
    const corrector::GroundRate.Corrector      # online correction of the limits
    const minutes::DayStore                    # X and Y of each station in `FIELD_UNIT`; the raw data are a series of their own
    const asked_from::Dict{String,DateTime}
    const open::Vector{GroundForecast}         # half-hourly forecasts without an outcome yet
    const results::Vector{Tuple{GroundForecast,Float64}}
end
"`file` holds the model; what an earlier run has kept in `folder` is read again."
function GroundPart(file::Union{AbstractString,Nothing}, folder::AbstractString, time::DateTime)
    part(model, identity, problem, corrector) = GroundPart(model, identity, problem, corrector, DayStore(2, 1440), Dict{String,DateTime}(), GroundForecast[], Tuple{GroundForecast,Float64}[])
    none(problem) = part(nothing, "", problem, GroundRate.Corrector(0.0, Dict{Tuple{String,Bool},Float64}(), Dict{Tuple{String,DateTime},Tuple{Bool,Float64}}()))
    file === nothing && return none("")
    model = try
        GroundRate.load_forecaster(file)
    catch e
        e isa InterruptException && rethrow()
        @error "the model of the ground forecast cannot be read" file exception = e
        return none("The model of the ground forecast could not be read.")
    end
    fresh() = GroundRate.Corrector(model; minutes=Dates.value(STEP)); path = corrector_file(folder)
    corrector = try
        c = isfile(path) ? GroundRate.load_corrector(path) : fresh()
        isfinite(c.rate) && c.rate > 0 && all(isfinite, values(c.shift)) &&
            all(v -> isfinite(v[2]) && v[2] >= 0, values(c.waiting)) || throw(ArgumentError("invalid ground correction"))
        c
    catch e
        e isa InterruptException && rethrow()
        @warn "the correction of the ground limits cannot be read; it starts anew" path exception = e
        fresh()
    end
    g = part(model, "ground-rates " * bytes2hex(open(sha256, file))[1:10], "", corrector); load!(g.minutes, joinpath(folder, "store", "ground"), Date(1))
    append!(g.results, r for back in 1:-1:0 for r in read_ground_rows(ground_log(folder, time - Month(back))) if GROUND_WINDOW <= time - r[1].issued <= Day(GROUND_SCORE_DAYS))
    settled = Set((f.station, f.issued) for (f, _) in g.results)
    append!(g.open, f for (f, _) in read_ground_rows(open_file(folder)) if f.issued <= time && !((f.station, f.issued) in settled))
    return g
end
corrector_file(folder) = joinpath(folder, "store", "ground_correction.txt")
open_file(folder) = joinpath(folder, "store", "ground_open.csv")
ground_log(folder, time) = joinpath(folder, "log", "ground_$(Dates.format(time, dateformat"yyyy-mm")).csv")

# ---- data ----------------------------------------------------------------------------------------------------------------
raw_name(station) = station * "-variation"
ground_source(name) = "field " * name
"The adjusted data of a station, or its raw data for a name of `raw_name`."
function field_url(name, from::DateTime, to::DateTime)
    station = first(split(name, '-')); return USGS * "?id=$station&elements=X,Y&type=$(name == station ? "adjusted" : "variation")&sampling_period=60&format=json&starttime=$(iso(from))&endtime=$(iso(to))"
end
"Puts minutes of X and Y into the store. Returns the time of the newest one."
function store_field!(minutes::DayStore, name, text::AbstractString, now::DateTime)
    answer = parse_json(text); times = get(answer, :times, ()); parts = Dict(String(get(v, :id, "")) => v[:values] for v in get(answer, :values, ())); newest = NEVER
    haskey(parts, "X") && haskey(parts, "Y") && !isempty(times) || throw(SourceError("the answer holds no values"))
    length(times) == length(parts["X"]) == length(parts["Y"]) || throw(SourceError("the times and field components have different lengths"))
    good(v) = usable_number(v) && abs(v) < 88_000                              # 88888 and 99999 stand for missing values
    for (text, x, y) in zip(times, parts["X"], parts["Y"])
        time = utc_time(text); time !== nothing && time <= now && good(x) && good(y) || continue
        store!(minutes, name, time, round.((x, y) ./ FIELD_UNIT)); newest = max(newest, time)
    end
    return newest
end
"Marks the values that repeat: all pairs of a run of at least `least` equal pairs, apart from the first one. Missing minutes do not end a run."
function repeats(a, b, least::Integer)
    out = falses(length(a)); run = Int[]; close!() = (length(run) >= least && (out[run[2:end]] .= true); empty!(run))
    for i in eachindex(a)
        isfinite(a[i]) || continue
        isempty(run) || (isequal(a[i], a[run[end]]) && isequal(b[i], b[run[end]])) || close!()
        push!(run, i)
    end
    close!(); return out
end
station_of(name) = String(first(split(name, '-')))
"X and Y [nT] of one series for `n` minutes from `start` on, without the minutes in which the data stand still."
function moving_field(minutes::DayStore, name, start::DateTime, n::Integer)
    x, y = (minutes_from(minutes, name, k, start, n) ./ 100 for k in 1:2); still = repeats(x, y, STANDS_STILL[GroundRate.GROUP[station_of(name)]])
    x[still] .= NaN; y[still] .= NaN; return x, y
end
"Time of the newest minute of a series that does not stand still; `NEVER` without any."
function newest_field(minutes::DayStore, name, through::DateTime=typemax(DateTime))
    newest = newest_time(minutes, name; through); newest == NEVER && return NEVER
    start = newest - Minute(1439); return start + Minute(findlast(isfinite, moving_field(minutes, name, start, 1440)[1]) - 1)
end
"Downloads of this part that are due, in the form of `due_jobs`. The raw data of a station are asked for only while it has no adjusted data of the last half hour."
function ground_jobs(s, now::DateTime, wide::Bool)
    g = s.ground; jobs = Pair{Source,Function}[]; oldest = DateTime(Date(now - Minute(GROUND_HISTORY))); add!(name, job) = due(s.sources[name], now) && push!(jobs, s.sources[name] => job)
    for station in GroundRate.STATIONS, name in (station, raw_name(station))
        name == station || (s.sources[ground_source(station)].asked != NEVER && now - newest_field(g.minutes, station, now - Minute(1)) >= GROUND_RECENT) || continue
        from, to = wanted_period(g.minutes, g.asked_from, name, now, wide, oldest)
        add!(ground_source(name), () -> begin
            t = download_text(field_url(name, from, to); complete=complete_json, request=s.request)
            () -> (newest = store_field!(g.minutes, name, t, now); g.asked_from[name] = min(get(g.asked_from, name, from), from); newest)
        end)
    end
    return jobs
end

"The series of each station that has a value of the last half hour: the adjusted data, otherwise the raw ones. The two are never joined, because their levels differ."
function series_in_use(minutes::DayStore, now::DateTime)
    used = Dict{String,String}()
    for station in GroundRate.STATIONS, name in (station, raw_name(station)); haskey(used, station) || now - newest_field(minutes, name, now - Minute(1)) >= GROUND_RECENT || (used[station] = name); end
    return used
end
"`n` values of one field from the minute `start` on."
function minutes_from(s::DayStore, name, field::Integer, start::DateTime, n::Integer)
    skip = Dates.value(start - DateTime(Date(start))) ÷ 60_000
    return series(s, name, field, Date(start), (skip + n - 1) ÷ 1440 + 1)[skip+1:skip+n]
end
"""
Names of the spacecraft in the order in which the storm forecast uses them. For the field, those that gave its last value come first and those whose field is turned against the others are left out. For the
plasma, those whose speed is in doubt are left out.
"""
function spacecraft_in_order(data)
    w = data.wind; j = findlast(>(0), w.field_from); usable(c) = j === nothing || !w.turned[j, c]
    return (field=data.names[sort(filter(usable, w.field_order); by=c -> !(c in w.field_used))], plasma=data.names[filter(c -> !w.doubtful[c], w.plasma_order)])
end

"""
Solar wind of `n` minutes from `start` on, and the spacecraft that measured the field: the first one of `order.field` with a value of the last $FIELD_SILENT minutes, otherwise the one with
the newest value. A minute in which the plasma reading of the first one of `order.plasma` is missing, flagged or false takes the reading of the next one, because radiation storms
blind these instruments just when a fast shock is on its way. Values that repeat are missing. `order` is the result of [`spacecraft_in_order`](@ref).
"""
function ground_wind(wind::DayStore, distances, start::DateTime, n::Integer, order)
    gaps() = fill(NaN, n); w = (bx=gaps(), by=gaps(), bz=gaps(), bt=gaps(), v=gaps(), n=gaps(), t=gaps(), x=gaps())
    function good(name, fields, flag, pair)
        x = [minutes_from(wind, name, k, start, n) for k in fields]; ok = (minutes_from(wind, name, flag, start, n) .== 1) .& .!repeats(x[pair[1]], x[pair[2]], SF.REPEATED_VALUES)
        return [ifelse.(ok, a, NaN) for a in x]
    end
    newest(a) = something(findlast(isfinite, a), 0)
    field = Dict(name => good(name, 1:4, 8, (3, 4)) for name in order.field); age = Dict(name => n - newest(x[3]) for (name, x) in field)
    (isempty(age) || minimum(values(age)) == n) && return w, nothing
    k = findfirst(name -> age[name] <= FIELD_SILENT, order.field); chosen = k === nothing ? argmin(name -> age[name], order.field) : order.field[k]
    foreach((a, b) -> a .= b, (w.bx, w.by, w.bz, w.bt), field[chosen]); w.x[1] = get(distances, chosen, NaN)
    for name in order.plasma
        v, density, temperature = good(name, 5:7, 9, (1, 2)); temperature ./= get(SF.TEMPERATURE_SCALE, name, 1.0)          # the rule against false speeds has the temperatures of ACE
        speed, density = GroundRate.trusted_plasma(v, density, temperature); scale = get(SF.SPEED_SCALE, name, 1.0)
        for i in 1:n; isfinite(w.v[i]) || !isfinite(speed[i]) || ((w.v[i], w.n[i], w.t[i]) = (scale * speed[i], density[i], temperature[i])); end
    end
    return w, chosen
end

# ---- forecast ------------------------------------------------------------------------------------------------------------
"Compares the forecasts whose thirty minutes are over with what followed. The outcomes correct the limits and give the score. An outcome with a missing minute is awaited for a day."
function settle_ground!(g::GroundPart, rates, start::DateTime, issue::DateTime)
    over(t) = t + GROUND_WINDOW + Minute(1) <= issue
    expired(t) = issue - t > Day(1)
    largest(station, t) = !expired(t) && haskey(rates, station) ? GroundRate.outcome(rates[station], start, t) : NaN
    decided(t, y) = isfinite(y) || expired(t)
    for (station, t) in sort!(collect(keys(g.corrector.waiting)); by=last)
        over(t) || continue
        y = largest(station, t); decided(t, y) && GroundRate.settle!(g.corrector, station, t, y)
    end
    new = [(f, y) for f in g.open if over(f.issued) for y in largest(f.station, f.issued) if decided(f.issued, y)]; done = Set((f.station, f.issued) for (f, _) in new)
    filter!(f -> !((f.station, f.issued) in done), g.open); append!(g.results, new); filter!(((f, _),) -> issue - f.issued <= Day(GROUND_SCORE_DAYS), g.results)
    return new
end

"""
Forecasts from the stores at the time `now`: `forecasts` for the stations, the time of `issue` (one minute after the newest minute of the network), the finished forecasts with
their outcomes in `new`, and what is needed for the remarks and the picture. `nothing` without any data of the last half hour. For `order` see [`ground_wind`](@ref).
"""
function make_ground_forecast(g::GroundPart, wind::DayStore, distances, now::DateTime, order)
    used = series_in_use(g.minutes, now); isempty(used) && return nothing
    n = GROUND_HISTORY; last = maximum(newest_field(g.minutes, name, now - Minute(1)) for name in values(used)); start = last - Minute(n - 1); issue = last + Minute(1)
    # A future forecast from before a clock correction must not suppress this half hour.
    filter!(f -> f.issued <= now, g.open)
    filter!(((key, _),) -> key[2] <= now, g.corrector.waiting)
    filter!(((f, _),) -> f.issued + GROUND_WINDOW <= now, g.results)
    field = Dict(station => moving_field(g.minutes, name, start, n) for (station, name) in used)
    noisy = GroundRate.noisy_stations(field, n); foreach(station -> delete!(field, station), noisy); w, spacecraft = ground_wind(wind, distances, start, n, order)
    rates = Dict(station => clean[3] for (station, clean) in GroundRate.without_jumps(field, 2, n)); new = settle_ground!(g, rates, start, issue)
    forecasts = map(GroundRate.outlooks(g.model, field, w, start, issue)) do o
        haskey(g.corrector.waiting, (o.station, issue)) || GroundRate.record!(g.corrector, g.model, o)
        shift = GroundRate.correction(g.corrector, o); limit(level) = GroundRate.limit(g.model, o, level; shift); chances = map(level -> GroundRate.probability(g.model, o, level), GROUND_LEVELS)
        recent = Float64(maximum(filter(isfinite, view(rates[o.station], n-29:n)); init=0f0))
        alert = maximum((level for (level, p) in zip(GROUND_LEVELS, chances) if p >= GroundRate.alert_cutoff(o.station, level, recent > level)); init=0)
        GroundForecast((o.station, issue, limit(0.5), limit(0.9), limit(0.95), limit(0.99), chances, alert, recent, o.ground_age, o.wind_age, GroundRate.shock_ahead(g.model, o), length(field) < FEW_STATIONS && !(0 <= o.wind_age <= OLD_WIND)))
    end
    half_hour(t) = floor(t, GROUND_WINDOW); kept = maximum(f.issued for f in Iterators.flatten((g.open, first.(g.results))); init=NEVER)
    half_hour(issue) > half_hour(kept) && append!(g.open, forecasts)
    missing_wind = count(isnan, view(w.bz, n-WIND_MEMORY+1:n)) / WIND_MEMORY; speed_age = n + 1 - something(findlast(isfinite, w.v), 0)
    return (; forecasts, issue, start, rates, used, noisy, spacecraft, new, missing_wind, speed_age)
end

# ---- the product ---------------------------------------------------------------------------------------------------------
rounded(x) = isfinite(x) ? round(Float64(x), sigdigits=3) : nothing
"Largest finite value of each group of `k` values."
largest_of(k, x) = [rounded(maximum(filter(isfinite, view(x, i:min(i + k - 1, length(x)))); init=-Inf32)) for i in 1:k:length(x)]
magnetic_latitude(station) = GroundRate.dipole_coordinates(GroundRate.GEO[station]...)[1]
"Share of the finished half hours of the last days in which the 90 % limit held."
function ground_score(results)
    known = [(f, y) for (f, y) in results if isfinite(y)]
    return (half_hours=length(known), limit_held=isempty(known) ? nothing : round(count(((f, y),) -> y <= f.limit90, known) / length(known), digits=3))
end

"Texts for the operator about everything that makes the ground forecast weaker than usual."
function ground_remarks(g::GroundPart, made, now::DateTime, problems)
    through = now - Minute(1)
    out = copy(problems); still = [GROUND_NAMES[x] for x in GroundRate.STATIONS if newest_time(g.minutes, x; through) > max(newest_field(g.minutes, x, through), now - GROUND_RECENT)]
    isempty(still) || push!(out, "The data stand still and were left out: $(join(still, ", ")).")
    made === nothing && return push!(out, "No ground data of the last half hour. There is no forecast.")
    age = now - (made.issue - Minute(1)); age > GROUND_LATE && push!(out, "The newest ground data are $(round(Int, age / Minute(1))) minutes old. A part of the thirty minutes is over already.")
    isempty(made.noisy) || push!(out, "The instrument is noisy and was left out: $(join((GROUND_NAMES[x] for x in made.noisy), ", ")).")
    silent = setdiff([GROUND_NAMES[x] for x in GroundRate.STATIONS if !(x in made.noisy) && !any(f -> f.station == x, made.forecasts)], still)
    isempty(silent) || push!(out, "No current data from $(join(silent, ", ")).")
    wind = maximum((f.wind_age for f in made.forecasts); init=-1)
    if any(f -> f.weak, made.forecasts); push!(out, "Few stations and no current solar wind. In a storm these limits are too low.")
    elseif !(0 <= wind <= OLD_WIND); push!(out, "No solar wind of the last $OLD_WIND minutes. A shock on its way would not be seen.")
    else
        made.missing_wind > 0.5 && push!(out, "More than half of the solar wind of the last $(WIND_MEMORY ÷ 60) hours is missing. The limits are less certain.")
        made.speed_age > SPEED_SILENT && push!(out, "No speed of the solar wind of the last $SPEED_SILENT minutes. The arrival of a shock is uncertain.")
    end
    return out
end

"The ground forecast as it is published."
function ground_product(g::GroundPart, made, now::DateTime; problems=String[])
    notes = ground_remarks(g, made, now, problems); head = (product="ground rate forecast", version=GROUND_VERSION, created=iso(now), quantity="largest change of the horizontal field from one minute to the next", unit="nT/min", model=g.identity, remarks=notes)
    (made === nothing || isempty(made.forecasts)) && return (; head..., status="no forecast", issued=iso(now), valid_until=iso(now + VALID_FOR))
    region(station) = REGIONS[GroundRate.GROUP[station]]; to = made.issue + GROUND_WINDOW; n = GROUND_HISTORY; shown = Dates.value(Minute(GROUND_PICTURE)); picture = n-shown+1:n
    stations = [(station=f.station, name=GROUND_NAMES[f.station], region=region(f.station), latitude=GroundRate.GEO[f.station][1], longitude=GroundRate.GEO[f.station][2], data=made.used[f.station] == f.station ? "adjusted" : "raw",
        minutes_since_newest=f.ground_age, last_30_minutes=rounded(f.recent), median=rounded(f.median), limit90=rounded(f.limit90), limit95=rounded(f.limit95), limit99=rounded(f.limit99),
        chances=Dict(string(level) => round(p, digits=3) for (level, p) in zip(GROUND_LEVELS, f.chances)), expected_level=f.alert, weak=f.weak, last_days=ground_score(filter(r -> r[1].station == f.station, g.results)),
        five_minute_maxima=largest_of(5, view(made.rates[f.station], picture))) for f in sort(made.forecasts; by=f -> -magnetic_latitude(f.station))]
    past = sort!([f for f in Iterators.flatten((g.open, first.(g.results))) if made.issue - GROUND_PICTURE <= f.issued < made.issue]; by=f -> f.issued); times = unique(f.issued for f in past)
    earlier = [(from=iso(t), to=iso(t + GROUND_WINDOW), limit90=Dict(f.station => rounded(f.limit90) for f in past if f.issued == t)) for t in times]
    return (; head..., status=isempty(notes) ? "normal" : "reduced data", issued=iso(made.issue), from=iso(made.issue), to=iso(to), valid_until=iso(min(now + VALID_FOR, to)), levels=GROUND_LEVELS,
        shock_ahead=any(f -> f.shock, made.forecasts), wind=(spacecraft=made.spacecraft, minutes_since_newest=(a = maximum(f.wind_age for f in made.forecasts); a < 0 ? nothing : a)),
        stations, picture=(from=iso(made.start + Minute(first(picture) - 1)), step_minutes=5, earlier_limits=earlier), last_days=(; days=GROUND_SCORE_DAYS, ground_score(g.results)...))
end

# ---- on disk -------------------------------------------------------------------------------------------------------------
const GROUND_HEADER = "issued,station,median,limit90,limit95,limit99,chance_18,chance_42,chance_66,chance_90,expected_level,last_30_minutes,ground_age_min,wind_age_min,shock,weak,observed"
# Keep both sides of the coverage comparison at full precision across restarts.
ground_row(f::GroundForecast, observed=NaN) = join((f.issued, f.station, f.median, f.limit90, f.limit95, f.limit99, f.chances..., f.alert, f.recent, f.ground_age, f.wind_age, Int(f.shock), Int(f.weak), observed), ',')
"Rows of a log as pairs of a forecast and its outcome; lines that cannot be read are left out."
function read_ground_rows(path)
    out = Tuple{GroundForecast,Float64}[]; isfile(path) || return out
    places = Dict{Tuple{String,DateTime},Int}()
    for line in eachline(path)
        f = split(line, ','); length(f) == 17 || continue
        time = tryparse(DateTime, f[1]); x = tryparse.(Float64, f[3:17])
        (time === nothing || any(isnothing, x) || !haskey(GROUND_NAMES, f[2]) || !all(isfinite, x[1:14])) && continue
        (0 <= x[1] <= x[2] <= x[3] <= x[4] && 1 >= x[5] >= x[6] >= x[7] >= x[8] >= 0 &&
         x[9] in (0, GROUND_LEVELS...) && x[10] >= 0 && all(v -> isinteger(v) && -1 <= v <= GROUND_HISTORY, x[11:12]) &&
         all(v -> v in (0, 1), x[13:14]) && (isnan(x[15]) || isfinite(x[15]) && x[15] >= 0)) || continue
        forecast = GroundForecast((String(f[2]), time, x[1:4]..., (x[5:8]...,), Int(x[9]), x[10], Int(x[11]), Int(x[12]), x[13] == 1, x[14] == 1))
        k = get!(places, (forecast.station, time), length(out) + 1)
        k > length(out) ? push!(out, (forecast, x[15])) : (out[k] = (forecast, x[15]))
    end
    return out
end
append_ground_rows(folder, new) = foreach(((f, y),) -> append_lines(ground_log(folder, f.issued), [ground_row(f, y)]; header=GROUND_HEADER), new)
"Writes the minutes, the correction and the open forecasts, so that the part can go on after a stop."
function keep_ground!(g::GroundPart, folder, now::DateTime)
    newest = maximum(last, keys(g.minutes.days); init=Date(1)); save!(g.minutes, joinpath(folder, "store", "ground"), min(Date(now), newest) - Day(GROUND_DAYS - 1)); mkpath(dirname(corrector_file(folder)))
    GroundRate.save_corrector(corrector_file(folder), g.corrector)
    replace_file(io -> (println(io, GROUND_HEADER); foreach(f -> println(io, ground_row(f)), g.open)), open_file(folder))
    return g
end

# Prepare the learning state privately. The observation stores are independent of publication.
function pending_ground(g::GroundPart)
    c = g.corrector
    next = GroundRate.Corrector(c.rate, copy(c.shift), copy(c.waiting))
    return GroundPart(g.model, g.identity, g.problem, next, g.minutes, g.asked_from, copy(g.open), copy(g.results))
end

function accept_ground!(g::GroundPart, pending::GroundPart)
    merge!(empty!(g.corrector.shift), pending.corrector.shift)
    merge!(empty!(g.corrector.waiting), pending.corrector.waiting)
    append!(empty!(g.open), pending.open)
    append!(empty!(g.results), pending.results)
    return g
end

"""
The ground part of a cycle: collects the data, issues the forecasts and publishes them. An error here is reported and changes nothing for the storm forecast.
`data` is that of the storm forecast, which has chosen between the spacecraft.
"""
function ground_cycle!(s, data, wide::Bool; clock=() -> now(UTC), collect::Bool=true, limit::Real=JOB_LIMIT_S)
    g = s.ground; g.model === nothing && return nothing
    try
        begun = clock(); collect && collect_data!(s, begun; jobs=ground_jobs(s, begun, wide), limit, at_once=USGS_AT_ONCE)
        pending = pending_ground(g)
        made = make_ground_forecast(pending, s.stores.wind, distances(s.stores.positions), begun, spacecraft_in_order(data))
        product = ground_product(pending, made, clock(); problems=clock_problems(s))
        publish(joinpath(s.folder, GROUND_FILE), product)
        accept_ground!(g, pending)
        try made === nothing || append_ground_rows(s.folder, made.new) finally keep_ground!(g, s.folder, begun) end
        g.problem = ""
        return product
    catch e
        e isa InterruptException && rethrow()
        @error "the ground forecast of this cycle failed" exception = (e, catch_backtrace())
        g.problem = "The ground forecast failed: " * first(split(sprint(showerror, e), '\n'))
        return nothing
    end
end
