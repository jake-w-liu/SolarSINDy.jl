# The outlook for the next three days: chances of a storm from the coronal mass ejections (CMEs) in the catalogue of NASA, the present state near
# the Earth and the usual activity. It is made every half hour in a task of its own; the five-minute forecasts never wait for it.

const OUTLOOK_FILE = "storm_outlook.json"
const OUTLOOK_VERSION = 1
const OUTLOOK_SOURCE = "CME catalogue"
const OUTLOOK_EVERY = Minute(30)
const OUTLOOK_RETRY = Minute(10)               # after a catalogue that could not be read
const OUTLOOK_VALID_FOR = Hour(3)
const OUTLOOK_LIMIT_S = 60.0                   # for all requests together
const OUTLOOK_WIND_HOURS = 12
const OUTLOOK_LEVELS_NT = (-50, -100, -200, -300)

# The model of the outlook describes the lowest one-minute value of SYM-H. The product speaks of the hourly Dst, which falls less deep. In the 17,337 windows of
# 24 hours of 2011-2026 as many reached the depth d in the shown hourly values as reached 1.106 d + 1.6 nT in SYM-H.
const MINUTE_DEPTH = (1.106, 1.6)
"Depth [nT] of the one-minute index that is as rare as this value of the hourly index."
minute_depth(level::Real) = MINUTE_DEPTH[1] * abs(level) + MINUTE_DEPTH[2]
"""
Chance that the lowest hourly Dst in the window of `f` is at or below `level` [nT]. `first_hours` is the chance of the next seven hours as a function of the level, or
`nothing`. A window that is open already begins with these hours. The seven-hour forecast knows them better, because it rests on the wind that is measured at L1; the CME model
stands for the hours that are left. On the 2,191 days of 2014-2019 this lowered the mean square error of the chances of -50 nT by 6 % against the larger of both chances.
"""
function window_chance(f::CMEStormOdds.StormForecast, first_hours, level::Real)
    depth = minute_depth(level); chance = depth > CMEStormOdds.LARGEST ? 0.0 : 1 - CMEStormOdds.below(f, depth)
    (first_hours === nothing || f.opens > f.issue) && return chance
    return 1 - (1 - first_hours(level)) * (1 - chance)^(1 - Hour(SF.FORECAST_HOURS) / (f.closes - f.opens))
end

"Level [nT] at or below which the lowest value lies with the probability `p`; `chance` gives the probability for a level."
function level_of(chance, p::Real)
    low, high = SF.LOWEST_DST_NT, 0.0
    for _ in 1:50; middle = (low + high) / 2; chance(middle) < p ? (low = middle) : (high = middle); end
    return (low + high) / 2
end

"Chances and 90 % range of the lowest hourly Dst in the window of a forecast of `CMEStormOdds`."
function hourly_window(f::CMEStormOdds.StormForecast, first_hours=nothing)
    chance(level) = window_chance(f, first_hours, level)
    return (; f.opens, f.closes, odds=[chance(level) for level in OUTLOOK_LEVELS_NT], low=level_of(chance, 0.05), median=level_of(chance, 0.5), high=level_of(chance, 0.95))
end
"The windows of an outlook `o` for the hourly Dst: three days, and one for each CME."
function hourly_windows(model, state, cmes, o, first_hours=nothing)
    simulations_running = o.simulations_running; window(f) = hourly_window(f, first_hours)
    return (days=window.(CMEStormOdds.daily_outlook(model, state, cmes, o.issue; simulations_running)),
            cmes=[window(CMEStormOdds.forecast(model, state, cmes, o.issue, c.window.opens, c.window.closes; about=c.id, simulations_running)) for c in o.cmes])
end

"What an outlook announced: storm class, its chance and the window of the day."
const Notice = @NamedTuple{issued::String, class::Int, chance::Float64, from::String, to::String}

function read_notices(xs)
    notices = Notice[(issued=String(x.issued), class=Int(x.class), chance=Float64(x.chance), from=String(x.from), to=String(x.to)) for x in xs]
    valid_time(t) = endswith(t, "Z") && tryparse(DateTime, chop(t)) !== nothing
    all(n -> n.class in 3:4 && 0 <= n.chance <= 1 && all(valid_time, (n.issued, n.from, n.to)) && n.from < n.to, notices) ||
        throw(ArgumentError("invalid outlook notices"))
    return notices
end

"An outlook can finish between cycles. Its published notices are then newer than the last service checkpoint."
function published_notices(folder, checkpoint)
    path = joinpath(folder, OUTLOOK_FILE)
    isfile(path) || return checkpoint
    try
        p = JSON.parse(read(path, String))
        return haskey(p, :held_notices) ? read_notices(p.held_notices) : checkpoint
    catch e
        e isa InterruptException && rethrow()
        @warn "the published outlook cannot be read; using the last saved notices" path exception=e
        return checkpoint
    end
end

"Model of the outlook, the task that is at work and the notices of the last hours. Without a model there is no outlook, and `problem` says why."
mutable struct Outlooker
    const model::Union{CMEStormOdds.StormModel,Nothing}
    const identity::String
    const problem::String
    task::Union{Task,Nothing}
    notices::Vector{Notice}
end
function Outlooker(path::Union{AbstractString,Nothing}, notices=Notice[])
    path === nothing && return Outlooker(nothing, "", "", nothing, notices)
    try
        return Outlooker(CMEStormOdds.load_model(path), "cme-storm-odds " * bytes2hex(sha256(read(path)))[1:10], "", nothing, notices)
    catch e
        e isa InterruptException && rethrow()
        @error "the model of the storm outlook cannot be read" path exception = e
        return Outlooker(nothing, "", "The model of the outlook for the next days could not be read.", nothing, notices)
    end
end

# ---- what the five-minute forecast already knows ---------------------------------------------------------------------------
"""
Wind of the last hours as pairs (times, values) for `CMEStormOdds.earth_state`. Where the magnetic field is measured but the plasma data are missing,
as in most great storms, the speed is the estimate of the forecaster; otherwise the outlook would take the southward field for harmless. The field goes
with its three components, because the odds were fitted with the strength of its hourly mean vector.
"""
function outlook_wind(made)
    h = made.data.history; last = made.data.issue ÷ 5; bins = max(last - 12OUTLOOK_WIND_HOURS + 1, 2):last; times = [h.origin + Minute(5(j - 1)) for j in bins]
    plasma = made.newest.plasma; keeper = SF.speed_keeper(h, first(bins) - 1, plasma)
    speed = map(bins) do j
        v = SF.keep!(keeper, j <= plasma ? h.v[j] : NaN, SF.hour_mean(h.b, j))
        isfinite(h.bz[j]) || isfinite(h.v[j]) ? v : NaN
    end
    return (; field=(times, h.bx[bins], h.by[bins], h.bz[bins]), bz=(times, h.bz[bins]), wind_speed=(times, speed))
end

"Chance that the lowest of the next seven hours reaches a level, as a function of the level; `nothing` without a forecast."
next_hours(f) = f === nothing ? nothing : level -> SF.chance_of_lowest(f, level)

# ---- the product -------------------------------------------------------------------------------------------------------------
const CATALOGUE_REMARKS = Dict(:stale => "The CME catalogue has had no new entry for several days after a busy time. It may not be up to date, and the chances may be too low.",
    :partial => "Only a part of the CME catalogue could be read. The chances may be too low.",
    :unavailable => "The CME catalogue cannot be read. The outlook knows nothing of CMEs under way, and its chances are too low if there is one.")
const STATE_NAMES = Dict("dst" => "Dst", "field" => "magnetic field at L1", "wind_speed" => "solar wind speed", "southward" => "southward field at L1", "ions" => "energetic ions at L1",
    "yearly_field" => "mean field of the last year", "past_dst" => "Dst of the last month", "storm_share" => "storms of the last half year")
in_words(name) = get(STATE_NAMES, String(name), String(name))

"Texts for the operator about everything that makes the outlook weaker than usual."
function outlook_remarks(o)
    out = haskey(CATALOGUE_REMARKS, o.catalogue) ? [CATALOGUE_REMARKS[o.catalogue]] : String[]
    o.simulations_running || o.catalogue == :unavailable || push!(out, "No recent simulations of CME arrivals. The arrival times come from the speed of each CME alone.")
    isempty(o.missing) || push!(out, "No recent values: $(join(in_words.(o.missing), ", ")). Usual values take their place.")
    return append!(out, replace(text, r"^\w+" => in_words) for text in o.outside_fit)
end

"One window as it is published: chances and the lowest hourly value with its 90 % range."
published_window(w) = (from=iso(w.opens), to=iso(w.closes), odds=Dict(string(level) => round(p, digits=3) for (level, p) in zip(OUTLOOK_LEVELS_NT, w.odds)), low=tenth(w.low), median=tenth(w.median), high=tenth(w.high))

"""
The outlook as it is published. `o` is the result of `CMEStormOdds.outlook`, `windows` that of [`hourly_windows`](@ref) and
`newest` the time of the newest analysis in the catalogue or `nothing`.
"""
function outlook_product(o, windows, issue::DateTime, created::DateTime, identity::AbstractString, newest)
    notes = outlook_remarks(o)
    cme(c, w) = (id=c.id, first_sight=iso(c.first_sight), speed_km_s=round(Int, c.speed), degrees_inside_cone=round(Int, c.margin), chance_to_reach_earth=round(c.chance_to_reach, digits=2), arrival_simulated=c.simulated,
              arrival=(expected=iso(c.arrival.centre), earliest=iso(c.arrival.low90), latest=iso(c.arrival.high90)), window=published_window(w))
    return (product="storm outlook", version=OUTLOOK_VERSION, issued=iso(issue), created=iso(created), valid_until=iso(issue + OUTLOOK_VALID_FOR), index="lowest hourly Dst of the window", unit="nT",
            model=identity, remarks=notes, status=isempty(notes) ? "normal" : "reduced data", catalogue=String(o.catalogue), catalogue_newest=newest === nothing ? nothing : iso(newest), days=published_window.(windows.days), cmes=map(cme, o.cmes, windows.cmes))
end

# ---- notice of a strong storm -----------------------------------------------------------------------------------------------
# Chances on one of the three days from which a storm class is announced. In replays with one outlook a day, intense storms were announced 4 times a year in 2011-2022
# and 18 times a year in 2023-2026, and followed in 39 % and 32 % of the cases. The notice named 24 of 48 intense storms before they began, 15 of them a day ahead or more.
const NOTICE_CHANCES = (3 => 0.15, 4 => 0.05)
const NOTICE_HOLD = Hour(6)

"""
Notices of the last hours together with those of a new outlook with the windows `days`. A notice ends with its day, or when no outlook of the last
$(Dates.value(NOTICE_HOLD)) hours has given it, so that small changes from one outlook to the next do not switch it on and off.
"""
function add_notices(earlier, issue::DateTime, days)
    now = iso(issue); held = [(; x..., issued=min(x.issued, now)) for x in earlier]             # a later time is left from a clock that has been set back
    out = Notice[x for x in held if iso(issue - NOTICE_HOLD) < x.issued && now < x.to]
    for (class, limit) in NOTICE_CHANCES
        chance, k = findmax(d -> d.odds[level_key(CLASS_BORDERS_NT[class])], days)
        chance >= limit && push!(out, (issued=now, class=class, chance=chance, from=days[k].from, to=days[k].to))
    end
    return out
end

"The notice as it is published: the newest one of the highest class; `nothing` without any."
function published_notice(notices)
    isempty(notices) && return nothing
    class = maximum(x.class for x in notices); x = notices[findlast(x -> x.class == class, notices)]
    return (; x..., name=CLASS_NAMES[class+1], level_nt=CLASS_BORDERS_NT[class], hold_hours=Dates.value(NOTICE_HOLD))
end

const OUTLOOK_LOG_HEADER = "issued,window,opens,closes,odds_50,odds_100,odds_200,odds_300,low_nt,median_nt,high_nt,catalogue,speed_km_s,degrees_inside_cone,chance_to_reach,arrival"
"Adds the numbers of the outlook model itself, which refer to the one-minute index SYM-H, to the log of the month, so that they can be compared with what followed."
function append_outlook(folder, o)
    line(name, w, rest...) = join((o.issue, name, w.opens, w.closes, round.(collect(w.odds), digits=4)..., tenth(-w.size.q95), tenth(-w.size.q50), tenth(-w.size.q05), o.catalogue, rest...), ',')
    lines = [[line("day $k", w, "", "", "", "") for (k, w) in enumerate(o.days)];
             [line(c.id, c.window, round(Int, c.speed), round(Int, c.margin), round(c.chance_to_reach, digits=3), floor(c.arrival.centre, Minute)) for c in o.cmes]]
    return append_lines(joinpath(folder, "outlooks_$(Dates.format(o.issue, dateformat"yyyy-mm")).csv"), lines; header=OUTLOOK_LOG_HEADER)
end

"""
Adds the state near the Earth on which an outlook rests, and the name of the parameter file, to a record of the month. The sources change their values later, and the stores of the
service reach back only a month. With this record and that of the catalogue the odds of another method can be compared later under the same conditions.
"""
function append_state(folder, issue::DateTime, identity, state)
    names = CMEStormOdds.STATE_NUMBERS; numbers = (isfinite(x) ? round(x; sigdigits=6) : "" for x in getfield.(Ref(state), names))
    return append_lines(joinpath(folder, "outlook_states_$(Dates.format(issue, dateformat"yyyy-mm")).csv"), [join((issue, identity, numbers...), ',')]; header=join(("issued", "model", names...), ','))
end

# ---- what the catalogue said -------------------------------------------------------------------------------------------------
# Entries of the catalogue are added, corrected and withdrawn, and the catalogue does not tell when. The service therefore keeps a record of the changes. Only with it can
# the outlook, or another method, be tested later on what was known at the time.
const CATALOGUE_LISTS = ("CMEAnalysis?" => "analyses", "WSAEnlilSimulations?" => "simulations")

"Entries of an answer of the catalogue with a short digest of each; `nothing` if the answer is no list."
function catalogue_entries(text)
    list = isempty(strip(text)) ? Any[] : try JSON.parse(text) catch e; e isa InterruptException ? rethrow() : nothing end
    return list isa AbstractVector ? Dict(bytes2hex(sha256(t))[1:16] => t for t in JSON.json.(list)) : nothing
end

# Replay the committed lines, not the cached last response. A crash can leave
# the cache either ahead of or behind the journal. In particular, the first
# write for a new month may have stopped halfway through an unchanged list.
function catalogue_state(record, name, until)
    held = Dict{String,Any}()
    fresh = true
    open(record, "r") do stream
        for line in eachline(stream)
            # A cut after a nested object can still end in a closing brace.
            complete_json(line) || continue
            r = try
                JSON.parse(line)
            catch e
                e isa ArgumentError || rethrow()
                continue
            end
            (r.list != name || DateTime(r.asked) > until) && continue
            fresh = false
            get(r, :empty, false) && (empty!(held); continue)
            haskey(r, :entry) ? (held[r.id] = r.entry) : delete!(held, r.id)
        end
    end
    return held, fresh
end

"""
Adds the changes in each valid list to the record of the month. Each month can be read alone.
The store keeps the last response for inspection. The journal determines which entries are already recorded.
"""
function record_catalogue(folder, store, asked::DateTime, answers)
    record = joinpath(folder, "catalogue_$(Dates.format(asked, dateformat"yyyy-mm")).jsonl")
    for (name, text) in answers
        path = joinpath(store, "catalogue_$name.json"); new = catalogue_entries(text); new === nothing && continue
        old, fresh = isfile(record) ? catalogue_state(record, name, asked) : (Dict{String,Any}(), true)
        lines = [["{\"asked\":\"$asked\",\"list\":\"$name\",\"id\":\"$id\",\"entry\":$(new[id])}" for id in sort!(collect(keys(new))) if !haskey(old, id)];
                 ["{\"asked\":\"$asked\",\"list\":\"$name\",\"id\":\"$id\"}" for id in sort!(collect(keys(old))) if !haskey(new, id)]]
        fresh && isempty(lines) && push!(lines, JSON.json((asked=string(asked), list=name, empty=true)))
        append_lines(record, lines); replace_file(io -> write(io, text), path)
    end
    return record
end

"Entries known at time `t` in the monthly record. An interrupted line is ignored."
function recorded_catalogue(folder, name, t::DateTime)
    record = joinpath(folder, "catalogue_$(Dates.format(t, dateformat"yyyy-mm")).jsonl")
    held, _ = catalogue_state(record, name, t)
    return collect(values(held))
end

# ---- the task ----------------------------------------------------------------------------------------------------------------
"Reads the sources of the outlook within `seconds`. An empty answer of the catalogue is a list without entries."
outlook_text(request) = (url; stop) -> download_text(url; timeout=30, stop, complete=t -> !occursin(r"DONKI|json", url) || isempty(strip(t)) || complete_json(t), request)

"Makes and publishes one outlook. `first_hours`: see [`window_chance`](@ref). Returns the time of the newest entry of the catalogue, its status, what went wrong with the sources, and the notices in force."
function make_outlook(model::CMEStormOdds.StormModel, identity, folder, issue::DateTime, wind, first_hours; notices=Notice[], request=plain_request, clock=() -> Dates.now(UTC), seconds::Real=OUTLOOK_LIMIT_S)
    text = outlook_text(request); store = joinpath(folder, "store", "outlook"); answers = Dict{String,String}(); guard = ReentrantLock()
    function noted(url; stop)
        answer = text(url; stop); k = findfirst(((part, _),) -> occursin(part, url), CATALOGUE_LISTS)
        # The second, 60-day search can supply events missing from the nine-day lists.
        suffix = occursin("startDate=$(Date(issue) - Day(60))", url) ? "_60" : ""
        k === nothing || lock(() -> answers[last(CATALOGUE_LISTS[k]) * suffix] = answer, guard)
        return answer
    end
    catalogue = Threads.@spawn LiveInputs.fetch_catalogue(issue; seconds, download=noted)
    s = LiveInputs.fetch_state(issue; wind..., cache=store, seconds, download=text); c = fetch(catalogue)
    o = CMEStormOdds.outlook(model, s.state, c.cmes, issue; catalogue=c.status, simulations=c.simulations)
    product = outlook_product(o, hourly_windows(model, s.state, c.cmes, o, first_hours), issue, clock(), identity, c.newest); notices = add_notices(notices, issue, product.days)
    publish(joinpath(folder, OUTLOOK_FILE), (; product..., notice=published_notice(notices), held_notices=notices))
    logs = joinpath(folder, "log"); problems = unique(vcat(c.problems, s.problems))
    try
        append_outlook(logs, o); append_state(logs, issue, identity, s.state); record_catalogue(logs, store, issue, answers)
    catch e                                                                  # the outlook is published, and its notices are still in force
        e isa InterruptException && rethrow(); pushfirst!(problems, "the logs of the outlook could not be written: " * first(split(sprint(showerror, e), '\n')))
    end
    return (; newest=something(c.newest, NEVER), status=c.status, problem=join(first(problems, 10), "; "), notices)
end

"Starts the next outlook when it is due and the last one has ended."
function start_outlook!(s, issue::DateTime, now::DateTime, made; clock=() -> Dates.now(UTC))
    o, source = s.outlook, s.sources[OUTLOOK_SOURCE]
    (o.model === nothing || o.task !== nothing || !due(source, now)) && return nothing
    source.asked = now; wind, hours = outlook_wind(made), next_hours(made.forecast)
    notices = copy(o.notices); o.task = Threads.@spawn make_outlook(o.model, o.identity, s.folder, issue, wind, hours; notices, request=s.request, clock)
    return nothing
end

"Takes over the result of an outlook that has ended, for the state of the sources. Waits for it at most `wait_s` seconds."
function finish_outlook!(s; wait_s::Real=0)
    task, source = s.outlook.task, s.sources[OUTLOOK_SOURCE]; task === nothing && return nothing
    wait_s > 0 && timedwait(() -> istaskdone(task), wait_s; pollint=0.1)
    istaskdone(task) || return nothing
    s.outlook.task = nothing
    if istaskfailed(task)
        problem, trace = last(current_exceptions(task)); problem isa InterruptException && throw(problem)
        @error "the outlook for the next days failed" exception = (problem, trace)
        failed_answer!(source, problem); source.asked -= OUTLOOK_EVERY - OUTLOOK_RETRY
        return nothing
    end
    r = fetch(task); s.outlook.notices = r.notices; incomplete = r.status in (:partial, :unavailable)
    r.status == :unavailable ? failed_answer!(source, SourceError(r.problem)) : good_answer!(source, source.asked, r.newest, incomplete ? r.problem : "")
    source.problem = r.problem; incomplete && (source.asked -= OUTLOOK_EVERY - OUTLOOK_RETRY)
    return r
end
