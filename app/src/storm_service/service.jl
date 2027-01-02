# The running service: sources, cycle and loop.

const PRODUCT_FILE = "storm_forecast.json"
const STATUS_FILE = "service_status.json"
const JOB_LIMIT_S = 45.0
const FIRST_JOB_LIMIT_S = 400.0               # the first cycle also fills the stores
const ISSUE_DELAY = Second(60)                # after the five-minute mark, so that the minute before it has arrived
const CLOCK_TOLERANCE = Minute(2)
const LOOK_EVERY_S = 10                       # a waiting service looks at the clock this often, because the clock can be set meanwhile

mutable struct Service
    const folder::String
    const model::SF.StormModel
    const model_problem::String
    const parameters::DstNow.Parameters
    const stores::Stores
    const sources::Dict{String,Source}
    const control::SF.RangeControl
    const past::Dict{DateTime,PastForecast}
    const comparisons::Vector{Comparison}
    const alert::AlertLevel
    const outlook::Outlooker
    const ground::GroundPart
    const filled::Set{Date}                   # days for which the daily files of ACE have been read
    const asked_from::Dict{String,DateTime}   # earliest minute for which each station has been asked
    const request::Function
    const started::DateTime
    issues::Int
    last_issue::DateTime
    clock_error::Millisecond                  # clock of this computer minus the time of the data service
end

station_source(name) = "minutes " * name
"The sources with the least number of seconds between two requests; 0 means in every cycle."
function new_sources(; ground::Bool=false)
    s = [Source("solar wind", 0), Source(POSITION_SOURCE, 3600), Source("quick-look Dst", 0), Source(KYOTO_SOURCE, 900), Source("ACE daily files", 6 * 3600), Source(OUTLOOK_SOURCE, Dates.value(Second(OUTLOOK_EVERY)))]
    for name in (USGS_STATIONS..., DST4); push!(s, Source(station_source(name), 0; when_silent=1800)); end
    for name in keys(INTERMAGNET_KINDS), kind in (name, second_kind(name)); push!(s, Source(station_source(kind), 600; when_silent=3600)); end
    ground && for station in GroundRate.STATIONS, name in (station, raw_name(station)); push!(s, Source(ground_source(name), 0; when_silent=1800)); end
    return Dict(x.name => x for x in s)
end

"""
    Service(folder; model_folder, parameter_file, outlook_file=nothing, ground_file=nothing, watch_chance=$WATCH_CHANCE, request=plain_request, time=now(UTC))

Service with its data in `folder`. What an earlier run has kept there is read again. When the trained model cannot be read,
the storm equation alone makes the forecasts, and every forecast says so. A watch is given for a storm class that has at least
the chance `watch_chance`. `outlook_file` holds the parameters of the outlook for the next days and `ground_file` the model of the
ground forecast; without these files the service leaves the part out.
"""
function Service(folder::AbstractString; model_folder::AbstractString, parameter_file::AbstractString, outlook_file::Union{AbstractString,Nothing}=nothing, ground_file::Union{AbstractString,Nothing}=nothing, watch_chance::Real=WATCH_CHANCE, request::Function=plain_request, time::DateTime=now(UTC))
    model, problem = try
        SF.load_storm_model(model_folder), ""
    catch e
        e isa InterruptException && rethrow()
        @error "the trained storm model cannot be read" model_folder exception = e
        SF.equation_only_model(), "The trained model could not be read. The forecast comes from the storm equation alone."
    end
    stores = Stores(); for (store, name) in ((stores.wind, "wind"), (stores.stations, "stations"), (stores.start, "start"), (stores.positions, "positions")); load!(store, joinpath(folder, "store", name), Date(1)); end
    load_quick_look!(stores.quick, joinpath(folder, "store", "quick_look.csv")); control, past, alert, notices = load_state(joinpath(folder, "store", "state.json"); watch_chance); ground = GroundPart(ground_file, folder, time)
    return Service(folder, model, problem, DstNow.load_parameters(parameter_file), stores, new_sources(; ground=ground.model !== nothing), control, past, load_comparisons(joinpath(folder, "log"), time), alert, Outlooker(outlook_file, published_notices(folder, notices)), ground, Set{Date}(), Dict{String,DateTime}(), request, time, 0, NEVER, Millisecond(0))
end

const POSITION_SOURCE = "spacecraft positions"
const SECOND_KIND_AFTER = Hour(3)              # silence of the usual kind after which the second kind of a station is asked
const KYOTO_SOURCE = "quick-look Dst from Kyoto"
const KYOTO_AFTER = Hour(3)                    # the newest hour is normally one to two hours old; from this age on the data centre itself is asked

"First day that is kept."
oldest_day(now::DateTime) = Date(now) - Day(STATION_DAYS)
"Limit the reference time to the day after the newest observation so a fast clock cannot empty the stores."
store_time(s::Stores, now::DateTime) = min(now, DateTime(maximum(last, Iterators.flatten((keys(s.wind.days), keys(s.stations.days))); init=Date(1)) + Day(1)))
oldest_day(s::Stores, now::DateTime) = oldest_day(store_time(s, now))

"Whether the stores have to be filled first: after a start, a long pause or a change of the clock."
begins_anew(s, now::DateTime) = s.last_issue == NEVER || abs(now - s.last_issue) > Hour(1)

# ---- data ----------------------------------------------------------------------------------------------------------------
"""
Period of minutes of the series `name` to ask for: from an hour before the newest known value to now, at most from `oldest` on. In the first cycle of the service and
of each hour (`wide`) it begins a day earlier, so that values that came late are not missed. A station that does not reach back to `oldest` is asked once for all of this time;
`asked_from` holds the earliest minute for which each one has been asked.
"""
function wanted_period(minutes::DayStore, asked_from, name, now::DateTime, wide::Bool, oldest::DateTime)
    reaches = min(oldest_time(minutes, name), get(asked_from, name, DateTime(9999)))
    return (reaches > oldest + Day(1) ? oldest : clamp(newest_time(minutes, name) - (wide ? Day(1) : Hour(1)), oldest, now - Hour(1))), now
end

"Days of the store without most of the minutes of ACE that have not been filled from a daily file since the start of the service."
function days_to_fill(s::Service, now::DateTime)
    filter!(<(Date(now)), s.filled)               # a file that was read before its day was over is not complete
    minutes(day) = (d = get(s.stores.wind.days, ("ACE", day), nothing); d === nothing ? 0 : count(isfinite, view(d, WIND_FIELDS, :)))
    return [day for day in Date(now)-Day(ACE_BACKFILL_DAYS):Day(1):Date(now)-Day(1) if !(day in s.filled) && minutes(day) < 1200]
end

"The days of `days` whose two files can be read, newest first, as (day, field, plasma)."
function ace_days(days, text)
    parts = asyncmap(sort(days; rev=true); ntasks=4) do day
        try (day, text(ace_url(day, "mag")), text(ace_url(day, "swepam"))) catch e; e isa InterruptException ? rethrow() : nothing end
    end
    found = filter(!isnothing, parts); isempty(found) && throw(SourceError("none of $(length(days)) days could be read"))
    return found
end

"""
Downloads that are due, as pairs of a source and a function that returns what is to be done with the answer. The downloads run at
the same time; the stores are changed afterwards, one answer after the other.
"""
function due_jobs(s::Service, now::DateTime)
    jobs = Pair{Source,Function}[]; at(name) = s.sources[name]; wide = begins_anew(s, now) || minute(now) < 5
    text(url; timeout=25) = download_text(url; timeout, complete=occursin("json", url) ? complete_json : t -> true, request=s.request)
    add!(name, job) = due(at(name), now) && push!(jobs, at(name) => job)
    add!("solar wind", () -> begin
        part(url) = try text(url) catch e; e isa InterruptException ? rethrow() : e end
        other = Threads.@spawn part("$NOAA/json/rtsw/rtsw_mag_1m.json"); plasma = part("$NOAA/json/rtsw/rtsw_wind_1m.json"); field = fetch(other)
        () -> store_wind!(s.stores.wind, field, plasma, now)
    end)
    add!(POSITION_SOURCE, () -> (t = text("$NOAA/json/rtsw/rtsw_ephemerides_1h.json"); () -> store_positions!(s.stores.positions, t, now)))
    add!("quick-look Dst", () -> begin
        t, time = download("$NOAA/products/kyoto-dst.json"; complete=complete_json, request=s.request)
        time == NEVER && return () -> store_quick_look!(s.stores.quick, t, now)
        () -> (s.clock_error = now - time; store_quick_look!(s.stores.quick, t, time))       # whether a value is final depends on its true age
    end)
    if at("quick-look Dst").asked != NEVER && now - maximum(keys(s.stores.quick.values); init=NEVER) > KYOTO_AFTER
        add!(KYOTO_SOURCE, () -> begin
            texts = [text(kyoto_url(month)) for month in unique(firstdayofmonth.((Date(now) - Day(1), Date(now))))]      # on the first day of a month also the table of the last one
            () -> maximum(store_kyoto_month!(s.stores.quick, t, now) for t in texts)
        end)
    end
    for name in (STATIONS..., DST4, keys(SECOND_KINDS)...)
        if haskey(SECOND_KINDS, name)
            usual = SECOND_KINDS[name]; (at(station_source(usual)).asked == NEVER || now - newest_time(s.stores.stations, usual) <= SECOND_KIND_AFTER) && continue
        end
        from, to = wanted_period(s.stores.stations, s.asked_from, name, now, wide, DateTime(oldest_day(now)))
        add!(station_source(name), () -> begin
            t = text(station_url(name, from, to); timeout=40)
            () -> (newest = store_minutes!(s.stores.stations, name, t, now); s.asked_from[name] = min(get(s.asked_from, name, from), from); newest)
        end)
    end
    fill_days = days_to_fill(s, now)
    isempty(fill_days) || add!("ACE daily files", () -> begin
        found = ace_days(fill_days, text)
        () -> maximum((push!(s.filled, day); store_ace_day!(s.stores.wind, day, field, plasma, now)) for (day, field, plasma) in found)
    end)
    return jobs
end

"Asks all sources that are due. A failure of one source changes nothing for the others."
function collect_data!(s::Service, now::DateTime; jobs=due_jobs(s, now), limit::Real=JOB_LIMIT_S, at_once::Integer=max(length(jobs), 1))
    # A slow group must not keep the same stations at the back of every queue.
    queue = length(jobs) > at_once ? sort(jobs; by=j -> j.first.asked) : jobs
    for ((source, _), answer) in zip(queue, run_jobs(last.(queue), limit; at_once))
        if answer isa NotAsked
            source.problem = sprint(showerror, answer)
            continue
        end
        source.asked = now
        try
            answer isa Exception ? failed_answer!(source, answer) : good_answer!(source, now, answer())
        catch e
            e isa InterruptException && rethrow()
            failed_answer!(source, e)
        end
    end
    return s
end

# ---- one cycle -----------------------------------------------------------------------------------------------------------
"Collects data, issues the forecast for `issue` and publishes it, then the ground forecast."
function run_cycle!(s::Service, issue::DateTime; clock=() -> now(UTC), collect::Bool=true)
    begun = clock(); anew = begins_anew(s, issue); limit = anew ? FIRST_JOB_LIMIT_S : JOB_LIMIT_S; finish_outlook!(s); collect && collect_data!(s, begun; limit)
    received_by = clock() # receipt and the age used to decide maturity can differ for a stalled feed
    (anew || minute(issue) == 0) && fill_start_values!(s.stores, s.parameters, issue; received_by)
    filter!(((issued, _),) -> issued < issue, s.past)                 # later ones were issued before the clock was set back
    new = compare!(s.past, s.control, s.stores.quick, begun; received_by)
    replaced = Set((c.issued, c.target) for c in new)
    filter!(c -> in_score(c, begun) && !((c.issued, c.target) in replaced), s.comparisons)
    append!(s.comparisons, new)
    made = make_forecast(s.model, s.parameters, s.stores, issue; widths=SF.range_widths(s.control), received_by); logs = joinpath(s.folder, "log")
    alert = raise!(s.alert, issue, made.forecast); recent = recent_days(made, s.stores.quick, s.past, s.comparisons, issue; received_by)
    product = forecast_product(made, issue, clock(); problems=service_problems(s), score=running_score(s.comparisons, begun), identity=s.model.identity, alert, recent)
    publish(joinpath(s.folder, PRODUCT_FILE), product); s.issues += 1; s.last_issue = issue
    made.forecast !== nothing && minute(issue) == 0 && (s.past[issue] = PastForecast(made.forecast))
    try
        made.forecast === nothing || append_log(logs, made.forecast); append_comparisons(logs, new)
    finally                                                                  # a log that cannot be written holds back neither the state nor the other products
        keep!(s, begun); start_outlook!(s, issue, begun, made; clock); ground_cycle!(s, made.data, anew || minute(begun) < 5; clock, collect, limit)
    end
    publish_status(s, clock(), "running")
    return product
end

"What is wrong with the service itself, for the remarks of the product."
function service_problems(s::Service)
    return isempty(s.model_problem) ? clock_problems(s) : [s.model_problem; clock_problems(s)]
end
clock_problems(s::Service) = abs(s.clock_error) <= CLOCK_TOLERANCE ? String[] :
    ["The clock of this computer is $(round(Int, abs(Dates.value(s.clock_error)) / 60_000)) minutes $(s.clock_error > Millisecond(0) ? "ahead of" : "behind") the time of the data service."]

"Writes the stores and the state, so that the service can go on after a stop."
function keep!(s::Service, now::DateTime)
    reference = store_time(s.stores, now)
    first = oldest_day(reference)
    wind_first = first_day(reference) - Day(1)  # retain the first day through an advance of the clock
    store = joinpath(s.folder, "store")
    save!(s.stores.wind, joinpath(store, "wind"), wind_first)
    save!(s.stores.positions, joinpath(store, "positions"), wind_first)
    save!(s.stores.stations, joinpath(store, "stations"), first)
    save!(s.stores.start, joinpath(store, "start"), first)
    save_quick_look(s.stores.quick, joinpath(store, "quick_look.csv"), first); save_state(joinpath(store, "state.json"), s.control, s.past, s.alert, s.outlook.notices)
    return s
end

"Sources for the status file. Those that stand in for another one, and the catalogue of an outlook without a model, are listed only once they have been asked."
listed_sources(s::Service) = (extra = [OUTLOOK_SOURCE; KYOTO_SOURCE; station_source.(keys(SECOND_KINDS)); ground_source.(raw_name.(GroundRate.STATIONS))...]; sort!([x for x in values(s.sources) if x.asked != NEVER || !isempty(x.problem) || !(x.name in extra)]; by=x -> x.name))
publish_status(s::Service, now, state; problem="") = publish(joinpath(s.folder, STATUS_FILE),
    (state, problem, written=iso(now), started=iso(s.started), issues=s.issues, clock_error_s=round(Int, Dates.value(s.clock_error) / 1000), last_issue=s.last_issue == NEVER ? nothing : iso(s.last_issue), model=s.model.identity, model_problem=s.model_problem,
     outlook_model=s.outlook.identity, outlook_problem=s.outlook.problem, ground_model=s.ground.identity, ground_problem=s.ground.problem,
     range_widths=round.(SF.range_widths(s.control), digits=3), sources=[source_state(x, now) for x in listed_sources(s)]))

"Mark this process's last complete snapshot as stopped while it still owns the folder."
function mark_stopped(folder, started, clock)
    path = joinpath(folder, STATUS_FILE)
    isfile(path) || return
    try
        status = parse_json(read(path, String))
        status.state == "running" && status.started == iso(started) || return
        # Keep the last issue, source times and diagnostics, even if the next cycle was interrupted.
        ended = Dict{String,Any}(String(k) => v for (k, v) in pairs(status))
        ended["state"] = "stopped"
        ended["stopped"] = iso(clock())
        publish(path, ended)
    catch e
        @warn "could not record the stop of the storm service" path exception = e
    end
end

const LAST_OUTLOOK_S = 240                     # wait for the outlook before a service with a given number of cycles ends
const LOCK_AGE_S = 20
"""
Lock of the folder. The lock of a service that has ended without removing it becomes free after a short time. A running service renews its lock every few seconds, so a
lock from the future that does not change was left before the clock was set back. Other errors, such as a full disk or a folder without the right to write, are reported as they are.
"""
function claim(folder; patience=6LOCK_AGE_S, age=LOCK_AGE_S)
    mkpath(folder); path = joinpath(folder, "service.lock"); begun = time_ns(); waited() = (time_ns() - begun) / 1e9; found = mtime(path)
    while true
        try
            return mkpidlock(path; wait=false, stale_age=age)
        catch e
            e isa InterruptException && rethrow()
            e isa PidlockedError || waited() < age || rethrow()
            waited() < patience || throw(ErrorException("another storm service is running in $folder"))
            waited() > age && mtime(path) == found > time() && rm(path; force=true)
            sleep(0.1age)
        end
    end
end

"""
The time of issue after `last`: waits until the data up to the next five-minute mark have arrived. When the clock has been set back by more than a step, the forecasts follow
it at once; otherwise there would be none until it shows the old time again.
"""
function next_issue(last::DateTime, clock, wait_until)
    while true
        newest = floor(clock() - ISSUE_DELAY, STEP)
        (newest > last || last - newest > STEP) && return newest
        wait_until(last + STEP + ISSUE_DELAY)
    end
end

"""
    run_service(service; cycles=typemax(Int), fail_fast=false)

Issues a forecast after each five-minute mark until the process is stopped or `cycles` forecasts have been made. An error in one cycle is
reported in the status file and the log; the next cycle follows unless `fail_fast` is set, in which case the error is rethrown.
Only one service can run in a folder. `wait_until` waits for a time of the clock, or less.
"""
function run_service(s::Service; cycles::Integer=typemax(Int), fail_fast::Bool=false, register_exit=nothing, clock=() -> now(UTC), wait_until=t -> sleep(clamp(Dates.value(t - clock()) / 1000, 0, LOOK_EVERY_S)))
    lock = claim(s.folder)
    # The command registers this callback for process termination. A later exit must never
    # touch the status of another service that has since claimed the same folder.
    folder, started = s.folder, s.started
    owned = Ref(true)
    function finish()
        owned[] || return
        owned[] = false
        mark_stopped(folder, started, clock)
    end
    try
        register_exit === nothing || register_exit(finish)
        issue = floor(clock() - ISSUE_DELAY, STEP); failed = false
        for n in 1:cycles
            failed = false
            try
                run_cycle!(s, issue; clock)
            catch e
                e isa InterruptException && rethrow()
                @error "this cycle of the storm service failed" issue exception = (e, catch_backtrace())
                try publish_status(s, clock(), "error"; problem=first(split(sprint(showerror, e), '\n'))) catch; end
                failed = true
                fail_fast && rethrow()
            end
            n == cycles && break
            issue = next_issue(issue, clock, wait_until)
        end
        if s.outlook.task !== nothing
            finish_outlook!(s; wait_s=LAST_OUTLOOK_S)
            save_state(joinpath(s.folder, "store", "state.json"), s.control, s.past, s.alert, s.outlook.notices)
            failed || publish_status(s, clock(), "running")
        end
    finally
        finish()
        # During shutdown a slow outlook can still write the product, catalogue and cache.
        # A replacement service must not take ownership of those files until that task exits.
        pending = s.outlook.task
        if pending === nothing || istaskdone(pending)
            close(lock)
        else
            errormonitor(@async try
                wait(pending; throw=false)
            finally
                close(lock)
            end)
        end
    end
    return s
end
