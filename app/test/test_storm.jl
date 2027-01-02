# The forecast of the storm service in the app: file, banner, alert texts, endpoints and page.
# Included by runtests.jl, which loads the server and defines the helpers used here.

const STORM_Z = dateformat"yyyy-mm-ddTHH:MM:SS"
storm_time(t::DateTime) = Dates.format(t, STORM_Z) * "Z"

"""
A product of the storm service. Its form is written out here independently of the service, so that a change on either side is noticed.
"""
function storm_product(issued::DateTime; level=2, watch=3, lowest=-90.4, watch_chance=0.312, remarks=String[], status="normal", model="storm model", source="SOLAR1", stations=["HON", "SJG"])
    odds = Dict("-50" => 0.97, "-100" => 0.312, "-200" => 0.004, "-300" => 0.0); full = floor(issued, Hour)
    hour(h, v) = (hour=h, from=storm_time(full + Hour(h - 1)), to=storm_time(full + Hour(h)), value=v, low=v - 25.0, median=v, high=v + 20.0, odds=odds)
    steps(n, last, minutes, value) = [(from=storm_time(last - Minute(minutes) * (n - i)), value=value(i), low=value(i) - 9.0, high=value(i) + 9.0) for i in 1:n]
    return (product="storm forecast", version=1, issued=storm_time(issued), created=storm_time(issued + Minute(1)), valid_until=storm_time(issued + Minute(15)),
        index="Dst on the scale of the quick-look values", unit="nT", model=model, remarks=remarks, status=status,
        alert=(level=level, name="moderate storm", since=storm_time(issued - Hour(2)), lowest_nt=lowest, hold_minutes=60, watch_from_chance=0.2, watch_level=watch, watch_name="intense storm",
            watch_chance=watch > level ? watch_chance : nothing, watch_nt=watch > level ? (0, -50.0, -100.0, -200.0)[watch] : nothing),
        now=(value=-55.2, standard_error=1.5, stations=stations), hours=[hour(h, v) for (h, v) in enumerate((-60.0, -72.0, -85.0, -90.0, -84.0, -75.0, -66.0))],
        lowest_of_seven_hours=(value=-90.0, low=-131.6, median=-89.0, high=-70.0, odds=odds), equation_alone=fill(-70.0, 7),
        wind=(measured=storm_time(issued - Minute(5)), field_from=source, plasma_from=source, density_from="IMAP", bz_nt=-12.4, field_nt=12.8, speed_km_s=554.8, density_per_cm3=14.0, next_hours_mv_m=fill(4.0, 7)),
        minutes_since_newest=(field=5, plasma=5, index=5, end_of_known_dst_hour=0),
        score_of_last_days=[(hour=h, forecasts=600, rms_error_nt=2.0 + h, rms_error_of_constant_level_nt=4.0 + h, share_in_range=0.91) for h in 1:7],
        recent=(index=(from=storm_time(issued - Hour(48)), step_minutes=5, values=[i == 100 ? nothing : -20.0 - i / 20 for i in 1:576]),
            quick_look=[(from=q.from, value=q.value, final=i < 46) for (i, q) in enumerate(steps(48, full - Hour(1), 60, i -> -20.0 - i / 2))],
            third_hour_forecasts=steps(20, full, 60, i -> -22.0 - i)))
end

"An outlook of the storm service, written out here independently of the service as well."
function outlook_product(issued::DateTime; remarks=String[], catalogue="ok", id="2026-12-19T18:00:00-CME-001", cmes=1, notice=0, noticed=issued)
    window(from, to, p, low, median) = (from=storm_time(from), to=storm_time(to), odds=Dict("-50" => p, "-100" => p / 3, "-200" => p / 20, "-300" => 0.001), low=low, median=median, high=-9.0)
    cme = (id=id, first_sight=storm_time(issued - Hour(20)), speed_km_s=1200, degrees_inside_cone=45, chance_to_reach_earth=0.83, arrival_simulated=true,
        arrival=(expected=storm_time(issued + Hour(25)), earliest=storm_time(issued + Hour(12)), latest=storm_time(issued + Hour(41))), window=window(issued + Hour(12), issued + Hour(41), 0.64, -188.0, -70.0))
    return (product="storm outlook", version=1, issued=storm_time(issued), created=storm_time(issued + Minute(1)), valid_until=storm_time(issued + Hour(3)), index="lowest hourly Dst of the window", unit="nT",
        model="outlook model", remarks=remarks, status=isempty(remarks) ? "normal" : "reduced data", catalogue=catalogue, catalogue_newest=catalogue == "unavailable" ? nothing : storm_time(issued - Hour(3)),
        days=[window(issued + Day(k - 1), issued + Day(k), p, low, median) for (k, p, low, median) in ((1, 0.31, -88.0, -34.0), (2, 0.58, -171.0, -62.0), (3, 0.12, -66.0, -22.0))], cmes=fill(cme, cmes),
        notice=notice == 0 ? nothing : (issued=storm_time(noticed), class=notice, chance=0.374, from=storm_time(issued + Day(1)), to=storm_time(issued + Day(2)), name=("", "", "intense storm", "extreme storm")[notice], level_nt=(0, 0, -100.0, -200.0)[notice], hold_hours=6))
end

"Limits of the storm service for the ground field, written out here independently of the service as well. `expected`: level that Fredericksburg is expected to pass."
function ground_limits(issued::DateTime; remarks=String[], expected=0, codes=["CMO", "FRD", "HON"], name="Fredericksburg", shock=false)
    station(code) = (place = code == "CMO" ? "College" : code == "FRD" ? name : "Honolulu"; k = code == "CMO" ? 8.0 : 1.0; level = code == "FRD" ? expected : 0;
        (station=code, name=place, region=code == "CMO" ? "auroral zone" : "middle latitudes", latitude=40.0, longitude=-77.0, data="adjusted", minutes_since_newest=1, last_30_minutes=0.9k, median=1.1k, limit90=3.4k, limit95=5.2k, limit99=12.1k,
         chances=Dict("18" => level > 0 ? 0.452 : 0.004k, "42" => level > 0 ? 0.231 : 0.0011, "66" => 0.0004, "90" => 0.0002), expected_level=level, weak=false, last_days=(half_hours=336, limit_held=0.917), five_minute_maxima=[i == 7 ? nothing : 0.4k + 0.01i for i in 1:72]))
    window(k) = (from=storm_time(issued - Minute(30k)), to=storm_time(issued - Minute(30k - 30)), limit90=Dict(code => 2.0 + k for code in codes if !(code == "HON" && k == 2)))
    return (product="ground rate forecast", version=1, created=storm_time(issued + Minute(3)), quantity="largest change of the horizontal field from one minute to the next", unit="nT/min", model="ground-rates 9eb0238a49", remarks=remarks,
        status=isempty(remarks) ? "normal" : "reduced data", issued=storm_time(issued), from=storm_time(issued), to=storm_time(issued + Minute(30)), valid_until=storm_time(issued + Minute(18)), levels=(18, 42, 66, 90), shock_ahead=shock,
        wind=(spacecraft="SOLAR1", minutes_since_newest=5), stations=station.(codes), picture=(from=storm_time(issued - Hour(6)), step_minutes=5, earlier_limits=[window(k) for k in 3:-1:1]), last_days=(days=7, half_hours=4704, limit_held=0.903))
end

"Runs `f(folder)` with the folder of the storm service set to a new folder that holds the products."
function with_storm_folder(f, product=nothing; outlook=nothing, ground=nothing)
    mktempdir() do folder
        for (name, p) in ("storm_forecast.json" => product, "storm_outlook.json" => outlook, "ground_forecast.json" => ground); p === nothing || write(joinpath(folder, name), p isa AbstractString ? p : JSON.json(p)); end
        withenv(() -> f(folder), "SOLARSINDY_STORM_DIR" => folder)
    end
end

"""
Runs `f()` while the outside services answer "not available", so that no request leaves this computer. A request that is still running when
Julia ends can crash the process. The answers grow too old during a slow test; a refresh that never ends then keeps the dashboard from asking.
"""
function without_outside_data(f)
    places = ((_SWPC_LOCK, () -> (_SWPC_CACHE[], _SWPC_REFRESH_TASK[]), old -> ((_SWPC_CACHE[], _SWPC_REFRESH_TASK[]) = old)),
              (_DBDT_LOCK, () -> (copy(_DBDT_CACHE), copy(_DBDT_REFRESH_TASKS)), old -> (merge!(empty!(_DBDT_CACHE), old[1]); merge!(empty!(_DBDT_REFRESH_TASKS), old[2]))),
              (_NET_LOCK, () -> (copy(_NET_CACHE), copy(_NET_REFRESH_TASKS)), old -> (merge!(empty!(_NET_CACHE), old[1]); merge!(empty!(_NET_REFRESH_TASKS), old[2]))))
    before = [lock(read, l) for (l, read, _) in places]; gate = Channel{Nothing}(1); held = Threads.@spawn take!(gate)
    lock(() -> (_SWPC_CACHE[] = (time(), (available=false,)); _SWPC_REFRESH_TASK[] = held), _SWPC_LOCK)
    lock(_DBDT_LOCK) do
        for station in network_stations(), minutes in (120, 240); _DBDT_CACHE[(station, minutes)] = (time(), (station=station, available=false)); _DBDT_REFRESH_TASKS[(station, minutes)] = held; end
    end
    lock(() -> (key = Tuple(network_stations()); _NET_CACHE[key] = (time(), []); _NET_REFRESH_TASKS[key] = held), _NET_LOCK)
    try
        result = f(); alone = lock(() -> _SWPC_REFRESH_TASK[] === held, _SWPC_LOCK) && all(==(held), lock(() -> collect(values(_DBDT_REFRESH_TASKS)), _DBDT_LOCK)) && all(==(held), lock(() -> collect(values(_NET_REFRESH_TASKS)), _NET_LOCK))
        @test alone                                                                    # nothing was asked
        return result
    finally
        put!(gate, nothing); wait(held); foreach(((l, _, restore), old) -> lock(() -> restore(old), l), places, before); _LOG_CACHE[] = nothing
    end
end

@testset "the storm forecast is used only while it is whole and valid" begin
    issue = DateTime(2026, 12, 20, 16, 5); state(product; at=issue + Minute(3)) = with_storm_folder(folder -> storm_state(; reference=at), product)
    good = state(storm_product(issue))
    @test good.available && good.reason == "" && good.age_minutes == 3.0 && length(good.forecast.hours) == 7 && good.service === nothing
    @test state(storm_product(issue); at=issue + Minute(15)).available
    old = state(storm_product(issue); at=issue + Minute(16))
    @test !old.available && occursin("out of date", old.reason) && old.age_minutes == 16.0 && old.forecast.issued == storm_time(issue)
    @test state(storm_product(issue); at=issue - Minute(5)).available                   # the clocks of two machines may differ a little
    early = state(storm_product(issue); at=issue - Minute(6))
    @test !early.available && occursin("future", early.reason) && early.forecast === nothing
    missing_file = state(nothing)
    @test !missing_file.available && occursin("not made a forecast yet", missing_file.reason) && missing_file.age_minutes === nothing
    no_data = state((product="storm forecast", version=1, issued=storm_time(issue), valid_until=storm_time(issue + Minute(15)), status="no forecast", remarks=["No data."]))
    @test !no_data.available && occursin("no data", no_data.reason) && no_data.forecast.remarks[1] == "No data."

    p = storm_product(issue); h = p.hours[1]; first_hour(x) = merge(p, (hours=[merge(h, x), p.hours[2:end]...],))
    damaged = ["", "{\"product\":", "[1, 2]", "null", JSON.json(p)[1:end-40], merge(p, (product="other",)), merge(p, (version=2,)), merge(p, (issued="yesterday",)), merge(p, (hours=p.hours[1:6],)),
        first_hour((value=nothing,)), first_hour((low=-20.0,)), first_hour((odds=Dict("-50" => 1.2),)), first_hour((odds=Dict{String,Float64}(),)), merge(p, (alert=merge(p.alert, (level=5,)),)),
        merge(p, (alert=merge(p.alert, (watch_level=1,)),)), merge(p, (alert=merge(p.alert, (watch_chance=nothing,)),)), merge(p, (now=merge(p.now, (value="-55",)),)), Base.structdiff(p, (alert=0,)), " "^(STORM_FILE_LIMIT + 1)]
    for product in damaged
        found = state(product)
        @test !found.available && occursin("damaged", found.reason) && found.forecast === nothing
    end
    with_storm_folder(storm_product(issue)) do folder                                   # a damaged status file does not take the forecast away
        write(joinpath(folder, "service_status.json"), "{")
        @test storm_state(; reference=issue).available && storm_state(; reference=issue).service === nothing
        write(joinpath(folder, "service_status.json"), "{\"state\":\"running\"}")
        @test storm_state(; reference=issue).service.state == "running"
    end
end

@testset "the outlook is shown only while it is whole and valid" begin
    issue = DateTime(2026, 12, 20, 16); state(outlook; at=issue + Minute(3)) = with_storm_folder(folder -> outlook_state(; reference=at); outlook)
    warned = state(outlook_product(issue; notice=3)); @test warned.available && warned.outlook.notice.class == 3 && outlook_notice(warned) ==
        (level=1, class=3, label="Intense storm", reason="a chance of 37% that Dst falls to -100 nT or lower between 21 Dec, 16:00 UTC and 22 Dec, 16:00 UTC (intense storm)")
    @test endswith(outlook_notice(state(outlook_product(issue; notice=3, noticed=issue - Hour(2)))).reason, "22 Dec, 16:00 UTC (intense storm), from the outlook of 20 Dec, 14:00 UTC")                  # the newest outlook may give another chance
    @test outlook_notice(state(outlook_product(issue; notice=4))).level == 2 && outlook_notice(state(outlook_product(issue; notice=3); at=issue + Hour(4))) === nothing && outlook_notice(state("{"; at=now(UTC))) === nothing   # failed: unknown
    @test all(outlook_notice(s).class == 0 for s in (state(outlook_product(issue)), state(outlook_product(issue; notice=3); at=issue + Hour(25)), state(nothing)))      # no notice, or not in use
    good = state(outlook_product(issue)); @test good.available && good.reason == "" && good.age_minutes == 3.0 && length(good.outlook.days) == 3 && only(good.outlook.cmes).speed_km_s == 1200
    @test state(outlook_product(issue); at=issue + Hour(3)).available && state(outlook_product(issue; cmes=0)).available
    old = state(outlook_product(issue); at=issue + Hour(3) + Minute(1)); @test !old.available && old.reason == "The newest outlook is out of date." && old.outlook.issued == storm_time(issue)
    early = state(outlook_product(issue); at=issue - Minute(6)); @test !early.available && occursin("future", early.reason) && early.outlook === nothing
    none = state(nothing); @test !none.available && none.reason == "The storm service has not made an outlook yet." && none.age_minutes === nothing

    p = outlook_product(issue); day, cme = p.days[1], p.cmes[1]; first_day(x) = merge(p, (days=[merge(day, x), p.days[2:3]...],)); first_cme(x) = merge(p, (cmes=[merge(cme, x)],))
    damaged = ["", "null", "[]", JSON.json(p)[1:end-30], JSON.json(storm_product(issue)), merge(p, (version=2,)), merge(p, (issued="soon",)), merge(p, (valid_until=nothing,)), merge(p, (days=p.days[1:2],)), Base.structdiff(p, (cmes=0,)),
        first_day((low=nothing,)), first_day((median=5.0,)), first_day((to="?",)), first_day((odds=Dict("-50" => 0.4, "-100" => 0.1, "-200" => 0.0),)), first_day((odds=merge(day.odds, Dict("-300" => 0.9)),)), first_day((odds=merge(day.odds, Dict("-50" => 1.2)),)),
        first_cme((id=7,)), first_cme((speed_km_s=nothing,)), first_cme((chance_to_reach_earth=1.4,)), first_cme((first_sight="",)), first_cme((arrival=merge(cme.arrival, (latest=nothing,)),)), first_cme((window=merge(cme.window, (high=-900.0,)),))]
    for outlook in damaged
        found = state(outlook); @test !found.available && found.reason == "The file of the outlook is damaged." && found.outlook === nothing
    end
    with_storm_folder() do folder                                                       # the service says why it makes no outlook
        write(joinpath(folder, "service_status.json"), JSON.json((state="running", outlook_problem="The model of the outlook for the next days could not be read.")))
        @test outlook_state(; reference=issue).reason == "The model of the outlook for the next days could not be read."
        write(joinpath(folder, "service_status.json"), JSON.json((state="running", outlook_problem=""))); @test outlook_state(; reference=issue).reason == none.reason
    end
end

@testset "the ground forecast is used only while it is whole and valid, and counts one step less than a measured rate" begin
    issue = DateTime(2026, 12, 20, 16); state(ground; at=issue + Minute(3), stations=USUAL_GROUND_STATIONS) = with_storm_folder(folder -> ground_state(; reference=at, stations); ground)
    good = state(ground_limits(issue)); @test good.available && good.reason == "" && good.age_minutes == 3.0 && good.station == "FRD" && good.forecast.stations[2].limit90 == 3.4 && ground_warning(good) == (level=0, class=0, reason="")
    warned = state(ground_limits(issue; expected=18)); @test ground_warning(warned) == (level=1, class=1, reason="a chance of 45% that ground dB/dt at Fredericksburg passes 18 nT/min before 16:30 UTC")
    @test [(w.level, w.class) for w in (ground_warning(state(ground_limits(issue; expected))) for expected in (18, 42, 66, 90))] == [(1, 1), (1, 2), (2, 3), (3, 4)]
    @test state(ground_limits(issue); stations=["SIT", "HON", "CMO"]).station == "HON" && state(ground_limits(issue; codes=["CMO"])).station === nothing            # the order of the facility decides, and nothing unasked stands in
    @test ground_warning(state(ground_limits(issue; codes=["CMO"]))) === nothing && ground_warning(state(ground_limits(issue; expected=18); at=issue + Minute(19))) === nothing && ground_warning(state("{"; at=now(UTC))) === nothing      # unknown
    @test all(ground_warning(s).class == 0 for s in (state(ground_limits(issue; expected=18); at=issue + Hour(25)), state(nothing)))                                          # not in use
    old = state(ground_limits(issue); at=issue + Minute(19)); @test !old.available && old.reason == "The newest ground forecast is out of date." && old.station === nothing
    none = state((product="ground rate forecast", version=1, status="no forecast", issued=storm_time(issue), valid_until=storm_time(issue + Minute(15)), remarks=["No ground data of the last half hour. There is no forecast."]))
    @test !none.available && none.reason == "The storm service has no data to make a ground forecast." && none.in_use && state(nothing).reason == "The storm service has not made a ground forecast yet."
    p = ground_limits(issue); one = p.stations[2]; change(x) = merge(p, (stations=[p.stations[1], merge(one, x)],)); chances(x) = change((chances=merge(one.chances, x),))
    for ground in ["", "[]", JSON.json(p)[1:end-30], JSON.json(storm_product(issue)), merge(p, (version=2,)), merge(p, (issued="soon",)), merge(p, (to=nothing,)), merge(p, (levels=(18, 42, 66),)), merge(p, (stations=[],)), Base.structdiff(p, (picture=0,)),
        change((limit90=nothing,)), change((median=5.0,)), change((limit99=4.0,)), change((median=-1.0,)), change((name=7,)), change((expected_level=20,)), change((five_minute_maxima=["high"],)), chances(Dict("42" => 0.9)), chances(Dict("18" => 1.2)), change((chances=Dict("18" => 0.1),)),
        merge(p, (picture=merge(p.picture, (earlier_limits=[(from="?", to=p.to, limit90=Dict("FRD" => 1.0))],)),)), merge(p, (picture=merge(p.picture, (earlier_limits=[(from=p.from, to=p.to, limit90=Dict("FRD" => "low"))],)),))]
        found = state(ground); @test !found.available && found.reason == "The file of the ground forecast is damaged." && found.forecast === nothing
    end
    with_storm_folder() do folder                                                       # the service says why there is no ground forecast
        write(joinpath(folder, "service_status.json"), JSON.json((state="running", ground_problem="The model of the ground forecast could not be read."))); @test ground_state(; reference=issue).reason == "The model of the ground forecast could not be read."
    end

    calm = with_storm_folder(_ -> storm_status(storm_state()), storm_product(floor(now(UTC), Minute(5)); level=0, watch=0, lowest=-12.0)); reading(x) = (available=true, station="FRD", max30_dbdt=x, max30_tier=dbdt_tier(x))
    both(x, expected) = compute_alert_state(calm, nothing, reading(x), nothing, ground_warning(state(ground_limits(issue; expected)))); quiet = both(3.0, 0); @test quiet.level == 0 && isempty(quiet.reasons) && quiet.inputs.ground_ahead == 0
    @test both(3.0, 42).level == 1 && both(3.0, 42).named == Dict(:ground_ahead => 2) && startswith(only(both(3.0, 42).reasons), "a chance of 23% that ground dB/dt at Fredericksburg passes 42 nT/min") && both(50.0, 90).level == 3 && both(50.0, 42).level == 2 && length(both(50.0, 42).reasons) == 2
    @test compute_alert_state(calm, nothing, reading(3.0), nothing, nothing).inputs.ground_ahead === nothing
    mktempdir() do folder                                                               # a message for the forecast, a second one for the measured rate, and none for the way back within three hours
        sent = []; at = now(UTC); path = joinpath(folder, "state.json"); reset_notify!(); _persist_alert_state(path, 0, false); tell(state; hours=0) = maybe_notify!(state; url="http://hook", state_path=path, reference=at + Minute(round(Int, 60hours)), post_fn=(url, headers, body) -> push!(sent, JSON.parse(body)))
        @test tell(both(3.0, 18)).fired && sent[1].level == 1 && occursin("Space-weather alert L1: a chance of 45% that ground dB/dt at Fredericksburg", sent[1].text) && !tell(both(3.0, 18); hours=0.1).fired
        @test tell(both(20.0, 18); hours=0.2).fired && occursin("ground dB/dt of 20.0 nT/min at FRD", sent[2].text) && !tell(both(3.0, 0); hours=1).fired && tell(both(3.0, 0); hours=3.5).kind == "allclear" && length(sent) == 3
        blind = compute_alert_state(calm, nothing, reading(3.0), nothing, nothing); @test tell(both(3.0, 18); hours=4).fired && !tell(blind; hours=5).fired                         # the forecast fails: it still counts for three hours
        @test tell(blind; hours=7.5).kind == "stale_onset" && occursin("no current data from the ground forecast", sent[end].text); reset_notify!()
    end
end

@testset "banner and alerts follow the storm forecast, and the hourly forecast replaces it" begin
    storm(; kwargs...) = with_storm_folder(_ -> storm_status(storm_state()), storm_product(floor(now(UTC), Minute(5)); kwargs...))
    st = storm()
    @test st.available && !st.stale && st.latest_observation.dst_nt == -55.2 && st.served_product == "storm forecaster" && st.lead_time.forecast_horizon_hours == 7.0
    @test st.threat.level == 2 && st.threat.label == "Moderate storm" && st.threat.watch && st.threat.watch_label == "Intense storm" && st.threat.point_min_dst_nt == -90.4 && st.threat.newest_lowest_dst_nt == -90.0
    @test st.threat.reason == "Dst of -90 nT now or within 7 hours (moderate storm)"
    @test st.threat.watch_reason == "a chance of 31% that Dst falls to -100 nT or lower within 7 hours (intense storm)"
    @test !storm(level=3, watch=3).threat.watch && storm(level=3, watch=3).threat.watch_reason == ""
    gone = with_storm_folder(_ -> storm_status(storm_state()))
    @test !gone.available && occursin("not made a forecast yet", gone.message)

    hourly = (available=true, stale=false, threat=(level=1, label="Minor storm", watch=false))
    @test primary_status(hourly, st) === st && primary_status(hourly, gone) === hourly
    upstream = (available=true, elevated=false, reasons=String[]); outage = (active=true, summary="stopped")
    composed = compose_alert_state(st, upstream, nothing, outage)                       # an outage of the hourly monitor leaves the storm forecast in use
    @test composed.level == 2 && !composed.stale && composed.reasons == [st.threat.reason, st.threat.watch_reason]
    level_of(status) = compose_alert_state(status, upstream, nothing, outage).level
    @test level_of(storm(level=0, watch=3, lowest=-12.0)) == 2 && level_of(storm(level=3, watch=3)) == 3       # a possible intense storm counts less than an expected one
    @test compose_alert_state(hourly, upstream, nothing, outage).stale && !compose_alert_state(hourly, upstream, nothing, (active=false,)).stale
    notice(class) = (level=class - 2, class=class, label=THREAT_LABELS[class+1], reason="a chance on Friday"); calm = storm(level=0, watch=0, lowest=-12.0); with_notice(status, class; out=outage) = compose_alert_state(status, upstream, nothing, out, notice(class))
    @test with_notice(calm, 3).level == 1 && with_notice(calm, 4).level == 2 && with_notice(calm, 3).reasons == ["a chance on Friday"]           # a storm that may come on one of the next days counts still less
    @test (with_notice(st, 3).level, with_notice(st, 3).reasons) == (composed.level, composed.reasons) && with_notice(st, 4).reasons == [composed.reasons; "a chance on Friday"] && with_notice(st, 4).level == 2      # and adds nothing to a watch of the same class
    @test with_notice(gone, 3; out=(active=false,)).level == 1 && build_alerts(DataFrame(), merge(gone, (generated_utc="",)), notice(3)).active      # it holds without the seven-hour forecast
    @test [a.kind for a in build_alerts(DataFrame(), st, notice(4)).alerts] == ["forecast", "outlook", "watch"] && [a.kind for a in build_alerts(DataFrame(), calm, notice(3)).alerts] == ["outlook"] && isempty(build_alerts(DataFrame(), calm).alerts)
    @test only(a.message for a in build_alerts(DataFrame(), calm, notice(3)).alerts) == "There is a chance on Friday."
    @test only(a.message for a in build_alerts(DataFrame(), st).alerts if a.kind == "forecast") == "Dst of -90 nT now or within 7 hours (moderate storm)."
    @test only(a.message for a in build_alerts(DataFrame(), st).alerts if a.kind == "watch") == "There is a chance of 31% that Dst falls to -100 nT or lower within 7 hours (intense storm)."
end

@testset "endpoints of the storm forecast" begin
    mktempdir() do folder; without_outside_data() do
        path = write_cycle_csv(joinpath(folder, "log.csv"), live_cycle_fixture(now(UTC) - Minute(10); served_pred=-20.0, served_lo=-28.0, served_hi=-10.0))
        _LOG_CACHE[] = nothing; handler = make_handler(path); get_json(p) = (r = handler(HTTP.Request("GET", p)); @test r.status == 200; JSON.parse(String(r.body)))
        with_storm_folder(storm_product(floor(now(UTC), Minute(5)); level=3, lowest=-140.0); outlook=outlook_product(floor(now(UTC), Minute(5))), ground=ground_limits(floor(now(UTC), Minute(5)); expected=90)) do _
            @test get_json("/api/storm").available && get_json("/api/storm").forecast.alert.level == 3
            status = get_json("/api/status"); fields(s) = Dict(k => v for (k, v) in pairs(s) if !(k in ("generated_utc", "age_hours")))
            @test fields(get_json("/api/storm").summary) == fields(status.storm)                     # the banner finds the same fields in both answers
            @test status.available && status.threat.level == 0 && status.storm.available && status.storm.threat.level == 3
            @test get_json("/api/alerts").threat_level == 3 && get_json("/api/health").storm_service.available && get_json("/api/health").storm_service.outlook.available
            @test get_json("/api/outlook").available && get_json("/api/outlook").outlook.days[2].odds["-50"] == 0.58
            g = get_json("/api/ground"); @test g.available && g.station == "FRD" && g.warning.class == 4 && g.forecast.stations[1].station == "CMO" && any(contains("ground dB/dt at Fredericksburg passes 90 nT/min"), get_json("/api/alerts").overall_reasons)
        end
        with_storm_folder(storm_product(floor(now(UTC), Minute(5)); level=0, watch=0, lowest=-12.0); outlook=outlook_product(floor(now(UTC), Minute(5)); notice=4)) do _
            a = get_json("/api/alerts"); @test a.active && a.overall_level == 2 && only(a.alerts).kind == "outlook" && only(a.alerts).level == 4 && startswith(only(a.alerts).message, "There is a chance of 37% that Dst falls to -200 nT or lower between ")
            sent = []; state_file = joinpath(folder, "state.json"); turn() = notify_cycle!(path; url="http://hook", state_path=state_file, post_fn=(url, headers, body) -> push!(sent, JSON.parse(body)), snapshot_fn=() -> (available=false,), dbdt_fn=() -> nothing)
            reset_notify!(); _persist_alert_state(state_file, 0, false); @test turn().result.fired && turn().result.reason == "no change"                 # one message for a new notice
            @test only(sent).level == 2 && occursin("Space-weather alert L2: a chance of 37%", only(sent).text); reset_notify!()
        end
        with_storm_folder() do _
            @test !get_json("/api/storm").available && !get_json("/api/status").storm.available && get_json("/api/alerts").threat_level == 0
            health = get_json("/api/health").storm_service
            @test !health.available && occursin("not made a forecast yet", health.reason) && !health.outlook.available && !get_json("/api/outlook").available && !get_json("/api/ground").available && get_json("/api/ground").warning.class == 0
        end

        # A record of the hourly forecast that cannot be read must not silence the storm forecast, neither on the page nor in the alerts.
        damaged = joinpath(folder, "damaged.csv"); write(damaged, "issue_time_utc,target_time_utc\n\"unterminated,2026-01-01T00:00:00\n")
        _LOG_CACHE[] = nothing; _LOG_PARSE_FAILURE[] = nothing; handler = make_handler(damaged); message = "The record of the hourly forecast cannot be read."
        with_storm_folder(storm_product(floor(now(UTC), Minute(5)); level=3, watch=3, lowest=-140.0)) do _
            status = @test_logs (:warn, r"hourly forecast cannot be read") match_mode=:any get_json("/api/status")
            @test !status.available && status.unreadable && status.message == message && status.calibration.n_verified == 0 && status.storm.available && status.storm.threat.level == 3
            a = get_json("/api/alerts"); @test a.threat_level == 3 && a.overall_level == 3 && !a.overall_stale && only(a.alerts).kind == "forecast"
            sent = []; state_file = joinpath(folder, "damaged_state.json"); reset_notify!(); _persist_alert_state(state_file, 0, false)
            turn = notify_cycle!(damaged; url="http://hook", state_path=state_file, post_fn=(url, headers, body) -> push!(sent, JSON.parse(body)), snapshot_fn=() -> (available=false,), dbdt_fn=() -> nothing)
            @test turn.result.fired && only(sent).level == 3 && !only(sent).stale; reset_notify!()
        end
        with_storm_folder() do _                                                        # without any forecast the state is unknown, never quiet
            a = get_json("/api/alerts"); @test !a.active && a.overall_level == 0 && a.overall_stale && get_json("/api/status").unreadable
        end
        _LOG_PARSE_FAILURE[] = nothing
    end; end
end

@testset "messages in a storm: a failure is no all-clear, and every new danger is told once" begin
    mktempdir() do folder
        path = write_cycle_csv(joinpath(folder, "log.csv"), live_cycle_fixture(now(UTC) - Minute(10); served_pred=-10.0, served_lo=-20.0, served_hi=-2.0)); issue = floor(now(UTC), Minute(5)); state_file = joinpath(folder, "state.json"); sent = []
        l1(bz) = (available=true, solar_wind=Dict{Symbol,Any}(:bz_gsm_nt => bz, :speed_kms => 700.0, :mag_time_utc => jdt(now(UTC)), :plasma_time_utc => jdt(now(UTC))))
        turn(product; outlook=nothing, snapshot=(available=false,)) = with_storm_folder(product; outlook) do _
            notify_cycle!(path; url="http://hook", state_path=state_file, post_fn=(url, headers, body) -> push!(sent, JSON.parse(body)), snapshot_fn=() -> snapshot, dbdt_fn=() -> nothing)
        end
        begin!(level) = (reset_notify!(); empty!(sent); _LOG_CACHE[] = nothing; _persist_alert_state(state_file, level, false)); storm(level, watch; at=issue, chance=0.35, lowest=-140.0) = storm_product(at; level, watch, lowest, watch_chance=chance); calm = storm(0, 0; lowest=-12.0)

        # The storm service stops during a storm while the hourly forecast is quiet: the state is unknown, not quiet.
        for lost in (storm(4, 4; at=issue - Minute(20)), "{", (product="storm forecast", version=1, issued=storm_time(issue), valid_until=storm_time(issue + Minute(15)), status="no forecast", remarks=["No data."]))
            begin!(4); r = turn(lost)
            @test r.state.stale && r.result.fired && r.result.kind == "stale_onset" && !occursin("all clear", only(sent).text) && occursin("L4", only(sent).text) && occursin("storm service", only(sent).text)
            @test !turn(lost).result.fired && length(sent) == 1
            r = turn(storm(4, 4)); @test r.result.kind == "restored" && r.result.level == 4 && occursin("extreme storm", sent[end].text)
        end
        begin!(1); r = turn(calm); @test r.result.kind == "allclear" && only(sent).text == "Space weather returned to quiet (all clear)."     # a valid quiet forecast is one
        begin!(1); turn(merge(calm, (status="reduced data", remarks=["No plasma data from L1. The speed is estimated."])))
        @test only(sent).text == "Space weather returned to quiet (all clear). This is less certain than usual. No plasma data from L1. The speed is estimated."
        for unused in (nothing, storm(4, 4; at=issue - Hour(25))); begin!(0); @test !turn(unused).state.stale && isempty(sent); end      # a service that is not in use is no failure

        # The first evaluation of a new installation, or of one whose record of the messages is damaged, comes in the middle of a storm.
        first!(record) = (reset_notify!(); empty!(sent); _LOG_CACHE[] = nothing; record === nothing ? rm(state_file; force=true) : write(state_file, record))
        for record in (nothing, "{\"level\": 4, \"sta")
            first!(record); r = turn(storm(4, 4)); @test r.result.fired && only(sent).level == 4 && occursin("extreme storm", only(sent).text) && !turn(storm(4, 4)).result.fired
            # After a damaged record nobody knows whether an alert was told and not ended. The state is told then, also when it is quiet.
            first!(record); r = turn(calm); @test record === nothing ? !r.result.fired && r.result.reason == "baseline set" && isempty(sent) :
                                                                       r.result.kind == "restored" && only(sent).level == 0 && occursin("quiet", only(sent).text)
        end

        # The combined level stays the same, but a stronger storm has become possible.
        begin!(0); turn(storm(3, 3)); @test length(sent) == 1
        r = turn(storm(3, 4)); @test r.result.fired && length(sent) == 2 && sent[2].level == 3 && occursin("a chance of 35% that Dst falls to -200 nT or lower within 7 hours", sent[2].text)
        turn(storm(3, 4)); turn(storm(3, 3)); turn(storm(3, 4)); @test length(sent) == 2                                                 # told once as long as the level stays
        turn(storm(2, 2; lowest=-70.0)); @test length(sent) == 3; turn(storm(2, 4; lowest=-70.0)); @test length(sent) == 4 && sent[4].level == 3
        begin!(0); warned = outlook_product(issue; notice=4); turn(calm; outlook=warned); @test only(sent).level == 2
        turn(storm(2, 3; lowest=-60.0); outlook=warned); @test length(sent) == 2 && occursin("-100 nT or lower within 7 hours", sent[2].text)      # seven hours tell more than three days
        begin!(0); turn(storm(2, 2; lowest=-60.0)); turn(storm(2, 2; lowest=-60.0); outlook=warned); @test length(sent) == 2 && occursin("-200 nT or lower between", sent[2].text)
        reset_notify!(); turn(storm(2, 2; lowest=-60.0); outlook=warned); @test length(sent) == 2                                          # a restart repeats nothing

        # The notice for the next days: its end is not the end of a storm, and a failed outlook does not end it.
        quiet_days = outlook_product(issue); begin!(0); turn(calm; outlook=warned); r = turn(calm; outlook="{"); @test r.result.level == 2 && !r.result.fired
        _RAISED_INPUTS[:outlook] = (2, now(UTC) - Hour(4)); r = turn(calm; outlook="{"); @test r.result.kind == "stale_onset" && occursin("no current data from the outlook for the next days", sent[end].text)
        begin!(0); turn(calm; outlook=warned); _RAISED_INPUTS[:outlook] = (2, now(UTC) - Hour(4)); r = turn(calm; outlook=quiet_days)
        @test r.result.kind == "allclear" && sent[end].text == "The notice for the next days has ended, and no storm is expected within the next hours."

        # Times from before the clock was set back: a hold does not last longer because of them.
        begin!(0); turn(storm(3, 3); outlook=warned); foreach(held -> foreach(k -> (held[k] = (first(held[k]), now(UTC) + Day(1))), collect(keys(held))), (_RAISED_INPUTS, _TOLD)); @test !isempty(_TOLD) && haskey(_RAISED_INPUTS, :outlook)
        turn(storm(3, 3); outlook="{"); @test length(sent) == 1 && all(last(x) <= now(UTC) for held in (_RAISED_INPUTS, _TOLD) for x in values(held))

        # Field and speed at L1 are part of the storm forecast. Alone they give an alert only while the hourly forecast stands in.
        begin!(0); @test turn(calm; snapshot=l1(-15.0)).result.level == 0 && isempty(sent)
        @test turn(nothing; snapshot=l1(-15.0)).result.level == 1 && occursin("L1 Bz -15.0 nT southward; L1 wind 700 km/s", only(sent).text)
        reset_notify!()
    end
end

@testset "the page shows the storm forecast and says when it is missing" begin
    node = Sys.which("node")
    if node === nothing
        @test_skip "node is unavailable; the page test needs a JS runtime"
    else
        mark = "<img src=x onerror=BOOM>"; escaped = "&lt;img src=x onerror=BOOM&gt;"; issue = floor(now(UTC), Minute(5))
        page(name) = read(joinpath(@__DIR__, "..", "public", name), String)
        # The alert text and the chart use the same thousandths, including ties at half a percent.
        odds_script = joinpath(mktempdir(), "odds.js")
        write(odds_script, page("storm.js") * "\nconsole.log(JSON.stringify(Array.from({length: 1001}, (_, k) => chance(k / 1000))));")
        shown_odds = JSON.parse(read(`$node $odds_script`, String))
        @test [_chance(k / 1000) for k in 0:1000] == replace.(shown_odds, "<" => "less than ", ">" => "more than ")
        @test _chance(0.665) == "67%"
        """
        Loads the page with these answers of the storm endpoint and of `/api/status`, and returns what it wrote. `change` can alter the
        answers, `first_do` runs after the programs of the page have been read; with `wait=false` the page is looked at although some answers have not come.
        """
        function show_page(storm, storm_part; width=1200, outlook=nothing, ground=nothing, change="", first_do="", wait=true)
            payloads = replace(RENDER_PROBE_PAYLOADS_JS, "@@MARKER@@" => mark, "@@SERVED@@" => CURRENT_OPERATIONAL_SERVED_MODEL_VERSION, "@@ISSUE@@" => storm_time(issue))
            answers = "PAYLOADS['/api/storm'] = $(JSON.json(storm)); PAYLOADS['/api/outlook'] = $(JSON.json(outlook)); PAYLOADS['/api/ground'] = $(JSON.json(ground)); PAYLOADS['/api/status'].storm = $(JSON.json(storm_part)); window.innerWidth = $width;\n$change\n"
            finish = "(async () => { $first_do $(wait ? "await refresh();" : "refresh(); for (let i = 0; i < 2000; i++) await null;") process.stdout.write(JSON.stringify({ sinks: SINKS, texts: TEXTS, errors: ERRORS, plots: PLOTS })); })();"
            script = joinpath(mktempdir(), "page.js"); write(script, PAGE_STUBS_JS * payloads * PAGE_FETCH_JS * answers * page("storm.js") * "\n" * page("ground.js") * "\n" * page("app.js") * finish)
            return JSON.parse(read(pipeline(ignorestatus(`$node $script`)), String))
        end
        state = with_storm_folder(_ -> storm_state(), storm_product(issue; remarks=["No plasma data. " * mark], status="reduced data", model="model " * mark, source=mark, stations=[mark]))
        seen = show_page(state, storm_status(state)); texts, sinks, plot = seen.texts, seen.sinks, seen.plots["storm-plot"]
        @test isempty(seen.errors)
        @test texts["threat-level"] == "MODERATE STORM" && texts["cur-dst"] == "−55" && texts["worst-dst"] == "−90" && texts["horizon"] == "7 h" && occursin("WATCH · a chance of 31%", texts["watch-flag"])
        @test texts["storm-badge"] == "reduced data" && occursin("for comparison", texts["earlier-role"]) && startswith(texts["updated"], "forecast issued")
        @test occursin("−55 nT", sinks["storm-figures"]) && occursin("90% range −132 nT to −70 nT", sinks["storm-figures"]) && occursin("555 km/s", sinks["storm-figures"])
        @test all(occursin(s, sinks["storm-odds"]) for s in ("−50 nT", "97%", "31%", "&lt;1%", "superstorm")) && count("role=\"meter\"", sinks["storm-odds"]) == 4
        @test count("<tr>", sinks["storm-table"]) == 9 && occursin("<td>lowest</td>", sinks["storm-table"])
        @test occursin("1 h ahead 3 nT (5 nT if the level is simply kept), range held 91%", texts["storm-caption"])
        @test occursin(escaped, sinks["storm-remarks"]) && occursin(escaped, sinks["storm-figures"]) && !any(occursin("<img", String(v)) for v in values(sinks))
        strings = [String(t[k]) for t in plot.traces for k in (:name, :hovertemplate) if haskey(t, k)]
        @test !any(occursin("<img", s) for s in strings) && Set(t.name for t in plot.traces if haskey(t, :name)) ==
            Set(["90% range", "earlier forecasts, 2–3 h ahead", "level from ground stations", "quick-look Dst (hourly)", "forecast"])
        forecast = only(t for t in plot.traces if get(t, :name, "") == "forecast"); level = only(t for t in plot.traces if get(t, :name, "") == "level from ground stations")
        @test forecast.y == [-60, -72, -85, -90, -84, -75, -66, -66] && length(forecast.x) == 8 && length(level.y) == 576 && level.y[100] === nothing
        lowest, highest = plot.layout.yaxis.range
        @test lowest < -115 && highest > 12 && length(plot.layout.shapes) == 3            # two reference levels in view and the time of issue
        wide, narrow = (DateTime(x[1:19]) for x in (plot.layout.xaxis.range[1], show_page(state, storm_status(state); width=400).plots["storm-plot"].layout.xaxis.range[1]))
        @test wide == issue - Hour(17) && narrow == issue - Hour(6)

        none = with_storm_folder(_ -> storm_state()); seen = show_page(none, storm_status(none)); texts = seen.texts
        @test isempty(seen.errors) && texts["storm-badge"] == "not available" && occursin("The hourly forecast below takes its place.", seen.sinks["storm-remarks"])
        @test texts["threat-level"] == "MODERATE STORM" && texts["cur-dst"] == "-40" && occursin("in use, because the storm service has no forecast", texts["earlier-role"])
        @test seen.sinks["storm-figures"] == "" && !haskey(seen.plots, "storm-plot") && texts["lost-flag"] == ""
        stopped = with_storm_folder(_ -> storm_state(), storm_product(issue - Minute(30))); seen = show_page(stopped, storm_status(stopped))      # a service that is in use and has failed
        @test isempty(seen.errors) && seen.texts["lost-flag"] == "NO STORM FORECAST · The newest storm forecast is out of date. This level comes from the hourly forecast."
        @test show_page(stopped, nothing; change="PAYLOADS['/api/status'] = null;").texts["lost-flag"] == "NO STORM FORECAST · The newest storm forecast is out of date. There is no hourly forecast either."
        # The banner needs only the answer of the storm service. Without the status it still knows the level and what is already watched.
        full(s) = merge(s, (summary=storm_status(s),)); lost = "PAYLOADS['/api/status'] = null;"; never = "PAYLOADS['/api/status'] = PAYLOADS['/api/network'] = new Promise(() => {});"
        for seen in (show_page(full(state), nothing; change=lost), show_page(full(state), nothing; change=never, wait=false))
            texts = seen.texts
            @test isempty(seen.errors) && texts["threat-level"] == "MODERATE STORM" && texts["cur-dst"] == "−55" && occursin("WATCH · a chance of 31%", texts["watch-flag"]) && startswith(texts["updated"], "forecast issued")
            @test haskey(seen.plots, "storm-plot") && occursin("−55 nT", seen.sinks["storm-figures"]) && occursin("for comparison", texts["earlier-role"])
        end
        seen = show_page(full(state), nothing; change=lost)
        @test occursin("The storm forecast is not affected.", seen.texts["banner-error"]) && occursin("Upstream status unavailable", seen.texts["upstream-caption"]) && occursin("live nowcast", seen.sinks["pipeline"])
        dark = show_page(full(none), nothing; change=lost)
        @test isempty(dark.errors) && dark.texts["threat-level"] == "UNKNOWN" && occursin("no valid forecast", dark.sinks["pipeline"]) && dark.texts["updated"] == "forecast unavailable" && startswith(dark.texts["banner-error"], "Backend status unavailable") && occursin("The hourly forecast is not available either.", dark.sinks["storm-remarks"])
        silent = show_page(nothing, nothing)
        @test isempty(silent.errors) && all(occursin("The server of this page does not answer.", silent.sinks[k]) for k in ("storm-remarks", "outlook-remarks", "ground-remarks"))

        day_text(t) = "$(day(t)) $(Dates.format(t, dateformat"u, HH:MM")) UTC"
        outlook(; kwargs...) = with_storm_folder(_ -> outlook_state(); outlook=outlook_product(issue; kwargs...)); seen = show_page(state, storm_status(state); outlook=outlook()); texts, sinks = seen.texts, seen.sinks
        @test texts["notice-flag"] == "" && show_page(state, storm_status(state); outlook=outlook(notice=4)).texts["notice-flag"] ==
            "OUTLOOK · a chance of 37% that Dst falls to −200 nT or lower between $(day_text(issue + Day(1))) and $(day_text(issue + Day(2))) (extreme storm)"
        @test endswith(show_page(state, storm_status(state); outlook=outlook(notice=4, noticed=issue - Hour(3))).texts["notice-flag"], "(extreme storm), from the outlook of $(day_text(issue - Hour(3)))")
        @test show_page(state, storm_status(state); outlook=outlook(notice=3)).texts["notice-flag"] == ""                  # the seven-hour forecast already watches this class
        @test show_page(full(state), nothing; outlook=outlook(notice=3), change=lost).texts["notice-flag"] == ""           # also when the status is missing
        calm = with_storm_folder(_ -> storm_state(), storm_product(issue; level=0, watch=0, lowest=-12.0)); @test occursin("−100 nT or lower", show_page(calm, storm_status(calm); outlook=outlook(notice=3)).texts["notice-flag"])
        @test isempty(seen.errors) && texts["outlook-badge"] == "all data present" && sinks["outlook-remarks"] == "" && count("role=\"meter\"", sinks["outlook-days"]) == 12 && occursin("no all-clear", texts["outlook-caption"]) && occursin("(newest entry $(day_text(issue - Hour(3))))", texts["outlook-caption"])
        @test all(occursin(s, sinks["outlook-days"]) for s in ("Next 24 hours", "24 to 48 hours ahead", "48 to 72 hours ahead", "31%", "58%", "12%", "Lowest Dst: −62 nT, 90% range −171 nT to −9 nT"))
        @test all(occursin(s, sinks["outlook-cmes"]) for s in ("1200 km/s", "Earth 45° inside its cone", "83%", "64%", ">$(day_text(issue + Hour(25)))<", "90% range $(day_text(issue + Hour(12))) to $(day_text(issue + Hour(41)))<"))
        @test occursin("1 CME under way to the Earth", sinks["pipeline"]) && occursin("live outlook", sinks["pipeline"]) && count("tag-live", sinks["pipeline"]) == count("tag-live", show_page(state, storm_status(state)).sinks["pipeline"]) + 2
        weak = show_page(state, storm_status(state); outlook=outlook(remarks=["The CME catalogue cannot be read. " * mark], catalogue="unavailable", cmes=0))
        @test !occursin("newest entry", weak.texts["outlook-caption"])
        @test isempty(weak.errors) && weak.texts["outlook-badge"] == "reduced data" && occursin(escaped, weak.sinks["outlook-remarks"]) && !occursin("<img", weak.sinks["outlook-remarks"]) && occursin("is not known at present", weak.sinks["outlook-cmes"])
        @test occursin("points to the Earth at present", show_page(state, storm_status(state); outlook=outlook(cmes=0)).sinks["outlook-cmes"])
        gone = show_page(state, storm_status(state); outlook=with_storm_folder(_ -> outlook_state()))
        @test isempty(gone.errors) && gone.texts["outlook-badge"] == "not available" && gone.sinks["outlook-days"] == "" && occursin("has not made an outlook yet", gone.sinks["outlook-remarks"])

        # the limits for the ground field
        ground(g; stations=USUAL_GROUND_STATIONS) = with_storm_folder(_ -> (s = ground_state(; stations); merge(s, (warning=ground_warning(s),))); ground=g); shown(g; kwargs...) = show_page(state, storm_status(state); ground=ground(g), kwargs...)
        seen = shown(ground_limits(issue)); texts, sinks, plot = seen.texts, seen.sinks, seen.plots["ground-plot"]; named(name) = only(t for t in plot.traces if get(t, :name, "") == name)
        @test isempty(seen.errors) && texts["ground-badge"] == "all data present" && sinks["ground-remarks"] == "" && texts["ground-flag"] == "" && occursin("≤ 3.4 nT/min", sinks["ground-figures"]) && occursin("0.9 nT/min", sinks["ground-figures"]) && occursin("≤ 12 nT/min", sinks["ground-figures"])
        @test count("role=\"meter\"", sinks["ground-odds"]) == 4 && count("<tr>", sinks["ground-table"]) == 4 && occursin("College", sinks["ground-table"]) && occursin("below 18", sinks["ground-table"]) && count("<option", sinks["ground-station"]) == 3 && occursin("value=\"FRD\" selected", sinks["ground-station"])
        @test occursin("In the last 7 days the 90% limit held in 90% of 4704 half hours at all stations and in 92% of 336 half hours at Fredericksburg.", texts["ground-caption"]) && occursin("up to 3.4 nT/min in the next 30 min at Fredericksburg (90% limit)", sinks["pipeline"])
        measured = named("measured, largest of 5 minutes"); @test length(measured.x) == length(measured.y) == 73 && measured.y[7] === nothing && measured.y[73] == measured.y[72] && startswith(measured.x[1], storm_time(issue - Hour(6))[1:19]) && startswith(measured.x[73], storm_time(issue)[1:19])
        @test named("90% limit").y == [3.4, 3.4] && named("earlier 90% limits").y == [5, 5, nothing, 4, 4, nothing, 3, 3, nothing] && plot.layout.yaxis.type == "log" && 10^plot.layout.yaxis.range[2] > 18 && length(plot.layout.shapes) == 1
        chosen = shown(ground_limits(issue); first_do="_groundStation = 'CMO';"); @test occursin("≤ 27 nT/min", chosen.sinks["ground-figures"]) && occursin("at Fredericksburg", chosen.sinks["pipeline"]) && occursin("half hours at College", chosen.texts["ground-caption"])
        warned = shown(ground_limits(issue; expected=42, shock=true, name=mark, remarks=["Few stations. " * mark])); @test isempty(warned.errors) && startswith(warned.texts["ground-flag"], "GROUND FIELD · a chance of 23% that ground dB/dt at ") && warned.texts["ground-badge"] == "reduced data"
        @test count("<li>", warned.sinks["ground-remarks"]) == 2 && occursin("A shock in the solar wind", warned.sinks["ground-remarks"]) && !any(occursin("<img", String(v)) for v in values(warned.sinks)) && occursin("above 42", warned.sinks["ground-table"])
        missing_ = show_page(state, storm_status(state); ground=ground(nothing)); @test isempty(missing_.errors) && missing_.texts["ground-badge"] == "not available" && occursin("has not made a ground forecast yet", missing_.sinks["ground-remarks"]) && missing_.sinks["ground-figures"] == "" && !haskey(missing_.plots, "ground-plot")
    end
end

@testset "the dashboard rejects incomplete inputs before composing an alert" begin
    t = DateTime(2019, 3, 1, 14, 5)
    state(p) = with_storm_folder(_ -> storm_state(; reference=t), p)
    p = storm_product(t)
    for broken in (Base.structdiff(p, (wind=0,)), Base.structdiff(p, (model=0,)), merge(p, (status="damaged",)),
                   merge(p, (valid_until=storm_time(t + Day(1)),)), merge(p, (remarks=nothing,)), merge(p, (recent=nothing,)),
                   merge(p, (now=Base.structdiff(p.now, (standard_error=0,)),)), merge(p, (alert=Base.structdiff(p.alert, (since=0,)),)),
                   merge(p, (hours=reverse(p.hours),)), merge(p, (lowest_of_seven_hours=merge(p.lowest_of_seven_hours, (odds=Dict("-50" => 0.5),)),)))
        f = state(broken)
        @test !f.available && f.in_use && f.forecast === nothing && !storm_status(f).available
    end
    g = ground_limits(t; codes=["FRD", "FRD"])
    x = with_storm_folder(_ -> ground_state(; reference=t, stations=["FRD"]); ground=g)
    @test !x.available && x.in_use && ground_warning(x) === nothing
    a = outlook_product(t; notice=3, noticed=t - Hour(5))
    read_at(p, at) = with_storm_folder(_ -> outlook_state(; reference=at); outlook=p)
    @test outlook_notice(read_at(a, t + Minute(59))).class == 3
    expired = read_at(a, t + Hour(1))
    @test expired.available && expired.outlook.notice === nothing && outlook_notice(expired).class == 0
    b = merge(a, (notice=merge(a.notice, (from=storm_time(t - Hour(4)), to=storm_time(t + Minute(5)))),))
    @test outlook_notice(read_at(b, t + Minute(4))).class == 3 && read_at(b, t + Minute(5)).outlook.notice === nothing
    higher = outlook_product(t; notice=4, noticed=t - Hour(5))
    later = (issued=storm_time(t), class=3, chance=0.25, from=storm_time(t + Day(1)), to=storm_time(t + Day(2)))
    mixed = merge(higher, (held_notices=[later],))
    @test outlook_notice(read_at(mixed, t + Minute(59))).class == 4
    @test outlook_notice(read_at(mixed, t + Hour(1))).class == 3 && read_at(mixed, t + Hour(1)).outlook.notice.chance == 0.25
    with_storm_folder() do folder
        write(joinpath(folder, "service_status.json"), JSON.json((state="error", issues=3, last_issue=storm_time(t-Minute(5)), written=storm_time(t))))
        missing_file = storm_state(; folder, reference=t)
        @test !missing_file.available && missing_file.in_use && occursin("missing", missing_file.reason)
        @test haskey(primary_status((available=true,), storm_status(missing_file)), :lost)
        @test !storm_state(; folder, reference=t+Hour(24)).in_use
    end
end

module StormServiceTools
include("storm_service/common.jl")
end
@testset "a forecast of the real service passes the checks of the app" begin
    # the product above is written by hand; this one comes from the service itself, run on invented data of a storm
    mktempdir() do folder
        issued = StormServiceTools.leave_storm_product(folder)
        withenv("SOLARSINDY_STORM_DIR" => folder) do
            state = storm_state(; reference=issued + Minute(2))
            @test state.available && state.reason == "" && state.age_minutes == 2.0 && state.service.state == "running"
            status = storm_status(state)
            @test status.available && status.threat.level >= 2 && status.threat.label == uppercasefirst(state.forecast.alert.name) && status.latest_observation.dst_nt == state.forecast.now.value
            @test startswith(status.threat.reason, "Dst of -") && occursin("now or within 7 hours", status.threat.reason)
        end
    end
end
