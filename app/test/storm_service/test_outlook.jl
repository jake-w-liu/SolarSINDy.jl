# Storm odds of the next days, their record and the notice.
include("common.jl")

@testset "outlook for the next days" begin
    read_outlook(folder) = JSON.parse(read(joinpath(folder, S.OUTLOOK_FILE), String)); source(s) = s.sources[S.OUTLOOK_SOURCE]; cycle(s, w) = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
    event(; arrival=T0 + Hour(34)) = (start=T0 - Hour(20) - Minute(1), speed=1200.0, longitude=0.0, half_angle=45.0, filed=T0 - Hour(17), arrival, simulated=T0 - Hour(14))
    untrained = ["The trained model could not be read. The forecast comes from the storm equation alone."]                                                            # the only remark of the forecasts in these tests
    # quiet, no CME
    folder = mktempdir(); w = FakeFeeds.World(T0); s = new_service(folder, w; outlook_file=OUTLOOK_PARAMETERS); cycle(s, w); @test s.outlook.task !== nothing && S.finish_outlook!(s; wait_s=300) !== nothing && s.outlook.task === nothing
    q = read_outlook(folder); @test q.issued == "2026-12-20T14:00:00Z" && q.valid_until == "2026-12-20T17:00:00Z" && q.status == "reduced data" && q.catalogue == "unavailable" && isempty(q.cmes)       # an empty catalogue is no quiet Sun
    @test [d.from for d in q.days] == ["2026-12-20T14:00:00Z", "2026-12-21T14:00:00Z", "2026-12-22T14:00:00Z"] && all(d -> 1 >= d.odds["-50"] >= d.odds["-100"] >= d.odds["-200"] >= d.odds["-300"] >= 0 && d.low <= d.median <= d.high <= 0, q.days)
    @test source(s).failures == 1 && occursin("no CME could be read", source(s).problem)
    # one CME that points to the Earth; a second, slow one passed long ago
    old = (start=T0 - Day(8), speed=500.0, longitude=60.0, half_angle=20.0, filed=T0 - Day(8) + Hour(5), arrival=nothing, simulated=nothing)
    folder = mktempdir(); w = FakeFeeds.World(T0; cmes=[event(), old]); s = new_service(folder, w; outlook_file=OUTLOOK_PARAMETERS); cycle(s, w); r = S.finish_outlook!(s; wait_s=300); quiet = q; q = read_outlook(folder)
    @test r.status == :ok && r.problem == "" && isempty(q.remarks) && q.status == "normal" && q.catalogue == "ok" && source(s).failures == 0 && source(s).newest == T0 - Hour(17)
    @test q.catalogue_newest == "2026-12-19T21:01:00Z" && quiet.catalogue_newest === nothing
    c = only(q.cmes); @test (c.id, c.speed_km_s, c.degrees_inside_cone, c.arrival_simulated) == ("2026-12-19T18:00:00-CME-001", 1200, 44, true) && c.chance_to_reach_earth > 0.6 && abs(DateTime(chop(c.arrival.expected)) - (T0 + Hour(36))) < Hour(3)      # in December the Earth stands 1.5° south of the ecliptic seen from the Sun's equator
    @test c.arrival.earliest < c.arrival.expected < c.arrival.latest && c.window.from < c.arrival.expected < c.window.to && c.window.odds["-50"] > 0.3
    @test q.days[2].odds["-50"] > 3quiet.days[2].odds["-50"] && q.days[2].odds["-50"] > q.days[3].odds["-50"] && q.days[2].low < quiet.days[2].low
    # a notice needs more than one CME in a quiet time; here a strong southward field has just reached L1
    given(q) = q.notice === nothing ? 0 : q.notice.class; expected(q) = (best = level -> maximum(d.odds[level] for d in q.days); best("-200") >= 0.05 ? 4 : best("-100") >= 0.15 ? 3 : 0); @test given(quiet) == expected(quiet) == 0 && given(q) == expected(q)
    shock(before, after) = t -> t < T0 - Hour(2) ? before : after; other = FakeFeeds.World(T0; cmes=[event()], bz=shock(1.0, -20.0), speed=shock(420.0, 650.0)); hit = new_service(mktempdir(), other; outlook_file=OUTLOOK_PARAMETERS); cycle(hit, other); S.finish_outlook!(hit; wait_s=300); strong = read_outlook(hit.folder)
    @test given(strong) == expected(strong) >= 3 && strong.days[1].odds["-50"] > q.days[1].odds["-50"]
    S.keep!(hit, other.now); @test S.load_state(joinpath(hit.folder, "store", "state.json"))[4] == hit.outlook.notices && maximum(n -> n.class, hit.outlook.notices) == strong.notice.class
    lines = split.(readlines(joinpath(folder, "log", "outlooks_2026-12.csv")), ','); @test length(lines) == 5 && allequal(length.(lines)) && [l[2] for l in lines[2:5]] == ["day 1", "day 2", "day 3", "2026-12-19T18:00:00-CME-001"]
    state = split.(readlines(joinpath(folder, "log", "outlook_states_2026-12.csv")), ','); number(name) = parse(Float64, state[2][findfirst(==(name), state[1])])                       # and what the outlook rested on
    @test length(state) == 2 && state[1][1:4] == ["issued", "model", "dst", "field"] && length(state[2]) == length(state[1]) == 9 && state[2][1] == "2026-12-20T14:00:00" && state[2][2] == q.model && state[2][end] == ""
    mean_vector(hour) = hypot(3, sum(w.bz(m) + FakeFeeds.wobble(m, 1) for m in hour:Minute(1):hour+Minute(59)) / 60); @test isapprox(number("field"), sum(mean_vector, DateTime(2026, 12, 20, 10):Hour(1):DateTime(2026, 12, 20, 12)) / 3; atol=0.01)
    @test 415 < number("wind_speed") < 425 && number("southward") >= 0 && number("yearly_field") > 2 && -30 < number("dst") < 10
    @test all(isfile(joinpath(folder, "store", "outlook", name)) for name in ("omni2_2025.dat", "omni2_2026.dat"))
    held(name) = S.recorded_catalogue(joinpath(folder, "log"), name, w.now); @test sort!([String(x.associatedCMEID) for x in held("analyses")]) == ["2026-12-12T14:01:00-CME-001", "2026-12-19T18:00:00-CME-001"] && length(held("simulations")) == 1
    # the next one follows after half an hour, or after ten minutes when the catalogue could not be read
    times = DateTime[]; begun(minutes) = (w.now = T0 + Minute(minutes); before = source(s).asked; cycle(s, w); S.finish_outlook!(s; wait_s=60); source(s).asked != before)
    @test [begun(m) for m in 5:5:35] == [false, false, false, false, false, true, false]; w.fails = url -> occursin("DONKI", url) ? "status 503" : ""
    @test [begun(m) for m in 40:5:80] == [false, false, false, false, true, false, true, false, true] && source(s).failures == 3 && occursin("503", source(s).problem) && read_outlook(folder).catalogue == "unavailable"
    @test any(contains("The CME catalogue cannot be read"), read_outlook(folder).remarks) && published(folder).remarks == untrained                             # the forecast does not depend on it
    w.fails = url -> occursin("WSAEnlil", url) ? "garbage" : ""; @test begun(90) && read_outlook(folder).catalogue == "partial" && length(read_outlook(folder).remarks) == 2 && length(read_outlook(folder).cmes) == 1
    # a slow catalogue holds up nothing, and there is never more than one outlook at work
    inner = FakeFeeds.request(w); w.fails = url -> ""; gate = Base.Event(); s = @test_logs (:error,) match_mode = :any S.Service(mktempdir(); model_folder=mktempdir(), parameter_file=PARAMETERS, outlook_file=OUTLOOK_PARAMETERS, time=w.now, request=(url, timeout) -> (occursin("DONKI", url) && wait(gate); inner(url, timeout)))
    cycle(s, w); task = s.outlook.task; w.now += Minute(40); r = cycle(s, w); @test task === s.outlook.task && !istaskdone(task) && r.remarks == untrained; notify(gate); @test S.finish_outlook!(s; wait_s=60).status == :ok
    # a parameter file that cannot be read costs the outlook alone
    broken = joinpath(mktempdir(), "m.toml"); write(broken, "version = "); s = new_service(mktempdir(), w; outlook_file=broken); r = cycle(s, w)
    @test r.remarks == untrained && s.outlook.task === nothing && occursin("could not be read", s.outlook.problem) && !isfile(joinpath(s.folder, S.OUTLOOK_FILE)) && !any(x -> x.name == S.OUTLOOK_SOURCE, S.listed_sources(s))
    # a service that ends after one forecast waits for the outlook
    w.now = T0; s = new_service(mktempdir(), w; outlook_file=OUTLOOK_PARAMETERS); S.run_service(s; cycles=1, clock=() -> w.now, wait_until=t -> nothing); @test isfile(joinpath(s.folder, S.OUTLOOK_FILE)) && s.outlook.task === nothing
end

@testset "outlook with a field that turns" begin
    # ten minutes southward, ten minutes northward: the hourly mean vector has only the 3 nT that do not turn; the strength of every minute is hypot(3, 5) = 5.8 nT
    w = FakeFeeds.World(T0; bz=t -> iseven(Dates.minute(t) ÷ 10) ? -5.0 : 5.0); s = new_service(mktempdir(), w); S.collect_data!(s, w.now; limit=100); S.fill_start_values!(s.stores, s.parameters, T0 - Minute(1)); made = S.make_forecast(s.model, s.parameters, s.stores, T0 - Minute(1)); wind = S.outlook_wind(made)
    @test all(b -> 5.5 < b < 6.2, filter(isfinite, made.data.history.b[end-60:end])) && isapprox(S.CMEStormOdds.earth_state(T0 - Minute(1); wind...).field, 3; atol=0.05)
    @test isapprox(S.LiveInputs.fetch_state(T0 - Minute(1); cache=nothing, download=S.outlook_text(FakeFeeds.request(w))).state.field, 3; atol=0.05)             # the reader of the feed itself does the same
end

@testset "outlook during a storm without plasma data" begin
    begins = DateTime(2026, 12, 20, 10); w = FakeFeeds.World(T0; bz=t -> t >= begins ? -20.0 : 1.0, speed=t -> t >= begins ? 700.0 : 420.0, plasma=t -> t < begins, dst=t -> FakeFeeds.quiet(t) - (t < begins + Hour(1) ? 0.0 : 130 * (1 - exp(-Dates.value(t - begins - Hour(1)) / 3.6e6 / 3))))
    s = new_service(mktempdir(), w; outlook_file=OUTLOOK_PARAMETERS); S.collect_data!(s, w.now; limit=100); S.fill_start_values!(s.stores, s.parameters, T0 - Minute(1)); made = S.make_forecast(s.model, s.parameters, s.stores, T0 - Minute(1)); wind = S.outlook_wind(made)
    known(x) = count(isfinite, x[2]); @test known(wind.wind_speed) == known(wind.field) == known(wind.bz) >= 140 && wind.bz[1] == wind.field[1] == wind.wind_speed[1] && last(wind.bz[1]) == T0 - Minute(6)
    speed = wind.wind_speed[2]; @test speed[end-60] ≈ 420 atol = 2
    @test 435 < speed[end] < 700
    state(; own...) = S.LiveInputs.fetch_state(T0 - Minute(1); own..., cache=nothing, download=S.outlook_text(FakeFeeds.request(w))).state
    a, b = state(; wind...), state(); @test a.southward ≈ b.southward rtol = 0.05
    @test a.field ≈ b.field rtol = 0.05
    @test a.wind_speed > b.wind_speed + 8 && isapprox(b.wind_speed, 420 / 1.025; atol=2)    # without the estimate it is the speed before the storm, as the sensor shows it
    o = S.CMEStormOdds.outlook(s.outlook.model, a, [], T0 - Minute(1)); hours = S.next_hours(made.forecast); alone, d = S.hourly_windows(s.outlook.model, a, [], o).days, S.hourly_windows(s.outlook.model, a, [], o, hours).days; f, day = made.forecast, S.published_window(d[1])
    # the first day is the seven-hour forecast with the CME model for the other 17 hours; it is never calmer than the seven hours alone, and a level below the reach of the CME model counts too
    @test f.odds[1, 8] > 0.9 && d[1].odds ≈ 1 .- (1 .- f.odds[:, 8]) .* (1 .- alone[1].odds) .^ (17 / 24) && all(d[1].odds .>= f.odds[:, 8]) && d[1].low <= f.low[8] && d[1].median <= f.median[8] && d[1].high <= f.high[8]
    today = S.CMEStormOdds.daily_outlook(s.outlook.model, a, [], T0 - Minute(1))[1]
    @test all(x -> isapprox(S.window_chance(today, hours, x[2]), x[1]; rtol=1e-6), ((0.05, d[1].low), (0.5, d[1].median), (0.95, d[1].high))) && isapprox(S.window_chance(today, hours, -950), S.SF.chance_of_lowest(f, -950); atol=1e-9) && S.window_chance(today, hours, -900) > 1e-6
    @test day.odds["-50"] == round(d[1].odds[1], digits=3) && day.median == S.tenth(d[1].median) && all(k -> d[k].odds == alone[k].odds && d[k].median == alone[k].median, 2:3)      # the later days stay as they are
    @test all(k -> all(alone[k].odds .< collect(o.days[k].odds)) && isapprox(alone[k].low, -(o.days[k].size.q95 - 1.6) / 1.106; atol=1e-6) && alone[k].opens == o.days[k].opens, 1:3)          # hourly values fall less deep than one-minute values
end

@testset "notice of a strong storm" begin
    t = DateTime(2026, 12, 24, 6); window(k, p100, p200) = (from=S.iso(t + Day(k - 1)), to=S.iso(t + Day(k)), odds=Dict("-50" => 0.9, "-100" => p100, "-200" => p200, "-300" => 0.0)); days(p...) = [window(k, x...) for (k, x) in enumerate(p)]
    n = S.add_notices(S.Notice[], t, days((0.1, 0.0), (0.149, 0.049), (0.05, 0.0))); @test isempty(n) && S.published_notice(n) === nothing
    n = S.add_notices(n, t, days((0.1, 0.0), (0.37, 0.04), (0.21, 0.0))); x = S.published_notice(n)
    @test (x.class, x.name, x.chance, x.level_nt, x.from, x.to, x.issued, x.hold_hours) == (3, "intense storm", 0.37, -100.0, "2026-12-25T06:00:00Z", "2026-12-26T06:00:00Z", "2026-12-24T06:00:00Z", 6)
    calm = days((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)); later(n, hours, d=calm) = S.add_notices(n, t + Minute(round(Int, 60hours)), d)
    @test S.published_notice(later(n, 5.5)).chance == 0.37 && isempty(later(n, 6.0))                                                                     # held for six hours after the last outlook that gave it
    n = later(n, 0.5, days((0.0, 0.0), (0.5, 0.12), (0.3, 0.02))); @test S.published_notice(n).name == "extreme storm" && S.published_notice(n).chance == 0.12 && length(n) == 3
    n = later(n, 1.0, days((0.0, 0.0), (0.4, 0.03), (0.3, 0.02))); @test S.published_notice(n).name == "extreme storm" && S.published_notice(later(n, 6.5)).name == "intense storm"      # the highest class of the last hours
    n = S.add_notices(S.Notice[], t, days((0.5, 0.0), (0.0, 0.0), (0.0, 0.0))); @test S.add_notices(n, t, calm) == n                                          # a second outlook of the same time takes nothing back
    @test isempty(S.add_notices([merge(only(n), (to=S.iso(t + Hour(1)),))], t + Hour(2), calm))                                                          # its day is over
    path = joinpath(mktempdir(), "state.json"); S.save_state(path, SF.RangeControl(), Dict{DateTime,S.PastForecast}(), S.AlertLevel(), n); @test S.load_state(path)[4] == n                # and it outlives a restart
end

@testset "catalogue after a torn first entry" begin
    # The cache still holds January's last response when the first February
    # line is interrupted. The next identical response must seed February.
    at = DateTime(2026, 2, 1)
    answer = Dict("analyses" => """[{"id":"A","speed":500},{"id":"B","speed":700}]""")
    mktempdir() do cache
        for tail in ("""{"asked":"2026-02-01T00:00:00","list":"analyses","id":"ab""",
                     """{"asked":"2026-02-01T00:00:00","list":"analyses","id":"ab","entry":{"speed":500}""")
            mktempdir() do journal
                S.record_catalogue(journal, cache, at - Minute(30), answer)
                write(joinpath(journal, "catalogue_2026-02.jsonl"), tail)
                S.record_catalogue(journal, cache, at + Minute(30), answer)
                @test isempty(S.recorded_catalogue(journal, "analyses", at))
                @test sort([x.speed for x in S.recorded_catalogue(journal, "analyses", at + Minute(30))]) == [500,700]
            end
        end
    end
end

@testset "catalogue with a missing cache" begin
    at = DateTime(2026, 1, 1)
    mktempdir() do journal
        mktempdir() do cache
            text = """[{"id":"A","speed":500},{"id":"B","speed":700}]"""
            path = S.record_catalogue(journal, cache, at, Dict("analyses" => text))
            # Only one of the two entries reached disk before the interruption.
            first_line, second_line = readlines(path)
            write(path, first_line * "\n" * first(second_line, 35))
            S.record_catalogue(journal, cache, at + Minute(30), Dict("analyses" => text))
            @test length(S.recorded_catalogue(journal, "analyses", at)) == 1
            @test length(S.recorded_catalogue(journal, "analyses", at + Minute(30))) == 2
            rm(joinpath(cache, "catalogue_analyses.json"))
            S.record_catalogue(journal, cache, at + Hour(1), Dict("analyses" => "[]"))
            @test isempty(S.recorded_catalogue(journal, "analyses", at + Hour(1)))
            @test length(S.recorded_catalogue(journal, "analyses", at + Minute(59))) == 2
        end
    end
end

@testset "record of the catalogue" begin
    folder, store = mktempdir(), mktempdir(); t = DateTime(2026, 12, 30, 12); a(id, v) = """{"id":"$id","speed":$v}"""; list(x...) = "[" * join(x, ",") * "]"; note(hours, analyses, runs="") = S.record_catalogue(folder, store, at(hours), Dict("analyses" => analyses, "simulations" => runs)); at(hours) = t + Minute(round(Int, 60hours))
    speeds(hours, name="analyses") = sort!([(String(x.id), x.speed) for x in S.recorded_catalogue(folder, name, at(hours))])
    note(0, list(a("A", 500.0)), list(a("run 1", 1))); note(1, list(a("A", 500.0), a("B", 900))); note(2, list(a("B", 950), a("A", 500.0))); note(3, "<html>"); note(4, list(a("A", 500.0))); note(5, ""); note(6, list(a("A", 500.0)))
    @test [speeds(h) for h in 0:6] == [[("A", 500.0)], [("A", 500.0), ("B", 900)], [("A", 500.0), ("B", 950)], [("A", 500.0), ("B", 950)], [("A", 500.0)], [], [("A", 500.0)]] && isempty(S.recorded_catalogue(folder, "analyses", t - Hour(1)))      # new, corrected, unreadable, withdrawn, empty
    @test speeds(0, "simulations") == [("run 1", 1)] && isempty(speeds(1, "simulations")) && length(readlines(joinpath(folder, "catalogue_2026-12.jsonl"))) == 9                                                                                  # only changes are written
    runs = list(a("run 1", 1), a("run 2", 2)); note(30, list(a("A", 500.0)), runs); note(47, list(a("A", 500.0)), "<html>"); note(47.5, list(a("A", 500.0)), runs); note(47.6, list(a("A", 500.0)), runs)
    @test speeds(30, "simulations") == speeds(47.5, "simulations") == [("run 1", 1), ("run 2", 2)] && count(contains("run"), readlines(joinpath(folder, "catalogue_2027-01.jsonl"))) == 2         # a list that could not be read at the first outlook of the month follows in full
    # Searching for a known list stops at its first entry. The reader must
    # close immediately, even with additional lines following that entry.
    mktempdir() do journal
        mktempdir() do cache
            answers = Dict("analyses" => list(a("A", 500), a("B", 900)))
            S.record_catalogue(journal, cache, t, answers)
            S.record_catalogue(journal, cache, t + Minute(30), answers)
            @test !still_open(journal)
        end
    end
    note(48, list(a("A", 500.0)), runs); @test speeds(48) == [("A", 500.0)] && length(readlines(joinpath(folder, "catalogue_2027-01.jsonl"))) == 3                                                                                                      # a new month begins with everything
end

@testset "remarks of the outlook" begin
    like(; catalogue=:ok, simulations_running=true, missing=Symbol[], outside_fit=String[]) = S.outlook_remarks((; catalogue, simulations_running, missing, outside_fit))
    @test isempty(like()) && isempty(like(catalogue=:quiet)) && all(k -> length(like(catalogue=k)) == 1, (:stale, :partial, :unavailable)) && length(like(catalogue=:unavailable, simulations_running=false)) == 1
    @test like(simulations_running=false) == ["No recent simulations of CME arrivals. The arrival times come from the speed of each CME alone."]
    @test like(missing=[:ions, :past_dst]) == ["No recent values: energetic ions at L1, Dst of the last month. Usual values take their place."]
    state = S.CMEStormOdds.EarthState(; field=48.0); model = S.CMEStormOdds.load_model(OUTLOOK_PARAMETERS); r = like(outside_fit=S.CMEStormOdds.outside_fit(model, state)); @test length(r) == 1 && startswith(r[1], "magnetic field at L1 = 48.0 lies outside")
    @test all(name -> haskey(S.STATE_NAMES, String(name)), S.CMEStormOdds.missing_inputs(model, S.CMEStormOdds.EarthState()))
end

@testset "outlook publication survives the last completed cycle" begin
    issue=DateTime(2019,3,1,14); clock=()->issue+Minute(1)
    event=(start=issue-Hour(20),speed=1200.,longitude=0.,half_angle=45.,filed=issue-Hour(17),arrival=issue+Hour(34),simulated=issue-Hour(14))
    w=FakeFeeds.World(clock(); cmes=[event], bz=t -> t>=issue-Hour(2) ? -20. : 1.,speed=t->t>=issue-Hour(2) ? 650. : 420.)
    folder=mktempdir()
    load_again() = @test_logs (:error,) match_mode=:any S.Service(folder; model_folder=mktempdir(),parameter_file=PARAMETERS,request=FakeFeeds.request(w),time=clock(),outlook_file=OUTLOOK_PARAMETERS,ground_file=GROUND_MODEL)
    s=load_again()
    S.run_service(s;cycles=1,clock)
    outlook=JSON.parse(read(joinpath(folder,S.OUTLOOK_FILE),String))
    @test outlook.notice !== nothing && outlook.notice.class >= 3 && !isempty(s.outlook.notices)
    @test load_again().outlook.notices == s.outlook.notices
    state = joinpath(folder,"store","state.json")
    @test S.load_state(state)[4] == s.outlook.notices
    S.save_state(state, s.control, s.past, s.alert, S.Notice[]) # process stopped between asynchronous publication and the next checkpoint
    @test load_again().outlook.notices == s.outlook.notices
    @test !isfile(joinpath(folder,"service.lock")) && s.outlook.task === nothing
    # A successful second search can contain events absent from the first lists.
    req = FakeFeeds.request(w)
    fallback(u, timeout) = occursin("DONKI", u) && occursin("startDate=$(Date(issue)-Day(9))", u) ? (200, "[]", clock()) : req(u, timeout)
    d = mktempdir()
    S.make_outlook(s.outlook.model, s.outlook.identity, d, issue, (;), nothing; request=fallback, clock)
    p = JSON.parse(read(joinpath(d, S.OUTLOOK_FILE), String))
    entries(name) = S.recorded_catalogue(joinpath(d, "log"), name, issue)
    @test isempty(entries("analyses")) && length(entries("simulations_60")) == 1
    @test only(entries("analyses_60")).associatedCMEID == only(p.cmes).id == FakeFeeds.name_of(event)
end
