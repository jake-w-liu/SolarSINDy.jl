# Whole cycles of the service: restarts, clock, lock, errors and a storm.
include("common.jl")

@testset "forecasts without interruption, after a restart and without data" begin
    folder = mktempdir(); w = FakeFeeds.World(T0); s = new_service(folder, w); p = run_until!(s, w, T0 + Hour(1)); q = published(folder)
    @test q.issued == "2026-12-20T15:00:00Z" && q.valid_until == "2026-12-20T15:15:00Z" && length(q.hours) == 7 && all(x -> x.last_answer !== nothing && x.failures_since == 0, JSON.parse(read(joinpath(folder, S.STATUS_FILE), String)).sources)
    @test abs(q.now.value + 8) < 3 && all(h -> h.low <= h.median <= h.high && abs(h.value + 8) < 12, q.hours) && q.wind.density_from == "IMAP" && q.wind.field_from == "mean of several" && q.wind.plasma_from == "SOLAR1"
    @test q.wind.density_per_cm3 ≈ 5 atol = 0.2
    @test q.minutes_since_newest.field == 5 && q.minutes_since_newest.end_of_known_dst_hour == 0
    x = q.recent.index; @test length(x.values) == 576 && x.from == "2026-12-18T15:00:00Z" && abs(x.values[end] + 8) < 3 && count(isnothing, x.values) < 30
    x = q.recent.quick_look; @test length(x) == 48 && x[end].from == "2026-12-20T14:00:00Z" && !x[end].final && x[1].final && all(h -> abs(h.value + 8) <= 1, x)
    @test [h.from for h in published(folder).recent.third_hour_forecasts] == String[]                                                          # the first forecast of the service was for later hours
    lines = readlines(joinpath(folder, "log", "forecasts_2026-12.csv")); @test length(lines) == 14 && all(l -> count(==(','), l) == count(==(','), lines[1]), lines)
    @test sort!(collect(keys(s.past))) == [DateTime(2026, 12, 20, 14), DateTime(2026, 12, 20, 15)]                                                   # the forecasts of the full hours wait for their outcome

    # the same forecast after a restart without any network, from what is on disk
    w.fails = url -> "timeout"; again = new_service(folder, w); w.now -= Minute(5); r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now)
    @test [h.value for h in r.hours] == [h.value for h in p.hours] && r.now.value == p.now.value && length(again.past) == 2
    @test all(x -> occursin("timed out", x.problem), [x for x in values(again.sources) if x.asked != S.NEVER]) && count(x -> x.asked != S.NEVER, values(again.sources)) == 11
    @test S.distances(again.stores.positions) == S.distances(s.stores.positions) && S.distances(s.stores.positions)["ACE"] ≈ 240
    @test readlines(joinpath(folder, "log", "forecasts_2026-12.csv")) == lines                                                                         # the same forecast is logged once
    w.now += Hour(3); r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now)
    @test r.status == "reduced data" && any(contains("magnetic field from L1 is 3 hours old"), r.remarks) && any(contains("No estimate from the ground stations"), r.remarks) && all(h -> isfinite(h.value), r.hours)
    w.now += Day(3); r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now); @test r.status == "no forecast" && any(contains("known from the last 6 hours. There is no forecast"), r.remarks)
    w.now += Day(40); r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now); @test r.status == "no forecast"; @test published(folder).status == "no forecast"
    w.fails = url -> ""; r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now); @test r.status == "no forecast" || r.status == "reduced data"       # the sources are not due yet
    w.now += Minute(5); r = S.run_cycle!(again, floor(w.now, S.STEP); clock=() -> w.now); @test abs(r.now.value + 8) < 3                                     # and back again
end

@testset "a storm" begin
    w, level = invented_storm(); s = new_service(mktempdir(), w); r = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
    @test abs(r.now.value - level(w.now)) < 8 && r.hours[3].value < r.now.value - 20 && 0.8 < r.hours[3].odds["-50"] < 0.99 && r.lowest_of_seven_hours.value <= minimum(h.value for h in r.hours) + 1
    @test r.alert.level >= 2 && r.alert.lowest_nt <= r.lowest_of_seven_hours.value + 0.1
end

@testset "clock, lock and errors in a cycle" begin
    folder = mktempdir(); w = FakeFeeds.World(T0); s = new_service(folder, w); r = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now + Minute(9)); @test any(contains("9 minutes ahead"), r.remarks)
    lock = S.claim(folder); @test_throws ErrorException S.claim(folder; patience=0); close(lock); close(S.claim(folder; patience=0))
    w.now = T0; turns = Ref(0); s = new_service(mktempdir(), w); broken = FakeFeeds.request(w)
    on_exit = Ref{Function}()
    S.run_service(s; cycles=3, register_exit=f -> (on_exit[] = f), clock=() -> w.now, wait_until=t -> (turns[] += 1; w.now = t)); @test s.issues == 3 && turns[] == 2 && s.last_issue == DateTime(2026, 12, 20, 14, 10)
    snapshot = joinpath(s.folder, S.STATUS_FILE)
    final = JSON.parse(read(snapshot, String))
    @test final.state == "stopped" && final.stopped == S.iso(w.now) && final.last_issue == S.iso(s.last_issue)
    @test final.issues == 3 && !isempty(final.sources) && !isfile(joinpath(s.folder, "service.lock"))
    # A replacement can have the same start time down to the second.
    S.publish_status(s, w.now, "running")
    other = read(snapshot)
    on_exit[]()
    @test read(snapshot) == other
    S.mark_stopped(s.folder, s.started - Second(1), () -> w.now)
    @test read(snapshot) == other
    logs = joinpath(s.folder, "log"); rm(logs; recursive=true); write(logs, "in the way")                                                              # the log cannot be written
    state = joinpath(s.folder, "store", "state.json"); rm(state)
    @test_logs (:error,) match_mode = :any S.run_service(s; cycles=1, clock=() -> w.now, wait_until=t -> nothing); @test JSON.parse(read(joinpath(s.folder, S.STATUS_FILE), String)).state == "error" && isfile(state)
    # a log whose last line was cut off loses only this line, and an empty one gets its header
    path = joinpath(folder, "some", "log.csv"); S.append_lines(path, String[]; header="a,b"); @test !ispath(path); S.append_lines(path, ["1,2"]; header="a,b"); S.append_lines(path, ["3,4", "5,6"]; header="a,b"); @test read(path, String) == "a,b\n1,2\n3,4\n5,6\n"
    write(path, "a,b\n1,2\n3,"); S.append_lines(path, ["5,6"]; header="a,b"); @test readlines(path) == ["a,b", "1,2", "3,", "5,6"]; write(path, ""); S.append_lines(path, ["1,2"]; header="a,b"); @test read(path, String) == "a,b\n1,2\n"
    # an error of the folder is not taken for another service
    Sys.islinux() && @test_throws Base.IOError S.claim("/proc"; patience=2, age=0.2)
    # the lock of a service that has ended, from the time before the clock was set back; a lock that is renewed is respected
    date!(path, t) = (f = Base.Filesystem.open(path, Base.Filesystem.JL_O_RDWR); Base.Filesystem.futime(f, t, t); close(f)); left = joinpath(folder, "service.lock"); write(left, "999999999 elsewhere"); date!(left, time() + 3600)
    close(@test_logs (:warn,) match_mode = :any S.claim(folder; age=1, patience=8)); write(left, "999999999 elsewhere"); date!(left, time() + 3600); renewed = Timer(_ -> date!(left, time() + 3600), 0.2; interval=0.4)
    @test_throws ErrorException Base.CoreLogging.with_logger(() -> S.claim(folder; age=1, patience=5), Base.CoreLogging.NullLogger()); close(renewed)
end

@testset "the clock is set while the service runs" begin
    # The true time is `w.now`; the clock of the computer differs from it by what `changes` says, as (minutes after the start, difference from then on).
    function run_with_clock(changes; minutes=27)
        w = FakeFeeds.World(T0); clock() = w.now + last(filter(c -> T0 + Minute(first(c)) <= w.now, changes))[2]; made = []
        s = @test_logs (:error,) match_mode = :any S.Service(mktempdir(); model_folder=mktempdir(), parameter_file=PARAMETERS, request=FakeFeeds.request(w), time=clock())
        function wait_until(t)
            length(made) < s.issues && (push!(made, (time=w.now, product=published(s.folder), asked=copy(w.asked))); empty!(w.asked))
            w.now += clamp(t - clock(), Millisecond(1), Millisecond(1000S.LOOK_EVERY_S)); w.now >= T0 + Minute(minutes) && throw(InterruptException())
        end
        try S.run_service(s; clock, wait_until) catch e; e isa InterruptException || rethrow(); end
        return s, made
    end
    no_change = last(last(run_with_clock([(0, Hour(0))]))).product
    for (name, changes) in ("an hour ahead at the start" => [(0, Hour(1)), (8, Hour(0))], "a day back for a while" => [(0, Hour(0)), (7, -Day(1)), (13, Hour(0))],
                            "forty days ahead for a while" => [(0, Hour(0)), (7, Day(40)), (13, Hour(0))], "years back at the start" => [(0, -Day(2500)), (8, Hour(0))])
        @testset "$name" begin
            s, made = run_with_clock(changes); p = last(made).product; wrong = [m for m in made if any(contains("The clock of this computer"), m.product.remarks)]
            @test maximum(diff([m.time for m in made])) <= Minute(5) + Second(S.LOOK_EVERY_S) && 1 <= length(wrong) <= 3                                       # a forecast every five minutes of true time
            # All sources are asked for each. Only while the clock is far ahead do the stations look silent, and silent stations are asked less often.
            @test all(m -> count(contains("rtsw_mag"), m.asked) == 1 && (any(contains("geomag.usgs"), m.asked) || m in wrong && startswith(name, "forty")), made)
            @test DateTime(chop(p.issued)) == floor(last(made).time - S.ISSUE_DELAY, S.STEP) && p.remarks == no_change.remarks && sort(p.now.stations) == sort(no_change.now.stations)
            @test abs(p.now.value - no_change.now.value) < 0.5 && abs(p.now.standard_error - no_change.now.standard_error) < 0.2 && p.minutes_since_newest.field == 5       # nothing of the data is lost
            @test length(S.names_of(s.stores.stations)) >= 8 && all(name -> count(isfinite, S.series(s.stores.stations, name, 1, Date(T0) - Day(20), 20)) > 28_000, S.STATIONS)
            @test all(isfinite, S.series(s.stores.start, "start", 13, Date(T0) - Day(3), 3)) && all(<=(DateTime(chop(p.issued))), keys(s.past))
        end
    end
    a = S.AlertLevel(); t = DateTime(2026, 12, 1); storm(level, lowest) = (level=level, lowest=lowest, odds=zeros(4, 8)); S.raise!(a, t + Hour(1), storm(-60.0, -120.0))
    r = S.raise!(a, t, storm(-10.0, -20.0)); @test r.level == 3 && r.since <= S.iso(t) && S.raise!(a, t + Minute(55), storm(-10.0, -20.0)).level == 3 && S.raise!(a, t + Minute(60), storm(-10.0, -20.0)).level == 0      # an alert is not lost
    notice = (issued=S.iso(t + Hour(1)), class=3, chance=0.3, from=S.iso(t), to=S.iso(t + Day(1))); calm = [(odds=Dict("-100" => 0.0, "-200" => 0.0), from="", to="")]
    kept = S.add_notices([notice], t, calm); @test length(kept) == 1 && isempty(S.add_notices(kept, t + Hour(6), calm)) && length(S.add_notices(kept, t + Hour(5), calm)) == 1
end

@testset "failed single-cycle run and an expired request budget" begin
    t = DateTime(2019, 3, 1, 4)
    s = @test_logs (:error,) match_mode=:any S.Service(mktempdir(); model_folder=mktempdir(), parameter_file=PARAMETERS, request=FakeFeeds.request(FakeFeeds.World(t)), time=t)
    stale = joinpath(s.folder, S.PRODUCT_FILE)
    write(stale, "earlier product")
    delete!(s.sources, "solar wind")
    @test_logs (:error, r"cycle of the storm service failed") @test_throws KeyError S.run_service(s; cycles=1, fail_fast=true, clock=()->t)
    @test s.issues == 0 && JSON.parse(read(joinpath(s.folder, S.STATUS_FILE), String)).state == "error"
    @test read(stale, String) == "earlier product" && !isfile(joinpath(s.folder, "service.lock"))
    gate = Base.Event()
    s.outlook.task = Threads.@spawn wait(gate)
    try
        @test_logs (:error, r"cycle of the storm service failed") @test_throws KeyError S.run_service(s; cycles=1, fail_fast=true, clock=()->t)
        @test isfile(joinpath(s.folder, "service.lock")) && !istaskdone(s.outlook.task)
    finally
        notify(gate)
        wait(s.outlook.task)
    end
    @test timedwait(()->!isfile(joinpath(s.folder, "service.lock")), 5) == :ok
    calls = Ref(0)
    request(url, timeout) = (calls[] += 1; (200, "[]", t))
    @test_throws S.SourceError S.outlook_text(request)("DONKI"; stop=time()-1)
    @test calls[] == 0
end

@testset "all data silent" begin
    w = FakeFeeds.World(T0); s = new_service(mktempdir(), w); at(minutes) = (w.now = T0 + Minute(minutes); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)); gone(r) = r.status == "no forecast" && !haskey(r, :hours) && any(contains("known from the last 6 hours. There is no forecast"), r.remarks)
    r = at(0); @test length(r.hours) == 7 && r.minutes_since_newest.field == 5; w.fails = url -> "timeout"
    # the newest value is the wind of the five minutes that ended at 14:05 (their first minute had arrived); at 20:05 it is six hours old, and then five minutes more
    r = at(365); @test r.status == "reduced data" && length(r.hours) == 7 && r.minutes_since_newest.end_of_known_dst_hour == 365 && r.minutes_since_newest.field == 360 && !gone(r); @test gone(at(370))
    # the wind or the storm level alone is enough; the plasma data alone are not
    w.fails = url -> occursin("rtsw_wind", url) ? "" : "timeout"; @test gone(at(380)); w.fails = url -> occursin("rtsw", url) ? "" : "timeout"; r = at(385); @test r.status == "reduced data" && r.minutes_since_newest.field == 5 && any(contains("No estimate from the ground stations since"), r.remarks)
    w.fails = url -> ""; r = at(420); @test r.status in ("normal", "reduced data") && r.minutes_since_newest.field == 5
    # At 21:01 the minute at 21:00 has arrived. It belongs to the five-minute bin
    # ending at 21:05. At 03:20 the next day that bin is 375 minutes old.
    @test S.newest_time(s.stores.wind, "SOLAR1") == DateTime(2026, 12, 20, 21)
    w.fails = url -> occursin("rtsw", url) || occursin("sohoftp", url) ? "timeout" : ""
    r = at(800)
    @test r.status == "reduced data" && length(r.hours) == 7 && abs(r.now.value + 8) < 3
    @test r.minutes_since_newest.field == 375 && r.minutes_since_newest.index == 5
end
