# Faulty or silent stations and sources.
include("common.jl")

@testset "silent stations" begin
    # An hour-old station estimate and a final reading for that same hour can
    # differ appreciably. Check the actual history slot across midnight.
    hour = DateTime(2026, 12, 31, 23)
    data = S.Stores()
    S.store!(data.start, "start", hour, [fill(-36.0, 12); -37.0; 4.0])
    kept_hour = S.kept_start(data, hour + Minute(125))
    @test kept_hour.hour == hour && kept_hour.value == -37
    # At a full hour the input must survive a restart exactly. A difference
    # smaller than one millionth of a nanotesla can change a tree decision.
    store = S.Stores()
    estimate = merge(kept_hour, (value=1.599217268666969, sd=0.9874158721836607,
        index=[fill(-5.550738647751254, 12); fill(NaN, 12)]))
    current = S.storm_history(store, estimate.made, estimate)
    S.keep_start_value!(store, estimate)
    restored = S.storm_history(store, estimate.made, S.kept_start(store, estimate.made))
    @test isequal(current.history.dst, restored.history.dst)
    @test isequal(current.history.index, restored.history.index)
    @test current.known == restored.known
    @test current.history.dst[current.known.hour+1] == Float32(estimate.value)
    @test current.history.index[current.known.index] == Float32(estimate.index[1])
    @test current.known.level_error == Float32(estimate.sd)
    data.quick.values[hour] = (-81.0, hour + Minute(125))
    data.quick.received[hour] = hour + Minute(130)
    for (issue_age, receipt_age, expected) in ((124, 130, -37.0), (125, 129, -37.0),
                                               (125, 130, -81.0), (180, 180, -81.0))
        result = S.storm_history(data, hour + Minute(issue_age), kept_hour;
                                 received_by=hour + Minute(receipt_age))
        slot = Dates.value(hour - result.history.origin) ÷ 3_600_000
        @test result.known.hour == slot
        @test result.history.dst[slot+1] == expected
    end
    data.quick.values[hour + Hour(1)] = (-56.0, hour + Minute(185))
    later_hour = S.storm_history(data, hour + Minute(185), kept_hour)
    slot = Dates.value(hour - later_hour.history.origin) ÷ 3_600_000
    @test later_hour.known.hour == slot + 1
    @test later_hour.history.dst[slot+1:slot+2] == [-81.0, -56.0]

    # Dst falls from -8 to -98 nT between 8:20 and 12:20 although the wind is quiet; from 12:32 on nothing arrives from the stations any more
    begins = DateTime(2026, 12, 20, 8, 20); silent = DateTime(2026, 12, 20, 12, 31); level(t) = FakeFeeds.quiet(t) - 90 * clamp((t - begins) / Hour(4), 0, 1); stations(url) = occursin("geomag.usgs", url) || occursin("imag-data", url)
    since(r) = any(contains("No estimate from the ground stations since"), r.remarks); last_value(r) = any(contains("The last final quick-look value of Dst is carried forward"), r.remarks)
    for (also, all_silent) in ((url -> false, false), (url -> occursin("kyoto-dst", url) || occursin("dst_realtime", url), true))
        w = FakeFeeds.World(silent; dst=level); w.fails = url -> w.now > silent && (stations(url) || also(url)) ? "timeout" : ""; folder = mktempdir(); s = new_service(folder, w)
        at(minutes, service=s) = (w.now = silent + Minute(minutes); S.run_cycle!(service, floor(w.now, S.STEP); clock=() -> w.now)); r = [at(m) for m in (0, 40, 45, 90)]
        # for 40 minutes the nowcast goes on with the old minutes, then the last start value is kept; the level does not jump at this change
        @test all(x -> !since(x) && length(x.now.stations) >= 5, r[1:2]) && all(since, r[3:4]) && all(x -> x.now.standard_error === nothing && isempty(x.now.stations), r[3:4]) && !any(last_value, r)
        values_ = [x.now.value for x in r]; @test all(x -> -103 < x < -85, values_) && abs(values_[3] - values_[2]) < 1.5 && all(x -> x.alert.level == 2 && x.status == "reduced data", r[3:4])
        @test r[4].minutes_since_newest.index >= 90
        # the same after a restart: the start value of the last full hour is on disk
        again = new_service(folder, w); x = at(90, again); @test since(x) && abs(x.now.value - values_[end]) < 5
        # once the hour of the start value or a later one has a final quick-look value, that value counts; without one the start value is used up to its limit
        x = at(110); @test since(x) && x.minutes_since_newest.end_of_known_dst_hour == 80 && -100 < x.now.value < -80
        x = at(Dates.value(Minute(S.KEEP_START)) + 60); @test last_value(x) && !since(x) && (all_silent ? x.now.value > -30 : x.now.value < -70)
    end
    # an old start value widens the ranges: in quiet times, 90 minutes after the last minute of the stations and at the same moment with their data
    w = FakeFeeds.World(silent); s = new_service(mktempdir(), w); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); w.now += Minute(90); w.fails = url -> stations(url) ? "timeout" : ""; old = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
    w.fails = url -> ""; new = S.run_cycle!(new_service(mktempdir(), w), floor(w.now, S.STEP); clock=() -> w.now); width(x, k) = x.hours[k].high - x.hours[k].low
    @test old.minutes_since_newest.index >= 90 && new.minutes_since_newest.index <= 10 && width(old, 1) > 1.1width(new, 1) && all(k -> width(old, k) > width(new, k), 2:7)
    # a start value from later than the issue is not used: the clock was set back
    w = FakeFeeds.World(silent; dst=level); s = new_service(mktempdir(), w); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); kept = s.stores.last_start[]; @test kept.made == floor(silent, S.STEP) && S.kept_start(s.stores, kept.made + Minute(5)) === kept
    # At a later issue the last usable five-minute index is still the one ending
    # five minutes before the stored estimate, even though the wind can advance.
    for lag in (5, 95, 720)
        later = S.storm_history(s.stores, kept.made + Minute(lag), kept)
        @test later.history.origin + Minute(5later.known.index) == kept.made - Minute(5)
        @test later.known.field - later.known.index == lag ÷ 5
    end
    x = S.kept_start(s.stores, kept.made - Minute(5)); @test x !== kept && x.made == DateTime(2026, 12, 20, 12) && x.hour == DateTime(2026, 12, 20, 11) && isfinite(x.value) && all(isnan, x.index[13:24])
    @test S.kept_start(S.Stores(), silent) === nothing && S.kept_start(s.stores, kept.made + S.KEEP_START + Hour(2)) === nothing
end

@testset "one source at a time fails" begin
    for (part, trouble) in (("rtsw_mag", "status 500"), ("rtsw_wind", "cut"), ("kyoto-dst", "garbage"), ("geomag.usgs", "timeout"), ("imag-data", "status 503"), ("sohoftp", "status 404"))
        folder = mktempdir(); w = FakeFeeds.World(T0; fails=url -> occursin(part, url) ? trouble : ""); s = new_service(folder, w); r = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
        @test r.status in ("reduced data", "normal") && all(h -> isfinite(h.value) && h.low <= h.high, r.hours)
        @test count(x -> x.failures > 0, values(s.sources)) >= 1
    end
end

@testset "stations that contradict the quick-look values" begin
    # one station that jumps is recognized at once; when all stations of one service jump, the stated errors and the ranges grow until a final quick-look value shows who is right
    begins = DateTime(2026, 12, 20, 13, 30); usgs = ("HON", "SJG", "GUA", "TUC", "Dst4"); half(h) = (h.high - h.low) / 2
    run_with(who, minutes) = (w = FakeFeeds.World(begins + Minute(minutes); jump=(name, t) -> t >= begins && name in who ? -150.0 : 0.0); S.run_cycle!(new_service(mktempdir(), w), floor(w.now, S.STEP); clock=() -> w.now))
    r = run_with(("GUA",), 40); @test abs(r.now.value + 8) < 2 && r.now.standard_error < 2 && !("GUA" in r.now.stations) && !any(contains("uncertain"), r.remarks); usual = half(r.hours[1])
    @test r.status == "reduced data" && any(contains("The data of GUA are probably wrong and were left out"), r.remarks) && !any(contains("probably wrong"), run_with((), 40).remarks)
    r = run_with(usgs, 90); @test r.now.standard_error > 15 && any(contains("The present storm level is uncertain"), r.remarks) && all(h -> half(h) > 1.6 * r.now.standard_error, r.hours) && usual < 20
    @test r.hours[1].odds["-50"] < 0.95
    r = run_with(usgs, 160); @test abs(r.now.value + 8) < 2 && r.now.standard_error < 4 && issetequal(r.now.stations, ["GUI", "HYB", "KAK"]) && half(r.hours[1]) < 1.3usual && !any(contains("uncertain"), r.remarks)
    @test any(contains("The data of GUA, HON, SJG and TUC are probably wrong and were left out"), r.remarks) && r.hours[1].odds["-50"] < 0.05
end

@testset "another zero level of the quick-look values" begin
    # the World Data Center counts all shown values from a new level about once a month: here all of the last week are 12 nT higher from one hour to the next
    w = FakeFeeds.World(T0); s = new_service(mktempdir(), w); cycle(time) = (w.now = time; S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)); values_(r) = [h.value for h in r.hours]
    half(h) = (h.high - h.low) / 2; before = run_until!(s, w, T0 + Hour(3)); @test abs(before.now.value + 8) < 2 && all(<(4), abs.(values_(before) .+ 8))
    w.zero = t -> 12.0; r = cycle(T0 + Hour(3) + Minute(10)); @test abs(r.now.value - 4) < 2.5 && r.now.standard_error < 4 && all(<(5), abs.(values_(r) .- 4)) && !any(contains("uncertain"), r.remarks)      # taken over at once
    r = run_until!(s, w, T0 + Hour(8)); @test abs(r.now.value - 4) < 2 && all(<(4), abs.(values_(r) .- 4)) && all(isapprox.(half.(r.hours), half.(before.hours); rtol=0.25))
    # in September 2020 the shown values were about 30 nT too low for more than two weeks: this is no storm that decays
    w = FakeFeeds.World(T0; zero=t -> -30.0); r = S.run_cycle!(new_service(mktempdir(), w), floor(w.now, S.STEP); clock=() -> w.now)
    @test abs(r.now.value + 38) < 2.5 && r.hours[1].value < -35 && r.hours[7].value < -32 && all(h -> h.low < -38 < h.high, r.hours)
end

@testset "old plasma data, learned widths, alert and a pause" begin
    w = FakeFeeds.World(T0; bz=t -> t > T0 - Hour(2) ? -15.0 : 1.0, dst=t -> FakeFeeds.quiet(t) - 62 * clamp((t - (T0 - Hour(5))) / Hour(4), 0, 1), plasma=t -> t < T0 - Hour(1)); s = new_service(mktempdir(), w)
    cycle(collect=true) = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now, collect); own(r, k) = sqrt(((r.hours[k].high - r.hours[k].low) / 2 / 1.6448536)^2 - S.SF.old_level_error(r.minutes_since_newest.index / 60, 0)^2)
    r = cycle(); @test any(contains("The newest plasma data from L1 are"), r.remarks) && r.minutes_since_newest.plasma >= 50 && r.alert.level >= 2 && r.alert.since == r.issued
    s.control.log_width .= [0.5, -0.4, 0, 0, 0, 0, 0, 0]; q = cycle(false); @test all(isapprox(own(q, k), f * own(r, k); atol=0.1) for (k, f) in ((1, exp(0.5)), (2, exp(-0.4)), (3, 1), (7, 1)))
    w.now += Hour(3) + Minute(5); cycle(); @test all(h -> isfinite(S.step_values(s.stores.start, "start", floor(T0, Hour) + Hour(h))[13]), 0:2)       # the start values of the pause are filled in from the minutes of the stations
end

@testset "a station whose data move to another kind" begin
    # Güímar did so on 14 December 2026; the base value of the new kind is 229 nT higher, and both kinds were sent for two days
    kind(s, time) = S.kind_in_use(s.stores.stations, "GUI", time); asked(w) = count(contains("Code=GUI&samplesPerDay=minute&format=iaga2002&dataStartDate=2026-11-19&dataDuration=32&publicationState=adjusted"), w.asked)
    w = FakeFeeds.World(T0; gui_changes=T0 - Day(9)); s = new_service(mktempdir(), w); cycle() = (r = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); w.now += Minute(5); r)
    r = cycle(); @test !("GUI" in r.now.stations) && asked(w) == 0 && !any(x -> x.name == "minutes GUI-adjusted", S.listed_sources(s))
    r = cycle(); @test "GUI" in r.now.stations && abs(r.now.value + 8) < 2 && asked(w) == 1 && any(x -> x.name == "minutes GUI-adjusted", S.listed_sources(s))
    @test kind.(Ref(s), T0 .- [Day(12), Day(9) + Hour(1), Day(9) - Hour(1), Day(9) - Hour(4), Day(0)]) == ["GUI", "GUI", "GUI", "GUI-adjusted", "GUI-adjusted"]
    near = S.step_values(s.stores.stations, "GUI-adjusted", T0 - Day(9) - Minute(5))[1] - S.step_values(s.stores.stations, "GUI", T0 - Day(9) - Minute(5))[1]; @test near ≈ 229.27 atol = 0.02      # never mixed
    # the change happens while the service runs
    w = FakeFeeds.World(T0; gui_changes=T0 + Hour(1)); s = new_service(mktempdir(), w); r = run_until!(s, w, T0 + Hour(3) + Minute(50)); @test asked(w) == 0 && abs(r.now.value + 8) < 2
    r = run_until!(s, w, T0 + Hour(4) + Minute(20)); @test asked(w) in 1:2 && s.sources["minutes GUI-adjusted"].failures == 0      # twice when a busy computer needs longer than the time limit for the first answer
    @test !("GUI" in r.now.stations) && abs(r.now.value + 8) < 2 && kind(s, w.now) == "GUI-adjusted"
    w.now = T0 + Hour(14); r = cycle(); @test "GUI" in r.now.stations && abs(r.now.value + 8) < 2                                        # after twelve hours with a base value from two days of the new kind
    # the usual kind comes back: the longer series stays in use until the usual one reaches back as well
    x = S.DayStore(1, 1440); put!(name, from, to) = foreach(m -> S.store!(x, name, m, (1.0,)), from:Minute(1):to); put!("GUI-adjusted", T0 - Day(8), T0); put!("GUI", T0 - Hour(20), T0)
    @test S.kind_in_use(x, "GUI", T0) == "GUI-adjusted"; put!("GUI", T0 - Day(3), T0); @test S.kind_in_use(x, "GUI", T0) == "GUI" && S.kind_in_use(x, "GUI", T0 + Day(1)) == "GUI" && S.kind_in_use(x, "HON", T0) == "HON"
    put!("GUI-adjusted", T0, T0 + Hour(6)); @test S.kind_in_use(x, "GUI", T0 + Hour(6)) == "GUI-adjusted"
end
