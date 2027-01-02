# Downloads, the store on the disk, the reading of every source, and the comparison with the outcome.
include("common.jl")

@testset "downloads" begin
    calls = Ref(0); answers(list) = (url, timeout) -> (calls[] += 1; x = list[min(calls[], length(list))]; x isa Exception ? throw(x) : x)
    calls[] = 0; @test S.download("u"; pause=0, request=answers([ErrorException("no route"), (200, "a", S.NEVER)]))[1] == "a" && calls[] == 2
    calls[] = 0; @test_throws S.SourceError("HTTP status 404") S.download("u"; pause=0, request=answers([(404, "", S.NEVER)])); @test calls[] == 1          # asking again is useless
    calls[] = 0; @test_throws S.SourceError("HTTP status 503") S.download("u"; pause=0, request=answers([(503, "", S.NEVER)])); @test calls[] == 2
    calls[] = 0; @test S.download("u"; pause=0, complete=S.complete_json, request=answers([(200, "[1, 2", S.NEVER), (200, "[1, 2]\n", S.NEVER)]))[1] == "[1, 2]\n"
    calls[] = 0; @test S.download("u"; pause=0, complete=S.complete_json, request=answers([(200, "[1, 2]\0\0", S.NEVER)]))[1] == "[1, 2]" && calls[] == 1       # NOAA sometimes adds NUL bytes
    @test S.server_time(["Date" => "Tue, 22 Dec 2026 21:56:12 GMT", "Age" => "18"]) == DateTime(2026, 12, 22, 21, 56, 30)
    @test S.server_time(["content-type" => "text"]) == S.NEVER
    r = S.run_jobs([() -> 1, () -> error("bad"), () -> (sleep(20); 3)], 1.0)
    @test r[1] == 1 && r[2] isa ErrorException && r[3] isa S.SourceError
    s = S.Source("x", 300; when_silent=1800); @test S.due(s, T0)
    s.asked = T0; s.newest = T0; @test !S.due(s, T0 + Minute(4)) && S.due(s, T0 + Second(280))
    s.asked = T0 + Hour(13); @test !S.due(s, T0 + Hour(13) + Minute(6)) && S.due(s, T0 + Hour(13) + Minute(30))      # a silent source is asked less often
end

@testset "store" begin
    folder = mktempdir(); s = S.DayStore(2, 1440)
    S.store!(s, "A-b", DateTime(2026, 5, 1, 0, 0), (1.5, NaN)); S.store!(s, "A-b", DateTime(2026, 5, 2, 23, 59), (2.5, 3)); S.store!(s, "C", DateTime(2026, 5, 2), (4, 5))
    S.store!(s, "C", DateTime(2026, 5, 2), (NaN, NaN)); @test S.step_values(s, "C", DateTime(2026, 5, 2)) == [4, 5]                            # nothing new replaces nothing
    @test_throws DimensionMismatch S.store!(s, "C", DateTime(2026, 5, 2), (1,))
    S.save!(s, folder, Date(2026, 5, 1)); @test isempty(s.changed) && length(readdir(folder)) == 3
    r = S.load!(S.DayStore(2, 1440), folder, Date(2026, 5, 1)); @test isequal(r.days, s.days) && S.names_of(r) == ["A-b", "C"]
    @test S.newest_time(r, "A-b") == DateTime(2026, 5, 2, 23, 59) && S.newest_time(r, "nothing") == S.NEVER
    @test isequal(S.series(r, "A-b", 1, Date(2026, 4, 30), 3)[[1, 1441, 4320]], [NaN, 1.5, 2.5])
    path = joinpath(folder, "C_2026-05-02.f32"); bytes = read(path); bytes[10] ⊻= 0x01; write(path, bytes); write(joinpath(folder, "C_2026-05-01.f32"), bytes[1:100]); write(joinpath(folder, "A-b_2026-05-01.f32.part"), "x")
    r = @test_logs (:warn,) (:warn,) S.load!(S.DayStore(2, 1440), folder, Date(2026, 5, 1)); @test S.names_of(r) == ["A-b"]                          # damaged files are left out
    S.save!(s, folder, Date(2026, 5, 2)); @test !haskey(s.days, ("A-b", Date(2026, 5, 1))) && !isfile(joinpath(folder, "A-b_2026-05-01.f32"))         # old days go
    path = joinpath(folder, "x.json"); S.replace_file(io -> write(io, "old"), path); @test_throws ErrorException S.replace_file(io -> (write(io, "ne"); error("the disk is full")), path); @test read(path, String) == "old"      # replaced as a whole or not at all
end

@testset "wind history survives a restart and an advance of the clock" begin
    folder = mktempdir()
    w = FakeFeeds.World(T0)
    s = new_service(folder, w)
    today = Date(T0)
    # Keep the limit on daily file requests independent of the history on disk.
    @test S.days_to_fill(s, T0) == collect(today-Day(26):Day(1):today-Day(1))
    @test S.first_day(T0) == today - Day(61)
    for age in (0, S.STATION_DAYS, S.STATION_DAYS + 1, 61, 62, 63)
        at = T0 - Day(age)
        S.store!(s.stores.wind, "ACE", at, ntuple(i -> i + age, S.WIND_FIELDS))
        S.store!(s.stores.positions, "ACE", floor(at, Hour), (200.0, 3.0))
        S.store!(s.stores.stations, "HON", at, (10.0,))
    end
    S.keep!(s, T0)
    function ages(store, at)
        sort!([Dates.value(at - day) for (_, day) in keys(store.days)])
    end
    @test ages(s.stores.stations, today) == [0, S.STATION_DAYS]
    @test ages(s.stores.wind, today) == ages(s.stores.positions, today) == [0, S.STATION_DAYS, S.STATION_DAYS + 1, 61, 62]
    S.keep!(s, T0 + Day(365))
    again = new_service(folder, w)
    @test ages(again.stores.wind, today) == ages(again.stores.positions, today) == [0, S.STATION_DAYS, S.STATION_DAYS + 1, 61]
    @test ages(again.stores.stations, today) == [0]
    @test S.step_values(again.stores.wind, "ACE", T0 - Day(61))[1] == 62
    @test S.step_values(again.stores.positions, "ACE", floor(T0, Hour) - Day(61)) == [200.0, 3.0]
    @test length(S.days_to_fill(again, T0)) == 26
end

@testset "reading the sources" begin
    w = FakeFeeds.World(T0); wind = S.DayStore(S.WIND_FIELDS, 1440); field, plasma = FakeFeeds.noaa_field(w), FakeFeeds.noaa_plasma(w)
    newest, problem = S.store_wind!(wind, field, plasma, T0); @test newest == T0 - Minute(1) && problem == "" && S.names_of(wind) == ["ACE", "IMAP", "SOLAR1"]
    x = S.step_values(wind, "ACE", T0 - Minute(1)); @test x[2:3] ≈ collect(FakeFeeds.shown_field("ACE", w, T0 - Minute(1))) rtol = 1e-6
    @test S.step_values(wind, "IMAP", T0 - Minute(1))[2] ≈ sqrt(5) rtol = 1e-6
    @test x[6] ≈ 3.0 atol = 0.05
    @test x[8:10] == [1, 1, 1]
    later = FakeFeeds.World(T0 + Minute(5)); before = S.step_values(wind, "ACE", T0 - Minute(1))
    newest, problem = S.store_wind!(wind, FakeFeeds.noaa_field(later), S.SourceError("HTTP status 500"), later.now)                 # only the field arrives
    @test newest == T0 + Minute(4) && occursin("no plasma: HTTP status 500", problem) && S.step_values(wind, "ACE", T0 - Minute(1)) == before
    x = S.step_values(wind, "ACE", T0 + Minute(2)); @test isfinite(x[3]) && isnan(x[5]) && isnan(x[10])                             # not taken for a blinded plasma sensor
    @test_throws S.SourceError S.store_wind!(wind, S.SourceError("a"), S.SourceError("b"), T0)
    @test_throws Exception S.store_wind!(wind, "[]", "[]", T0)
    day = S.DayStore(S.WIND_FIELDS, 1440); S.store_ace_day!(day, Date(T0), FakeFeeds.ace_day(w, "/20261220_ace_mag_1m.txt"), FakeFeeds.ace_day(w, "/20261220_ace_swepam_1m.txt"), T0)
    @test S.step_values(day, "ACE", T0 - Minute(1))[1:7] ≈ before[1:7] rtol = 1e-5
    # the status with which the live feed passes a record on: 0 and 2 for the field, 0, 1 and 6 for the plasma
    row(minute, status, values) = "2026 12 20  $(lpad(minute, 4, '0'))   61395  $(60minute)    $status  $values\n"; statuses = (0, 1, 2, 3, 4, 6, 9); S.store_ace_day!(day, Date(T0) - Day(1), join(row(m, x, "2.0 1.0 -3.0 3.8 0.0 0.0") for (m, x) in enumerate(statuses)), join(row(m, x, "4.0 400.0 8.0e+04") for (m, x) in enumerate(statuses)), T0)
    flags(k) = [x for (m, x) in enumerate(statuses) if S.step_values(day, "ACE", DateTime(Date(T0)) - Day(1) + Minute(m))[k] == 1]; @test flags(8) == [0, 2] && flags(9) == [0, 1, 6]

    # fill values, here in records that are marked as good, neither count nor take the place of a value from the live feed
    S.store_ace_day!(wind, Date(T0), row(1300, 0, "-999.9 -999.9 -999.9 -999.9 0.0 0.0") * row(1301, 0, "2.0 1.0 -3.0 3.8 0.0 0.0"), row(1300, 0, "-9999.9 -9999.9 -1.00e+05") * row(1301, 1, "-9999.9 410.0 9.0e+04"), T0)
    x = S.step_values(wind, "ACE", DateTime(2026, 12, 20, 13)); @test x[2:3] ≈ collect(FakeFeeds.shown_field("ACE", w, DateTime(2026, 12, 20, 13))) rtol = 1e-6; @test 419 < x[5] < 421
    x = S.step_values(wind, "ACE", DateTime(2026, 12, 20, 13, 1)); @test x[3] == -3 && x[5] == 410 && isnan(x[6]) && x[7] == 90_000
    S.store_ace_day!(day, Date(T0) - Day(2), row(5, 0, "-999.9 -999.9 -999.9 -999.9 0.0 0.0"), row(5, 0, "-9999.9 -9999.9 -1.00e+05"), T0); r = S.sensor_records(day, "ACE", Date(T0) - Day(2), 1); @test r.plasma_sent[6] && !r.plasma_good[6] && isnan(r.v[6]) && isnan(r.bz[6])

    # a daily file fills the minutes before the installation; what the service has collected itself keeps its mark
    S.store_ace_day!(wind, Date(T0) - Day(1), FakeFeeds.ace_day(w, "/20261219_ace_mag_1m.txt"), FakeFeeds.ace_day(w, "/20261219_ace_swepam_1m.txt"), T0); kind(hour) = S.step_values(wind, "ACE", DateTime(2026, 12, 19, hour))[10]
    @test kind(10) == 3 && kind(15) == 1 && S.sensor_records(wind, "ACE", Date(T0) - Day(1), 1).plasma_sent[[601, 901]] == [true, true] && S.collected_since(wind, Date(T0)) == Date(T0) - Day(1)

    stations = S.DayStore(1, 1440); url(name) = S.station_url(name, T0 - Hour(2), T0)
    for name in ("HON", "HYB", S.DST4); S.store_minutes!(stations, name, name == "HYB" ? FakeFeeds.intermagnet(w, url(name)) : FakeFeeds.usgs(w, url(name)), T0); end
    @test S.newest_time(stations, "HON") == T0 - Minute(2) && S.newest_time(stations, "HYB") == T0 - Minute(13) && S.newest_time(stations, S.DST4) == DateTime(2026, 12, 20, 13, 49)       # 99999 is no value
    @test S.step_values(stations, "HYB", T0 - Hour(1))[1] ≈ FakeFeeds.station(w, "HYB", T0 - Hour(1)) atol = 0.01
    @test_throws S.SourceError S.store_minutes!(stations, "HON", """{"times": [], "values": []}""", T0)
    @test_throws S.SourceError S.store_minutes!(stations, "KAK", "The service is not available", T0)
    @test occursin("dataStartDate=2026-12-19&dataDuration=2&publicationState=reported&orientation=HDZF", S.station_url("GUI", T0 - Hour(20), T0)) && occursin("Code=GUI&", S.station_url("GUI-adjusted", T0, T0)) &&
          occursin("State=adjusted&orientation=HDZF", S.station_url("GUI-adjusted", T0, T0)) && occursin("State=adjusted&orientation=HDZF", S.station_url("KAK", T0, T0))

    quick = S.DstNow.QuickLookStore(); @test S.store_quick_look!(quick, FakeFeeds.quick_look(w), T0) == DateTime(2026, 12, 20, 13)
    @test S.final_value(quick, DateTime(2026, 12, 20, 11)) == round(FakeFeeds.quiet(DateTime(2026, 12, 20, 11, 30))) && isnan(S.final_value(quick, DateTime(2026, 12, 20, 12)))         # 121 minutes old: not final yet
    folder = mktempdir(); path = S.save_quick_look(quick, joinpath(folder, "q.csv"), Date(2026, 12, 15)); again = S.load_quick_look!(S.DstNow.QuickLookStore(), path); @test again.values == quick.values && length(again.values) == 24 * 5 + 14
end

@testset "independent storm feeds and malformed responses" begin
    t = DateTime(2019, 3, 1, 4)
    field = JSON.json([(time_tag=S.iso(t), source="ACE", bx_gsm=1, by_gsm=3, bz_gsm=-4, bt=5, overall_quality=0)])
    plasma = JSON.json([(time_tag=S.iso(t), source="ACE", proton_density=8.0, proton_speed=640.0, proton_temperature=80000, overall_quality=0)])
    for broken in ("<html>maintenance]", "[null]", "{}", "[]")
        w = S.DayStore(S.WIND_FIELDS, 1440)
        newest, problem = S.store_wind!(w, field, broken, t)
        v = S.step_values(w, "ACE", t)
        @test newest == t && occursin("no plasma", problem) && v[3] == -4 && isnan(v[5]) && isnan(v[10])
        w = S.DayStore(S.WIND_FIELDS, 1440)
        newest, problem = S.store_wind!(w, broken, plasma, t)
        v = S.step_values(w, "ACE", t)
        @test newest == S.NEVER && occursin("no magnetic field", problem) && isnan(v[3]) && v[5] == 640
        @test_throws S.SourceError S.store_wind!(w, broken, broken, t)
    end
    quick = S.DstNow.QuickLookStore()
    @test_throws S.SourceError S.store_quick_look!(quick, JSON.json([(time_tag=S.iso(t + Hour(1)), dst=-10)]), t)
    @test_throws S.SourceError S.store_quick_look!(quick, JSON.json([(time_tag=S.iso(t), dst=9999)]), t)
    @test_throws S.SourceError S.store_quick_look!(quick, JSON.json([(time_tag=S.iso(t), dst=-999)]), t)
    @test_throws S.SourceError S.store_quick_look!(quick, JSON.json([(time_tag=S.iso(t), dst=true)]), t)
    @test S.store_quick_look!(quick, JSON.json([nothing, (time_tag=S.iso(t - Hour(1)), dst=-20), (time_tag=S.iso(t), dst=9999)]), t) == t - Hour(1)
    @test collect(keys(quick.values)) == [t - Hour(1)]
    w = S.DayStore(S.WIND_FIELDS, 1440)
    S.store_wind!(w, replace(field, "\"bz_gsm\":-4" => "\"bz_gsm\":true"), plasma, t)
    @test isnan(S.step_values(w, "ACE", t)[3])
    logs, store = mktempdir(), mktempdir()
    S.record_catalogue(logs, store, t, Dict("analyses"=>"[]", "simulations"=>""))
    @test isempty(S.recorded_catalogue(logs, "analyses", t)) && isempty(S.recorded_catalogue(logs, "simulations", t))
    S.record_catalogue(logs, store, t + Hour(1), Dict("analyses"=>"[{\"speed\":500}]"))
    @test only(S.recorded_catalogue(logs, "analyses", t + Hour(1))).speed == 500 && !still_open(logs)
end

@testset "late quick-look receipt across restart" begin
    t = DateTime(2019, 3, 1, 4)
    q = S.DstNow.QuickLookStore()
    S.DstNow.update!(q, t + Hour(6), [t, t + Hour(1)], [-42.0, -10.0])
    @test q.values[t] == (-42.0, t + Minute(155)) && S.receipt_time(q, t) == t + Hour(6)
    path = S.save_quick_look(q, joinpath(mktempdir(), "q.csv"), Date(t))
    reopened = S.load_quick_look!(S.DstNow.QuickLookStore(), path)
    @test reopened.values == q.values && S.receipt_time(reopened, t) == t + Hour(6)
    @test isnan(S.final_value(reopened, t, t + Hour(5))) && S.final_value(reopened, t, t + Hour(6)) == -42
    S.save_quick_look(reopened, path, Date(t) + Day(1))
    @test isempty(reopened.values) && isempty(reopened.received)
    write(path, "hour,dst_nt,received\n$t,-15.0,$(t + Minute(125))\n")
    old = S.load_quick_look!(S.DstNow.QuickLookStore(), path)
    @test S.receipt_time(old,t) == t + Minute(125) && S.final_value(old,t) == -15
end

@testset "quick-look values that may still change" begin
    # Hold the receipt cutoff fixed. Both observations predate the issue, only the second has matured.
    decision = DateTime(2019, 3, 1, 14)
    h0 = decision - Hour(3)
    boundary = S.Stores()
    for delay in (124, 125)
        boundary.quick.values[h0] = (-61.0, h0 + Minute(delay))
        tested = S.storm_history(boundary, decision, nothing)
        hour0 = Dates.value(h0 - tested.history.origin) ÷ 3_600_000
        if delay == 124
            @test isnan(tested.history.dst[hour0+1]) && tested.known.hour == S.SF.NO_HOUR
        else
            @test tested.history.dst[hour0+1] == -61.0 && tested.known.hour == hour0
        end
    end
    # a value counts when it was seen at least 125 minutes after the beginning of its hour; the two newest ones were last seen a minute earlier than that
    issue = DateTime(2026, 12, 20, 14); stores = S.Stores(); for h in 1:30; t = issue - Hour(h); stores.quick.values[t] = h <= 2 ? (-60.0, t + Minute(124)) : (-10.0, t + Minute(125)); end
    d = S.storm_history(stores, issue, nothing); n = Dates.value(issue - d.history.origin) ÷ 3_600_000; @test all(isnan, d.history.dst[n-1:n]) && all(==(-10), d.history.dst[n-29:n-2]) && d.known.hour == n - 3
end

@testset "comparison with the outcome" begin
    t = DateTime(2026, 12, 1, 6); past = Dict(t => S.PastForecast(t, -10.0, fill(-20.0, 8), fill(-30.0, 8), fill(-12.0, 8), fill(false, 8))); control = SF.RangeControl(); quick = S.DstNow.QuickLookStore()
    S.DstNow.update!(quick, t + Minute(180), [t, t + Hour(1)], [-15.0, -40.0]); new = S.compare!(past, control, quick, t + Minute(180))
    @test [(c.target, c.outcome) for c in new] == [(1, -15.0)] && isempty(S.compare!(past, control, quick, t + Minute(185)))                        # the second hour is not final, the first counts once
    w = SF.range_widths(control); @test w[1] < 1 && all(==(1), w[2:8])
    S.DstNow.update!(quick, t + Hour(12), [t + Hour(k) for k in 0:8], [-15.0, -40.0, -20, -20, -20, -20, -20, -20, -20]); new = S.compare!(past, control, quick, t + Hour(12))
    @test length(new) == 7 && new[end].target == 8 && new[end].outcome == -40 && isempty(past) && SF.range_widths(control)[2] > 1
    score = S.running_score([S.Comparison(t, 1, -20, -30, -12, -10, -15); new], t + Day(1)); @test score[1].forecasts == 1 && score[1].rms_error_nt == 5 && score[1].rms_error_of_constant_level_nt == 5 && score[1].share_in_range == 1 && score[2].share_in_range == 0
    folder = mktempdir(); S.append_comparisons(folder, new); @test isequal(S.load_comparisons(folder, t + Day(1)), new) && isempty(S.load_comparisons(folder, t + Day(31)))
    past[t] = S.PastForecast(t, -10.0, fill(-20.0, 8), fill(-30.0, 8), fill(-12.0, 8), fill(false, 8)); alert = S.AlertLevel(0.2, [(t, -51.5, (0.5, 0.1, 0.0))], 2, t); path = S.save_state(joinpath(folder, "state.json"), control, past, alert); c, q, a = S.load_state(path)
    @test c.log_width == control.log_width && q[t].low == past[t].low && a.recent == alert.recent && (a.level, a.since, a.watch_chance) == (2, t, 0.2)
    write(path, "{\"log_width\": [0.1"); c, q, a = @test_logs (:warn,) S.load_state(path); @test isempty(q) && all(==(1), SF.range_widths(c)) && isempty(a.recent)
    S.compare!(past, control, quick, t + Day(6)); @test isempty(past)
end

@testset "score continuity over February, repeated rows and a clock correction" begin
    t = DateTime(2019, 3, 1, 4)
    logs = mktempdir()
    sample(issued, y=-15) = S.Comparison(issued, 1, -20, -30, -12, -10, y)
    S.append_comparisons(logs, [sample(t - Day(31)), sample(t - Day(30)), sample(t - Day(29)), sample(t - Day(2), -50),
        sample(t - Day(2)), sample(t + Day(2)), sample(t - Hour(1)), sample(t - Hour(5), NaN)])
    score = S.load_comparisons(logs, t)
    @test sort([c.issued for c in score]) == [t - Day(30), t - Day(29), t - Day(2)]
    @test all(c -> c.outcome == -15, score)
    @test S.running_score(score, t)[1].rms_error_nt == 5
    @test S.running_score(score, t + Minute(1))[1].forecasts == 2

    stores = S.Stores(); q = stores.quick; older = t - Hour(1)
    S.DstNow.update!(q, t + Hour(5), [older, t, t + Hour(2)], [-25.0, -35.0, -45.0])
    past = Dict(older => S.PastForecast(older, -8, fill(-8.0,8), fill(-20.0,8), zeros(8), fill(false,8)))
    control = SF.RangeControl()
    @test isempty(S.compare!(past, control, q, t)) && all(iszero, control.log_width)
    @test S.storm_history(stores, t, nothing).known.hour == SF.NO_HOUR
    @test isempty(S.compare!(past, control, q, older + Minute(124)))
    @test isempty(S.compare!(past, control, q, older + Minute(125))) # mature but received after that time
    q.values[older] = (-25.0, older + Minute(125))
    delete!(q.received, older)
    @test isempty(S.compare!(past, control, q, older + Minute(124)))
    @test only(S.compare!(past, control, q, older + Minute(125))).outcome == -25
    @test S.storm_history(stores, older + Minute(125), nothing).known.hour >= 0
    @test isempty(S.compare!(past, control, q, t + Day(6))) && isempty(past)

    m = S.DayStore(2, 1440)
    S.store!(m, "FRD", t + Hour(1), (100, -100))
    S.store!(m, "CMO", t - Minute(2), (100, -100))
    S.store!(m, "CMO", t + Day(1), (80, -80))
    @test S.series_in_use(m, t) == Dict("CMO" => "CMO")
    @test S.newest_time(m, "CMO"; through=t) == t - Minute(2)
    @test S.newest_time(m, "CMO") == t + Day(1)
    @test isempty(S.series_in_use(m, t + Minute(28)))
end

@testset "alert level" begin
    @test S.storm_class.((-29.9, -30, -50, -99.9, -100, -200, -900)) == (0, 1, 2, 2, 3, 4, 4)
    like(level, lowest, chances...) = (level=level, lowest=lowest, odds=[zeros(4, 7) [chances...; zeros(4 - length(chances))]])
    a = S.AlertLevel(); t = DateTime(2026, 12, 1); step(minutes, values...) = S.raise!(a, t + Minute(minutes), values == () ? nothing : like(values...))
    @test step(0) === nothing
    r = step(5, -10.0, -28.0, 0.19, 0.01); @test (r.level, r.name, r.watch_level, r.lowest_nt, r.watch_chance, r.watch_nt) == (0, "quiet", 0, -28.0, nothing, nothing)
    r = step(10, -12.0, -52.0, 0.55, 0.21, 0.19); @test (r.level, r.since, r.watch_level, r.watch_name, r.watch_chance, r.watch_nt) == (2, "2026-12-01T00:10:00Z", 3, "intense storm", 0.21, -100.0)   # up at once
    r = step(15, -12.0, -20.0, 0.30, 0.02); @test (r.level, r.watch_level, r.lowest_nt, r.since, r.watch_chance) == (2, 3, -52.0, "2026-12-01T00:10:00Z", 0.21)                # and held
    r = step(65, -12.0, -20.0, 0.22, 0.02); @test (r.level, r.watch_level) == (2, 3)
    r = step(70, -12.0, -20.0, 0.10, 0.02); @test (r.level, r.watch_level, r.since, r.watch_chance) == (0, 2, "2026-12-01T01:10:00Z", 0.3)                                       # until no forecast of the last hour has reached it
    @test step(75).level == 0 && step(200) === nothing                                                                                                  # without forecasts the level is unknown after an hour
    r = step(300, -120.0, -90.0, 1.0, 1.0, 0.1); @test (r.level, r.since, r.watch_level, r.watch_chance) == (3, "2026-12-01T05:00:00Z", 3, nothing)              # the present level counts too
    early = S.AlertLevel(0.05); @test S.raise!(early, t, like(-10.0, -20.0, 0.06)).watch_level == 2 && S.raise!(S.AlertLevel(), t, like(-10.0, -20.0, 0.06)).watch_level == 0
    @test_throws ArgumentError S.AlertLevel(0.0)
end

@testset "direction of the field of ACE" begin
    w = FakeFeeds.World(T0; bz=t -> -6 + 4sinpi(Dates.value(t - T0) / 3.7e7)); today = Date(T0); first = S.first_day(T0); stores = S.Stores(); true_bz(t) = w.bz(t) + FakeFeeds.wobble(t, 1)
    for d in 0:S.HISTORY_DAYS-1; day = today - Day(d); S.store_ace_day!(stores.wind, day, FakeFeeds.ace_day(w, "/$(Dates.format(day, "yyyymmdd"))_ace_mag_1m.txt"), FakeFeeds.ace_day(w, "/$(Dates.format(day, "yyyymmdd"))_ace_swepam_1m.txt"), T0); end
    bins = 288(S.HISTORY_DAYS - 1) + Dates.value(T0 - DateTime(today)) ÷ 300_000; expected = [sum(true_bz(DateTime(first) + Minute(5j - k)) for k in 1:5) / 5 for j in 1:bins]
    rest(s) = (x = S.wind_series(s, T0)[1]; (bz=x.bz[1:bins] .- expected, by=x.by[1:bins] .- sqrt(5)))
    # without a position only the mean of three degrees is taken off: at the end six degrees of the turn stay
    r = rest(stores); @test maximum(abs, r.bz) > 0.2 && isapprox(r.by[end], sind(6) * expected[end] + (cosd(6) - 1) * sqrt(5), atol=0.01)
    # A single position feed covers the most recent month. Until older
    # positions accumulate the service must use the first available latitude.
    S.store_positions!(stores.positions, FakeFeeds.positions(w), T0)
    oldest = ceil(T0 - Day(30), Hour)
    prior = Dates.value(oldest - DateTime(first)) ÷ 300_000
    available = S.latitudes(stores.positions, "ACE", first, S.HISTORY_DAYS)
    @test prior > 0 && all(==(available[prior+1]), available[1:prior])
    @test isapprox(available[1], FakeFeeds.ace_latitude(oldest); atol=1e-5)
    partial = rest(stores)
    @test maximum(abs, partial.bz[prior+1:end]) < 0.005 && maximum(abs, partial.by[prior+1:end]) < 0.005
    # Exercise the full span, as after the service has saved the positions for two months.
    S.store_positions!(stores.positions, FakeFeeds.positions(w; since=DateTime(first)), T0)
    @test haskey(stores.positions.days, ("ACE", first))
    r = rest(stores); @test maximum(abs, r.bz) < 0.005 && maximum(abs, r.by) < 0.005
    # the positions of the last fifteen days are missing: the last known latitude goes on, and at the end 0.7 degrees of the turn stay
    for d in 0:14; delete!(stores.positions.days, ("ACE", today - Day(d))); end
    left = FakeFeeds.ace_latitude(T0) - FakeFeeds.ace_latitude(DateTime(today) - Day(14) - Hour(1)); r = rest(stores)
    @test 0.7 < left < 0.75 && isapprox(r.bz[end], -sind(left) * sqrt(5); atol=0.003) && maximum(abs, r.bz[1:288(S.HISTORY_DAYS-15)]) < 0.005
    # they are known only since yesterday
    for d in 1:S.HISTORY_DAYS; delete!(stores.positions.days, ("ACE", today - Day(d))); end
    S.store_positions!(stores.positions, FakeFeeds.positions(w), T0); for d in 2:30; delete!(stores.positions.days, ("ACE", today - Day(d))); end
    x = S.latitudes(stores.positions, "ACE", first, S.HISTORY_DAYS); @test all(isfinite, x) && all(==(x[1]), x[1:288(S.HISTORY_DAYS-2)]) && isapprox(x[end], 6; atol=0.01)
    @test all(isnan, S.latitudes(stores.positions, "WIND", first, S.HISTORY_DAYS))
end

@testset "choice between the spacecraft" begin
    # 25 days of records: a field that turns slowly, 400 km/s
    today = Date(T0); issue = floor(T0, S.STEP); parameters = S.DstNow.load_parameters(PARAMETERS)
    function records(day, angle, from, kind)
        x = fill(NaN32, S.WIND_FIELDS, 1440); last = day == today ? S.step_of(S.DayStore(1, 1440), T0) - 1 : 1440
        for m in from:last; t = 1440Dates.value(day - today) + m; z = cis(deg2rad(angle)) * (4cis(t / 300) + 0.2cos(1.7t)); x[:, m] .= (1, imag(z), real(z), hypot(1, abs(z)), 400 + sin(0.7t), 5 + 0.1sin(0.3t), 8e4, 1, 1, kind); end
        return x
    end
    # name => (first day before today, angle); the days before the installation come from daily files
    filled(craft...; installed=25) = (stores = S.Stores(); foreach(((name, (days, angle)),) -> foreach(d -> stores.wind.days[(name, today - Day(d))] = records(today - Day(d), angle, d == 1 && days == 1 ? 1100 : 1, d <= installed ? 1 : 3), 0:days), craft); stores)
    # SOLAR1 has covered ten of the last twenty complete days today, but only
    # nine yesterday. Its promotion today must leave yesterday's inputs intact.
    crossed = filled("ACE" => (25, 0), "SOLAR1" => (10, 0))
    previous, prevnames = S.wind_series(crossed, issue - Day(1))
    current, names = S.wind_series(crossed, issue)
    earlier = 288 * (S.HISTORY_DAYS - 1) + 120
    yesterday = earlier - 288
    @test previous.field_from[earlier] == findfirst(==("ACE"), prevnames)
    @test current.field_from[yesterday] == findfirst(==("ACE"), names)
    @test names[current.plasma_from[yesterday]] == "ACE"
    @test current.field_from[earlier] == SF.SEVERAL_SPACECRAFT
    @test names[current.plasma_from[earlier]] == "SOLAR1"
    @test all(k -> isequal(getfield(current, k)[yesterday], getfield(previous, k)[earlier]), (:bx, :by, :bz, :v, :n, :t))
    # IMAP normally supplies the density. Five high-flux days in the last
    # ten move its median out of range today. Coverage did not change.
    drift = filled("ACE" => (25, 0), "IMAP" => (25, 0))
    for d in 0:5
        drift.wind.days[("IMAP", today - Day(d))][6, :] .*= 2.8
    end
    shared, sources = S.wind_series(drift, issue)
    @test shared.density_from[yesterday] == findfirst(==("IMAP"), sources)
    @test shared.density_from[earlier] == SF.SEVERAL_SPACECRAFT
    function with(craft...; installed=25)
        stores = filled(craft...; installed); w, names = S.wind_series(stores, issue); j = findlast(>(0), w.field_from); made = S.make_forecast(SF.equation_only_model(), parameters, stores, issue)
        return (field=w.field_from[j] == SF.SEVERAL_SPACECRAFT ? "mean" : names[w.field_from[j]], plasma=names[w.plasma_from[j]], order=S.spacecraft_in_order((; wind=w, names)), doubt=w.in_doubt, remarks=S.remarks(made, String[]))
    end
    r = with("ACE" => (25, 0), "IMAP" => (25, 0), "SOLAR1" => (25, 0)); @test r.field == "mean" && r.plasma == "SOLAR1" && r.order == (field=["SOLAR1", "IMAP", "ACE"], plasma=["SOLAR1", "IMAP", "ACE"]) && isempty(r.doubt)
    # A full five-minute bin on one spacecraft. At 300 km/s the slow-wind temperature
    # cutoff is 52,920 K on ACE and 74,088 K on SOLAR1. Vary density to exclude a stuck sensor.
    for (name, kelvin, expected) in (("ACE", 40000, 300.0), ("IMAP", 40000, 307.5), ("SOLAR1", 65000, 307.5), ("ACE", 65000, NaN))
        sample = filled(name => (1, 0))
        for a in values(sample.wind.days)
            a[5, :] .= 300; a[7, :] .= kelvin
        end
        v = first(S.wind_series(sample, issue)).v[288(S.HISTORY_DAYS - 1) + 150]
        @test isnan(expected) ? isnan(v) : v ≈ expected
    end
    # back after a long silence: it fills gaps only; but in a new installation, where only ACE has a past, it counts at once
    r = with("ACE" => (25, 0), "IMAP" => (25, 0), "SOLAR1" => (5, 0)); @test r.field == "mean" && r.plasma == "IMAP" && r.order.field == ["IMAP", "ACE", "SOLAR1"]
    r = with("ACE" => (25, 0), "IMAP" => (1, 0), "SOLAR1" => (1, 0); installed=1); @test r.field == "mean" && r.plasma == "SOLAR1"
    r = with("ACE" => (25, 0), "IMAP" => (4, 0), "SOLAR1" => (4, 0); installed=4); @test r.field == "mean" && r.plasma == "SOLAR1"
    # the only other spacecraft comes back after weeks of silence: this is no new installation
    r = with("ACE" => (25, 0), "SOLAR1" => (3, 0)); @test r.field == "ACE" && r.plasma == "ACE" && r.order.field == ["ACE", "SOLAR1"]
    r = with("ACE" => (25, 0), "SOLAR1" => (3, 0); installed=3); @test r.field == "mean" && r.plasma == "SOLAR1"
    # a field with a wrong direction: found by the majority; with two spacecraft the preferred one is used, and the operator is told
    contradiction(r) = any(contains("points in another direction"), r.remarks)
    r = with("ACE" => (25, 0), "IMAP" => (25, 0), "SOLAR1" => (25, 90)); @test r.field == "mean" && r.plasma == "SOLAR1" && r.order.field == ["IMAP", "ACE"] && isempty(r.doubt) && !contradiction(r)
    r = with("ACE" => (25, 90), "SOLAR1" => (25, 0)); @test r.field == "SOLAR1" && r.doubt == ["ACE"] && r.order.field == ["SOLAR1"] && contradiction(r)
    r = with("ACE" => (25, 90), "IMAP" => (25, 0), "SOLAR1" => (25, 0)); @test r.field == "mean" && isempty(r.doubt) && r.order.field == ["SOLAR1", "IMAP"] && !contradiction(r)
    r = with("ACE" => (25, 20), "SOLAR1" => (25, 0)); @test r.field == "mean" && isempty(r.doubt) && !contradiction(r)
    # the direction becomes wrong an hour ago: 10 nT to the north instead of the south. A third spacecraft decides; without one the mean stays in use, and the operator is told after half an hour
    function reversed(name, minutes, others...)
        stores = filled((c => (25, 0) for c in (name, others...))...); last = S.step_of(stores.wind, T0) - 1; k = last-119:last
        for c in (name, others...); d = stores.wind.days[(c, today)]; d[3, k] .= -10 .+ 1e-4 .* (k .- first(k)); d[2, k] .= 0; d[4, k] .= 10.1; c == name && (d[3, last-minutes+1:last] .*= -1); end
        w, names = S.wind_series(stores, issue); made = S.make_forecast(SF.equation_only_model(), parameters, stores, issue)
        return (bz=w.bz[findlast(>(0), w.field_from)], order=S.spacecraft_in_order((; wind=w, names)).field, remarks=filter(contains("contradicted each other"), S.remarks(made, String[])))
    end
    r = reversed("SOLAR1", 60, "ACE", "IMAP"); @test r.bz < -9 && r.order == ["IMAP", "ACE", "SOLAR1"] && isempty(r.remarks)
    r = reversed("SOLAR1", 60, "ACE"); @test -5.2 < r.bz < -4.7 && only(r.remarks) == "The magnetic fields at ACE and SOLAR1 have contradicted each other for 50 minutes, and nothing shows which one is right. The forecast uses their mean."
    @test isempty(reversed("SOLAR1", 35, "ACE").remarks) && length(reversed("SOLAR1", 40, "ACE").remarks) == 1
    @test S.collected_since(S.DayStore(S.WIND_FIELDS, 1440), today) == today
    # what is said about a time does not change when later data arrive. From 12:00 on SOLAR1 shows 24% more speed. The two others agree with each other, and from 12:40 to 12:45 the mean of the last hour differs from theirs by more than 15% for the first time
    all_data, early = (filled("ACE" => (25, 0), "IMAP" => (25, 0), "SOLAR1" => (25, 0)) for _ in 1:2); foreach(s -> s.wind.days[("SOLAR1", today)][5, 721:end] .*= 1.24, (all_data, early))
    foreach(name -> early.wind.days[(name, today)][:, 761:end] .= NaN32, ("ACE", "IMAP", "SOLAR1")); j = 288(S.HISTORY_DAYS - 1) + 152
    (a, names), (b, _) = S.wind_series(early, DateTime(today) + Minute(760)), S.wind_series(all_data, issue); @test all(k -> isequal(getfield(a, k)[1:j], getfield(b, k)[1:j]), (:bz, :v, :n, :t, :field_from, :plasma_from, :density_from))
    @test names[b.plasma_from[j]] == "SOLAR1" && b.v[j] > 490 && names[b.plasma_from[j+1]] == "IMAP"
end

@testset "missed requests stay due and go first in the next cycle" begin
    w = FakeFeeds.World(T0); s = new_service(mktempdir(), w)
    a, b = S.Source("a", 600), S.Source("b", 600)
    asked = String[]
    job(x) = () -> (push!(asked, x.name); () -> T0)
    jobs = [a => job(a), b => job(b)]
    S.collect_data!(s, T0; jobs, limit=0, at_once=1)
    @test isempty(asked)
    for x in (a, b)
        @test x.asked == S.NEVER && x.failures == 0 && S.due(x, T0 + Minute(5))
        @test occursin("not asked", x.problem)
    end
    a.asked = T0; a.failures = 1
    S.collect_data!(s, T0 + Minute(10); jobs, limit=10, at_once=1)
    @test asked == ["b", "a"]
    @test all(x -> x.asked == T0 + Minute(10) && x.failures == 0 && isempty(x.problem), (a, b))
    # A request under way counts as failed. A request still in the queue was never sent.
    delayed = Channel{Nothing}(1); done = Channel{Nothing}(1)
    slow = () -> (take!(delayed); put!(done, nothing); () -> T0 + Minute(20))
    jobs2 = [a => slow, b => job(b)]
    S.collect_data!(s, T0 + Minute(20); jobs=jobs2, limit=1, at_once=1)
    put!(delayed, nothing)
    @test timedwait(() -> isready(done), 5) == :ok
    @test a.asked == T0 + Minute(20) && a.failures == 1 && a.newest == T0
    @test b.asked == T0 + Minute(10) && b.failures == 0 && occursin("not asked", b.problem)
    @test asked == ["b", "a"]
end

@testset "reject misaligned minute arrays before writing any station value" begin
    times = [S.iso(T0 - Minute(2)), S.iso(T0 - Minute(1))]
    xy(x, y) = JSON.json((; times, values=[(id="X", values=x), (id="Y", values=y)]))
    g = S.DayStore(2, 1440); h = S.DayStore(1, 1440)
    @test_throws S.SourceError S.store_field!(g, "SIT", xy([12], [14, 16]), T0)
    @test_throws S.SourceError S.store_field!(g, "SIT", xy([12, 13], [14, 16, 18]), T0)
    @test S.newest_time(g, "SIT") == S.NEVER
    for v in ([5], [5, 6, 7])
        text = JSON.json((; times, values=[(id="H", values=v)]))
        @test_throws S.SourceError S.store_minutes!(h, "HON", text, T0)
    end
    @test S.newest_time(h, "HON") == S.NEVER
    @test S.store_field!(g, "SIT", xy([12, 13], [14, 16]), T0) == T0 - Minute(1)
end
