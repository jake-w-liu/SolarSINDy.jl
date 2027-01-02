# Limits for the rate of change of the ground field.
include("common.jl")

@testset "ground: reading, inputs and the first forecast" begin
    w = FakeFeeds.World(T0; sends=(name, kind, t) -> !(name == "SIT" && t == T0 - Minute(9))); folder = mktempdir(); s = new_service(folder, w; ground_file=GROUND_MODEL); g = s.ground
    minutes = S.DayStore(2, 1440); url = S.field_url("SIT", T0 - Hour(1), T0); text = FakeFeeds.field_minutes(w, url); @test S.store_field!(minutes, "SIT", text, T0) == T0 - Minute(3)
    @test S.step_values(minutes, "SIT", T0 - Minute(3)) == 100 * [20_000 + 6isodd(Dates.value(T0 - Minute(3) - DateTime(2026)) ÷ 60_000), 3_000] && all(isnan, S.step_values(minutes, "SIT", T0 - Minute(9)))
    @test S.store_field!(S.DayStore(2, 1440), "SIT", text, T0 - Minute(30)) == T0 - Minute(30)                                          # nothing from the future
    @test_throws S.SourceError S.store_field!(minutes, "SIT", FakeFeeds.usgs(w, S.usgs_url("TUC", T0 - Hour(1), T0)), T0); @test_throws S.SourceError S.store_field!(minutes, "SIT", "{}", T0)
    places = S.DayStore(2, 24); @test S.store_positions!(places, FakeFeeds.positions(w), T0) == DateTime(2026, 12, 20, 14) && S.distances(places)["SOLAR1"] ≈ 214 && S.distances(places)["ACE"] ≈ 240
    @test_throws S.SourceError S.store_positions!(places, """[{"time_tag":"2026-12-20T14:00:00","source":"ACE","x_gse":1000,"y_gse":0,"z_gse":0}]""", T0); @test S.distances(places)["ACE"] ≈ 240

    S.run_cycle!(s, floor(T0, S.STEP); clock=() -> T0); p = JSON.parse(read(joinpath(folder, S.GROUND_FILE), String)); issue = T0 - Minute(2)     # the newest minute is 13:58
    @test p.status == "normal" && isempty(p.remarks) && p.issued == p.from == S.iso(issue) && p.to == S.iso(issue + Minute(30)) && p.valid_until == S.iso(T0 + Minute(15)) && !p.shock_ahead
    order = [String(x.station) for x in p.stations]; @test length(order) == 14 && Set(order[1:4]) == Set(["BRW", "DED", "CMO", "SIT"]) && order[12:14] == ["SJG", "HON", "GUA"]        # from the auroral zone to the equator
    station(name) = only(x for x in p.stations if x.station == name); @test station("CMO").last_30_minutes == 6 && station("BOU").last_30_minutes ≈ 0.4 && station("BOU").minutes_since_newest == 1 && station("BOU").data == "adjusted"
    @test length(station("BOU").five_minute_maxima) == 72 && all(≈(0.4), station("BOU").five_minute_maxima) && p.picture.from == S.iso(issue - Hour(6)) && p.wind.spacecraft == "SOLAR1" && p.wind.minutes_since_newest == 5

    # The same forecast from arrays that are made by hand and not by way of the store.
    start = issue - Minute(1560); times = start:Minute(1):issue-Minute(1); two(name) = (x = [FakeFeeds.north_east(w, name, "adjusted", t) for t in times]; (first.(x), last.(x))); field = Dict(name => two(name) for name in S.GroundRate.STATIONS)
    gap = findfirst(==(T0 - Minute(9)), collect(times)); foreach(a -> a[gap] = NaN, field["SIT"]); at(f) = [t < T0 ? Float64(Float32(f(t))) : NaN for t in times]; alone(x) = (y = fill(NaN, 1560); y[1] = x; y)
    wind = (bx=at(t -> 2.0), by=at(t -> sqrt(5.0)), bz=at(t -> w.bz(t) + FakeFeeds.wobble(t, 1)), bt=at(t -> hypot(w.bz(t) + FakeFeeds.wobble(t, 1), 3.0)), v=at(t -> 420 + FakeFeeds.wobble(t, 2)), n=at(t -> 2 + 0.1FakeFeeds.wobble(t, 3)), t=at(t -> 80_000.0), x=alone(214.0))
    for o in S.GroundRate.outlooks(g.model, field, wind, start, issue)
        x = station(o.station); @test x.limit90 ≈ S.GroundRate.limit(g.model, o, 0.9) rtol = 0.0051; @test x.limit99 ≈ S.GroundRate.limit(g.model, o, 0.99) rtol = 0.0051; @test x.chances["18"] ≈ S.GroundRate.probability(g.model, o, 18) atol = 0.002
    end
    @test length(w.asked) == length(unique(w.asked)) && count(contains("elements=X,Y"), w.asked) == 14 && !any(contains("type=variation&sampling_period=60&format=json&starttime=2026-12-19T00:00:00Z"), w.asked)
end

@testset "ground: outcomes, correction, restart and requests" begin
    # a disturbance from 14:21 on: strong at BOU and CMO, weak at the other stations of middle latitude, none at low latitude (at a single station the module would take it for a fault)
    w = FakeFeeds.World(T0; stir=(name, t) -> t < T0 + Minute(20) || name in ("GUA", "HON", "SJG", "BRW", "DED", "SIT") ? FakeFeeds.quiet_field(name, t) : name == "BOU" ? 14.0 : name == "CMO" ? 90.0 : 3.0)
    folder = mktempdir(); options = (ground_file=GROUND_MODEL,); s = new_service(folder, w; options...); run_until!(s, w, T0 + Minute(29)); before = copy(s.ground.corrector.shift); asked = length(w.asked)
    @test isempty(before) && length(s.ground.corrector.waiting) == 14 * 6 && length(s.ground.open) == 14 * 2 && isempty(s.ground.results)          # issued 13:59, 14:04 ... 14:24; the half hours begin with 13:59 and 14:04
    s = new_service(folder, w; options...); @test length(s.ground.corrector.waiting) == 84 && length(s.ground.open) == 28                                       # all of it survives a restart
    run_until!(s, w, T0 + Minute(35)); @test length(s.ground.corrector.waiting) == 14 * 7 && length(s.ground.results) == 14                                # the forecast of 13:59 is over: the cycle at 14:36 has its last minute, 14:29
    first_one = only(f for (f, _) in s.ground.results if f.station == "BOU"); y = only(y for (f, y) in s.ground.results if f.station == "BOU"); @test y ≈ 14 atol = 0.01; @test first_one.limit90 < 14
    # one step of the correction: five times the step of a service that runs every minute, 0.9 of it up after an exceedance, 0.1 of it down after a limit that held
    step = 5 * s.ground.model.rate; @test s.ground.corrector.shift[("BOU", false)] ≈ 0.9step && s.ground.corrector.shift[("HON", false)] ≈ -0.1step
    rows = readlines(S.ground_log(folder, T0)); @test rows[1] == S.GROUND_HEADER && length(rows) == 15 && length(unique(split(r, ',')[2] for r in rows[2:end])) == 14 && endswith(only(r for r in rows if occursin(",BOU,", r)), ",14.0")
    read_back = S.read_ground_rows(S.ground_log(folder, T0)); @test length(read_back) == 14 && all(((f, y),) -> any(((h, z),) -> h.station == f.station && isapprox(h.limit90, f.limit90; rtol=1e-4) && isapprox(z, y; atol=1e-3), s.ground.results), read_back)
    p = JSON.parse(read(joinpath(folder, S.GROUND_FILE), String)); held = count(((f, y),) -> y <= f.limit90, s.ground.results); @test p.last_days.half_hours == 14 && isapprox(p.last_days.limit_held, held / 14; atol=1e-3)
    @test length(p.picture.earlier_limits) == 2 && p.picture.earlier_limits[1].from == "2026-12-20T13:59:00Z" && isapprox(p.picture.earlier_limits[1].limit90.BOU, first_one.limit90; rtol=0.01)
    station(name) = only(x for x in p.stations if x.station == name); @test station("CMO").expected_level == 66 && station("CMO").chances["66"] >= 0.34 && station("CMO").chances["90"] < 0.32 && station("HON").expected_level == 0
    later = [u for u in w.asked[asked+1:end] if occursin("elements=X,Y", u)]; hours(u) = (m = match(r"starttime=([^Z]+)Z&endtime=([^Z]+)Z", u); (DateTime(m[2]) - DateTime(m[1])) / Hour(1)); @test length(later) == 28 && all(u -> hours(u) <= 25.1, later) && hours(last(later)) < 1.2
    write(S.ground_log(folder, T0), join(rows[1:3], '\n') * "\n2026-12-20T14:04:00,BOU,1,NaN\ntext\n" * replace(rows[4], r",\d+,\d+,\d,\d,[\d.]+$" => ",x,1,0,0,1") * '\n'); write(S.corrector_file(folder), "damaged"); w.now += Minute(5)
    g = @test_logs (:warn, r"correction of the ground limits") S.GroundPart(GROUND_MODEL, folder, w.now); @test length(g.results) == 2 && isempty(g.corrector.shift) && length(g.open) == 28      # damaged parts are left out
end

@testset "ground: missing data, faults and errors" begin
    w = FakeFeeds.World(T0; sends=(name, kind, t) -> !(name == "HON" && kind == "adjusted" && t > T0 - Hour(2)) && !(name == "GUA" && t > T0 - Hour(2)), stir=(name, t) -> name == "FRN" ? 3.0 : FakeFeeds.quiet_field(name, t))
    folder = mktempdir(); s = new_service(folder, w; ground_file=GROUND_MODEL); product() = JSON.parse(read(joinpath(folder, S.GROUND_FILE), String)); names(p) = [x.station for x in p.stations]
    S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test p.status == "reduced data" && !("HON" in names(p)) && !("GUA" in names(p)) && !("FRN" in names(p)) && length(p.stations) == 11
    @test any(contains("noisy and was left out: Fresno"), p.remarks) && any(contains("No current data from Guam, Honolulu."), p.remarks) && length(p.remarks) == 2
    w.now += Minute(5); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); hon = only(x for x in p.stations if x.station == "HON"); @test hon.data == "raw" && hon.last_30_minutes ≈ 0.4                    # the raw data stand in; no jump of 700 nT
    @test Set(x.name for x in S.listed_sources(s) if occursin("variation", x.name)) == Set(["field HON-variation", "field GUA-variation"])
    # neither wind nor most of the stations
    w = FakeFeeds.World(T0; bz=t -> 1.0, sends=(name, kind, t) -> name in ("BOU", "CMO", "FRD"), fails=url -> occursin("rtsw_mag", url) || occursin("rtsw_wind", url) || occursin("sohoftp", url) ? "status 503" : ""); folder = mktempdir(); s = new_service(folder, w; ground_file=GROUND_MODEL)
    S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test length(p.stations) == 3 && all(x -> x.weak, p.stations) && any(contains("In a storm these limits are too low."), p.remarks) && p.wind.spacecraft === nothing && p.wind.minutes_since_newest === nothing
    w.sends = (name, kind, t) -> t < T0 - Minute(3); w.now += Minute(20); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test any(contains("minutes old. A part of the thirty minutes is over"), p.remarks) && p.valid_until == p.to
    w.now += Minute(15); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test p.status == "no forecast" && !haskey(p, :stations) && any(contains("No ground data of the last half hour"), p.remarks)
    # an error in this part changes nothing for the storm forecast
    w.sends = (name, kind, t) -> true; w.now += Minute(5); delete!(s.sources, S.ground_source("BOU")); product = @test_logs (:error, r"ground forecast of this cycle failed") match_mode = :any S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
    status = JSON.parse(read(joinpath(folder, S.STATUS_FILE), String)); @test product.issued == S.iso(floor(w.now, S.STEP)) && status.state == "running" && startswith(status.ground_problem, "The ground forecast failed: ")
    @test_logs (:error, r"model of the ground forecast cannot be read") S.GroundPart(PARAMETERS, mktempdir(), w.now); s = new_service(mktempdir(), w; ground_file=PARAMETERS); @test s.ground.model === nothing && s.ground.problem == "The model of the ground forecast could not be read." && !any(startswith("field "), keys(s.sources))
    s = new_service(mktempdir(), w); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); @test s.ground.problem == "" && !isfile(joinpath(s.folder, S.GROUND_FILE))
end

@testset "ground: data that stand still" begin
    # all equal pairs of a long run apart from the first one; a missing minute does not end a run, a change of one component does
    one = ones(9); @test S.repeats([1, 1, 1, 2, 2, 3, 3, 3, 3.0], one, 3) == Bool[0, 1, 1, 0, 0, 0, 1, 1, 1] && S.repeats([1, NaN, 1, 1, 2, 5, 5, NaN, 7], one, 3) == Bool[0, 0, 1, 1, 0, 0, 0, 0, 0]
    @test !any(S.repeats(one, [1, 1, 2, 2, 3, 3, 4, 4, 5.0], 3)) && !any(S.repeats(one, one, 10)) && count(S.repeats(one, one, 9)) == 8 && isempty(S.repeats(Float64[], Float64[], 3))
    minutes = S.DayStore(2, 1440); fill!(name, last) = foreach(t -> S.store!(minutes, name, t, (2_000_000 + (t < last ? 100isodd(Dates.value(t) ÷ 60_000) : 7), 300_000)), T0-Hour(3):Minute(1):T0-Minute(3))
    fill!("CMO", T0 - Minute(6)); @test S.newest_field(minutes, "CMO") == T0 - Minute(3); fill!("CMO", T0 - Minute(7)); @test S.newest_field(minutes, "CMO") == T0 - Minute(7)            # four and five equal minutes in the auroral zone
    fill!("BOU", T0 - Minute(16)); @test S.newest_field(minutes, "BOU") == T0 - Minute(3); fill!("BOU", T0 - Minute(17)); @test S.newest_field(minutes, "BOU") == T0 - Minute(17)        # 14 and 15 elsewhere
    x, y = S.moving_field(minutes, "BOU", T0 - Minute(20), 18); @test all(isfinite, x[1:4]) && all(isnan, x[5:18]) && isnan.(x) == isnan.(y) && x[4] ≈ 20_000.07
    fill!("CMO", T0 - Minute(40)); fill!("CMO-variation", T0); @test S.series_in_use(minutes, T0) == Dict("CMO" => "CMO-variation", "BOU" => "BOU")

    # two stations hang since 13:40: first the age of their data is shown, after half an hour there is no forecast for them
    w = FakeFeeds.World(T0; stir=(name, t) -> t >= T0 - Minute(21) && name in ("CMO", "BRW") ? 0.0 : FakeFeeds.quiet_field(name, t)); folder = mktempdir(); s = new_service(folder, w; ground_file=GROUND_MODEL)
    product() = JSON.parse(read(joinpath(folder, S.GROUND_FILE), String)); station(p, name) = only(x for x in p.stations if x.station == name); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product()
    @test p.status == "reduced data" && p.remarks == ["The data stand still and were left out: Barrow, College."] && length(p.stations) == 14 && station(p, "CMO").minutes_since_newest in 18:20 && station(p, "DED").minutes_since_newest == 1
    w.now += Minute(15); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test length(p.stations) == 12 && p.remarks == ["The data stand still and were left out: Barrow, College."]
    # Both raw streams must be requested. An empty subset would also pass if neither was asked for.
    @test Set(x.name for x in S.listed_sources(s) if occursin("variation", x.name)) == Set(["field CMO-variation", "field BRW-variation"])
    w.stir = (name, t) -> t >= T0 - Minute(21) ? 0.0 : FakeFeeds.quiet_field(name, t); foreach(d -> delete!(s.ground.minutes.days, d), collect(keys(s.ground.minutes.days))); empty!(s.ground.asked_from); w.now += Minute(5)
    S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product(); @test p.status == "no forecast" && any(startswith("The data stand still and were left out: Boulder, Barrow, Stennis"), p.remarks) && any(contains("There is no forecast."), p.remarks)

    # all stations hang since 13:40: twenty minutes later the forecast is that of 13:41, not one for a quiet field at 14:00
    w = FakeFeeds.World(T0; stir=(name, t) -> t >= T0 - Minute(21) ? 0.0 : FakeFeeds.quiet_field(name, t)); folder = mktempdir(); s = new_service(folder, w; ground_file=GROUND_MODEL); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); p = product()
    @test p.status == "reduced data" && p.issued == "2026-12-20T13:41:00Z" && length(p.stations) == 14 && all(x -> x.minutes_since_newest == 1, p.stations) && any(contains("The newest ground data are 21 minutes old"), p.remarks)

    # gaps in the solar wind and a silent plasma sensor
    w = FakeFeeds.World(T0; plasma=t -> t < T0 - Minute(63)); s = new_service(mktempdir(), w; ground_file=GROUND_MODEL); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); order = (field=["SOLAR1", "IMAP", "ACE"], plasma=["SOLAR1", "IMAP", "ACE"])
    notes(now=T0) = S.ground_product(s.ground, S.make_ground_forecast(s.ground, s.stores.wind, Dict("SOLAR1" => 214.0), now, order), now).remarks; @test notes() == ["No speed of the solar wind of the last 60 minutes. The arrival of a shock is uncertain."]
    w = FakeFeeds.World(T0; plasma=t -> t < T0 - Minute(61)); s = new_service(mktempdir(), w; ground_file=GROUND_MODEL); S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now); @test isempty(notes())
    gap(from, to) = foreach(name -> s.stores.wind.days[(name, Date(T0))][1:4, S.step_of(s.stores.wind, T0 - Minute(from)):S.step_of(s.stores.wind, T0 - Minute(to))] .= NaN32, order.field)
    gap(100, 12); @test isempty(notes()); gap(104, 12); @test notes() == ["More than half of the solar wind of the last 3 hours is missing. The limits are less certain."]
end

@testset "ground: wind of several spacecraft" begin
    w = FakeFeeds.World(T0; bz=t -> -3.0); wind = S.DayStore(S.WIND_FIELDS, 1440); S.store_wind!(wind, FakeFeeds.noaa_field(w), FakeFeeds.noaa_plasma(w), T0); start = T0 - Minute(60); n = 60
    order = (field=["SOLAR1", "IMAP", "ACE"], plasma=["SOLAR1", "ACE", "IMAP"]); ground_wind(distances) = S.ground_wind(wind, distances, start, n, order); x, craft = ground_wind(Dict("SOLAR1" => 214.0))
    @test craft == "SOLAR1" && x.x[1] == 214 && isequal(x.bz, S.minutes_from(wind, "SOLAR1", 3, start, n)) && x.v[1:59] ≈ 1.025 .* S.minutes_from(wind, "SOLAR1", 5, start, 59)
    day = Date(T0); k(t) = S.step_of(wind, t); wind.days[("SOLAR1", day)][5:7, k(T0 - Minute(30)):k(T0)] .= NaN32                                          # no plasma in the last half hour: that of the next one
    x, craft = ground_wind(Dict{String,Float64}()); @test craft == "SOLAR1" && isnan(x.x[1]) && isapprox(x.n[10], 2; atol=0.05); @test x.n[50] ≈ 3 atol = 0.05                       # ACE counts 0.6 of the density, SOLAR1 0.4
    wind.days[("SOLAR1", day)][9, k(T0 - Minute(50))] = 0; @test ground_wind(Dict{String,Float64}())[1].n[11] ≈ 3 atol = 0.05                                      # a flagged reading does not count
    wind.days[("SOLAR1", day)][1:4, k(T0 - Minute(22)):k(T0)] .= NaN32; @test ground_wind(Dict("ACE" => 240.0))[2] == "IMAP"                                     # its field is too old
    wind.days[("SOLAR1", day)][3, k(T0 - Minute(20))] = 1; @test ground_wind(Dict("ACE" => 240.0))[2] == "SOLAR1"
    # a field that repeats its values for 15 minutes counts as missing from the second of them on
    w = FakeFeeds.World(T0; bz=t -> -3.0); S.store_wind!(wind, FakeFeeds.noaa_field(w), FakeFeeds.noaa_plasma(w), T0); hang!(name, fields, from) = (d = wind.days[(name, day)]; d[fields, k(T0 - Minute(from)):k(T0 - Minute(1))] .= d[fields, k(T0 - Minute(from))])
    hang!("SOLAR1", 1:4, 14); x, craft = ground_wind(Dict{String,Float64}()); @test craft == "SOLAR1" && x.bz[59] == x.bz[47] == x.bz[60-13]; hang!("SOLAR1", 1:4, 15); x, craft = ground_wind(Dict{String,Float64}()); @test craft == "SOLAR1" && isfinite(x.bz[46]) && all(isnan, x.bz[47:60])
    hang!("SOLAR1", 1:4, 21); @test ground_wind(Dict{String,Float64}())[2] == "SOLAR1"; hang!("SOLAR1", 1:4, 22); @test ground_wind(Dict{String,Float64}())[2] == "IMAP"
    @test ground_wind(Dict{String,Float64}())[1].n[50] ≈ 2 atol = 0.05; hang!("SOLAR1", 5:7, 15); x, _ = ground_wind(Dict{String,Float64}()); @test isapprox(x.n[46], 2; atol=0.05) && all(isapprox.(x.n[47:59], 3; atol=0.05))                 # the plasma of the next one
    # 280 km/s and 45,000 K: 3.5 times the usual temperature at ACE, but 2.5 times at SOLAR1, whose sensor shows 1.4 times as much
    usual = 1000 * (0.031 * 280 - 5.1)^2; foreach(name -> wind.days[(name, day)][5:7, k(T0 - Minute(60)):k(T0 - Minute(1))] .= [280 .+ 0.01 .* (1:60)'; 4 .+ 0.001 .* (1:60)'; fill(3.5usual, 60)'], ("SOLAR1", "IMAP", "ACE"))
    alone(name) = S.ground_wind(wind, Dict{String,Float64}(), start, n, (field=["IMAP"], plasma=[name]))[1].v; @test all(isfinite, alone("SOLAR1")[1:59]) && all(isnan, alone("ACE")) && all(isnan, alone("IMAP"))
    @test S.ground_wind(S.DayStore(S.WIND_FIELDS, 1440), Dict{String,Float64}(), start, n, order)[2] === nothing && S.ground_wind(wind, Dict{String,Float64}(), start, n, (field=String[], plasma=String[]))[2] === nothing
end

@testset "ground coverage and damaged restart files" begin
    t = DateTime(2019, 3, 1, 4); folder = mktempdir()
    f = S.GroundForecast(("FRD", t, 1.0, 9.0, 10.0, 15.0, (0.1, 0.05, 0.02, 0.0), 0, 2.0, 3, 4, false, false))
    y = hypot(9.0, 0.01) # just above the limit, rounded to it by a three-decimal log
    S.append_ground_rows(folder, [(f, y), (f, y)])
    rows = S.read_ground_rows(S.ground_log(folder, t))
    @test only(rows) == (f, y) && S.ground_score(rows) == (half_hours=1, limit_held=0.0)
    open(S.ground_log(folder, t), "a") do io
        println(io, replace(S.ground_row(f, y), ",9.0," => ",NaN,"))
        println(io, replace(S.ground_row(f, y), ",3,4,0,0," => ",1e100,4,0,0,"))
    end
    @test S.read_ground_rows(S.ground_log(folder, t)) == rows
    c = S.corrector_file(folder); mkpath(dirname(c)); write(c, "ground-rate-corrector 1\n0.0002\nshift FRD 0 NaN\n")
    g = @test_logs (:warn, r"correction of the ground limits") S.GroundPart(GROUND_MODEL, folder, t + Hour(1))
    @test isempty(g.corrector.shift) && g.results == rows
    # A 26-hour backfill can include complete observations for an already expired forecast.
    for elapsed in (1441, 1440)
        empty!(g.results)
        g.corrector.waiting[("FRD", t)] = (false, f.limit90)
        push!(g.open, f)
        issue = t + Minute(elapsed)
        result = S.settle_ground!(g, Dict("FRD"=>fill(15.0, S.GROUND_HISTORY)), issue - Minute(S.GROUND_HISTORY), issue)
        @test isempty(g.open) && isempty(g.corrector.waiting)
        if elapsed > 1440
            @test isempty(g.corrector.shift) && isnan(only(result)[2])
        else
            @test g.corrector.shift[("FRD", false)] == 0.9g.corrector.rate && only(result)[2] == 15.0
        end
    end
    path = joinpath(folder, "state.json")
    S.save_state(path, SF.RangeControl(), Dict{DateTime,S.PastForecast}(), S.AlertLevel(), [(issued=S.iso(t), class=5, chance=0.2, from=S.iso(t), to=S.iso(t+Day(1)))])
    @test_logs (:warn, r"state of the storm service") S.load_state(path)
    days = mktempdir(); write(joinpath(days,"FRD_2019-13-01.f32"), "bad")
    m = @test_logs (:warn, r"damaged file") S.load!(S.DayStore(2, 1440), days, Date(2019))
    @test isempty(m.days) && S.save!(m, days, Date(2019)) === m
end

@testset "ground: a failed publication leaves no forecast to learn from" begin
    folder = mktempdir()
    w = FakeFeeds.World(T0)
    s = new_service(folder, w; ground_file=GROUND_MODEL)
    g = s.ground
    path = joinpath(folder, S.GROUND_FILE)
    part = path * ".part"
    cycle() = S.run_cycle!(s, floor(w.now, S.STEP); clock=() -> w.now)
    mkdir(part)
    @test_logs (:error, r"ground forecast of this cycle failed") match_mode=:any cycle()
    @test !isfile(path) && isempty(g.open) && isempty(g.results) && isempty(g.corrector.waiting)
    rm(part)
    run_until!(s, w, T0 + Minute(30))
    @test length(g.open) == 28 && length(g.corrector.waiting) == 98
    first_product = read(path)
    open_before, results_before = copy(g.open), copy(g.results)
    waiting_before, shift_before = copy(g.corrector.waiting), copy(g.corrector.shift)
    @test w.now == T0 + Minute(35)
    mkdir(part)
    @test_logs (:error, r"ground forecast of this cycle failed") match_mode=:any cycle()
    @test read(path) == first_product
    @test isequal(g.open, open_before) && isequal(g.results, results_before)
    @test g.corrector.waiting == waiting_before && g.corrector.shift == shift_before
    rm(part)
    w.now += Minute(5)
    cycle()
    @test length(g.results) == 28
    @test !any(key -> key[2] == T0 + Minute(33), keys(g.corrector.waiting))
    back = S.GroundPart(GROUND_MODEL, folder, w.now)
    @test isequal(back.results, g.results) && isequal(back.open, g.open)
    @test back.corrector.waiting == g.corrector.waiting && back.corrector.shift == g.corrector.shift
end

@testset "a failed file replacement preserves the destination" begin
    mktempdir() do folder
        path = mkdir(joinpath(folder, "blocked"))
        marker = joinpath(path, "example")
        write(marker, "existing")
        @test_throws Base.IOError S.publish(path, (sequence=1,))
        @test isfile(marker) && read(marker, String) == "existing"
        good = joinpath(folder, "product.json")
        S.publish(good, (sequence=1,))
        S.publish(good, (sequence=2,))
        @test JSON.parse(read(good, String)).sequence == 2
    end
end
