# Tests of the storm odds of coronal mass ejections with missing, wrong and damaged answers of the sources.
module CMERepairTests
# One test for every fault that the two independent checks found in versions 1 and 2; numbers 1 to 13 fail with the files of version 1, numbers 14 to 22 with those of version 2; numbers 23 to 25 close gaps that planted mistakes showed; number 26 came from repeating the attacks of the second check. The start program runs as in the live service, but every answer comes
# from memory: the saved solar wind, ions and Dst of 22 December 2026 (reference/live), a small CME catalogue and constant files for Dst and for the yearly field. No request is sent.
using Test, Dates, JSON
using SolarSINDy.CMEStormOdds, SolarSINDy.LiveInputs
include(joinpath(@__DIR__, "..", "examples", "cme_storm_outlook.jl"))

const NOW = DateTime(2026, 12, 22, 19, 54, 30)
const NAME = "2026-12-21T08:00:00-CME-001"                  # one CME of 900 km/s towards the Earth, with a simulated arrival on 24 December 2 UTC
saved(name) = read(joinpath(@__DIR__, "reference", "cme_storm_odds", "live", name), String)
cone(id, speed, t21) = (associatedCMEID=id, CMEID=id, speed=speed, latitude=0.0, longitude=0.0, halfAngle=45.0, time21_5=t21, isMostAccurate=true, featureCode="LE", versionId=1, submissionTime="2026-12-21T14:00Z", link="https://x/DONKI/view/CMEAnalysis/7/1")
simulation(arrival; done="2026-12-21T16:00Z", name="WSA-ENLIL/1", inputs=[cone(NAME, 900.0, "2026-12-21T12:00Z")]) = (simulationID=name, modelCompletionTime=done, estimatedShockArrivalTime=arrival, isEarthGB=false, cmeInputs=inputs)
const ANALYSES, SIMULATIONS = JSON.json([cone(NAME, 900.0, "2026-12-21T12:00Z")]), JSON.json([simulation("2026-12-24T02:00Z")])
"Analyses of CMEs that started one after the other, `step` hours apart, up to 25 days before the issue."
earlier(n, step) = JSON.json([(; cone("$(floor(NOW, Second) - Day(25) - Hour(step * k))-CME-001", 500.0, string(NOW - Day(25) - Hour(step * k) + Hour(5)))..., link="https://x/DONKI/view/CMEAnalysis/$k/1") for k in 1:n])
month_file(m, v) = join(("DST" * Dates.format(d, "yymm") * "*" * Dates.format(d, "dd") * "RRX020   0" * lpad(v, 4)^25 for d in m:Day(1):lastdayofmonth(m)), '\n')
year_file(y, b) = join(("$y $d $h 2612 71 71 64 64 $b $b" for d in 1:daysinyear(y) for h in 0:23), '\n')

const CHANGES, ASKED = Pair{String,Any}[], String[]         # part of an address => other answer (text, error or function of the address), in force for one run
const PAUSE, UNDER_WAY, MOST = Ref(0.0), Ref(0), Ref(0)     # seconds that an answer takes, requests that wait for their answer at the moment, and the largest number of them
function answer(url; stop=0)
    push!(ASKED, url); UNDER_WAY[] += 1; MOST[] = max(MOST[], UNDER_WAY[])
    PAUSE[] > 0 && sleep(PAUSE[]); UNDER_WAY[] -= 1
    for (part, a) in CHANGES
        occursin(part, url) && return a isa Exception ? throw(a) : a isa Function ? a(url) : a
    end
    for (part, a) in ("CMEAnalysis" => ANALYSES, "WSAEnlil" => SIMULATIONS, "rtsw_wind" => WIND, "rtsw_mag" => FIELD, "epam" => IONS, "kyoto-dst" => WEEK); occursin(part, url) && return a; end
    m = match(r"dst(\d{4})\.for", url); m === nothing || return month_file(Date("20" * m[1], dateformat"yyyymm"), -12)
    y = match(r"omni2_(\d{4})", url); y === nothing || return year_file(parse(Int, y[1]), 7.0)
    error("no answer for $url")
end
const WIND, FIELD, IONS, WEEK = saved("wind.json"), saved("mag.json"), saved("ions.json"), saved("dst.json")

"Runs the start program; returns the JSON record and the printed text."
function program(changes...; cache=mktempdir(), more=String[])
    empty!(ASKED); empty!(CHANGES); append!(CHANGES, collect(Pair{String,Any}, changes)); file, printed = tempname(), tempname()
    open(io -> redirect_stdout(() -> outlook_now(["--json", file, "--cache", cache, "--model", joinpath(@__DIR__, "reference", "cme_storm_odds", "model_test_2026.toml"), more...]; issue=NOW, download=answer), io), printed, "w")
    return JSON.parse(read(file, String)), read(printed, String)
end
noted(o, words...) = any(n -> all(w -> occursin(w, n), words), o.notes)
asked(part) = count(contains(part), ASKED)
"The text with every number of the field `key` changed by the function `f`."
with_values(f, text, key) = replace(text, Regex("(?<=\"$key\": )[-\\d.]+") => x -> string(f(parse(Float64, x))))

@testset verbose=true "Repairs" begin

all_well, text = program()
@testset "All sources in order" begin
    e = JSON.parse(saved("expected.json")); s = all_well.state
    @test all_well.catalogue == "ok" && [c.id for c in all_well.cmes] == [NAME] && all_well.cmes[1].simulated && isempty(all_well.notes)
    @test s.dst ≈ e.dst && s.field ≈ e.field && s.wind_speed ≈ e.wind_speed && s.southward ≈ e.southward && s.ions ≈ e.ions && s.yearly_field ≈ 7
    @test occursin(NAME, text) && !occursin("CATALOGUE", text) && !occursin("missing", text)
    @test DateTime(all_well.newest_values["CME catalogue"]) == DateTime(2026, 12, 21, 14) && occursin("2026-12-21 14:00", text)
    dst_addresses = filter(contains("kugi.kyoto"), ASKED); months = [match(r"/dst_realtime/20(\d{4})/dst(\d{4})\.for", u) for u in dst_addresses]        # two recent months, each from the place of the real-time values
    @test length(months) == 2 && !any(isnothing, months) && all(m -> m[1] == m[2], months) && Set(m[1] for m in months) == Set(["2611", "2612"])
    @test length(all_well.days) == 3 && all(d -> 1 > d.odds.below_50 > d.odds.below_100 > d.odds.below_200 > d.odds.below_300 > 0, all_well.days)
end
without_cme = program("CMEAnalysis" => earlier(5, 100), "WSAEnlil" => "")[1]
odds(o) = [o.days[k].odds.below_50 for k in 1:3]

@testset "1. Limit of the field" begin
    strong = with_values(x -> 48, with_values(x -> x + 45.5, FIELD, "bt"), "bx_gsm"); o, _ = program("rtsw_mag" => strong); size = o.days[1].size
    @test 47 < o.state.field < 49 && noted(o, "field = 48")
    @test size.q50 < 150 && size.q95 < 600                                                       # version 1: median about 530 nT, 95 % at 2000 nT
    o, _ = program("rtsw_mag" => with_values(x -> 48, FIELD, "bt")); @test o.state.field === nothing && noted(o, "same value (48.0)")       # an instrument that is stuck
end
@testset "2. One limit for all sizes" begin
    model = load_model(joinpath(@__DIR__, "reference", "cme_storm_odds", "model_version1.toml")); state = EarthState(dst=-150, field=60, wind_speed=900, southward=50)
    f = forecast(model, state, CME[], NOW, NOW, NOW + Day(1)); q = [storm_size(f, p) for p in 0.005:0.01:0.995]
    @test maximum(q) <= 1000                                                                     # version 1: up to 3000 nT, and a median above the mean
    @test sum(q) / 100 ≈ mean_storm_size(f) rtol = 0.01
end
@testset "3. The same CME twice" begin
    model = load_model(joinpath(@__DIR__, "reference", "cme_storm_odds", "model_version1.toml")); c, _ = read_donki(JSON.parse(ANALYSES), JSON.parse(SIMULATIONS)); f(k) = storm_odds(forecast(model, EarthState(), repeat(c, k), NOW, NOW + Day(1), NOW + Day(2)), 50)
    @test f(1) == f(2) == f(5)
end
@testset "4. Catalogue empty or unusable" begin
    now_and_far(near, far) = url -> occursin("startDate=2026-12-13", url) ? near : far
    o, text = program("DONKI" => ""); @test o.catalogue == "unavailable" && occursin("NOT AVAILABLE", text) && odds(o) ≈ odds(without_cme) && asked("startDate=2026-10-23") == 2
    o, text = program("CMEAnalysis" => now_and_far("", earlier(5, 100)), "WSAEnlil" => ""); @test o.catalogue == "quiet" && isempty(o.cmes) && noted(o, "5 in the 51 days before", "2026-11-23")
    o, text = program("CMEAnalysis" => now_and_far("[]", earlier(61, 9)), "WSAEnlil" => "[]"); @test o.catalogue == "stale" && occursin("NOT KEPT UP TO DATE", text)
    o, _ = program("CMEAnalysis" => now_and_far("", ANALYSES)); @test o.catalogue == "ok" && [c.id for c in o.cmes] == [NAME]              # only the first answer was empty
    for a in ("<html>maintenance</html>", "null", "{\"error\": \"maintenance\"}", "[1, null, \"x\"]", "[{}]", ErrorException("no route"))
        o, text = program("DONKI" => a); @test o.catalogue == "unavailable" && odds(o) ≈ odds(without_cme) && occursin("NOT AVAILABLE", text)
    end
    o, _ = program("CMEAnalysis" => "<html>maintenance</html>"); @test o.catalogue == "partial" && [c.id for c in o.cmes] == [NAME] && noted(o, "CME analyses", "<html>")       # the run still tells about the CME
    o, text = program("WSAEnlil" => ErrorException("no route")); @test o.catalogue == "partial" && !o.simulations_running && [c.id for c in o.cmes] == [NAME] && !o.cmes[1].simulated && occursin("ONLY IN PART", text)
    o, _ = program("CMEAnalysis" => JSON.json([cone(NAME, "?", "2026-12-21T12:00Z")]), "WSAEnlil" => ""); @test o.catalogue in ("partial", "unavailable") && noted(o, NAME)
end
@testset "5. Unexpected forms of JSON" begin
    for a in ("{\"error\": \"maintenance\"}", "null", "[[1, 2], [3, 4]]", "[\"x\"]", "<html>maintenance</html>", WIND[1:5000])
        o, _ = program("rtsw_wind" => a); @test o.state.wind_speed === nothing && o.state.field ≈ all_well.state.field && noted(o, "solar wind speed")
    end
    o, _ = program("kyoto-dst" => "[[\"time_tag\", \"dst\"], [\"2026-12-22 15:00:00\", \"-31\"], [\"2026-12-22 16:00:00\", \"-33\"], [\"2026-12-22 17:00:00\", \"-32\"]]"); @test o.state.dst == -32      # the table form that NOAA used before
end
@testset "6. Damaged monthly Dst file" begin
    good = month_file(Date(2026, 11), -12)
    for (bad, words) in ((good[1:24] * " x2 " * good[29:end], "1 hours"), (good[1:24] * "    " * good[29:end], "1 hours"), ("<html>404</html>", "202611"))
        cache = mktempdir(); o, _ = program("dst2611" => bad; cache); @test noted(o, "Dst of", words) && length(o.days) == 3
        program(; cache); @test asked("dst2611") == 1 && asked("dst2612") == 0                # the damaged month is asked for again, the good one is not
    end
end
@testset "7. Old runs, versions and speeds as text" begin
    o, _ = program("WSAEnlil" => JSON.json([simulation(nothing; done="2013-05-01T00:00Z", name="old"), simulation("2026-12-24T02:00Z")])); @test odds(o) == odds(all_well) && noted(o, "before May 2014")
    speed_used(changes) = program("CMEAnalysis" => JSON.json([(; cone(NAME, 1000.0, "2026-12-21T12:00Z")..., changes...)]))[1].cmes[1].speed       # 900 km/s, the speed in the run, if the analysis is not read
    @test speed_used((;)) == speed_used((; versionId="1")) == speed_used((; speed="1000")) == speed_used((; isMostAccurate="true")) == 1000
end
@testset "8. Times that cannot be right" begin
    wrong_year = (JSON.json([cone(NAME, 900.0, "2025-12-21T12:00Z")]), JSON.json([simulation("2025-12-24T02:00Z"; inputs=[cone(NAME, 900.0, "2025-12-21T12:00Z")])]))
    o, _ = program("CMEAnalysis" => wrong_year[1], "WSAEnlil" => wrong_year[2]); from_speed, _ = program("WSAEnlil" => JSON.json([simulation("2026-12-24T99:00Z")]))
    @test [c.id for c in o.cmes] == [NAME] && noted(o, NAME, "21.5 solar radii") && noted(o, "simulated arrival")
    @test abs(DateTime(o.cmes[1].arrival.centre) - DateTime(from_speed.cmes[1].arrival.centre)) < Hour(1) && !o.cmes[1].simulated && o.cmes[1].chance_to_reach ≈ all_well.cmes[1].chance_to_reach
end
@testset "9. Impossible numbers" begin
    o, _ = program("kyoto-dst" => with_values(x -> -999, WEEK, "dst")); @test o.state.dst ≈ -12 && o.days[1].odds.below_200 < 0.01      # the monthly file stands in; version 1: 99.9 % below -200 nT
    o, _ = program("rtsw_wind" => with_values(x -> 3999, WIND, "proton_speed")); @test o.state.wind_speed === nothing && noted(o, "solar wind speed", "150 to 3000")
    o, _ = program("omni2" => year_file(2026, 999.9)); @test o.state.yearly_field === nothing && noted(o, "yearly_field")
end
@testset "10. No spacecraft marked as active" begin
    o, _ = program("rtsw" => url -> replace(occursin("wind", url) ? WIND : FIELD, "\"active\": true" => "\"active\": false"))
    @test o.state.field ≈ all_well.state.field atol = 1; @test o.state.wind_speed ≈ all_well.state.wind_speed atol = 30; @test noted(o, "solar wind speed", "marked as active")
end
@testset "11. Slow servers" begin
    MOST[] = 0; PAUSE[] = 0.2; program(); PAUSE[] = 0; @test length(ASKED) == MOST[] == 10                                    # ten addresses, all asked at the same time, so that a slow server costs its time once
end
@testset "12. Other forms of a time and of a name" begin
    entry = cone(NAME, 1000.0, "2026-12-21T12:00Z"); arrival_with(changes) = (c = program("CMEAnalysis" => JSON.json([(; entry..., changes...)]))[1].cmes[1]; (c.speed, c.arrival.centre))
    @test arrival_with((;)) == arrival_with((; submissionTime="2026-12-21 14:00:00+00:00")) == arrival_with((; time21_5="2026-12-21T13:00+01:00")) && arrival_with((;))[1] == 1000
    @test arrival_with((; link="https://x/other/form"))[1] == 1000                                  # an analysis whose number cannot be read counts as well
    o, _ = program("CMEAnalysis" => JSON.json([(; entry..., associatedCMEID="CME of 21 December", associatedCMEstartTime="2026-12-21T08:00Z")]), "WSAEnlil" => "")
    @test length(o.cmes) == 1 && DateTime(o.cmes[1].first_sight) == DateTime(2026, 12, 21, 8)
end
@testset "13. Catalogue and wind from different places" begin
    empty!(CHANGES); empty!(ASKED); c = fetch_catalogue(NOW; download=answer); @test length(c.cmes) == 1 && c.status === :ok && all(contains("DONKI"), ASKED)
    minutes = [NOW - Minute(k) for k in 0:600]; empty!(ASKED)
    s = fetch_state(NOW; wind_speed=(minutes, fill(505.0, 601)), field=(minutes, fill(9.0, 601)), bz=(minutes, fill(-4.0, 601)), cache=nothing, download=answer)
    @test (s.state.wind_speed, s.state.field, s.state.southward) == (505, 9, 4) && s.state.ions ≈ all_well.state.ions && asked("rtsw") == 0
end
@testset "Typing error in an option" begin
    mktempdir() do tmp
        cd(tmp) do
            empty!(ASKED)
            @test_throws ErrorException outlook_now(["--jsn", "x"]; issue=NOW, download=answer)          # version 1 went on without the file that was asked for
            @test_throws ErrorException outlook_now(["--json", "--cache", "x"]; issue=NOW, download=answer)      # version 2 took "--cache" for the name of the file
            @test_throws ErrorException outlook_now(["--seconds", "soon"]; issue=NOW, download=answer)
            for args in (["--cache"], ["--archive", "arc", "--cache"], ["--json", ""],
                          ["--seconds", "Inf"], ["--cache", "x", "--cache", "y"], ["stray"])
                @test_throws ErrorException outlook_now(args; issue=NOW, download=answer)
            end
            yield()
            @test isempty(ASKED)
            @test isempty(readdir())
        end
    end
end
@testset "14. An empty or old list is no quiet Sun" begin
    o, text = program("CMEAnalysis" => "[]"); @test o.catalogue == "partial" && [c.id for c in o.cmes] == [NAME] && noted(o, "CME analyses", "empty") && occursin("ONLY IN PART", text)
    @test asked("startDate=2026-10-23") == 2 && (program(); asked("startDate=2026-10-23") == 0)                                                             # an empty list is asked for again, a good one is not
    first_empty(far) = url -> occursin("startDate=2026-12-13", url) ? "[]" : far
    o, _ = program("WSAEnlil" => first_empty(SIMULATIONS)); @test o.catalogue == "ok" && o.simulations_running && o.cmes[1].simulated && odds(o) == odds(all_well)
    o, _ = program("CMEAnalysis" => first_empty(ANALYSES), "WSAEnlil" => url -> occursin("startDate=2026-12-13", url) ? SIMULATIONS : error("no route")); @test o.catalogue == "ok" && o.cmes[1].simulated && odds(o) == odds(all_well)      # each answer holds one of the lists
    o, _ = program("WSAEnlil" => "[]"); @test o.catalogue == "partial" && !o.simulations_running && !o.cmes[1].simulated && noted(o, "CME simulations", "empty")
    unknown, _ = program("WSAEnlil" => ErrorException("no route")); @test o.cmes[1].chance_to_reach == unknown.cmes[1].chance_to_reach                       # an empty list says no more than none
    young = "2026-12-22T15:00:00-CME-001"; o, _ = program("CMEAnalysis" => JSON.json([(; cone(young, 900.0, "2026-12-22T19:00Z")..., submissionTime="2026-12-22T19:30Z")]), "WSAEnlil" => "[]"); @test o.catalogue == "ok" && o.simulations_running && [c.id for c in o.cmes] == [young]      # too early for a run
    young_list = JSON.json([(; cone(young, 900.0, "2026-12-22T19:00Z")..., submissionTime="2026-12-22T19:30Z")]); o, _ = program("CMEAnalysis" => young_list, "WSAEnlil" => ErrorException("no route")); @test o.catalogue == "partial" && !o.simulations_running      # here only the failed request tells it
    silent(n, days) = JSON.json([(; cone("$(floor(NOW, Second) - Day(days) - Hour(8k))-CME-001", 500.0, string(NOW - Day(days) - Hour(8k) + Hour(5)))..., longitude=90.0, submissionTime=string(NOW - Day(days) - Hour(8k) + Hour(7)), link="https://x/DONKI/view/CMEAnalysis/$k/1") for k in 1:n])
    o, text = program("CMEAnalysis" => silent(5, 5), "WSAEnlil" => "[]"); @test o.catalogue == "stale" && noted(o, "2026-12-17T18:54:30", "not kept up to date") && occursin("NOT KEPT UP TO DATE", text)
    @test program("CMEAnalysis" => silent(3, 5), "WSAEnlil" => "[]")[1].catalogue == "ok" && program("CMEAnalysis" => silent(5, 4), "WSAEnlil" => "[]")[1].catalogue == "ok"      # few CMEs before the pause, or a pause of four days: a quiet Sun
    last_year = JSON.json([(; cone("2025-12-21T08:00:00-CME-001", 900.0, "2025-12-21T12:00Z")..., submissionTime="2025-12-21T14:00Z")]); o, _ = program("CMEAnalysis" => last_year, "WSAEnlil" => ""); @test o.catalogue == "unavailable" && noted(o, "another time")
end
@testset "15. Compiling does not use up the time" begin
    start = DateTime(2026, 1, 10, 9)
    for (url, period) in (("rtsw_mag",1), ("rtsw_wind",1), ("epam",5))
        times = [DateTime(row.time_tag) for row in JSON.parse(LiveInputs.invented_answer(url))]
        @test times == collect(start:Minute(period):start+Minute(179))
    end
    begun = DateTime(2026, 1, 10, 12); c = LiveInputs.read_catalogue(begun, nothing, 60, LiveInputs.Loader(LiveInputs.invented_answer)); s = LiveInputs.read_sources(begun, LiveInputs.Loader(LiveInputs.invented_answer))      # the invented answers go through every step
    @test LiveInputs.PREPARED[] && c.status === :ok && length(c.cmes) == 1 && length(c.cmes[1].runs) == 1 && isempty(c.problems) && isempty(s.problems)
    @test all(k -> k === :storm_share || isfinite(getfield(s.state, k)), CMEStormOdds.STATE_NUMBERS)
    stops = Dict{String,Float64}(); t0 = time(); fetch_catalogue(NOW; seconds=40, download=(url; stop) -> (stops[url] = stop - t0; occursin("startDate=2026-12-13", url) ? "" : answer(url; stop)))
    @test length(stops) == 4 && all(((u, s),) -> occursin("startDate=2026-12-13", u) ? 20 <= s < 25 : 40 <= s < 45, stops)      # the first request may take half of the time, so that the second one keeps the other half
end
@testset "16. Entries that break off the reading" begin
    o, _ = program("CMEAnalysis" => replace(ANALYSES, "[{" => "[{\"a\\u0000\":1},{"; count=1)); @test o.catalogue == "partial" && [c.id for c in o.cmes] == [NAME] && noted(o, "CME analyses", "1 entries")
    o, _ = program("CMEAnalysis" => ANALYSES[1:end-1] * "," * replace(ANALYSES[2:end], NAME => "2026-12-21T09:00:00-CME-\\uZZZZ")); @test NAME in [c.id for c in o.cmes] && length(o.days) == 3
    o, _ = program("WSAEnlil" => replace(SIMULATIONS, "[{" => "[{\"a\\u0000\":1},{"; count=1)); @test o.catalogue == "partial" && o.cmes[1].simulated
    o, _ = program("kyoto-dst" => "[[\"time\\u0000\",\"dst\"],[\"2026-12-22 15:00:00\",\"-31\"]]"); @test o.state.dst ≈ -12 && noted(o, "Dst of the last week")                                 # the monthly file stands in
end
@testset "Atomic CME records use the model that made the forecast" begin
    mktempdir() do dir
        text = read(joinpath(@__DIR__, "reference", "cme_storm_odds", "model_test_2026.toml"), String)
        path, json = joinpath(dir, "run.toml"), joinpath(dir, "run.json")
        write(path, text)
        write(json * ".part", "another write")
        function mock(url; stop)
            write(path, text * "\n")
            return "[]"
        end
        args = ["--model", path, "--json", json, "--archive", joinpath(dir, "archive"), "--cache", joinpath(dir, "cache")]
        redirect_stdout(devnull) do
            outlook_now(args; issue=DateTime(2016, 5, 22), download=mock)
            @test JSON.parse(read(json, String)).model.sha256 == bytes2hex(sha256(text))
            outlook_now(args; issue=DateTime(2016, 5, 22), download=mock)
            @test JSON.parse(read(json, String)).model.sha256 == bytes2hex(sha256(text * "\n"))
        end
        @test read(json * ".part", String) == "another write"
        dirs = readdir(joinpath(dir, "archive"); join=true)
        @test length(dirs) == 2 && all(d -> isfile(joinpath(d, "outlook.json")), dirs)
        @test_throws ErrorException outlook_now(["--model", path, "--json", path]; issue=DateTime(2016, 5, 22), download=mock)
        @test read(path, String) == text * "\n"
    end
end

@testset "17. Files that cannot be written" begin
    file = tempname(); write(file, "a file, no folder"); text = tempname()
    open(io -> redirect_stderr(() -> program(; more=["--archive", file]), io), text, "w"); @test occursin("NOT WRITTEN", read(text, String))
    folder = mktempdir(); program(; more=["--archive", folder]); @test readdir(folder) == ["20261222T195430-model_test_2026"] && "outlook.json" in readdir(joinpath(folder, "20261222T195430-model_test_2026"))      # two models may share the folder
end
@testset "18. Wrong year in the name of a CME" begin
    wrong = "2025-12-21T08:00:00-CME-001"; o, _ = program("CMEAnalysis" => replace(ANALYSES, NAME => wrong), "WSAEnlil" => replace(SIMULATIONS, NAME => wrong))
    @test o.catalogue == "ok" && [c.id for c in o.cmes] == [wrong] && noted(o, wrong, "time in the name does not fit") && abs(DateTime(o.cmes[1].first_sight) - DateTime(2026, 12, 21, 8)) < Hour(1)
    @test o.cmes[1].simulated && o.cmes[1].arrival.centre == all_well.cmes[1].arrival.centre && all(isapprox.(odds(o), odds(all_well); atol=0.01))
end
@testset "19. A blank in a name, a run of the future" begin
    spaced = JSON.json([simulation("2026-12-24T02:00Z"; inputs=[cone(NAME * " ", 900.0, "2026-12-21T12:00Z")])]); o, _ = program("WSAEnlil" => spaced); @test odds(o) == odds(all_well) && length(o.cmes) == 1
    o, _ = program("WSAEnlil" => JSON.json([simulation("2026-12-24T02:00Z"), simulation(nothing; done="2027-12-21T16:00Z", name="WSA-ENLIL/2")])); @test odds(o) == odds(all_well) && noted(o, "WSA-ENLIL/2", "future")
end
@testset "20. Copies of another time" begin
    cache = mktempdir(); program(; cache); kept = only(filter(contains("dst_realtime-202612"), readdir(cache; join=true))); program(; cache); @test asked("dst2612") == 0
    f = Base.Filesystem.open(kept, Base.Filesystem.JL_O_RDWR); Base.Filesystem.futime(f, time() + 1e6, time() + 1e6); close(f); program(; cache); @test asked("dst2612") == 1                         # a date in the future says nothing about the age
    empty!(CHANGES); s = fetch_state(NOW; yearly_field=Inf, cache, download=answer); @test s.state.yearly_field ≈ 7 && any(contains("Inf"), s.problems)
    empty!(ASKED); fetch_state(NOW; dst_days=181, cache=nothing, download=answer); @test asked("dst_provisional/202607") == 1 && asked("dst_realtime/202607") == 0 && asked("dst_realtime/202612") == 1      # old months are tried first where they become provisional
end
@testset "21. Many CMEs" begin
    model = load_model(joinpath(@__DIR__, "reference", "cme_storm_odds", "model_test_2026.toml")); many(n) = [CME("c$k", NOW - Hour(40), [ConeFit(NOW - Hour(30), 700, 0, 0, 40, NOW - Hour(35))]) for k in 1:n]
    f = [forecast(model, EarthState(), many(n), NOW, NOW, NOW + Day(1)) for n in (1, 19, 20, 21, 40)]; @test [length(x.cmes) for x in f] == [1, 19, 20, 21, 40]                                          # version 2 used 20 of them at most
    @test issorted([storm_odds(x, 200) for x in f]; lt=<=)
end
@testset "22. A measured rise of the field never lowers the chance of a deep storm" begin
    live = load_model(joinpath(@__DIR__, "..", "deploy", "cme_storm_odds", "model_live.toml")); cme = CME("due", NOW - Hour(40), [ConeFit(NOW - Hour(36), 1500, 0, 0, 45, NOW - Hour(37))], [Simulation(NOW - Hour(30), NOW + Hour(3))])
    chance(field, size) = storm_odds(forecast(live, EarthState(; field, dst=-10, wind_speed=420, southward=0.0, ions=0.0), [cme], NOW, NOW, NOW + Day(1)), size)
    # the same with and without a storm in progress, a southward field and the CME; on the first day a stronger southward field does not lower the chance either
    for dst in (0, -60, -180), south in (0.0, 2.0), list in (CME[], [cme]), lead in (0, 24)
        chances(; more...) = (f = forecast(live, EarthState(; (; dst, field=5.0, wind_speed=420, southward=south, ions=0.0, more...)...), list, NOW, NOW + Hour(lead), NOW + Hour(lead + 24)); [storm_odds(f, d) for d in (50, 100, 200, 300)])
        @test all(chances(field=12.0) .>= chances()) && (lead > 0 || all(chances(field=12.0, southward=9.0) .>= chances(field=12.0)))
    end
    @test all(size -> issorted([chance(b, size) for b in 3:1:40]), (50, 100, 200, 300))                                                                                                               # version 2: from 31 to 24 % at -100 nT between 3 and 10 nT
end
@testset "23. Values from after the time of issue" begin
    empty!(CHANGES); issue = NOW - Hour(3); read_at(download) = fetch_state(issue; yearly_field=7.0, cache=nothing, download); s = read_at(answer)
    only_before(url; stop=0) = (a = answer(url; stop); any(p -> occursin(p, url), ("rtsw", "epam")) ? JSON.json([r for r in JSON.parse(a) if DateTime(replace(first(r.time_tag, 19), " " => "T")) <= issue]) : a)
    @test length(s.newest) >= 4 && all(t -> issue - Hour(3) < t <= issue, values(s.newest)); cut = read_at(only_before)
    @test all(k -> isequal(getfield(s.state, k), getfield(cut.state, k)), CMEStormOdds.STATE_NUMBERS) && s.newest == cut.newest
end
@testset "24. Two months of Dst, each with its own values" begin
    o, _ = program("kyoto-dst" => ErrorException("no route"), "dst2611" => month_file(Date(2026, 11, 1), -12), "dst2612" => month_file(Date(2026, 12, 1), -50)); @test o.state.dst ≈ -50
end
@testset "25. What the readers tell a caller of their own" begin
    empty!(CHANGES); @test fetch_catalogue(NOW; download=answer).simulations
    push!(CHANGES, "WSAEnlil" => "[]"); c = fetch_catalogue(NOW; download=answer); empty!(CHANGES); @test c.status === :partial && !c.simulations              # the list is there, but wrongly empty
    for f in (() -> fetch_catalogue(NOW; download=answer), () -> fetch_state(NOW; yearly_field=7.0, cache=nothing, download=answer)); LiveInputs.PREPARED[] = false; f(); @test LiveInputs.PREPARED[]; end      # compiled before the limit of time begins
end
@testset "26. A width that no CME can have" begin                              # a missing value, and 45 degrees in radians
    for width in (0.0, 0.785)
        id = "2026-12-21T20:00:00-CME-009"; entry = merge(cone(id, 1500.0, "2026-12-21T22:00Z"), (halfAngle=width, submissionTime="2026-12-22T01:00Z", link="https://x/DONKI/view/CMEAnalysis/9/1"))
        r = LiveInputs.read_donki(JSON.parse(JSON.json([entry])), JSON.parse("[]")); @test isempty(r.cmes) && any(p -> contains(p, id) && contains(p, "half angle"), r.problems)
    end
end

end
end
