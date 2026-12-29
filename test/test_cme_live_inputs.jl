# Tests of the readers behind the storm odds of coronal mass ejections.
module CMELiveInputsTests
# Tests of LiveInputs.jl. No request leaves this computer. Expected values: worked out in plain Python from the same saved answers (reference/live), read off the public Kyoto table, or
# set by hand in small made-up answers. The download is tested against a small server that runs inside this program.
using Test, Dates, JSON, Random, Sockets
using SolarSINDy.CMEStormOdds, SolarSINDy.LiveInputs
sample(name) = read(joinpath(@__DIR__, "reference", "cme_storm_odds", "live", name), String)
analysis(id, filed, v; lat=0.0, lon=0.0, half=40.0, t21="2026-12-20T12:00Z", number=7, version=1, marked=true, feature="LE") =
    Dict{Symbol,Any}(:associatedCMEID => id, :submissionTime => filed, :speed => v, :latitude => lat, :longitude => lon, :halfAngle => half, :time21_5 => t21, :isMostAccurate => marked, :featureCode => feature, :versionId => version, :link => "https://x/DONKI/view/CMEAnalysis/$number/$version")
run_of(name, done, arrival, inputs; gb=false) = Dict{Symbol,Any}(:simulationID => name, :modelCompletionTime => done, :estimatedShockArrivalTime => arrival, :isEarthGB => gb, :cmeInputs => inputs)
input(id, v; t21="2026-12-20T12:00Z") = Dict{Symbol,Any}(:CMEID => id, :speed => v, :latitude => 0.0, :longitude => 0.0, :halfAngle => 40.0, :time21_5 => t21, :isMostAccurate => true)
const A, B = "2026-12-20T08:00:00-CME-001", "2026-12-20T09:00:00-CME-001"

@testset verbose=true "LiveInputs" begin

@testset "Times and numbers" begin
    t = DateTime(2026, 12, 22, 12, 35)
    @test LiveInputs.utc.(["2026-12-22T12:35Z", "2026-12-22 12:35", "2026-12-22T14:35+02:00", "2026-12-22T07:05:00-0530", " 2026-12-22 12:35:00.000 UTC"]) == fill(t, 5)
    @test LiveInputs.utc("2026-12-22 12:35:10.000") == t + Second(10)
    @test all(isnothing, LiveInputs.utc.([nothing, "", "soon", "2026-13-22T12:35Z", "2026-12-22", 5]))
    @test LiveInputs.number.([3, "3.5", " -4 ", 2.0f0]) == [3, 3.5, -4, 2] && all(isnan, LiveInputs.number.([nothing, "", "fast", true, Inf, "1e999"]))
end

@testset "Monthly Dst file" begin
    t, v, p = read_kyoto_month(sample("dst2610.txt")); d = Dict(zip(t, v))
    @test length(t) == 31 * 24 && t[1] == DateTime(2026, 10, 1) && t[end] == DateTime(2026, 10, 31, 23) && isempty(p)
    @test [d[DateTime(2026, 10, 1, h)] for h in 0:23] == [4, 3, 5, 7, 8, 11, 11, 12, 12, 12, 10, 9, 9, 8, 7, 7, 6, 5, 7, 8, 4, -1, -3, -3]      # first row of the table on the public page
    line = "DST2405*11PPX120  -3 -28 -51 -91   09999" * "9999"^19 * "9999\n"
    t, v, p = read_kyoto_month(line)
    @test v == [-328, -351, -391, -300] && t[4] == DateTime(2024, 5, 11, 3) && isempty(p)      # base value in units of 100 nT, 9999 = missing
    t, v, p = read_kyoto_month(replace(line, " -51" => " x51"))
    @test v == [-328, -391, -300] && t[2] == DateTime(2024, 5, 11, 2) && length(p) == 1 && startswith(p[1], "1 hours")      # one damaged number costs one hour
    t, v, p = read_kyoto_month(replace(line, "05*11" => "05*99") * line)
    @test length(v) == 4 && startswith(p[1], "24 hours")                      # an impossible date costs one day
    @test length(read_kyoto_month("<html>not here</html>").problems) == 1
end

@testset "Yearly OMNI file" begin
    text(b) = "2025 365 22 2612 71 71 64 64   5.4   5.1\n2025 365 23 2612 71 71 64 64 $b 999.9\nnot a line\n2025 999 23 2612 71 71 64 64   5.4 999.9\n"
    s = LiveInputs.read_omni_year(text("  6.6")); @test s.first == DateTime(2025, 12, 31, 22) && s.values == [5.4, 6.6]
    @test LiveInputs.read_omni_year(text("999.9")).values == [5.4]
    @test isempty(LiveInputs.read_omni_year("<html>").values)
end

@testset "State from saved answers" begin
    e = JSON.parse(sample("expected.json")); issue = DateTime(String(e.issue)); answers = (; wind=JSON.parse(sample("wind.json")), field=JSON.parse(sample("mag.json")), ions=JSON.parse(sample("ions.json")), dst_week=JSON.parse(sample("dst.json")))
    state, problems, newest = read_state(issue; answers..., dst_months=[sample("dst2610.txt"), sample("dst2611.txt")], yearly_field=7.5)
    @test state.dst ≈ e.dst && state.field ≈ e.field && state.wind_speed ≈ e.wind_speed && state.southward ≈ e.southward && state.ions ≈ e.ions
    @test state.storm_share ≈ e.storm_share && state.storm_share > 0 && state.yearly_field == 7.5
    @test state.past_dst.first == DateTime(2026, 10, 1) && state.past_dst.values[end] == 5 && newest["Dst"] == DateTime(2026, 12, 22, 19) && isempty(problems)
    empty_state, p, _ = read_state(issue)
    @test all(k -> isnan(getfield(empty_state, k)), CMEStormOdds.STATE_NUMBERS) && length(p) >= 5      # nothing available: everything missing and said so
    late, p, _ = read_state(issue + Hour(6); answers...)
    @test isnan(late.wind_speed) && isnan(late.southward) && any(contains("older than three hours"), p)      # a feed that stopped is not used as if it were fresh
    # records without the components of the field: the mean of the strengths of the minutes, which is larger here by 0.094 nT, and a word about it
    bare = [Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(r) if !(k in ("bx_gsm", "by_gsm"))) for r in answers.field]; s, p, _ = read_state(issue; answers..., field=bare, dst_months=[sample("dst2610.txt"), sample("dst2611.txt")], yearly_field=7.5)
    @test s.field ≈ 2.5787222222222224 && s.southward ≈ e.southward && length(p) == 1 && occursin("no components", p[1])
    # own series of the caller take the place of the sources, also with another spacing; the record of the newest value then has no entry
    own = ([issue - Minute(5k) for k in 0:100], fill(505.0, 101)); s, p, newest = read_state(issue; answers..., given=(; wind_speed=own))
    @test s.wind_speed == 505 && s.field ≈ e.field && !haskey(newest, "solar wind speed") && !any(contains("solar wind speed"), p)
    flagged = [merge(r, Dict("dsflag_p7" => 9)) for r in answers.ions]; @test isnan(read_state(issue; answers..., ions=flagged).state.ions)      # ions that NOAA itself calls bad
    s, p, _ = read_state(issue; answers..., given=(; field=([issue], [1.0, 2.0]), bz=[], dst="none", wind_speed=own))      # own series with mistakes: each costs its input and nothing else
    @test isnan(s.field) && isnan(s.southward) && isnan(s.dst) && s.wind_speed == 505 && s.ions ≈ e.ions && all(name -> any(contains(name), p), ("solar wind field", "southward field", "Dst"))
end

@testset "NOAA retransmissions do not change spacecraft coverage or instrument status" begin
    t = DateTime(2015,1,1)
    row(i, v) = Dict{Symbol,Any}(:source=>"ACE", :active=>true, :time_tag=>string(t-Minute(i)),
                                :overall_quality=>0, :proton_speed=>v)
    function series(rows)
        problems = String[]
        x = LiveInputs.noaa_series("wind",rows,:proton_speed,t,problems,Dict{String,DateTime}())
        return x, problems
    end
    a, b, old = row(0,400.), row(0,700.), row(1,410.)
    for rows in ([a,b,a,old], [b,old,a,a], [old,a,a,b])
        x, p = series(rows)
        @test x == ([t-Minute(1)], [410.])
        @test any(contains("conflict"), p)
    end
    x, p = series(fill(a,12))
    @test x == ([t], [400.]) && isempty(p)
    @test series([(; a...), (; old...)]) == series([old, a])
    @test series([(; a...), (; b...), (; old...)]) == series([a, b, old])
    for flag in (nothing, false, 0.1, "bad", 1)
        @test first(series([merge(a,Dict(:overall_quality=>flag))])) === nothing
    end
    backup = [merge(row(k,500. + k), Dict(:source=>"IMAP",:active=>false)) for k in 1:5]
    x, p = series(vcat(fill(a,4),backup))
    @test x[2] == collect(505.:-1.:501.) && any(contains("IMAP"),p)
    u = Dict{Symbol,Any}(:time_tag=>string(t), :bt=>5., :bx_gsm=>1., :by_gsm=>1., :bz_gsm=>-4.)
    v = merge(u,Dict(:bz_gsm=>4.))
    @test LiveInputs.noaa_series("field",[v,u],:bt,t,String[],Dict{String,DateTime}();
                                 parts=(:bx_gsm,:by_gsm,:bz_gsm)) === nothing
end

@testset "Choice of the spacecraft and stuck values" begin
    issue = DateTime(2026, 12, 22, 12); minutes = 1:360
    rows(craft, active, value) = [Dict{Symbol,Any}(:time_tag => string(issue - Minute(k)), :active => active, :source => craft, :bt => value(k), :overall_quality => 0) for k in minutes]
    field(list) = (p = String[]; (LiveInputs.noaa_series("field", list, :bt, issue, p, Dict{String,DateTime}()), p))
    wave(level) = k -> level + 0.01 * (k % 7)
    x, p = field(vcat(rows("SOLAR1", true, wave(5)), rows("ACE", false, wave(9)))); @test maximum(x[2]) < 6 && isempty(p)      # the active spacecraft alone, never a mixture
    x, p = field(vcat(rows("SOLAR1", false, wave(5)), rows("ACE", false, wave(9)))); @test allunique(x[1]) && length(p) == 1    # nobody marked as active: one of the others stands in
    x, p = field(vcat(rows("SOLAR1", true, k -> k > 20 ? 9999.9 : 5.0), rows("ACE", false, wave(9)))); @test minimum(x[2]) >= 9 && any(contains("ACE"), p)      # the active one gives next to nothing
    whole(craft, active, value, v) = [merge(r, Dict{Symbol,Any}(zip((:bx_gsm, :by_gsm, :bz_gsm), v))) for r in rows(craft, active, value)]       # the components come from the records that are chosen
    vectors(list) = LiveInputs.noaa_series("field", list, :bt, issue, String[], Dict{String,DateTime}(); parts=(:bx_gsm, :by_gsm, :bz_gsm)); x = vectors(vcat(whole("ACE", false, wave(9), (1, 2, 9)), whole("SOLAR1", true, wave(5), (-3, 4, 0.5))))
    @test length(x) == 4 && length(x[1]) == 360 && [unique(v) for v in x[2:4]] == [[-3], [4], [0.5]] && [unique(v) for v in vectors(vcat(whole("ACE", false, wave(9), (1, 2, 9)), whole("SOLAR1", true, k -> 7.77, (-3, 4, 0.5))))[2:4]] == [[1], [2], [9]]
    x, p = field(rows("SOLAR1", true, k -> k <= 60 ? 7.77 : 5 + 0.01 * (k % 7))); @test length(x[2]) == 300 && any(contains("same value"), p)      # one hour of the same number
    x, p = field(rows("SOLAR1", true, k -> 10 < k <= 50 ? 7.77 : 5 + 0.01 * (k % 7))); @test length(x[2]) == 320 && !(7.77 in x[2]) && any(contains("(7.77) 40 times"), p)      # part of an hour
    x, p = field(vcat(rows("SOLAR1", true, k -> k <= 200 ? 7.77 : 5 + 0.01 * (k % 7)), rows("ACE", false, wave(9)))); @test minimum(x[2]) >= 9 && any(contains("same value"), p) && any(contains("ACE"), p)      # another spacecraft stands in for the hanging one
    x, p = field(vcat(rows("SOLAR1", true, wave(5)), rows("ACE", false, k -> 7.77))); @test maximum(x[2]) < 6 && isempty(p)                         # what hangs on a spacecraft in reserve costs nothing
    x, p = field(rows("SOLAR1", true, k -> 10 < k <= 19 ? 7.77 : 5 + 0.01 * (k % 7))); @test length(x[2]) == 360 && isempty(p)                      # nine equal values are still taken for real
    x, p = field([merge(r, Dict{Symbol,Any}(:bz_gsm => k <= 40 ? -40.0 : -3.0)) for (k, r) in enumerate(rows("SOLAR1", true, wave(5)))]); @test length(x[2]) == 320 && any(contains("40 impossible"), p)      # no part of the field is larger than the whole
    ions(value) = (p = String[]; (LiveInputs.noaa_series("ions", [Dict{Symbol,Any}(:time_tag => string(issue - Minute(5k)), :p7 => value(k), :dsflag_p7 => 0) for k in 1:100], :p7, issue, p, Dict{String,DateTime}(); flag=:dsflag_p7), p))
    x, p = ions(k -> 500.0); @test x === nothing && any(contains("same value"), p)                                      # hanging ions
    x, p = ions(k -> 0.3); @test length(x[2]) == 100 && isempty(p)                                                      # the quiet background may repeat itself
    x, p = field(rows("SOLAR1", true, k -> 4000.0)); @test x === nothing && any(contains("no valid value"), p)
    bad = rows("SOLAR1", true, wave(5)); foreach(r -> r[:overall_quality] = 1, bad); @test field(bad)[1] === nothing            # values that NOAA itself calls bad
    text = rows("SOLAR1", true, k -> string(5 + 0.01 * (k % 7))); @test length(field(text)[1][2]) == 360                       # numbers as text
end

@testset "Catalogue" begin
    list = [analysis(A, "2026-12-20T13:00Z", 700.0), analysis(A, "2026-12-20T15:00Z", 800.0; version=2), analysis(B, "2026-12-20T14:00Z", 9974.0), analysis(B, "2026-12-20T14:30Z", nothing), analysis(B, "2026-12-20T16:00Z", 974.0; number=9)]
    sims = [run_of("WSA/1", "2026-12-20T14:10Z", "2026-12-23T01:00Z", [input(A, 700.0)]; gb=true), run_of("WSA/1", "2026-12-20T14:10Z", "2026-12-23T01:00Z", [input(A, 700.0)]), run_of("WSA/2", "2026-12-20T17:00Z", nothing, [input(A, 800.0), input(B, 974.0)])]
    cmes, problems, unread = read_donki(list, sims)
    @test [c.id for c in cmes] == [A, B] && cmes[1].start == DateTime(2026, 12, 20, 8) && unread == 0
    @test length(cmes[1].runs) == 2 && cmes[1].runs[1].known == DateTime(2026, 12, 20, 15, 10) && cmes[1].runs[1].glancing      # one hour after the end of the run; the repeated run counts once
    v(c, h, m=0) = (f = CMEStormOdds.cone_at(c, DateTime(2026, 12, 20, h, m)); f === nothing ? nothing : f.speed)
    @test v(cmes[1], 12, 59) === nothing && v(cmes[1], 13) == 700 && v(cmes[1], 15) == 800
    @test v(cmes[2], 15) === nothing && v(cmes[2], 16) == 974                  # the typing error of 9974 km/s never counts
    @test length(problems) == 2 && any(contains("9974"), problems)
    @test CMEStormOdds.simulation_at(cmes[1], DateTime(2026, 12, 20, 15, 9)) === nothing
    last_run = CMEStormOdds.simulation_at(cmes[1], DateTime(2026, 12, 20, 18)); @test last_run.arrival === nothing && !last_run.hit      # the last run counts, here one without arrival
    live, _ = read_donki(list, sims; fetched=DateTime(2026, 12, 20, 17, 10)); @test live[1].runs[2].known == DateTime(2026, 12, 20, 17, 10)      # what is in the answer is known
    # times at the edges of the limits: 30 h after the first sight, arrival 5 and 124 h after the launch
    ok, p, _ = read_donki([analysis(A, "2026-12-20T13:00Z", 700.0; t21="2026-12-21T14:00Z")], [run_of("r$k", "2026-12-20T14:1$(k)Z", t, [input(A, 700.0)]) for (k, t) in enumerate(("2026-12-20T13:00Z", "2026-12-25T12:00Z"))])
    @test isempty(p) && ok[1].cones[1].time21 == DateTime(2026, 12, 21, 14) && all(r -> r.arrival !== nothing, ok[1].runs)
    off, p, _ = read_donki([analysis(A, "2026-12-20T13:00Z", 700.0; t21="2026-12-21T14:01Z")], [run_of("r$k", "2026-12-20T14:1$(k)Z", t, [input(A, 700.0)]) for (k, t) in enumerate(("2026-12-20T12:59Z", "2026-12-25T12:01Z"))])
    @test length(p) == 3 && all(r -> r.arrival === nothing && r.hit, off[1].runs)
    @test off[1].cones[1].time21 - DateTime(2026, 12, 20, 8) == Second(round(Int, 18 * 695700 / 700))      # first sight + 18 solar radii at 700 km/s = 4 h 58 min
    @test read_donki([], [run_of("n", "2026-12-20T14:10Z", "N/A", [input(A, 700.0)])]).cmes[1].runs[1].hit == false
    @test read_donki([], []).cmes isa Vector{CME}
    # of several analyses the marked one counts, then the leading edge before the shock front, then the newest
    speed(list) = CMEStormOdds.cone_at(read_donki(list, []).cmes[1], DateTime(2026, 12, 21)).speed; one = analysis(A, "2026-12-20T13:00Z", 700.0; number=1); two(; changes...) = analysis(A, "2026-12-20T15:00Z", 900.0; number=2, changes...)
    @test speed([one, two()]) == 900 && speed([one, two(marked=false)]) == 700 && speed([one, two(feature="SH")]) == 700
    # a cone that misses the Earth by nine degrees does not point to it, unless a run predicts an arrival
    miss = merge(one, Dict{Symbol,Any}(:longitude => 49.0)); near(runs) = CMEStormOdds.qualifies(read_donki([miss], runs).cmes[1], DateTime(2026, 12, 21)); @test !near([]) && near([run_of("r", "2026-12-20T14:10Z", "2026-12-23T01:00Z", [input(A, 700.0)])])
    # lost entries are counted: a run without readable inputs, an entry that is no record, a CME of which nothing can be read; a bad entry of a CME that is known otherwise is no loss
    lost(analyses, runs) = read_donki(analyses, runs).unread; good = analysis(A, "2026-12-20T13:00Z", 700.0)
    @test lost([good], [run_of("x", "2026-12-20T14:10Z", nothing, "junk")]) == lost([good, 5], []) == lost([good, analysis(B, "?", 700.0)], []) == 1 && lost([good, analysis(A, "?", 700.0)], []) == 0
end

@testset "Random damage" begin
    # 400 answers with one to four values replaced by nonsense: nothing may end the program, and the odds stay odds
    model, issue, rng = load_model(joinpath(@__DIR__, "reference", "cme_storm_odds", "model_test_2026.toml")), DateTime(2026, 12, 21, 12), Xoshiro(20261223)
    junk = Any[nothing, "", "abc", -999, 1e300, -1, true, Any[], Dict{Symbol,Any}(), Any[1, "x"], "2026-13-45T99:99Z", "0001-01-01T00:00Z", "9999-12-31T23:59Z", "é°", 10^18, NaN]
    wind() = Any[Dict{Symbol,Any}(:time_tag => string(issue - Minute(10k)), :active => true, :source => "SOLAR1", :proton_speed => 400.0 + k, :overall_quality => 0) for k in 1:30]
    function damage!(x)
        for _ in 1:rand(rng, 1:4)
            y = x
            while true
                k = rand(rng, y isa AbstractDict ? sort!(collect(keys(y))) : eachindex(y)); inner = y[k]
                inner isa Union{Dict{Symbol,Any},Vector{Any}} && !isempty(inner) && rand(rng) < 0.9 ? (y = inner) : (y[k] = rand(rng, junk); break)
            end
        end
    end
    stopped = String[]; reported = 0
    for trial in 1:400
        x = Any[Any[analysis(A, "2026-12-20T13:00Z", 700.0), analysis(B, "2026-12-20T14:00Z", 900.0; number=9)], Any[run_of("WSA/1", "2026-12-20T14:10Z", "2026-12-23T01:00Z", Any[input(A, 700.0)])], wind(), Any[Dict{Symbol,Any}(:time_tag => string(floor(issue, Hour) - Hour(k)), :dst => -10) for k in 1:30]]
        damage!(x)
        try
            c = read_donki(x[1], x[2]; fetched=issue); s = read_state(issue; wind=x[3], dst_week=x[4]); reported += !isempty(c.problems) || length(s.problems) > 4
            f = forecast(model, s.state, c.cmes, issue, issue, issue + Day(1)); 0 < storm_odds(f, 100) < storm_odds(f, 50) < 1 || error("no odds")
        catch err
            push!(stopped, "trial $trial: " * LiveInputs.reason(err))
        end
    end
    @test isempty(stopped)
    @test reported > 100
end

@testset "Download" begin
    # a server that answers with the given statuses, one per request; status 0 = accepts the connection and never answers
    function served(job, statuses...)
        port, server = listenany(ip"127.0.0.1", 18080); requests, held = String[], TCPSocket[]
        task = @async for status in statuses
            socket = accept(server); push!(held, socket); lines = String[]
            while (l = readline(socket)) != ""; push!(lines, l); end
            push!(requests, join(lines, '\n')); status == 0 && continue
            write(socket, "HTTP/1.1 $status X\r\nContent-Length: 4\r\nConnection: close\r\n\r\ntext"); close(socket)
        end
        try; return job("http://127.0.0.1:$(Int(port))/x"), requests
        finally; close(server); foreach(close, held); end
    end
    text, requests = served(url -> LiveInputs.download_text(url), 200); @test text == "text" && length(requests) == 1
    @test occursin("User-Agent: space-weather-client/1.0", requests[1]) && !occursin(r"@|From:|Referer:|Cookie:", requests[1])
    text, requests = served(url -> LiveInputs.download_text(url), 503, 200); @test text == "text" && length(requests) == 2      # an error of the server is asked again
    _, requests = served(url -> (@test_throws ErrorException LiveInputs.download_text(url)), 404, 200); @test length(requests) == 1      # a missing file is not
    seconds = @elapsed ((_, requests) = served(url -> (@test_throws Exception LiveInputs.download_text(url; stop=time() + 2)), 0, 0, 0, 0)); @test length(requests) == 1 && 1 < seconds < 10      # a silent server costs the limit and is not asked again after it
end

@testset "Cache" begin
    folder, problems, requests = mktempdir(), String[], Ref(0); long_text(x) = length(x) > 3
    text(answer; hours=1) = LiveInputs.cached_text(url -> (requests[] += 1; answer isa Exception ? throw(answer) : answer), "https://x", folder, "a.txt", hours, problems; good=long_text)
    @test text("first") == "first" && text("second") == "first" && requests[] == 1                      # valid for one hour
    @test text("third"; hours=0) == "third" && text("fourth") == "third" && isempty(problems)           # too old: asked again and kept again
    @test text(ErrorException("no route"); hours=0) == "third" && occursin("no route", problems[end])      # no answer: the old copy, and it is said so
    @test text("bad"; hours=0) == "third" && occursin("damaged", problems[end]) && read(joinpath(folder, "a.txt"), String) == "third"      # a damaged answer does not replace a good copy
    folder = mktempdir(); @test text("bad") == "bad" && isempty(readdir(folder)) && (@test_throws ErrorException text(ErrorException("no route"))) isa Test.Pass
end

@testset "Files that are kept" begin
    folder, problems = mktempdir(), String[]
    LiveInputs.keep(folder, "a.txt", "text", problems); LiveInputs.keep(nothing, "b.txt", "text", problems); LiveInputs.keep(folder, "c.txt", ErrorException("x"), problems)
    @test readdir(folder) == ["a.txt"] && isempty(problems)
    LiveInputs.keep(folder, "a.txt", "updated", problems)
    @test read(joinpath(folder, "a.txt"), String) == "updated" && isempty(problems)
    blocked = mkdir(joinpath(folder, "blocked"))
    marker = joinpath(blocked, "example")
    write(marker, "existing")
    failures = String[]
    LiveInputs.keep(folder, "blocked", "new", failures)
    @test length(failures) == 1 && isfile(marker) && read(marker, String) == "existing"
    LiveInputs.keep(joinpath(folder, "a.txt"), "d.txt", "text", problems); @test length(problems) == 1      # a place where nothing can be written is named and costs nothing else
end

end
end
