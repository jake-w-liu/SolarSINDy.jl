# Tests of the storm forecaster. Expected values come from hand calculations, closed forms and general properties.
module StormForecasterTests
using Test, Dates, Random, SHA
using SolarSINDy; const SF = SolarSINDy.StormForecaster

# round coefficients that can be checked by hand
const Q0 = SF.StormEquation(10, 8, 5, 0.5, 6, 4, 50, 0.5, 0.1, 80, 3)

"Forty days of plausible wind and index with one storm; `seed` changes the noise."
function sample_history(; days=40, seed=1, storm_bin=288 * (days - 3))
    r = MersenneTwister(seed); n = 288days; smooth(x) = [sum(view(x, max(j - 11, 1):j)) / (j - max(j - 11, 1) + 1) for j in eachindex(x)]
    by = 3 .* smooth(randn(r, n)) .* 3; bz = 3 .* smooth(randn(r, n)) .* 3; bx = 2 .* smooth(randn(r, n)) .* 3
    v = 420 .+ 40 .* sin.((1:n) ./ 900) .+ randn(r, n); d = 5 .+ smooth(randn(r, n)); t = 8e4 .+ 1e3 .* randn(r, n)
    for j in storm_bin:min(storm_bin + 143, n); bz[j] -= 18; v[j] += 250; d[j] += 10; end
    b = sqrt.(bx .^ 2 .+ by .^ 2 .+ bz .^ 2) .+ 0.1; p = SF.dynamic_pressure.(d, v)
    index = zeros(n); x = 0.0
    for j in 1:n
        e = v[j] * max(-bz[j], 0) * 1e-3; x += (SF.injection(Q0, e, p[j]) - x / SF.fast_decay(Q0, e)) / 12; index[j] = x + SF.pressure_level(Q0, p[j])
    end
    dst = [sum(view(index, 12h+1:12h+12)) / 12 - 4 for h in 0:n÷12-1]
    return (; bx, by, bz, b, v, n=d, t, p, index, dst)
end
history(s; origin=DateTime(2015, 1, 1)) = SF.StormHistory(origin, s.bx, s.by, s.bz, s.b, s.v, s.n, s.t, s.p, s.index, 0, s.dst)
altered(s; changes...) = merge(map(copy, s), (; changes...))
"Whether this process still holds a file of `folder` open. Linux lists the open files. Windows does not remove one, so the files are gone after this question."
function still_open(folder)
    Sys.islinux() && return any(f -> islink(f) && startswith(readlink(f), realpath(folder)), readdir("/proc/self/fd"; join=true))
    try; foreach(rm, readdir(folder; join=true)); return false; catch e; e isa Base.IOError || rethrow(); return true; end
end
content(x) = x
content(x::Vector{SF.ErrorDistribution}) = [(d.scores, d.values, d.tail, d.lower_slope) for d in x]
same(a, b) = all(k -> isequal(content(getfield(a, k)), content(getfield(b, k))), fieldnames(SF.StormForecast))

"The text file of a wind spread."
function spread_text(s::SF.WindSpread)
    line(key, x) = key * " = " * join(x, ',') * "\n"
    return line("levels", s.levels) * line("edges", s.edges) * join(line("centres_$h", s.centres[:, h]) * join(line("quantiles_$(h)_$c", s.quantiles[:, c, h]) for c in axes(s.centres, 1)) * line("places_$h", s.places[:, h]) for h in 1:7) *
           join(line("bursts_$b", s.bursts[:, b]) for b in eachindex(s.edges))
end

include("test_exact_decay.jl")

@testset "storm equation" begin
    @test SF.injection(Q0, 0.5, 3.0) == 0 && SF.injection(Q0, 0.0, 50.0) == 0
    @test SF.injection(Q0, 50.5, 12.0) ≈ -5 * 50 / sqrt(2) * 2 rtol = 1e-12                # x = Es, (12/3)^0.5 = 2
    @test SF.injection(Q0, 1e7, 3.0) ≈ -250 rtol = 1e-6                                     # limit a * Es
    @test SF.injection(Q0, 10.5, 0.0) ≈ -50 / sqrt(1.04) * sqrt(0.1) rtol = 1e-12            # smallest pressure 0.3 nPa
    @test SF.fast_decay(Q0, 0.0) == 9 && SF.fast_decay(Q0, 4.0) == 6 && SF.fast_decay(Q0, 8.0) == 5 && isapprox(SF.fast_decay(Q0, 1e6), 3; atol=1e-4)
    @test SF.pressure_level(Q0, 4.0) == 12
    # no driving: exponential decay towards the pressure level with 9 h for the fast and 80 h for the slow part
    hours = zeros(7); steps = 84; level = -100.0
    last = SF.run_storm!(hours, Q0, zeros(steps), fill(4.0, steps), level, 4.0, -30.0)
    exact(h) = 12 + (-112 + 30) * 9 * (exp(-(h - 1) / 9) - exp(-h / 9)) - 30 * 80 * (exp(-(h - 1) / 80) - exp(-h / 80))
    @test all(h -> isapprox(hours[h], exact(h); atol=0.35), 1:7)                             # step error of the order 5 min / (2 * 9 h) of 82 nT
    @test last ≈ 12 - 82 * (1 - 1 / 108)^84 - 30 * (1 - 1 / 960)^84 rtol = 1e-10
    # constant driving for a long time: input times decay time for both parts
    long = zeros(1000); SF.run_storm!(long, Q0, fill(5.5, 12000), fill(3.0, 12000), 0.0, 3.0, 0.0); rate = -25 / sqrt(1.01)
    @test long[end] ≈ 0.9 * rate * (3 + 6 / (1 + 5.5 / 4)) + 0.1 * rate * 80 + 10sqrt(3) - 8 rtol = 1e-4
    # a deeper level needs a stronger field
    lowest(e) = (x = zeros(7); SF.run_storm!(x, Q0, fill(e, 84), fill(5.0, 84), -20.0, 5.0, 0.0); minimum(x))
    @test issorted([lowest(e) for e in (0, 1, 3, 10, 30, 100, 300, 1000)]; rev=true)
    @test_throws ArgumentError SF.StormEquation(10, 8, -5, 0.5, 6, 4, 50, 0.5, 0.1, 80, 3)
    @test_throws ArgumentError SF.StormEquation(10, 8, 5, 0.5, 6, 4, NaN, 0.5, 0.1, 80, 3)
end

@testset "second equation" begin
    # small steps of dD*/dt = -4.4 (E - 0.49) - D*/tau, independent of the exact step of the module
    function fine(level, start_pressure, field, pressure)
        x = level - 7.26sqrt(start_pressure) + 11; hours = zeros(7); parts = 300
        for k in 1:84, i in 1:parts
            e = field[k]; tau = 2.40exp(9.74 / (4.69 + e)); x += ((e > 0.49 ? -4.4 * (e - 0.49) : 0.0) - x / tau) / 12 / parts
            i == parts && (hours[(k-1)÷12+1] += (x + 7.26sqrt(pressure[k]) - 11) / 12)
        end
        return hours
    end
    h = history(sample_history()); q = Q0; wind_run = SF.WindRun(q, h)
    for issue in (60 * 24 * 37 + 120, 60 * 24 * 37 + 360, 60 * 24 * 38), late in (0, 12)
        k = SF.known_at(issue); known = SF.KnownUntil(k.field - late, k.plasma - late, k.index, k.hour); ws = SF.Workspace(); s = SF.prepare!(ws, h, q, wind_run, issue, known); field = zeros(84); pressure = zeros(84)
        for n in 1:84
            i = s.now.first_step + n - 1; after = 5.0 * (i - SF.WINDOW_BINS); measured(x, now) = isfinite(x[i]) ? x[i] : now
            field[n] = after <= 0 ? measured(ws.window.driver, s.now.driver) : 0.35 + (s.now.driver - 0.35) * exp(-after / 360); pressure[n] = after <= 0 ? measured(ws.window.pressure, s.now.pressure) : 2 + (s.now.pressure - 2) * exp(-after / 600)
        end
        out = SF.run_second!(zeros(8), ws.window, s.now, s.level); @test all(isapprox.(out[1:7], fine(s.level, s.now.arriving_pressure, field, pressure); atol=0.02)) && out[8] == minimum(out[1:7])
    end
    # weights by hand
    o = SF.SecondOpinion(0.6, -100, 0.8, -2000); w(k, level, o=o) = SF.opinion_weight(o, k, Float64(level))
    @test all(k -> w(k, -100) == 0 && w(k, 30) == 0, 1:7) && w(1, -500) == 0 && w(4, -200) ≈ 0.3 && w(7, -200) ≈ 0.6 && w(7, -150) ≈ 0.3 && w(7, -500) == 0.8
    # beyond the training: the weight grows to its limit within 50 nT, and the larger of both weights counts
    p = SF.SecondOpinion(0, -100, 0.8, -90); @test w(7, -90, p) == 0 && w(7, -115, p) ≈ 0.4 && w(7, -140, p) ≈ 0.8 && w(7, -500, p) ≈ 0.8 && w(4, -140, p) ≈ 0.4 && w(1, -500, p) == 0
    p = SF.SecondOpinion(0.6, -100, 0.8, -150); @test w(7, -150, p) ≈ 0.3 && w(7, -175, p) ≈ 0.45 && w(7, -200, p) ≈ 0.8 && w(4, -200, p) ≈ 0.4 && w(4, -500, p) == 0.8
    for wrong in ((-0.1, -100, 0.8, -300), (0.1, 10, 0.8, -300), (0.1, -100, 1.1, -300), (NaN, -100, 0.8, -300), (0.1, -100, 0.8, 5), (0.1, -100, 0.8, NaN)); @test_throws ArgumentError SF.SecondOpinion(wrong...); end
end

@testset "zero level" begin
    # five equations with a known answer
    r = MersenneTwister(8); a = randn(r, 9, 5); a = a' * a; b = randn(r, 5); @test all(isapprox.(SF.solve_five!([a b]), a \ b; rtol=1e-9))
    s = sample_history(); q = Q0; h = history(s); run = SF.WindRun(q, h); hours = length(s.dst)
    # the index from the wind alone: one run of the equation over the whole history, 50 minutes later than at L1
    shift = SF.DRIVEN_TRAVEL_STEPS; long = zeros(hours); e = [s.v[j] * max(-s.bz[j], 0) * 1e-3 for j in eachindex(s.v)]
    SF.run_storm!(long, q, [zeros(shift); e[1:end-shift]], [fill(2.0, shift); s.p[1:end-shift]], SF.pressure_level(q, 2.0), 2.0, 0.0)
    @test all(t -> isapprox(run.driven[t], long[t]; atol=1e-6), 1:hours) && minimum(long) < -200 && all(>(0.99), run.measured[60:end])
    # weighted regression written out, from the hours of the last two weeks; the second time the depth of an hour is counted from the first result
    issue = 60 * 24 * 37 + 360; k = SF.known_at(issue)
    function direct(dst, last)
        t = [t for t in k.hour-335:last if isfinite(dst[t+1])]; x = [f(m * (i % 24 + 0.5) / 24 * 2pi) for i in t, (f, m) in ((cos, 0), (cos, 1), (sin, 1), (cos, 2), (sin, 2))]
        y = [dst[i+1] - run.driven[i+1] for i in t]; c = zeros(5)
        for _ in 1:2
            w = [run.measured[i+1]^2 * exp((i - k.hour) / 120) / (1 + (min(dst[i+1] - z, run.driven[i+1], 0) / 30)^2) for (i, z) in zip(t, x * c)]
            c = (x' * (w .* x) + [i == j ? (i == 1 ? 15.0 : 30.0) : 0.0 for i in 1:5, j in 1:5]) \ (x' * (w .* y))
        end
        return m -> c[1] + c[2]cos(2pi * m / 1440) + c[3]sin(2pi * m / 1440) + c[4]cos(4pi * m / 1440) + c[5]sin(4pi * m / 1440)
    end
    level(d; known=k, run=run, origin=h.origin) = SF.zero_level!(zeros(5, 6), SF.StormHistory(h, d), run, known, known.hour)
    wave = [6 + 5cos(2pi * (t % 24 + 0.5) / 24) for t in 0:hours-1]; other = s.dst .+ wave
    for d in (s.dst, other); z = level(d); g = direct(d, k.hour); @test all(m -> isapprox(SF.zero_at(z, issue + m), g(360 + m); atol=1e-9), 0:97:1440); end
    # a level that has lasted for two weeks is found up to the weight of the ridge: with W hours of data W / (W + 15) of the constant and
    # W/2 / (W/2 + 30) of a daily wave, whose mean square is 1/2
    a, b = level(s.dst), level(other); W = a.hours; seen(m) = 6 * W / (W + 15) + 5 * (W / 2) / (W / 2 + 30) * cos(2pi * m / 1440)
    @test 80 < W < 120 * (1 - exp(-336 / 120)) + 1 && all(m -> isapprox(SF.zero_at(b, m) - SF.zero_at(a, m), seen(m); atol=0.4), 0:60:1440)
    # it stays in the forecast; without it the equation takes it for a storm that decays
    lift(c) = SF.StormHistory(h.origin, s.bx, s.by, s.bz, s.b, s.v, s.n, s.t, s.p, s.index .+ c, 0, s.dst .+ c); quiet = 60 * 24 * 36
    m = SF.equation_only_model(q); change(c, at=quiet) = SF.forecast(m, lift(c), at).hourly .- SF.forecast(m, h, at).hourly; @test all(>(9), change(12)) && all(<(-25), change(-30))
    # The depth of a storm is counted from it, so the ranges and the share of the second equation do not take a wrong level for a deeper storm. The ridge leaves
    # 15 / (W + 15) of 30 nT in the depth, about 4 nT; what of this decays within seven hours widens the ranges a little.
    width(c, at) = (f = SF.forecast(m, lift(c), at); f.high .- f.low)
    @test all(isapprox.(width(-30, quiet), width(0, quiet); rtol=0.1)) && all(isapprox.(width(-30, issue), width(0, issue); rtol=0.05)) && all(x -> -30 < x < -26, change(-30, issue))
    function depths(c, at)
        moved = lift(c); wind = SF.WindRun(q, moved); space = SF.Workspace(SF.naming_writer(), SF.naming_writer()); state = SF.prepare!(space, moved, q, wind, at, SF.known_at(at)); SF.main_inputs!(space, moved, q, wind, state)
        present = SF.zero_at(state.zero, at); input(name) = Float64(space.inputs.values[findfirst(==(name), space.inputs.names)]); return state.level - present, SF.rolling_hour(moved, at) - present, input("level"), input("dst_0")
    end
    for at in (quiet, issue), c in (0, -30); depth, hour_depth, first_input, second_input = depths(c, at); @test isapprox(first_input, depth; atol=1e-4) && isapprox(second_input, hour_depth; atol=1e-4); end
    @test 1 < depths(0, quiet)[1] - depths(-30, quiet)[1] < 30 * 15 / 95 && depths(-30, issue)[1] < -300
    lost = SF.KnownUntil(k.field - 288 * 15, k.plasma - 288 * 15, k.index, k.hour); none = SF.zero_level!(zeros(5, 6), h, run, lost, k.hour); @test none.hours == 0 && all(==(0), none.waves)      # no hour with known wind in two weeks
    # hours after the last known wind and hours in a long gap of the wind do not count
    late = SF.KnownUntil(k.field - 600, k.plasma, k.index, k.hour); z = level(s.dst; known=late); g = direct(s.dst, fld(k.field - 600 + shift, 12) - 1); @test all(m -> isapprox(SF.zero_at(z, issue + m), g(360 + m); atol=1e-9), 0:97:1440)
    ended = altered(s); ended.bz[k.field-599:end] .= NaN; e = SF.zero_level!(zeros(5, 6), history(ended), SF.WindRun(q, history(ended)), k, k.hour); @test e.waves == z.waves && 40 < e.hours < level(s.dst).hours      # a stream that stopped two days ago
    gap = altered(s); gap.v[k.field-3000:k.field-100] .= NaN; holes = SF.WindRun(q, history(gap)); @test holes.measured[(k.field-200)÷12] < 1e-6 && level(s.dst; run=holes).hours < 0.35level(s.dst).hours
    # an origin at another hour of the day changes nothing
    cut(x, n) = x[n+1:end]; moved = SF.StormHistory(h.origin + Hour(7), (cut(x, 84) for x in (s.bx, s.by, s.bz, s.b, s.v, s.n, s.t, s.p, s.index))..., 0, cut(other, 7))
    f = SF.forecast(m, moved, issue - 420); g = SF.forecast(m, SF.StormHistory(h, other), issue); @test f.time == g.time && isapprox(f.hourly, g.hourly; atol=0.02)
end

@testset "pressure after the newest measurement" begin
    hours = [4.0, 6, 8, 7, 5, 3, 2]
    @test SF.later_pressure(10.0, 600.0, false, hours) ≈ 2 + 8exp(-1) && SF.later_pressure(10.0, 0.0, true, hours) == 10 && SF.later_pressure(10.0, 15.0, true, hours) ≈ 7
    @test all(k -> isapprox(SF.later_pressure(10.0, 60.0k - 30, true, hours), hours[k]), 1:6) && SF.later_pressure(10.0, 60.0, true, hours) ≈ 5 && isapprox(SF.later_pressure(10.0, 600.0, true, hours), 2; atol=0.01)
    # beyond the seventh hour both go back to their ordinary values with a time of ten hours, 17 hours after the newest measurement by 63%; of the drawn winds only strong ones do
    strong = [fill(5.0, 6); 4.0]; @test isapprox(SF.later_pressure(10.0, 1020.0, true, strong), 2 + 2exp(-1); atol=1e-2) && isapprox(SF.continued(:predicted, 8.0, 1020.0, strong), 0.35 + 3.65exp(-1); atol=1e-2) && isapprox(SF.continued(:predicted, 8.0, 420.0, strong), 4; atol=1e-2)
    @test SF.late_factor(4.0, 1020.0) ≈ (0.35 + 3.65exp(-1)) / 4 && SF.late_factor(4.0, 420.0) == 1 && SF.late_factor(0.2, 1020.0) == 1
    # the runs use the predicted pressure only when all seven hours have one; higher pressure lifts the index at once
    h = history(sample_history()); q = Q0; wind_run = SF.WindRun(q, h); issue = 60 * 24 * 36; run(p) = (ws = SF.Workspace(); s = SF.prepare!(ws, h, q, wind_run, issue, SF.known_at(issue)); ws.pressures .= p; copy(SF.main_inputs!(ws, h, q, wind_run, s).hourly))
    relaxed = run(fill(NaN, 7)); @test run([fill(9.0, 6); NaN]) == relaxed && all(run(fill(9.0, 7))[3:7, 2] .> relaxed[3:7, 2] .+ 5)
end

"""
Spread of the wind for tests. The value that followed is the prediction times `factors[l]` at the probabilities 0.1, 0.5 and 0.9. All winds
stand at `places`, or in pairs of opposite place. `shape` is the structure within every hour.
"""
function simple_spread(; factors=(1.0, 1.0, 1.0), places=[mod(0.5 + w * h * 0.0937, 0.98) + 0.01 for w in 1:32, h in 1:7], shape=ones(12))
    centres = [0.1, 0.2, 0.8]; places = size(places, 1) == 32 ? vcat(places, 1 .- places) : places
    return SF.WindSpread([0.1, 0.5, 0.9], repeat(centres, 1, 7), [f * c for f in factors, c in centres, _ in 1:7], places, [0.0, 0.5], hcat(shape, shape))
end

@testset "wind ensemble population moments" begin
    # A real identical column once yielded a positive spread and a different tree path.
    for x in (-4.153975163240227, 0.1, 127.5, -1.0e6)
        column = fill(x, 64)
        @test SF.wind_moments(column) == (x, 0.0)
        column[1:32] .= nextfloat(x)
        mean, sigma = SF.wind_moments(column)
        @test mean == Float64((BigFloat(x) + BigFloat(nextfloat(x))) / 2)
        @test sigma == (nextfloat(x) - x) / 2
    end
    offsets = collect(-32:31) ./ 1024
    for x in (0.0, -8192.0, 1048576.0)
        column = offsets .+ x
        mean, sigma = SF.wind_moments(column)
        exact = sum(BigFloat.(column)) / 64
        @test mean == Float64(exact)
        @test sigma == Float64(sqrt(sum(v -> abs2(BigFloat(v) - exact), column) / 64))
    end
end

@testset "winds that may follow" begin
    s = simple_spread(factors=(0, 1, 3)); winds = zeros(64, 7); hours = [1, 2, 3, 4, 5, 6, 12.0]; SF.draw_winds!(winds, s, hours, 10.0)
    # between two levels the ratio is a line: 0 at 0.1, m at 0.5, 3m at 0.9; beyond the last class (0.8) the shape stays
    expected(p, m) = m * (p <= 0.1 ? 0 : p <= 0.5 ? (p - 0.1) / 0.4 : p <= 0.9 ? 1 + 2 * (p - 0.5) / 0.4 : 3)
    @test all(isapprox(winds[w, h], expected(s.places[w, h], hours[h]); atol=1e-12) for w in 1:64, h in 1:7)
    @test SF.draw_winds!(winds, s, zeros(7), 10.0) ≈ [0.1 * 10 * expected(s.places[w, h], 1) for w in 1:64, h in 1:7]          # below the first class: its distribution
    # one certain wind without structure is the same as a run with the hourly means, whether the wind is new, an hour old or nine hours old. Beyond the seventh predicted
    # hour the driving goes back to 0.35 mV/m with a time of ten hours
    h = history(sample_history()); q = Q0; wind_run = SF.WindRun(q, h); issue = 60 * 24 * 37 + 360
    for old in (0, 12, 108)
        known = SF.KnownUntil(SF.known_at(issue).field - old, SF.known_at(issue).plasma - old, SF.known_at(issue).index, SF.known_at(issue).hour)
        ws = SF.Workspace(); state = SF.prepare!(ws, h, q, wind_run, issue, known); hours = max(state.size, 5.0) .* [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]; r = SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, hours, simple_spread(), state.size)
        field = copy(r.field); pressure = copy(r.pressure); measured = SF.WINDOW_BINS - state.now.first_step + 1       # steps with measured wind; negative when the wind is old
        fade(n) = n <= 84 ? 1.0 : (0.35 + (hours[7] - 0.35) * exp(-(5n - 420) / 600)) / hours[7]
        for k in 1:84
            n = k - measured; i = state.now.first_step + k - 1; n <= 0 && (field[k] = isfinite(ws.window.driver[i]) ? ws.window.driver[i] : state.now.driver; continue)
            m = hours[min((n - 1) ÷ 12 + 1, 7)] * fade(n); field[k] = n <= 6 ? m + (1 - (n - 0.5) / 6) * (state.now.driver - m) : m
        end
        column = zeros(7); SF.run_storm!(column, q, field, pressure, state.level, state.now.arriving_pressure, state.slow)
        @test r.base ≈ vcat(column, minimum(column)) && r.hourly[:, 1] ≈ column && all(<(1e-6), r.spread); certain = copy(column)
        @test all(iszero, r.spread)
        @test all(j -> r.many[j, :] == r.base, 1:64)
        # 64 different winds with bursts, each run on its own: mean, standard deviation and the mean of the lowest hours
        s = simple_spread(factors=(0, 1, 3), shape=1:12 |> x -> x ./ 6.5); single = zeros(8, 64)
        for w in 1:64
            for k in 1:84; n = k - measured; n > 0 || continue; m = hours[min((n - 1) ÷ 12 + 1, 7)]; e = expected(s.places[w, min((n - 1) ÷ 12 + 1, 7)], m) * ((n - 1) % 12 + 1) / 6.5 * fade(n); field[k] = n <= 6 ? e + (1 - (n - 0.5) / 6) * (state.now.driver - e) : e; end
            SF.run_storm!(column, q, field, pressure, state.level, state.now.arriving_pressure, state.slow); single[1:7, w] .= column; single[8, w] = minimum(column)
        end
        r = SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, hours, s, state.size); m = vec(sum(single, dims=2)) ./ 64
        @test r.base ≈ m && r.spread ≈ [sqrt(sum(abs2, single[k, :] .- m[k]) / 64) for k in 1:8] && (old > 84 || r.base[8] < minimum(r.base[1:7]))         # nine hours later the storm recovers in every wind
        # the mean of the runs is the forecast: twice each wind gives the runs of the two halves
        low = copy(SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, hours, simple_spread(places=fill(0.1, 64, 7), factors=(0, 1, 2)), state.size).base)
        high = copy(SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, hours, simple_spread(places=fill(0.9, 64, 7), factors=(0, 1, 2)), state.size).base)
        both = SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, hours, simple_spread(places=repeat([0.1, 0.9], 32, 7), factors=(0, 1, 2)), state.size)
        @test both.base ≈ (low .+ high) ./ 2 && both.spread ≈ abs.(high .- low) ./ 2 && (old > 84 || high[7] < certain[7] < low[7])
        # southward bursts within the hour gain more energy than a steady field of the same mean because of the threshold
        weak = fill(0.045 * state.size, 7); steady = copy(SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, weak, simple_spread(), state.size).base)
        burst = SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, weak, simple_spread(shape=[zeros(9); fill(4.0, 3)]), state.size); @test burst.base[7] < steady[7]
        # without a complete prediction or V*B there is one run and no spread
        for (x, size) in ((fill(NaN, 7), state.size), (hours, NaN)); r = SF.run_core!(ws.runs, q, ws.window, state.now, state.level, state.slow, x, simple_spread(), size); @test all(isnan, r.spread) && r.base[8] == minimum(r.hourly[:, 1]) && r.base[1:7] == r.hourly[:, 1]; end
    end
    # text file and refusals
    mktempdir() do folder
        path = joinpath(folder, "wind_spread.txt"); s = simple_spread(factors=(0, 1, 3), shape=[zeros(9); fill(4.0, 3)]); write(path, spread_text(s)); t = SF.read_wind_spread(path)
        @test all(k -> getfield(s, k) == getfield(t, k), fieldnames(SF.WindSpread))
        text = read(path, String); write(path, replace(text, "places_3" => "places_9")); @test_throws ArgumentError SF.read_wind_spread(path); write(path, text * "end\n"); @test_throws ArgumentError SF.read_wind_spread(path)
        @test !still_open(folder)                                                                                       # a refused file can be replaced at once
    end
    @test_throws ArgumentError simple_spread(factors=(1, 0.5, 2))
    @test_throws ArgumentError simple_spread(factors=(1, NaN, 2))
    @test_throws ArgumentError simple_spread(shape=fill(1.1, 12))
    @test_throws ArgumentError simple_spread(places=fill(1.0, 64, 7))
    @test_throws ArgumentError simple_spread(places=fill(0.5, 63, 7))
end

"Twenty days of constant wind and index. V Bs = 0.4 mV/m lies below the threshold of the equation. The index lies 6 nT below Dst."
function constant_history(change! = x -> nothing; origin=DateTime(2015, 3, 3), days=20)
    n = 288days; x = (bx=fill(1.0, n), by=fill(-2.0, n), bz=fill(-1.0, n), b=fill(5.0, n), v=fill(400.0, n), n=fill(5.0, n), t=fill(1e5, n), p=fill(1.6, n), index=fill(-20.0, n), dst=fill(-14.0, n ÷ 12))
    change!(x); return SF.StormHistory(origin, x.bx, x.by, x.bz, x.b, x.v, x.n, x.t, x.p, x.index, 0, x.dst)
end
"State, workspace and all inputs by name for one issue."
function prepared(h, issue; known=SF.known_at(issue))
    ws = SF.Workspace(SF.naming_writer(), SF.naming_writer()); run = SF.WindRun(Q0, h); s = SF.prepare!(ws, h, Q0, run, issue, known); SF.main_inputs!(ws, h, Q0, run, s)
    table(w) = Dict(name => Float64(w.values[i]) for (i, name) in enumerate(w.names)); return (; s, ws, wind=table(ws.wind_inputs), main=table(ws.inputs))
end
const ISSUE = 60 * 24 * 18 + 75          # 21 March, 01:15
const NEWEST = ISSUE ÷ 5                 # five-minute bin of the issue; the newest known one is the bin before it

@testset "inputs of the trees by hand" begin
    # constant wind: ratios to B = 5 nT, coupling with sin^2(theta/2) = (1 - cos theta)/2 and cos theta = Bz/Bt, beta, travel time over 221 Earth radii
    x = prepared(constant_history(), ISSUE); @test (x.wind["bx_ratio_3_0"], x.wind["by_ratio_3_0"], x.wind["bz_ratio_3_0"]) == (0.2f0, -0.4f0, -0.2f0)
    @test x.main["nw_15"] ≈ 1e-3 * 400^(4 / 3) * 5^(1 / 3) * ((1 + 1 / sqrt(5)) / 2)^(4 / 3) rtol = 1e-6
    @test x.main["beta_60"] ≈ log((0.0416e-3 * 1e5 + 5.34) * 5 / 25) rtol = 1e-6
    @test x.main["travel"] ≈ 221 * 6371.2 / 400 / 60 rtol = 1e-6                        # 58.7 min
    # the wind of a bin arrives 58.7 min or 12 steps later, so the bins up to the one before the issue reach Earth in the steps 1 to 11 after it
    @test x.main["steps_ahead"] == 11
    # The root of the pressure rises by 0.01 for each bin and is 1 in the bin of the issue. In the steps 1 to 3 after the issue the bins 11 to 9 before it arrive, in the six steps before the issue the bins 17 to 12.
    y = prepared(constant_history(x -> for j in NEWEST-60:length(x.p); x.p[j] = (1 + 0.01 * (j - NEWEST))^2; end), ISSUE).main; @test y["p_a0"] ≈ 0.90 rtol = 1e-6
    @test y["p_a-30"] ≈ 0.855 rtol = 1e-6
    # the northern magnetic pole leans towards the Sun at 16:40 UT and away from it at 04:40 UT; at the equinox the axis of rotation does not lean
    tilt(minutes) = prepared(constant_history(), 60 * 24 * 18 + minutes).main["tilt"]; @test abs(tilt(16 * 60 + 40) - 9.7) < 0.6 && abs(tilt(4 * 60 + 40) + 9.7) < 0.6
    # Dst over sixty minutes that end at a quarter past: 45 of them lie in the hour before (offset 2 nT) and 15 in the last one (offset 6 nT)
    hour = ISSUE ÷ 60 - 1; y = prepared(constant_history(x -> (x.dst[hour] = -18.0)), ISSUE).main; @test y["dst_change_1"] ≈ -14 - (-20 + 0.75 * 2 + 0.25 * 6) rtol = 1e-6
    # the lowest Dst of the last six and twelve hours: the deep hour is the seventh before a full hour
    y = prepared(constant_history(x -> (x.dst[24*18-6] = -70.0)), 60 * 24 * 18).main; @test y["dst_min_6"] == 0 && y["dst_min_12"] == -56
end

@testset "start value and recent error by hand" begin
    # the measured ring current is never split into a slow part deeper than the whole and a fast part above zero
    @test SF.split_level(Q0, -10.0, 4.0, -50.0) == (0.0, -22.0) && SF.split_level(Q0, -10.0, 4.0, -7.0) == (-15.0, -7.0)
    # constant driving of 5.5 mV/m at 3 nPa: both parts approach input times decay time, each with its share of the input
    rate = -25 / sqrt(1.01); tau = 3 + 6 / (1 + 5.5 / 4); base = 10sqrt(3) - 8; part(start, limit, decay) = limit + (start - limit) * (1 - 1 / 12decay)^36
    level, energy = SF.run_back(Q0, fill(5.5, 36), fill(3.0, 36), -100.0, 3.0, -30.0); @test level ≈ part(-70 - base, 0.9rate * tau, tau) + part(-30.0, 0.1rate * 80, 80) + base && energy ≈ 3rate
    # an index of the last ten minutes counts as present, an older one not. The middle of the last full hour lies 9 steps back, so its Dst is newer than an index of 13 steps
    h = constant_history(); age(steps) = (k = SF.KnownUntil(NEWEST - 1, NEWEST - 1, NEWEST - steps, ISSUE ÷ 60 - 1); SF.newest_level(h, ISSUE, k, SF.storm_level(h, k)))
    @test age(1) == (-14.0, 0) && age(2) == (-14.0, 0) && age(3) == (-14.0, 3) && age(13) == (-14.0, 9)
    # a level of three hours ago is carried on relative to the zero level: what lies below it decays with 3 + 6/1.1 h
    tau = 3 + 6 / 1.1; base = 10sqrt(1.6) - 8; x = prepared(h, ISSUE; known=SF.KnownUntil(NEWEST - 1, NEWEST - 1, NEWEST - 36, ISSUE ÷ 60 - 4)); zero(back) = SF.zero_at(x.s.zero, ISSUE - 5back)
    @test zero(0) < -10 && x.s.level ≈ zero(0) + base + (-14 - zero(36) - base) * (1 - 1 / 12tau)^36
    # Eight hours without any data after six hours with 6 mV/m and 9 nPa. The level is carried on as if the driving had gone back to 0.35 mV/m with a time of six hours and the pressure to
    # 2 nPa with one of ten hours. When the wind really does so, a user who has it gets the same level, the same pressure at the magnetopause and nearly the same second equation.
    stop = NEWEST - 97; law(now, quiet, time, j) = quiet + (now - quiet) * exp(-5 * (j - stop) / time)
    h = constant_history(x -> (x.v .= 500; x.p .= 2; x.bz[stop-71:stop] .= -12; x.p[stop-71:stop] .= 9; for j in stop+1:length(x.p); x.bz[j] = -law(6, 0.35, 360, j) / 0.5; x.p[j] = law(9, 2, 600, j); end))
    hour = 5 * (stop + 1) ÷ 60 - 1; ended = prepared(h, ISSUE; known=SF.KnownUntil(stop, stop, stop, hour)); goes_on = prepared(h, ISSUE; known=SF.KnownUntil(NEWEST - 1, NEWEST - 1, stop, hour))
    @test ended.s.level ≈ goes_on.s.level && ended.s.level < -40 && isapprox(ended.s.now.arriving_pressure, goes_on.s.now.arriving_pressure; atol=0.1) && all(isapprox.(ended.ws.second, goes_on.ws.second; atol=0.5))
    # the index stays 40 nT below the quiet level while the equation says that a part of this decays within an hour: the error of the equation is negative
    x = prepared(constant_history(x -> (x.index[NEWEST-40:end] .= -60; x.dst[ISSUE÷60-3:end] .= -54)), ISSUE); decayed = zero(0) + base + (-54 - zero(12) - base) * (1 - 1 / 12tau)^12
    @test isapprox(x.main["equation_error_1"], -54 - decayed; atol=0.5) && x.main["equation_error_1"] < -3
end

@testset "zero level in the runs by hand" begin
    # wind of which one half is measured gives each hour a quarter of its weight: sum of exp(-k/120) / 4 over 336 hours
    h = constant_history(x -> (x.dst .= 10.0)); hours = 24 * 20; run = SF.WindRun(Q0, h, zeros(288 * 20), 1.0, zeros(hours), fill(0.5, hours)); k = SF.known_at(60 * hours)
    @test SF.zero_level!(zeros(5, 6), h, run, k, k.hour).hours ≈ 0.25 * (1 - exp(-336 / 120)) / (1 - exp(-1 / 120)) rtol = 1e-9
    # each forecast hour gets the zero level of its middle, which is nearly the mean over its sixty minutes
    x = prepared(constant_history(x -> for t in eachindex(x.dst); x.dst[t] += 15cospi((t - 0.5) / 12); end), ISSUE); mean_of(hour) = sum(SF.zero_at(x.s.zero, ISSUE + 60 * (hour - 1) + m - 0.5) for m in 1:60) / 60
    @test all(k -> isapprox(x.ws.zero[k], mean_of(k); atol=0.1), 1:7) && maximum(x.ws.zero) - minimum(x.ws.zero) > 5
    # it is added to the forecast of every drawn wind
    s, ws = x.s, x.ws; hours = s.size .* [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]; go(zero) = (r = SF.run_core!(ws.runs, Q0, ws.window, s.now, -40.0, 0.0, hours, simple_spread(factors=(0, 1, 3)), s.size, SF.NO_PRESSURES, zero); (copy(r.base), copy(r.spread), copy(r.hourly)))
    lift = [3.0, -5, 7, 1, -9, 2, 4]; a, b = go(zeros(7)), go(lift); @test b[1][1:7] ≈ a[1][1:7] .+ lift && b[2][1:7] ≈ a[2][1:7] && b[3] ≈ a[3] .+ lift && b[1][8] <= minimum(b[1][1:7])
end

@testset "Signed offsets and representable forecast times" begin
    h = SF.StormHistory(DateTime(2015), [fill(x,288) for x in (1.,1.,-6.,7.,444.,6.,1e5,1.8,-45.)]...,
                        0,fill(-48.,24))
    m = SF.equation_only_model()
    @test SF.rolling_hour(h, UInt(50)) == SF.rolling_hour(h, 50) == -48.
    @test isnan(SF.rolling_hour(h, UInt(50); newest_index=UInt(4)))
    @test_throws ArgumentError SF.rolling_hour(h, 50; least=0)
    @test isnan(SF.index_hour_mean(h, typemax(Int), 288))
    @test isnan(SF.hourly_dst(h, typemax(UInt)))
    for t in (0, 5, 50, 55, 60, 65, 115, 180, 600, 1440, 1445)
        k = SF.known_at(t)
        @test SF.newest_known(h, k, UInt(t)) == SF.newest_known(h, k, t)
        @test isequal(SF.rolling_hour(h, UInt(t)), SF.rolling_hour(h, t))
        @test isequal(SF.rolling_hour(h, UInt(t); newest_index=UInt(max(k.index,0))),
                      SF.rolling_hour(h, t; newest_index=max(k.index,0)))
    end
    for t in (typemax(Int), typemin(Int) + 10, typemax(Int) ÷ 10_000)
        @test_throws ArgumentError SF.forecast(m, h, t)
    end
    # The issue fits, but one of its seven target hours would overflow.
    limit = SF.minutes_after(h, typemax(DateTime))
    @test_throws ArgumentError SF.forecast(m, h, limit - 6 * 60)
    @test SF.forecast(m, h, 60).time == DateTime(2015,1,1,1)
end

@testset "Unsigned clocks cannot reveal unreceived observations" begin
    h = SF.StormHistory(DateTime(2015),[fill(x,288) for x in (1.,1.,-12.,13.,720.,4.,1e5,2.7,NaN)]...,
                        0,fill(NaN,24))
    m = SF.equation_only_model()
    # At minute 600 a 720-minute delay ends 24 bins before origin.
    for (t,d) in ((UInt(600),720),(600,UInt(720)),(UInt(600),UInt(720)))
        k = SF.known_at(t;wind_delay=d,index_delay=d)
        @test k == SF.KnownUntil(-24,-24,-24,9)
        @test isnothing(SF.forecast_if_current(m,h,t;known=k))
    end
    @test SF.known_at(600;dst_delay_hours=UInt(12)).hour == -3
    @test SF.known_at(UInt(3)) == SF.KnownUntil(-1,-1,-1,-1)
    @test_throws ArgumentError SF.known_at(600;wind_delay=typemax(UInt))
    for t in (UInt(60),Int128(60))
        @test same(SF.forecast(m,h,t),SF.forecast(m,h,60))
    end
end

@testset "wind and index that are known" begin
    s = sample_history(); h = history(s); issue = 60 * 24 * 38
    k = SF.known_at(issue); @test (k.field, k.plasma, k.index, k.hour) == (12 * 24 * 38 - 1, 12 * 24 * 38 - 1, 12 * 24 * 38 - 1, 24 * 38 - 1)
    @test SF.known_at(issue + 7).field == 12 * 24 * 38 && SF.known_at(issue + 4).field == 12 * 24 * 38 - 1
    bad = altered(s); bad.bz[10] = -9999; bad.v[11] = 0; bad.v[12] = Inf; bad.index[13] = 99999; w = history(bad)
    @test isnan(w.bz[10]) && isnan(w.v[11]) && isnan(w.v[12]) && isnan(w.index[13]) && w.bz[9] == s.bz[9]
    # the newest values that exist, and streams that are too old
    gap = altered(s); j = 12 * 24 * 38; gap.v[j-20:j] .= NaN; gap.bz[j-577:j] .= NaN; g = SF.newest_known(history(gap), k, issue)
    @test g.plasma == j - 21 && g.field == SF.NO_DATA && g.index == j - 1 && g.hour == 24 * 38 - 1
    # the same when the data exist, but were received only until five days ago, for the field two days
    ends(age) = (e = SF.newest_known(h, SF.KnownUntil(j - min(age, 576), j - age, j - age, k.hour), issue); (j - e.field, j - e.plasma, j - e.index))
    @test ends(1440) == (576, 1440, 1440) && ends(1441)[2:3] == (j - SF.NO_DATA, j - SF.NO_DATA) && SF.newest_known(h, SF.KnownUntil(j - 577, j, j, k.hour), issue).field == SF.NO_DATA
    # the last pressure is held for two hours, also when it was measured 50 minutes before the window begins: for 14 more bins of the window
    w = SF.fill_window!(SF.WindWindow(), h, SF.KnownUntil(j, j - SF.WINDOW_BINS - 10, j, k.hour)); @test all(==(s.p[j-SF.WINDOW_BINS-10]), w.pressure[1:14]) && all(isnan, w.pressure[15:end])
    # speed after plasma data are lost: 420 + (400 - 420) exp(-24/60) + (1 - exp(-24/12)) (8.4 (40 - 6) - 26) after a day in a field of 40 nT
    keeper = SF.SpeedKeeper(); SF.keep!(keeper, 400.0, NaN); value = 0.0
    for _ in 1:288; value = SF.keep!(keeper, NaN, 40.0); end
    @test value ≈ 420 - 20exp(-0.4) + (1 - exp(-2)) * 259.6 rtol = 1e-12
    @test SF.keep!(keeper, 510.0, NaN) == 510
    # the level at issue is the index of the last ten minutes plus its offset to Dst (here -4 nT)
    level = SF.storm_level(h, k); @test level.offset ≈ -4 atol = 0.2
    @test level.level ≈ (s.index[j-1] + s.index[j-2]) / 2 + level.offset
    @test SF.rolling_hour(h, issue) == s.dst[24*38] && isapprox(SF.rolling_hour(h, issue + 30), sum(s.index[j-5:j+6]) / 12 - 4; atol=0.05)
end

@testset "Sixth-hour correction without a recent minute index" begin
    # Corrections at hours 5, 6 and 7 are -6, +2 and -2 nT, respectively.
    # A 1:2:1 weighted mean gives -1 nT. Keep the pressure-driven bend
    # of the equation at hour six.
    p = [-65.,-66.,-67.,-68.,-70.,-78.,-74.,-79.]
    eq = [-66.,-67.,-68.,-69.,-64.,-80.,-72.]
    ages = (5,5,7200,65)
    f(a;level=-50.,base=p,run=eq) = begin
        v = copy(base)
        applied = SF.index_gap_point!(v,run,level,a)
        applied, v
    end
    expected = [-65.,-66.,-67.,-68.,-70.,-81.,-74.,-81.]
    @test f(ages) == (true,expected)
    @test f((123,5,7200,124)) == (true,expected)
    @test f(ages;level=nextfloat(-50f0)) == (false,p)
    for a in ((5,5,7199,65),(5,5,7200,64),(5,5,7200,125),
              (65,5,7200,65),(5,65,7200,65),(5,5,7200,7200))
        @test f(a) == (false,p)
    end
    @test f(ages;run=p[1:7].+2) == (false,p) # a constant correction stays fixed
    @test f(ages;run=[eq[1:6]; NaN]) == (false,p)
    for limit in SF.STORM_LEVELS_NT, side in (-1,1)
        x = fill(limit+side,8)
        curve = copy(x[1:7])
        curve[5] += 8side
        @test f(ages;base=x,run=curve) == (false,x)
    end
    deeper = [p[1:7];-93.]
    @test f(ages;base=deeper) == (true,[expected[1:7];-93.])
end

@testset "Issuing forecasts within six hours of a usable observation" begin
    n = 288 * 20
    t = 5n
    hour = n ÷ 12 - 1
    columns = [fill(x,n) for x in (1.,2.,-12.,13.,720.,4.,1e5,2.7,-115.)]
    h = SF.StormHistory(DateTime(2013),columns...,0,fill(-110.,hour+1))
    none = SF.KnownUntil(0,0,0,SF.NO_HOUR)
    for m in (SF.equation_only_model(), SF.load_storm_model(joinpath(@__DIR__, "..", "deploy", "storm_forecaster")))
        wind_run = SF.WindRun(m.equation,h)
        workspace = SF.Workspace()
        issue(at,k) = SF.forecast_if_current(m,h,at;known=k,wind_run,workspace)
        @test isnothing(issue(0,none)) # bin zero means no observation
        @test isnothing(issue(t,none))
        @test isnothing(issue(t,SF.KnownUntil(0,n,0,SF.NO_HOUR))) # plasma alone
        @test isnothing(issue(t,SF.KnownUntil(0,0,n,SF.NO_HOUR))) # no offset to Dst
        @test isnothing(issue(t,SF.KnownUntil(n-73,n,n-73,hour-7)))
        # Each of Bz, Dst and an index on the Dst scale suffices on its own.
        for k in (SF.KnownUntil(n-72,0,0,SF.NO_HOUR),
                  SF.KnownUntil(0,0,0,hour-6),
                  SF.KnownUntil(0,0,n-72,hour-7))
            @test same(issue(t,k),SF.forecast(m,h,t;known=k,wind_run))
            @test isnothing(issue(t+1,k))
        end
        @test same(SF.forecast_if_current(m,h,t;wind_run,plasma_recovery=true),
                   SF.forecast(m,h,t;wind_run,plasma_recovery=true))
        # Hourly Dst ended 65 minutes ago. Without a minute index only
        # the fitted forecast should smooth its sixth-hour correction.
        gap = SF.KnownUntil(n,n,0,hour-1)
        a = issue(t+5,gap)
        b = SF.forecast_if_current(m,h,t+5;known=gap,wind_run,workspace,index_gap=true)
        @test a.ages == b.ages == (5,5,7200,65)
        if isempty(m.corrections)
            @test same(a,b)
        else
            r = a.hourly .- a.equation
            @test b.hourly[6] ≈ a.equation[6] + (r[5]+2r[6]+r[7])/4
            @test b.hourly[6] != a.hourly[6]
            @test b.identity == a.identity * "+index-gap"
            @test b.hourly[[1:5;7]] == a.hourly[[1:5;7]]
            @test b.lowest == min(a.lowest,b.hourly[6])
            @test a.equation == b.equation && a.odds == b.odds
            @test a.low == b.low && a.median == b.median && a.high == b.high
            @test content(a.distributions) == content(b.distributions)
        end
        @test_throws ArgumentError SF.forecast_if_current(m,h,-5)
        @test_throws ArgumentError SF.forecast_if_current(m,h,t;wind_run,widths=zeros(8))
    end
    # Missing values and physical rejections take precedence over receipt timestamps.
    h.bz[n-72:end] .= NaN
    h.index[n-72:end] .= Inf
    h.dst[end-6:end] .= NaN
    m = SF.equation_only_model()
    @test isnothing(SF.forecast_if_current(m,h,t))
    h.bz[n-72] = -5.
    @test !isnothing(SF.forecast_if_current(m,h,t))
    @test isnothing(SF.forecast_if_current(m,h,t+1))
end

@testset "An issue cannot see the end of an outage in a later bin" begin
    issue = 38 * 1440 + 3
    last = issue ÷ 5
    cutoff = SF.known_at(issue; wind_delay=0, index_delay=0, level_error=2.)
    later = SF.known_at(issue + 1440; wind_delay=0, index_delay=0, level_error=2.)
    models = (SF.equation_only_model(Q0), SF.load_storm_model(joinpath(@__DIR__, "..", "deploy", "storm_forecaster")))
    for key in (:bz, :v)
        s = sample_history()
        s[key][last-89:last] .= NaN
        s.dst[last÷12-5:last÷12] .= -80.
        resumed = history(s)
        s[key][last+1:end] .= NaN
        silent = history(s)
        for m in models
            expected = SF.forecast(m, silent, issue; known=cutoff)
            @test same(expected, SF.forecast(m, resumed, issue; known=cutoff))
            @test same(expected, SF.forecast(m, silent, issue; known=later))
            @test same(expected, SF.forecast(m, resumed, issue; known=later))
        end
    end
end

@testset "Reusing a wind run after an in-place revision" begin
    s = sample_history()
    issue = 38 * 1440
    j = issue ÷ 5 - 60
    m = SF.equation_only_model(Q0)
    for key in (:bz, :b, :v, :p)
        h = history(s)
        cache = SF.WindRun(Q0, h)
        shared = SF.StormHistory(h, h.dst; copy_index=true)
        a = getfield(shared, key)
        a[j] += 1
        @test_throws ArgumentError SF.forecast(m, h, issue; wind_run=cache)
        @test_throws ArgumentError SF.forecast(m, history(s), issue; wind_run=cache)
        rebuilt = SF.WindRun(Q0, h)
        @test same(SF.forecast(m, h, issue), SF.forecast(m, shared, issue; wind_run=rebuilt))
        view(a, j-1:j) .= NaN
        @test_throws ArgumentError SF.forecast(m, shared, issue; wind_run=rebuilt)
    end
    # A shortened column may otherwise reach an unchecked array access.
    for key in (:bx, :by, :n, :t, :index)
        h = history(s)
        cache = SF.WindRun(Q0, h)
        pop!(getfield(h, key))
        @test_throws DimensionMismatch SF.forecast(m, h, issue; wind_run=cache)
        @test_throws DimensionMismatch SF.WindRun(Q0, h)
    end
end

@testset "wind cache matches the equation, clock and measurements" begin
    s = sample_history()
    h = history(s)
    m = SF.equation_only_model(Q0)
    issue = 60 * 24 * 38
    cache = SF.WindRun(Q0, h)
    fresh = SF.forecast(m, h, issue)
    @test same(fresh, SF.forecast(m, history(s), issue; wind_run=cache))
    revised = SF.StormHistory(h, h.dst .+ 1; copy_index=true)
    @test revised.v === h.v && revised.index !== h.index
    @test same(SF.forecast(m, revised, issue), SF.forecast(m, revised, issue; wind_run=cache))
    for key in (:bz, :b, :v, :p)
        other = altered(s)
        other[key][issue÷5-60] += 1
        @test_throws ArgumentError SF.forecast(m, history(other), issue; wind_run=cache)
    end
    @test_throws ArgumentError SF.forecast(m, history(s; origin=DateTime(2014)), issue; wind_run=cache)
    @test_throws ArgumentError SF.forecast(SF.equation_only_model(), h, issue; wind_run=cache)
    @test_throws ArgumentError SF.forecast(m, history(sample_history(days=39)), issue; wind_run=cache)
    pop!(cache.measured)
    @test_throws ArgumentError SF.forecast(m, h, issue; wind_run=cache)
end

@testset "reported data ages include the minutes since the most recent bin" begin
    h = history(sample_history())
    issue = 60 * 24 * 38
    m = SF.equation_only_model(Q0)
    cache = SF.WindRun(Q0, h)
    for minute in (0, 1, 2, 3, 4, 5, 39, 59, 60, 64)
        t = issue + minute
        k = SF.known_at(t; plasma_delay=16, index_delay=0, dst_delay_hours=3)
        f = SF.forecast(m, h, t; known=k, wind_run=cache)
        @test f.ages == (t-5k.field, t-5k.plasma, t-5k.index, t-60*(k.hour+1))
    end
    gone = SF.KnownUntil(SF.NO_DATA, SF.NO_DATA, SF.NO_DATA, SF.NO_HOUR)
    @test SF.forecast(m, h, issue+4; known=gone, wind_run=cache).ages == ntuple(_ -> 7200, 4)
end

@testset "forecasts use nothing that was measured later" begin
    s = sample_history(); m = SF.equation_only_model(Q0); r = MersenneTwister(5)
    for issue in (60 * 24 * 37 + 35, 60 * 24 * 38, 60 * 24 * 37 + 5)
        k = SF.known_at(issue); f = SF.forecast(m, history(s), issue); later = altered(s)
        for key in (:bx, :by, :bz, :b, :v, :n, :t, :p, :index); x = later[key]; x[k.field+1:end] .= 50 .+ 400 .* rand(r, length(x) - k.field); end
        later.dst[k.hour+2:end] .= -500
        @test same(f, SF.forecast(m, history(later), issue))
        # and a change of the last known value matters: -15 nT in the mean of two bins, of which its offset to Dst gives back at most 5 nT
        now = altered(s); now.index[k.index] -= 30; @test -15.01 < SF.forecast(m, history(now), issue).level - f.level < -9.99
    end
end

@testset "A missing speed and a receipt cutoff preserve the same slow current" begin
    # The slow run remembers the strongest field since the last speed.
    # Here that peak precedes the restart by six days. It must survive
    # even if the five-day display limit has already expired.
    n = 12 * 288
    last_speed = n - 8 * 288
    columns = [fill(x,n) for x in (1.,1.,2.,6.,510.,4.,1e5,2.5,-105.)]
    columns[3][last_speed+1:last_speed+72] .= -30.
    columns[4][last_speed+1:last_speed+72] .= 55.
    columns[3][end-95:end] .= -22.
    columns[4][end-95:end] .= 22.1
    all_known = SF.KnownUntil(n,n,n,n÷12-1)
    for first_gap in (1,last_speed+1)
        h = SF.StormHistory(DateTime(2015),columns...,0,fill(-108.,n÷12))
        for key in (:v,:n,:t,:p)
            getfield(h,key)[first_gap:end] .= NaN
        end
        for model in (SF.equation_only_model(), SF.load_storm_model(joinpath(@__DIR__,"..","deploy","storm_forecaster")))
            wind_run = SF.WindRun(model.equation,h)
            issue(k) = SF.forecast_if_current(model,h,5n; known=k,wind_run)
            uninterrupted = issue(all_known)
            @test uninterrupted.ages == (0,7200,0,0)
            for cutoff in (last_speed+1440,last_speed+1441,n-2*288,n-85)
                k = SF.KnownUntil(n,cutoff,n,n÷12-1)
                # Running the same recurrence on identical visible
                # samples must reproduce every output exactly.
                @test SF.slow_at(wind_run,k,n-12) == SF.slow_at(wind_run,all_known,n-12)
                @test same(issue(k),uninterrupted)
            end
        end
    end

    # A cutoff before the 20-day slow-current window must also preserve
    # the peak. Ignore later speeds even when present in the history.
    n = 24 * 288
    h = SF.StormHistory(DateTime(2015),[fill(x,n) for x in (1.,1.,2.,6.,510.,4.,1e5,2.5,-105.)]...,
                        0,fill(-108.,n÷12))
    h.b[290:350] .= 55.
    h.bz[end-95:end] .= -22.
    h.b[end-95:end] .= 22.1
    partial = SF.KnownUntil(n,200,n,n÷12-1)
    full = SF.KnownUntil(n,n,n,n÷12-1)
    cut = deepcopy(h)
    cut.v[201:end] .= NaN
    cut.p[201:end] .= NaN
    original = SF.WindRun(Q0,h)
    masked = SF.WindRun(Q0,cut)
    for j in n-14:n
        # The full run subtracts the decayed prefix. The restart begins
        # at zero, so allow rounding across 5760 five-minute steps.
        @test SF.slow_at(original,partial,j) ≈ SF.slow_at(masked,full,j) rtol=1e-12
    end
end

@testset "A history ending before issue and its explicit gaps agree" begin
    # Wind stops six hours before issue. A shorter stored history must
    # still let the slow current decay until the issue time.
    n = 8 * 288
    columns = [fill(x,n) for x in (1.,1.,2.,6.,510.,4.,1e5,2.5,-105.)]
    columns[3][end-215:end] .= -22.
    columns[4][end-215:end] .= 22.1
    function make(m,pad,hour)
        data = [vcat(x[1:m],fill(NaN,pad)) for x in columns]
        SF.StormHistory(DateTime(2015),data...,0,fill(-108.,hour+1))
    end
    h, padded = make(n,0,n÷12-1),make(n,72,n÷12-1)
    for model in (SF.equation_only_model(),SF.load_storm_model(joinpath(@__DIR__,"..","deploy","storm_forecaster")))
        for minutes in (60,61,360)
            t = 5n + minutes
            a = SF.forecast_if_current(model,h,t)
            b = SF.forecast_if_current(model,padded,t)
            @test a.ages == b.ages == (minutes,minutes,minutes,minutes)
            @test same(a,b)
        end
    end

    # Dst can be current when the five-minute history ended earlier.
    # With ten bins of travel, the first two wind bins of the hour
    # complete its entire driver history at Earth.
    for missing in (1,9,10,11)
        before = n-missing
        a = make(before,0,n÷12-1)
        b = make(before,missing,n÷12-1)
        k = SF.KnownUntil(before,before,before,n÷12-1)
        zero(h) = SF.zero_level!(zeros(5,6),h,SF.WindRun(Q0,h),k,k.hour)
        @test zero(a) == zero(b)
        @test same(SF.forecast_if_current(SF.equation_only_model(),a,5n; known=k),
                   SF.forecast_if_current(SF.equation_only_model(),b,5n; known=k))
    end
end

@testset "lost data" begin
    s = sample_history(); m = SF.equation_only_model(Q0); issue = 60 * 24 * 37 + 360; full = SF.forecast(m, history(s), issue); j = fld(issue, 5)
    @test full.level < -40 && full.lowest < -60
    lost(keys, from=1) = (x = altered(s); foreach(k -> x[k][from:end] .= NaN, keys); x)
    for (keys, from) in (((:v, :n, :t, :p), j - 30), ((:bx, :by, :bz, :b), j - 30), ((:bx, :by, :bz, :b, :v, :n, :t, :p), 1), ((:index,), j - 12), ((:index,), 1), ((:dst,), 24 * 37 + 2), ((:index, :dst), 1), ((:bx, :by, :bz, :b, :v, :n, :t, :p, :index, :dst), 1))
        f = SF.forecast(m, history(lost(keys, from)), issue)
        @test all(isfinite, f.hourly) && all(isfinite, f.low) && all(f.low .<= f.median .<= f.high) && all(x -> 0 <= x <= 1, f.odds) && f.lowest <= minimum(f.hourly)
    end
    # a silent stream and a stream that is known to have ended give the same forecast
    quiet = SF.forecast(m, history(lost((:v, :n, :t, :p), j - 30)), issue); k = SF.known_at(issue)
    @test isapprox(quiet.hourly, SF.forecast(m, history(s), issue; known=SF.KnownUntil(k.field, j - 31, k.index, k.hour)).hourly; rtol=1e-12) && quiet.ages[2] == 155
    # the same for every start of the gap up to four days, for the slow part of the ring current alone
    q = Q0; complete = SF.WindRun(q, history(s))
    for (age, keys) in ((3, (:bz, :b)), (30, (:v, :p)), (200, (:v, :p)), (700, (:bz, :b)), (1100, (:v, :p, :bz, :b)))
        gap = SF.WindRun(q, history(lost(keys, j - age))); all_known = SF.known_at(issue); cut = :bz in keys ? j - age - 1 : k.field, :v in keys ? j - age - 1 : k.plasma
        for bin in (j - age - 5, j - age + 2, j - 1); @test SF.slow_at(gap, all_known, bin) ≈ SF.slow_at(complete, SF.KnownUntil(cut..., k.index, k.hour), bin) rtol = 1e-10; end
    end
    # constant wind from the south, 5.5 mV/m at 3 nPa: the slow part approaches input times decay time
    n = 288 * 25; steady = SF.StormHistory(DateTime(2015), zeros(n), zeros(n), fill(-11.0, n), fill(11.0, n), fill(500.0, n), fill(6.0, n), fill(1e5, n), fill(3.0, n), zeros(n), 0, zeros(n ÷ 12))
    @test SF.slow_at(SF.WindRun(q, steady), SF.known_at(5n), n - 1) ≈ 0.1 * -25 / sqrt(1.01) * 80 * (1 - (1 - 1 / 960)^5760) rtol = 1e-10
    # without the index the last hourly Dst is carried forward with the wind
    f = SF.forecast(m, history(lost((:index,))), issue); @test abs(f.level - full.level) < 25 && f.ages[3] == 5 * SF.AGE_LIMIT_BINS
    # ages count from the newest five-minute mean and from the end of the last hour with a known Dst
    @test SF.forecast(m, history(s), issue + 35).ages == (5, 5, 5, 35) && SF.forecast(m, history(lost((:dst,), 24 * 37 + 5)), issue + 10).ages == (5, 5, 5, 130)
    # a wrong hourly Dst does not enter: its offset to the index is larger than any that was measured
    wrong = altered(s); wrong.dst[24*37+6] += 480; @test abs(SF.forecast(m, history(wrong), issue).level - full.level) < 1
end

records(n; v=400.0, b=6.0, density=5.0) = (r = SF.SensorRecords(n); g = MersenneTwister(3); r.v .= v .+ randn(g, n); r.n .= density .+ 0.1 .* randn(g, n); r.t .= 1e5 .+ randn(g, n); r.bx .= randn(g, n) ./ 5; r.by .= randn(g, n) ./ 5; r.bz .= -b / 2 .+ randn(g, n) ./ 5; r.b .= b .+ randn(g, n) ./ 50; r.field_good .= true; r.plasma_good .= true; r.plasma_sent .= true; r)
@testset "sensor checks" begin
    r = records(600); m = SF.checked_means(r); @test length(m.v) == 120 && all(isfinite, m.v) && m.v[7] ≈ sum(r.v[31:35]) / 5 && m.bz[1] ≈ sum(r.bz[1:5]) / 5
    # a sensor that is blinded by a radiation storm: false speeds near 280 km/s with 90,000 K, seven times the usual temperature, and no flag
    blind = records(1200; v=700.0); blind.v[601:1200] .= 280 .+ randn(MersenneTwister(4), 600); blind.t[601:1200] .= 9e4; @test SF.usual_temperature(280) ≈ 12816.4
    @test all(isnan, SF.checked_means(blind).v[121:240]) && all(isfinite, SF.checked_means(blind).v[1:120]) && !any(SF.usable_plasma(blind)[601:1200])
    # every second reading is false: the fast ones between them stay in use
    half = records(600; v=700.0); half.v[301:2:600] .= 280 .+ randn(MersenneTwister(4), 150); half.t[301:2:600] .= 9e4; u = SF.usable_plasma(half); @test !any(u[301:2:600]) && all(u[302:2:600]) && all(u[1:300])
    # true slow wind is cool; hot readings among cool ones do not matter, and a warmer sensor is judged on its own scale
    slow = records(1200; v=280.0); slow.t .= 2e4; slow.t[2:3:1200] .= 9e4; @test all(SF.usable_plasma(slow))
    slow.t .= 5e4; @test !any(SF.usable_plasma(slow)) && all(SF.usable_plasma(slow; temperature_scale=1.4)) && all(isfinite, SF.checked_means(slow; temperature_scale=1.4).v)
    # the false readings begin in a true slow wind: noticed when more than half of the readings of the last hour are hot (31 of 60)
    slow.t[1:600] .= 2e4; slow.t[601:1200] .= 9e4; @test findfirst(!, SF.usable_plasma(slow)) == 631
    # most records of the hour are missing or flagged: the rest is not trusted either
    few = records(600); few.plasma_good[301:600] .= false; few.plasma_good[303:3:600] .= true; @test !any(SF.usable_plasma(few)[360:600]) && all(SF.usable_plasma(few)[1:300])
    # values that do not change for a quarter of an hour, impossible values
    hang = records(600); hang.v[301:400] .= hang.v[300]; hang.n[301:400] .= hang.n[300]; hang.bz[301:400] .= hang.bz[300]; hang.b[301:400] .= hang.b[300]
    @test all(isnan, SF.checked_means(hang).v[64:80]) && all(isnan, SF.checked_means(hang).bz[64:80]) && isfinite(SF.checked_means(hang).v[81])
    odd = records(600); odd.bz[301:305] .= -80; odd.v[306:310] .= 9999; @test isnan(SF.checked_means(odd).bz[61]) && isnan(SF.checked_means(odd).v[62])
    # a jump of the speed: at once with a stronger field, after three means without it
    shock = records(600); shock.v[301:600] .+= 250; shock.b[301:600] .*= 2.5; shock.bz[301:600] .*= 2.5; v = SF.checked_means(shock; restore_confirmed=false).v; @test isfinite(v[61]) && v[61] > 600
    jump = records(600); jump.v[301:600] .+= 250; v = SF.checked_means(jump; restore_confirmed=false).v; @test all(isnan, v[61:62]) && v[63] > 600 && all(>(600), SF.checked_means(jump).v[61:63])
    spike = records(600); spike.v[301:305] .+= 250; v = SF.checked_means(spike).v; @test isnan(v[61]) && isfinite(v[62])
    fall = records(600; v=700.0); fall.v[301:600] .= 400 .+ randn(MersenneTwister(4), 300); v = SF.checked_means(fall; restore_confirmed=false).v; @test all(isnan, v[61:63]) && v[64] < 410
    # false readings of a blinded sensor also reach higher speeds: usual are 62,700 K at 420 km/s, 40 times as much is impossible
    mixed = records(600); mixed.t[301:302] .= [2.4e6, 2.6e6]; mixed.v[301:302] .= 420; @test SF.usable_plasma(mixed)[300:303] == [true, true, false, true]
    # the scale of the speed is applied to what has passed the checks: 320 km/s of a blinded sensor stay false although 1.04 times 320 lies above the slow readings
    @test SF.checked_means(r; speed_scale=1.025).v == 1.025 .* m.v && SF.checked_means(r; speed_scale=1.025).n == m.n
    hot = records(600; v=320.0); hot.t .= 2e5; @test all(isnan, SF.checked_means(hot; speed_scale=1.04).v)
    dense = records(600); dense.n[301:305] .= 60; n = SF.checked_means(dense).n; @test isnan(n[61]) && isfinite(n[62]) && isfinite(SF.checked_means(dense).v[61])
end

@testset "Independent spacecraft and consistent bin axes" begin
    craft(v,b=2.,n=5.) = (bx=ones(48),by=ones(48),bz=ones(48),b=fill(b,48),v=fill(v,48),n=fill(n,48),t=fill(8e4,48))
    streams=[craft(400.),craft(410.)]
    # A repeated source must never gain a second vote or the weight of two independent instruments.
    for names in (["ACE","ACE"],["ACE"," ace "],[" ","IMAP"])
        @test_throws ArgumentError SF.merge_spacecraft(names,streams)
    end
    @test_throws DimensionMismatch SF.merge_spacecraft(["ACE"],streams)
    @test_throws DimensionMismatch SF.merge_spacecraft(["ACE","DSCOVR"],streams;density_misfits=[0.])
    @test_throws ArgumentError SF.merge_spacecraft(["ACE","DSCOVR"],streams;since=0)
    @test_throws ArgumentError SF.merge_sensors(streams;best_density=3)
    @test_throws ArgumentError SF.merge_sensors(streams;field_order=[1,1])
    @test_throws ArgumentError SF.merge_sensors(streams;plasma_order=[1])
    @test_throws DimensionMismatch SF.merge_sensors(streams;plasma_settled=trues(3))
    @test_throws DimensionMismatch SF.merge_sensors(streams;field_settled=trues(1))
    for key in keys(streams[1])
        bad = merge(streams[1],NamedTuple{(key,)}((zeros(49),)))
        @test_throws DimensionMismatch SF.merge_sensors([bad,streams[2]])
    end
    # A new sensor can fill a gap after the first established one has stopped.
    fresh,old = craft(410.),craft(400.)
    old.v[end] = NaN
    m = SF.merge_sensors([fresh,old];plasma_settled=[false,true])
    @test all(==(2),m.plasma_from[1:end-1]) && m.plasma_from[end] == 1
    @test all(==(400.),m.v[1:end-1]) && m.v[end]==410.
    # An unquantified density error does not establish a preferred density sensor.
    prefer = [craft(400.,2.,4.),craft(410.,2.,9.)]
    for bad in (Inf,NaN,-.1)
        m = SF.merge_spacecraft(["ACE","IMAP"],prefer;density_misfits=[0.,bad])
        @test m.n[end] ≈ 6 && m.density_from[end]==SF.SEVERAL_SPACECRAFT
    end
    for bad in (0.,-1.,Inf,NaN)
        @test_throws ArgumentError SF.checked_means(SF.SensorRecords(10);speed_scale=bad)
        @test_throws ArgumentError SF.checked_means(SF.SensorRecords(10);temperature_scale=bad)
    end
end

@testset "One NOAA source has one vote per product and UTC minute" begin
    origin=DateTime(2015)
    a=(source="ACE",time_tag=string(origin),overall_quality=0,bx_gsm=0.,by_gsm=1.,bz_gsm=-4.,bt=5.)
    b=merge(a,(source=" ace ",))
    c=merge(a,(source="Ace",bz_gsm=4.))
    for batch in ([a,b,c],[c,a,b])
        rec=Dict{String,SF.SensorRecords}()
        @test SF.read_noaa_records!(rec,batch,[],origin,5)==(0,3)
        @test length(rec)==1 && haskey(rec,"ACE") && !rec["ACE"].field_good[1] && isnan(rec["ACE"].bz[1])
        @test SF.read_noaa_records!(rec,[b,a],[],origin,5)==(1,1)
        @test rec["ACE"].field_good[1] && rec["ACE"].bz[1]==-4.
    end
    # A pre-existing key persists across batches. Ambiguous keys fail
    # before a later correction can partly overwrite the input.
    x=SF.SensorRecords(5)
    existing=Dict("Ace"=>x)
    @test SF.read_noaa_records!(existing,[a],[],origin,5)==(1,0)
    @test length(existing)==1 && x.bz[1]==-4.
    existing["ACE"]=SF.SensorRecords(5)
    @test_throws ArgumentError SF.read_noaa_records!(existing,[c],[],origin,5)
    @test x.bz[1]==-4. && isnan(existing["ACE"].bz[1])
end

@testset "Every measured field component must fit the reported magnitude" begin
    # ACE's rotation mixes By into Bz. A corrupt By must not create
    # a false southward field in a minute with a plausible Bz.
    origin = DateTime(2015,1,1)
    sample(j) = (source="ACE",time_tag=string(origin+Minute(j-1)),overall_quality=0,
                 bx_gsm=0.,by_gsm=3.,bz_gsm=-4. - j/100,bt=5.)
    for bad in ((bx_gsm=-9999.,), (by_gsm=-999.,), (bx_gsm=5.,by_gsm=5.),
                (bx_gsm=Inf,), (by_gsm=NaN,), (bz_gsm=-999.,))
        rows = [merge(sample(i),isodd((i-1)÷5) ? bad : (;)) for i in 1:15]
        rows[3] = merge(rows[3],bad)
        records = Dict{String,SF.SensorRecords}()
        SF.read_noaa_records!(records,rows,[],origin,15)
        r = records["ACE"]
        @test findall(SF.usable_field(r)) == [1,2,4,5,11,12,13,14,15]
        bins = SF.checked_means(r)
        @test all(isnan, (bins.bx[2],bins.by[2],bins.bz[2],bins.b[2]))
        SF.turn_back!(bins.by,bins.bz,fill(90.,3))
        @test isequal(bins.bz,[3.,NaN,3.])
    end
end

@testset "A majority can overrule the preferred speed" begin
    # A 75 km/s difference exceeds 15% of 437.5 km/s, but stays below
    # the separate outlier limit of 20% of 400 km/s.
    n = 48
    craft(v) = (bx=ones(n),by=ones(n),bz=ones(n),b=fill(2.,n),
                v=fill(v,n),n=fill(5.,n),t=fill(8e4,n))
    for ahead in (false,true), order in ([1,2,3],[3,2,1])
        series = [craft(400.) for _ in 1:3]
        series[order[1]].v .= 475.
        m = SF.merge_sensors(series; plasma_order=order,look_ahead=ahead)
        @test m.v[end] == 400. && m.plasma_from[end] == order[2]
        @test m.doubtful[order] == [true,false,false]
        # A single dissenting speed cannot break a tie. Nor can a
        # shock confirmed by the last 15 minutes trigger a switch.
        series[order[3]].v .= NaN
        @test SF.merge_sensors(series;plasma_order=order,look_ahead=ahead).v[end] == 475.
        for i in order[2:3]
            series[i].v .= 400.
            series[i].v[end-2:end] .= 475.
        end
        series[order[1]].v[1:end-3] .= 500.
        a = SF.merge_sensors(series;plasma_order=order,look_ahead=ahead)
        @test a.v[end] == 475. && !any(a.doubtful)
    end
end

@testset "Unsettled spacecraft cannot displace an established reading" begin
    craft(z,v,n) = (bx=ones(84),by=ones(84),bz=fill(z,84),b=fill(abs(z)+1,84),
                    v=fill(v,84),n=fill(n,84),t=fill(8e4,84))
    main = craft(-18.,750.,4.)
    first = craft(19.,410.,46.)
    second = craft(18.,420.,45.)
    for ahead in (false,true), k in 1:3
        series = circshift([main,first,second],k-1)
        established = (1:3) .== k
        m = SF.merge_sensors(series;field_settled=established,plasma_settled=established,
                             look_ahead=ahead)
        @test all(==(k),m.field_from) && all(==(k),m.plasma_from)
        @test !any(m.turned[:,k]) && !m.doubtful[k]
        @test m.bz[end] == -18. && m.v[end] == 750.

        # Established peers can still identify a conflicting third.
        m = SF.merge_sensors(series;look_ahead=ahead)
        @test m.turned[end,k] && m.field_from[end] == SF.SEVERAL_SPACECRAFT
        @test m.bz[end] == 18.5 && m.v[end] in (410.,420.)
    end
    # A density still needs its own checks when speeds agree.
    a, b = craft(-18.,750.,46.), craft(-18.,750.,45.)
    m = SF.merge_sensors([main,a,b];plasma_settled=[true,false,false],
                         look_ahead=false,best_density=2)
    @test m.n == main.n && all(==(1),m.density_from)
    # A real gap is still eligible for a replacement.
    main.bz[end] = main.v[end] = main.n[end] = NaN
    m = SF.merge_sensors([main,a,b];field_settled=[true,false,false],
                         plasma_settled=[true,false,false],look_ahead=false)
    @test m.field_from[end] == m.plasma_from[end] == m.density_from[end] == 2
end

@testset "A rejected field cannot disqualify the backup that agrees with the retained field" begin
    # Instruments 1 and 2 are established. The last one is new.
    # Only 1 and 3 agree. The new one stays available for a later gap.
    function stream(z,last)
        x=[i<=last ? z : NaN for i in 1:168]
        (bx=zeros(168),by=zeros(168),bz=x,b=abs.(x),v=fill(400.,168),n=fill(5.,168),t=fill(8e4,168))
    end
    for ahead in (false,true)
        streams=[stream(-18.,84),stream(18.,84),stream(-19.,168)]
        m=SF.merge_sensors(streams;field_settled=[true,true,false],look_ahead=ahead)
        @test m.turned[84,:] == [false,true,false]
        @test m.field_from[84] == 1
        @test m.field_from[end] == 3 && m.bz[end]==-19.
    end
end

@testset "A new density sensor fills gaps only" begin
    n = 22 * 288
    craft() = (bx=ones(n),by=ones(n),bz=ones(n),b=fill(2.,n),
               v=fill(400.,n),n=fill(4.,n),t=fill(8e4,n))
    stable, new = craft(), craft()
    stable.n[end-1] = NaN
    new.v[1:end-300] .= NaN
    new.n .= 25.
    m = SF.merge_spacecraft(["ACE","IMAP"],[stable,new];look_ahead=false)
    @test m.plasma_from[end-2:end] == [1,1,1]
    @test m.density_from[end-2:end] == [1,2,1]
    @test m.n[end-2:end] == [4.,25.,4.]
    @test SF.dynamic_pressure(m.n[end],m.v[end]) ≈ 1.28
end

@testset "density scale" begin
    n = 288 * 12; v = fill(400.0, n); @test all(isnan, SF.flux_medians(v, fill(2.0, n))[1:864]) && all(==(2.0), SF.flux_medians(v, fill(2.0, n))[865:end])
    x = SF.flux_medians(v, fill(2.0, n); usual=3.5); @test all(==(3.5), x[1:864]) && all(==(2.0), x[865:end])        # the usual value until three days are known
    @test SF.calibrated_density(400.0, 2.0, 2.0) ≈ 4.5 && SF.calibrated_density(800.0, 30.0, 2.0) ≈ sqrt(60^2 + 4.5^2 - 4) / 2
    @test SF.calibrated_density(400.0, 7.0, NaN) == 7 && SF.calibrated_density(400.0, 7.0, 5.0) == 7 && SF.calibrated_density(400.0, 20.0, 18.0) == 10
    @test SF.density_misfit(5.0) == 0 && SF.density_misfit(NaN) == Inf && SF.dynamic_pressure(5, 400) ≈ 1.6
end

@testset "several spacecraft" begin
    a, b, c = (SF.checked_means(records(1200; v=x)) for x in (500.0, 505.0, 495.0)); m = SF.merge_sensors([a, b, c])
    @test all(==(1), m.plasma_from) && isequal(m.v, a.v) && all(==(SF.SEVERAL_SPACECRAFT), m.field_from) && m.bz ≈ a.bz
    wrong = merge(a, (; v=copy(a.v))); wrong.v[121:240] .*= 2; m = SF.merge_sensors([wrong, b, c]); @test all(==(2), m.plasma_from[121:240]) && all(==(1), m.plasma_from[1:100])
    silent = merge(a, (; v=copy(a.v), bz=copy(a.bz))); silent.v[50:60] .= NaN; silent.bz[70:80] .= NaN; m = SF.merge_sensors([silent, b])
    @test all(==(2), m.plasma_from[50:60]) && m.plasma_from[61] == 1 && all(==(2), m.field_from[70:80])
    magnet = merge(a, (; bz=3 .* a.bz .+ 10, b=3 .* a.b .+ 10)); m = SF.merge_sensors([magnet, b, c]); @test all(==(SF.SEVERAL_SPACECRAFT), m.field_from) && m.bz ≈ b.bz && m.b ≈ b.b
    # the mean field: of 4 and -10 nT the southward parts are 0 and 10, of 4 and 10 nT the mean is 7. A spacecraft that is not settled takes no part and fills only a gap
    lone(x, bz) = (bx=fill(x, 70), by=fill(2x, 70), bz=bz, b=fill(abs(3x), 70), v=fill(400.0, 70), n=fill(5.0, 70), t=fill(8e4, 70))                # shorter than the comparison of the directions
    m = SF.merge_sensors([lone(-1.0, fill(4.0, 70)), lone(3.0, [j <= 35 ? -10.0 : 10.0 for j in 1:70])]); @test all(==(-5), m.bz[1:35]) && all(==(7), m.bz[36:70]) && all(==(1), m.bx) && all(==(2), m.by) && all(==(6), m.b)
    late = SF.merge_sensors([silent, b]; field_settled=[true, false], plasma_settled=[true, false]); @test all(==(2), late.field_from[70:80]) && all(==(1), late.field_from[1:69]) && isequal(late.bz[1:69], a.bz[1:69]) && all(==(1), late.density_from[1:49])
    # the density is the geometric mean of all, or that of the best one while it has a value
    dense(factor) = merge(a, (; n=factor .* a.n)); three = [dense(1.0), dense(2.0), dense(4.0)]; m = SF.merge_sensors(three); @test m.n ≈ 2 .* a.n && all(==(SF.SEVERAL_SPACECRAFT), m.density_from)
    three[3].n[50:60] .= NaN; m = SF.merge_sensors(three; best_density=3); @test m.n[61:end] == three[3].n[61:end] && all(==(3), m.density_from[61:end]) && m.n[50:60] ≈ sqrt(2) .* a.n[50:60]
    @test all(==(3), SF.merge_spacecraft(["ACE", "DSCOVR", "IMAP"], [a, b, c]).density_from) && all(==(SF.SEVERAL_SPACECRAFT), SF.merge_spacecraft(["ACE", "DSCOVR", "IMAP"], [a, b, c]; density_misfits=[0, 0, 0.6]).density_from)
    @test_throws ArgumentError SF.merge_sensors([])
    # the field and the plasma have orders of their own
    m = SF.merge_sensors([a, b, c]; field_order=[3, 1, 2], plasma_order=[2, 3, 1], field_settled=falses(3), plasma_settled=falses(3)); @test all(==(3), m.field_from) && all(==(2), m.plasma_from) && all(==(2), m.density_from) && isequal(m.bz, c.bz) && isequal(m.v, b.v)
    # without a look ahead nothing that comes later changes an earlier value; with it the hour after a value counts (false speeds from bin 121 on)
    part = merge(a, (; v=copy(a.v))); part.v[121:240] .*= 2; cut(s, n) = map(x -> x[1:n], s); same(x, y) = all(isequal(selectdim(getfield(x, k), 1, 1:123), getfield(y, k)) for k in keys(y) if !(k in (:doubtful, :field_used, :contradiction)))
    @test same(SF.merge_sensors([part, b, c]; look_ahead=false), SF.merge_sensors(cut.([part, b, c], 123); look_ahead=false)) && !same(SF.merge_sensors([part, b, c]), SF.merge_sensors(cut.([part, b, c], 123)))
end

@testset "A gap interrupts consecutive field contradictions" begin
    craft(x) = (bx=ones(12),by=zeros(12),bz=fill(x,12),b=fill(15.,12),
                v=fill(400.,12),n=fill(4.,12),t=fill(8e4,12))
    a, b = craft(-14.), craft(14.)
    a.bz[9] = b.bz[9] = NaN
    m = SF.merge_sensors([a,b];look_ahead=false)
    @test m.contradiction == 3
    a.bz[end] = b.bz[end] = NaN
    m = SF.merge_sensors([a,b];look_ahead=false)
    @test m.contradiction == 0 && m.field_used == [1,2]
end

@testset "a wrong direction or density within the hour" begin
    # A field of 20 nT with 10 nT to the south. From bin 101 on the first spacecraft shows the south as north: after k bins its hour mean differs by 20k/12 nT, from the fifth on by more than 40% of the strength.
    n = 190; craft(bz, density=fill(5.0, n)) = (bx=zeros(n), by=fill(sqrt(300), n), bz=bz, b=fill(20.0, n), v=fill(400.0, n), n=density, t=fill(1e5, n)); south = fill(-10.0, n); wrong = [j <= 100 ? -10.0 : 10.0 for j in 1:n]
    go(series...; more...) = SF.merge_sensors(collect(series); look_ahead=false, more...)
    m = go(craft(wrong), craft(south), craft(south)); @test all(==(-10), m.bz[1:100]) && m.bz[101:104] ≈ fill(-20 / 3, 4) && all(==(-10), m.bz[105:n]) && m.field_used == [2, 3] && m.contradiction == 0 && !any(m.turned)
    # two spacecraft: nothing shows which one is right. The mean of the southward parts stays in use, and the contradiction is counted
    m = go(craft(wrong), craft(south)); @test all(==(-5), m.bz[101:n]) && m.field_used == [1, 2] && m.contradiction == n - 104 && go(craft(south), craft(south)).contradiction == 0
    # Three that all differ: the third shows no north or south from bin 101 on. After seven to nine bins it is still within 8 nT of either, but these two are not: the one in the middle remains. From the tenth on no two agree, and none is left out.
    m = go(craft(wrong), craft(south), craft([j <= 100 ? -10.0 : 0.0 for j in 1:n])); @test m.field_used == [1, 2, 3] && m.bz[n] ≈ -10 / 3 && m.bz[107:109] == zeros(3) && m.contradiction == n - 109
    # in a weak field a difference below 5 nT does not count; the 60 bins are too few for the comparison of the directions
    weak(bz) = (bx=zeros(60), by=fill(1.0, 60), bz=fill(bz, 60), b=fill(3.0, 60), v=fill(400.0, 60), n=fill(5.0, 60), t=fill(1e5, 60)); @test go(weak(2.4), weak(-2.4), weak(-2.4)).field_used == [1, 2, 3] && go(weak(2.6), weak(-2.6), weak(-2.6)).field_used == [2, 3]
    # the best density sensor counts ten times too much from bin 101 on: after k bins its hour mean is 1 + 9k/12 times that of the others, from the tenth on more than 8. Up to seven times are no fault
    many = [j <= 100 ? 5.0 : 50.0 for j in 1:n]; m = go(craft(south, many), craft(south), craft(south); best_density=1); @test all(==(50), m.n[101:109]) && all(≈(5), m.n[110:n]) && all(==(1), m.density_from[1:109]) && all(==(SF.SEVERAL_SPACECRAFT), m.density_from[110:n])
    dense = [j <= 100 ? 5.0 : 35.0 for j in 1:n]; @test go(craft(south, dense), craft(south), craft(south); best_density=1).n[n] == 35 && go(craft(south), craft(south, dense), craft(south, dense); best_density=1).n[n] == 5
    # a tenth of the true density: 1 - 0.9k/12 of it after k bins, from the twelfth on less than an eighth. A sixth is no fault
    few = [j <= 100 ? 5.0 : 0.5 for j in 1:n]; m = go(craft(south, few), craft(south), craft(south)); @test all(≈(5), m.n[112:n]) && all(≈((0.5 * 25)^(1 / 3)), m.n[101:111]) && go(craft(south, few .+ 0.34 * (few .< 1)), craft(south), craft(south)).n[n] ≈ (0.84 * 25)^(1 / 3) && go(craft(south, many), craft(south); best_density=1).n[n] == 50
end

@testset "speeds that contradict each other" begin
    n = 4 * 288; craft(v) = (x = v isa Real ? fill(float(v), n) : float.(v); (bx=zeros(n), by=ones(n), bz=ones(n), b=fill(2.0, n), v=x, n=fill(5.0, n), t=fill(1e5, n))); until(j, v) = [i <= j ? v : NaN for i in 1:n]
    go(series...) = SF.merge_sensors(collect(series); look_ahead=false)
    # the second one shows 480 instead of 340 km/s. When the first one falls silent after bin 300, the wrong speed is not used for a day; one that agreed steps in at once
    m = go(craft(until(300, 340)), craft(480)); @test all(==(1), m.plasma_from[1:300]) && all(==(0), m.plasma_from[301:588]) && all(==(2), m.plasma_from[589:n]) && all(isnan, m.v[301:588]) && all(≈(5), m.n[1:300]) && all(isnan, m.n[301:588])
    @test go(craft(until(300, 340)), craft(380)).plasma_from[301] == 2 && go(craft(until(300, 340)), craft(400)).plasma_from[301] == 0 && go(craft(until(n, 340)), craft(480)).doubtful == [false, true]
    # it showed 480, then agreed for eight hours. After a gap of all data it is believed at once, whatever it shows
    @test go(craft(until(300, 340)), craft([i <= 200 ? 480 : i <= 300 ? 345 : i <= 320 ? NaN : 480 for i in 1:n])).plasma_from[321] == 2
    # believed again when the mean of its last hour is near the last speed in use: from bin 401 on it shows 350 instead of 480, and with seven such values of twelve the mean is 404
    @test findfirst(==(2), go(craft(until(300, 350)), craft([i <= 400 ? 480 : 350 for i in 1:n])).plasma_from) == 407
    # the preferred one of three goes wrong slowly: the other two confirm each other, there is never a gap, and it does not step in when they fall silent
    drift = [500 - 150 * clamp((i - 100) / 200, 0, 1) for i in 1:n]; m = go(craft(drift), craft(until(500, 500)), craft(until(500, 505))); @test all(>(0), m.plasma_from[1:500]) && m.plasma_from[1] == 1 && all(==(2), m.plasma_from[260:500]) && all(==(0), m.plasma_from[501:788]) && m.plasma_from[789] == 1
    # The second one sees a shock 20 minutes before the preferred one, which falls silent 15 minutes after it. The hour means still differ, but the newest 15 minutes agree, and the speed goes on.
    shock(at, last) = [j > last ? NaN : j < at ? 400 : 800 for j in 1:n]; m = go(craft(shock(105, 107)), craft(shock(101, n))); @test m.v[1:104] == fill(400, 104) && all(==(800), m.v[105:n]) && all(==(2), m.plasma_from[108:n])
    # While the hour means differ, the density of the second one stays out of the mean. After the preferred one has fallen silent it is the only one.
    two(at, last, n1) = merge(craft(shock(at, last)), (; n=[isfinite(x) ? n1 : NaN for x in shock(at, last)])); m = go(two(105, n, 4.0), two(101, n, 9.0)); k = findall(==(1), m.density_from)
    @test k == 102:112 && all(≈(6), m.n[[1:101; 113:n]]) && all(==(4), m.n[k]) && all(==(9), go(two(105, 107, 4.0), two(101, n, 9.0)).n[108:n])
    # after ten minutes nothing shows yet that both have seen the same: the speed of the second one is in doubt for a day after the last comparison
    m = go(craft(shock(105, 106)), craft(shock(101, n))); @test count(isnan, m.v) == SF.COMPARISON_MEMORY_BINS && isnan(m.v[107]) && m.v[107+SF.COMPARISON_MEMORY_BINS] == 800
    # one of the other two is wrong: the preferred one and the third confirm each other
    m = go(craft(until(300, 500)), craft(700), craft(510)); @test all(==(1), m.plasma_from[1:300]) && all(==(3), m.plasma_from[301:n]) && m.doubtful == [false, true, false]
end

@testset "A radial field has no transverse direction" begin
    # Tiny residuals survive the subtraction of twelve identical terms.
    # Identical fields cannot have opposite directions.
    craft(z) = begin
        bz = [fill(0.1,12); zeros(288); fill(z,84)]
        bx = 4 .+ 0.1sin.(eachindex(bz))
        (bx=bx, by=zeros(384), bz=bz, b=hypot.(bx,bz),
         v=fill(450.,384), n=fill(5.,384), t=fill(1e5,384))
    end
    a, b = craft(NaN), craft(-18.)
    angle = SF.field_turns(a,b)
    @test angle[299] == 0 && all(isnan,angle[300:end])
    m = SF.merge_sensors([a,b];look_ahead=false)
    @test !any(m.turned) && all(==(2),m.field_from[301:end])
    @test m.bz[end] == -18.
    h = SF.StormHistory(DateTime(2015),m.bx,m.by,m.bz,m.b,m.v,m.n,m.t,
                        SF.dynamic_pressure.(m.n,m.v),fill(NaN,384),0,Float64[])
    @test !isnothing(SF.forecast_if_current(SF.equation_only_model(),h,1925))
    # Reset the empty sums exactly without imposing a strength cutoff.
    a.bz[301] = b.bz[301] = 1e-10
    @test SF.field_turns(a,b)[301] == 0
end

@testset "Field turn at small norm" begin
    constant(x) = (by=zeros(length(x)),bz=x)
    # The final old vector leaves in the same step as the first new one.
    seq = constant([fill(.1,12);zeros(287);1e-10])
    @test SF.field_turns(seq,seq)[end] == 0.
    # Squaring both sides of the coherence test can underflow both to zero.
    weak = constant(fill(1e-100,72))
    balanced = constant(repeat([1e-100,-1e-100],36))
    @test isnan(SF.field_turns(weak,balanced)[end])
    @test SF.field_turns(weak,weak)[end] == 0.
end

@testset "turned field" begin
    n = 3 * 288; g = MersenneTwister(8); memory(x) = accumulate((y, e) -> 0.98y + e, x); true_field = complex.(memory(randn(g, n)), memory(randn(g, n)))      # bz + i by
    craft(angles; field=true_field) = (z = field .* cis.(deg2rad.(angles)) .+ 0.1 .* complex.(randn(g, n), randn(g, n)); (bx=zeros(n), by=imag.(z), bz=real.(z), b=abs.(z) .+ 0.01, v=fill(400.0, n), n=fill(5.0, n), t=fill(1e5, n)))
    right, right2, turned = craft(0), craft(0), craft(60)
    # a northward field that is turned by 40 degrees points north and to dusk (by > 0)
    north = (by=zeros(n), bz=ones(n)); dusk = (by=fill(sind(40), n), bz=fill(cosd(40), n)); @test all(≈(40), SF.field_turns(north, dusk)[72:n]) && all(isnan, SF.field_turns(north, dusk)[1:71]) && all(≈(-40), SF.field_turns(dusk, north)[72:n])
    # the field of ACE is turned back by three degrees more than its latitude: what points 40 degrees from north to dusk at a latitude of 37 degrees points north
    y, z = copy(dusk.by), copy(dusk.bz); SF.turn_back!(y, z, SF.ace_turn.(fill(37.0, n))); @test all(x -> abs(x) < 1e-12, y) && z ≈ ones(n) && SF.ace_turn(-3.0) == 0 && SF.ace_turn(NaN) == 3
    y, z = [0.0, 0.0], [1.0, 1.0]; SF.turn_back!(y, z, [90.0, -30.0]); @test y ≈ [-1, 0.5] && isapprox(z, [0, sqrt(3) / 2]; atol=1e-12); @test_throws DimensionMismatch SF.turn_back!(y, z, [1.0])
    @test all(x -> abs(x - 60) < 3, SF.field_turns(right, turned)[72:n]) && all(isnan, SF.field_turns(right, craft(0; field=complex.(randn(g, n), randn(g, n))))[288:n])
    # the field of the turned one is left out, its plasma data stay in use
    south(x...) = [(s = sum(z -> max(-z.bz[j], 0), x) / length(x); s > 0 ? -s : sum(z -> z.bz[j], x) / length(x)) for j in 1:n]
    m = SF.merge_sensors([turned, right, right2]); @test m.bz[1:71] ≈ south(turned, right, right2)[1:71] && m.bz[72:n] ≈ south(right, right2)[72:n] && all(==(1), m.plasma_from)
    @test SF.turned_fields([right, turned, right2])[n, :] == [false, true, false] && SF.turned_fields([right, right2, turned])[n, :] == [false, false, true] && !any(SF.turned_fields([right, craft(20), right2]))
    # of two that disagree the preferred one is believed; its gaps stay open, while one that agrees fills them
    gap = map(copy, right); foreach(k -> getfield(gap, k)[500:510] .= NaN, (:bx, :by, :bz, :b)); m = SF.merge_sensors([gap, turned]); @test all(isnan, m.bz[500:510]) && m.bz[511] == right.bz[511]
    @test SF.merge_sensors([gap, right2]).bz[500:510] == right2.bz[500:510]
    # the order decides between two, whatever their places in the list
    @test SF.turned_fields([right, turned], [2, 1])[n, :] == [true, false] && SF.merge_sensors([right, turned]; field_order=[2, 1]).field_from[n] == 2
    # the contradiction is reported as long as no third spacecraft confirms the one in use
    @test SF.unconfirmed_direction([right, turned], fill(1, n)) == [2] && SF.unconfirmed_direction([turned, right], fill(2, n)) == [1] && isempty(SF.unconfirmed_direction([right, turned, right2], fill(1, n))) &&
          isempty(SF.unconfirmed_direction([right, right2], fill(1, n))) && isempty(SF.unconfirmed_direction([right, turned], zeros(Int, n))) && isempty(SF.unconfirmed_direction([right, right2, turned], fill(SF.SEVERAL_SPACECRAFT, n)))
    # when the right one falls silent the turned one is not believed for ten more days, counted from the last comparison (at least 72 common values of the last 288)
    long(s, days) = map(x -> repeat(x, days ÷ 3), s); lost = map(copy, long(right, 15)); foreach(k -> getfield(lost, k)[865:end] .= NaN, (:bx, :by, :bz, :b)); x = SF.turned_fields([lost, long(turned, 15)])
    last_comparison = 864 + 288 - 72; @test all(x[72:last_comparison+2880, 2]) && !any(x[last_comparison+2881:end, 2]) && !any(x[:, 1])
    # a turn that begins at a certain time is noticed within a day and forgotten a day after its end
    late = craft([288 < j <= 576 ? 60 : 0 for j in 1:n]); marked = SF.turned_fields([right, right2, late])[:, 3]; @test !any(marked[1:289]) && all(marked[500:576]) && !marked[n] && SF.turned_fields([late])[n, 1] == false
end

@testset "A gap breaks confirmation of a speed or particle flux jump" begin
    for restore in (false,true), (base,jump,needed) in ((400.,650.,3),(700.,400.,4))
        for before in 1:needed-1
            prefix = [fill(base,12); fill(jump,before); NaN]
            v = [prefix; fill(jump,needed)]
            n, t = fill(4.,length(v)), fill(1e5,length(v))
            SF.hold_back_speeds!(v,n,t,fill(5.,length(v)),restore)
            @test all(isnan, v[13:length(prefix)])
            @test all(isnan, n[13:length(prefix)-1]) && all(isnan, t[13:length(prefix)-1])
            @test v[end] == jump
            @test all(restore ? isfinite : isnan, v[length(prefix)+1:end-1])
        end
    end
    for restore in (false,true), before in 1:2
        prefix = [fill(4.,12); fill(50.,before); NaN]
        n = [prefix; fill(50.,3)]
        SF.hold_back_densities!(n,fill(400.,length(n)),fill(5.,length(n)),restore)
        @test all(isnan, n[13:length(prefix)])
        @test n[end] == 50.
        @test all(restore ? isfinite : isnan, n[length(prefix)+1:end-1])
    end
end

@testset "Daily wind agrees with a complete causal merge" begin
    n = 14*288
    first = n-287
    function craft(v,z)
        return (bx=zeros(n), by=zeros(n), bz=fill(z,n), b=fill(5.,n),
                v=fill(v,n), n=fill(3.,n), t=fill(8e4,n))
    end
    function check_day(series; kwargs...)
        full = SF.merge_sensors(series; look_ahead=false, kwargs...)
        last = SF.merge_sensors_since(series,first; look_ahead=false, kwargs...)
        for key in (:bx,:by,:bz,:b,:v,:n,:t,:field_from,:plasma_from,:density_from)
            @test isequal(last[key][first:end],full[key][first:end])
        end
        @test last.doubtful==full.doubtful && last.turned[first:end,:]==full.turned[first:end,:]
        return last
    end
    # Exactly 72 vectors are in the one-day window at the last
    # comparison. It still matters ten days later for one final bin.
    a, b = craft(400.,5.), craft(410.,-5.)
    end_of_turn = first - SF.TURN_MEMORY_BINS
    a.bz .= NaN
    a.bz[end_of_turn-287:end_of_turn-216] .= 5.
    m = check_day([a,b])
    @test isnan(m.bz[first]) && m.bz[first+1]==-5.
    # While the preferred spacecraft is missing, a disputed speed
    # cannot take its place before the earlier comparison expires.
    a, b, c = craft(400.,5.), craft(600.,5.), craft(410.,5.)
    a.v[first:end] .= NaN
    c.v[first:end] .= NaN
    @test SF.speed_replay_start([a,b,c],first)==1
    @test isnan(check_day([a,b,c]).v[first])
    # Full agreement before midnight clears the earlier dispute.
    b.v[first-12:first-1] .= 400.
    @test SF.speed_replay_start([a,b,c],first)==first
    @test check_day([a,b,c]).v[first]==600.
    # A single missing mean prevents the reset, even if all other
    # instruments agree. An established sensor may be absent.
    b.v[first-1] = NaN
    @test SF.speed_replay_start([a,b,c],first) < first
    check_day([a,b,c];plasma_settled=[true,false,true])
end

@testset "Causal snapshot of minute wind readings" begin
    origin = DateTime(2015)
    function stream(n; start=1)
        local r = SF.SensorRecords(n)
        for j in start:n
            r.bx[j] = r.by[j] = 0.
            r.bz[j] = -4. + 0.01mod(j,5)
            r.b[j] = 5.
            r.v[j] = 400.
            r.n[j] = 1. + 0.01mod(j,5)
            r.t[j] = 8e4
            r.field_good[j] = r.plasma_good[j] = r.plasma_sent[j] = true
        end
        return r
    end
    at(r,t;kw...) = SF.snapshot_wind(r,origin,origin+Minute(t);kw...)
    empty_wind = at(Dict{Symbol,SF.SensorRecords}(),12)
    @test isempty(empty_wind.names) && length(empty_wind.v)==2 && all(isnan,empty_wind.p)
    @test empty_wind.field_from == [0,0]
    @test isempty(at(Dict(:ACE=>stream(0)),0).v)
    @test_throws ArgumentError at(Dict(:ACE=>stream(5),:ace=>stream(5)),10)
    @test_throws ArgumentError SF.snapshot_wind(Dict(:ACE=>stream(5)),origin+Hour(1),origin+Hour(2))
    r = stream(15)
    original = deepcopy(r)
    # Only the first bin is available. Later readings and a missing
    # suffix give exactly the same result, including the source labels.
    x = at(Dict(:DSCOVR=>r),13)
    @test isequal(x,at(Dict(" dscovr "=>stream(5)),13))
    @test x.names == ["DSCOVR"] && x.field_from == x.plasma_from == [1,0]
    @test x.v[1] == 400. && isnan(x.v[2])
    @test x.p[1] ≈ 0.32*1.02 && isnan(x.p[2])
    @test all(k->isequal(getfield(r,k),getfield(original,k)),fieldnames(SF.SensorRecords))
    r.bz[6:end] .= -400.
    r.b[6:end] .= 420.
    r.v[6:end] .= 2900.
    @test isequal(x,at(Dict(:DSCOVR=>r),13))
    late = at(Dict(:DSCOVR=>r),13;known=SF.KnownUntil(2,1,0,-1))
    @test late.bz[2] == -400. && isnan(late.v[2])
    late = at(Dict(:DSCOVR=>original),13;known=SF.KnownUntil(1,2,0,-1))
    @test isnan(late.bz[2]) && late.v[2] == 400.
    # Rotation and calibration are applied separately to each sensor.
    a = stream(5)
    a.by .= 10.
    a.bz .= 0.
    a.b .= 10.
    a.n .= 5.
    ace = at(Dict(:ACE=>a),10)
    @test ace.by[1] ≈ 10cosd(3) && ace.bz[1] ≈ 10sind(3)
    @test ace.n[1] ≈ sqrt(33.) && ace.p[1] ≈ 0.32sqrt(33.)
    @test at(Dict(:ACE=>a),10;ace_latitude=[-3.]).bz[1] == 0.
    @test isequal(ace,at(Dict(:ACE=>a),10;ace_latitude=[NaN,45.]))
    solar = at(Dict(:SOLAR1=>a),10)
    @test solar.v[1] ≈ 410.
    @test solar.n[1] ≈ sqrt((5*1.025)^2+4.5^2-2.5^2)/1.025
    @test solar.p[1] ≈ 2e-6 * solar.n[1] * 410^2
    # At the start of an hour the latitude at that timestamp suffices.
    # The next hour cannot influence an earlier bin.
    @test isequal(ace,at(Dict(:ACE=>a),10;ace_latitude=[0.,70.]))
    start = DateTime(2004,8,23)
    early = SF.snapshot_wind(Dict(:ACE=>a),start,start+Minute(10))
    @test early.bz[1] ≈ 10sind(35.4)
    # A speed belongs to its own instrument, even when another instrument
    # provides the density. Compute pressure only after merging the two.
    imap, solar1 = stream(5), stream(5)
    imap.n .= 3.
    solar1.v .= 440.
    merged = at(Dict(:SOLAR1=>solar1,:ACE=>a,:IMAP=>imap),10)
    @test merged.names == ["ACE","IMAP","SOLAR1"]
    @test merged.plasma_from[1] == 3 && merged.density_from[1] == 2
    @test merged.v[1] ≈ 451. && merged.n[1] == 3.
    @test merged.p[1] ≈ 2e-6 * 3 * 451^2
    solar1.v .= 280.
    solar1.t .= 5e4
    @test at(Dict(:SOLAR1=>solar1),10).v[1] ≈ 287.
    @test isnan(at(Dict(:DSCOVR=>solar1),10).v[1])
    # Five-minute jumps are never put back by a later confirmation.
    r = stream(35)
    r.v[16:end] .= 650.
    jump = at(Dict(:DSCOVR=>r),40)
    @test all(isnan,jump.v[4:5]) && jump.v[6]==650.
    # The current partial day must not move the settlement cutoff.
    # Exactly half as many values over the two completed days suffice.
    r = stream(2895)
    for (start,new) in ((1441,true),(1446,false))
        q = at(Dict(:IMAP=>stream(2895;start),:DSCOVR=>r),2900)
        @test q.names == ["DSCOVR","IMAP"]
        @test q.field_from[579] == (new ? SF.SEVERAL_SPACECRAFT : 1)
        @test q.plasma_from[579] == (new ? 2 : 1)
        @test q.v[579] ≈ (new ? 410. : 400.)
        @test q.field_from[288] == 1 && q.plasma_from[288] == 1
    end
    # Before 72 completed hours the density keeps its own scale.
    d = at(Dict(:DSCOVR=>stream(4330)),4330)
    @test d.n[864] ≈ 1.02 && d.n[865] ≈ 4.5 && isnan(d.n[866])
    @test d.p[865] ≈ 1.44
end

@testset "Bounded wind input and retained state" begin
    o=DateTime(2015)
    r=Dict{Symbol,SF.SensorRecords}()
    @test_throws ArgumentError SF.snapshot_wind(r,o,o+Day(367))
    @test_throws ArgumentError SF.snapshot_state(r,o,o+Day(367))
    @test length(SF.snapshot_wind(r,o,o+Day(366)).v)==366*288
    @test SF.snapshot_state(r,o,o+Day(366)).bins==36*288
    q=SF.SensorRecords(5)
    broken=deepcopy(q)
    empty!(broken.b)
    @test_throws DimensionMismatch SF.snapshot_wind(Dict(:ACE=>broken),o,o)
    many=Dict(string(i)=>SF.SensorRecords(0) for i in 1:17)
    @test_throws ArgumentError SF.snapshot_wind(many,o,o+Minute(10))
    fewer=Dict(string(i)=>SF.SensorRecords(0) for i in 1:5)
    @test_throws ArgumentError SF.snapshot_state(fewer,o,o+Day(366))
    state=SF.snapshot_state(Dict(:ACE=>q),o,o+Day(1))
    empty!(state.sensors["ACE"].measured.bz)
    @test_throws DimensionMismatch SF.snapshot_wind(r,o+Day(1),o+Day(2);state)
    # A short interval at the low end of DateTime needs the original
    # ACE spin-phase correction. Its offset from 2004 overflows Int64.
    base=DateTime(Dates.UTM(cld(typemin(Int64),86_400_000)*86_400_000))
    q.field_good .= true
    q.bx .= 0.; q.by .=10.; q.bz .= 0.; q.b .=10.
    z=SF.snapshot_wind(Dict(:ACE=>q),base,base+Minute(10))
    @test z.bz[1] ≈ 10sind(35.4)
end

@testset "Causal carry of the wind checks across UTC midnight" begin
    old = DateTime(2015)
    midnight = old + Day(1)
    function plain(minutes)
        r = SF.SensorRecords(minutes)
        for i in eachindex(r.b)
            r.bx[i]=r.by[i]=0.
            r.bz[i]=-4. + mod(i,5)*0.01
            r.b[i]=5.
            r.v[i]=400.
            r.n[i]=2. + mod(i,5)*0.01
            r.t[i]=8e4
            r.field_good[i]=r.plasma_sent[i]=r.plasma_good[i]=true
        end
        return r
    end
    slice(r,i) = SF.SensorRecords((getfield(r,k)[i] for k in fieldnames(SF.SensorRecords))...)
    onlycraft(r) = Dict(:DSCOVR=>r)
    function split_wind(r,n=1440)
        state=SF.snapshot_state(onlycraft(r),old,midnight)
        issue=old+Minute(length(r.v)+5)
        from_raw=SF.snapshot_wind(onlycraft(r),old,issue)
        rest=onlycraft(slice(r,n+1:length(r.v)))
        next=SF.snapshot_wind(rest,midnight,issue;state)
        @test isequal(next,SF.snapshot_wind(rest,midnight,issue;state))
        for k in (:bx,:by,:bz,:b,:v,:n,:t,:p,:field_from,:plasma_from,:density_from)
            @test isequal(next[k],from_raw[k][n÷5+1:end])
        end
        return next
    end
    # Two disputed means before midnight count toward the third, but
    # are never restored by later readings.
    rise=plain(1455)
    rise.v[1431:end].=650.
    @test split_wind(rise).v[1]==650.
    peak=plain(1455)
    peak.n[1431:end].+=40.
    @test isfinite(split_wind(peak).p[1])
    fall=plain(1455)
    fall.v[1426:end].=270.
    fall.t[1426:end].=1e4
    @test split_wind(fall).v[1]==270.
    # The previous day's magnetic field may confirm a shock immediately.
    shock=plain(1455)
    shock.v[1441:end].=650.
    shock.b[1441:end].=25.
    @test split_wind(shock).v[1]==650.
    # The same stuck readings fill fourteen minutes before midnight.
    stuck=plain(1460)
    stuck.bz[1427:end].=-4.
    stuck.n[1427:end].=2.
    @test all(isnan,split_wind(stuck).v)
    # Earlier flags still count for the first hour.
    flags=plain(1510)
    flags.plasma_good[1381:1440].=false
    out=split_wind(flags)
    @test isnan(out.v[1]) && isfinite(out.v[12])
    # No number of missing days clears the last twelve accepted fluxes.
    seed=SF.snapshot_state(onlycraft(plain(60)),old,midnight)
    empty_pages=Dict{Symbol,SF.SensorRecords}()
    origin=old+Day(90)
    carry=SF.snapshot_state(empty_pages,midnight,origin;state=seed)
    empty_issue=SF.snapshot_wind(empty_pages,origin,origin+Hour(1);state=carry)
    @test all(isnan,empty_issue.v) && all(isnan,empty_issue.bz) && all(isnan,empty_issue.p)
    @test all(iszero,empty_issue.field_from) && all(iszero,empty_issue.plasma_from)
    high=plain(15)
    high.n.+=48.
    warm=SF.snapshot_wind(onlycraft(high),origin,origin+Minute(20);state=carry)
    cold=SF.snapshot_wind(onlycraft(high),origin,origin+Minute(20))
    @test all(isfinite,cold.p[1:3]) && all(isnan,warm.p[1:2]) && warm.p[3]==cold.p[3]
    @test isequal(warm.v,cold.v) && warm.density_from==[0,0,1,0]
    @test_throws ArgumentError SF.snapshot_wind(onlycraft(high),origin,origin+Minute(20);state=seed)
    @test_throws ArgumentError SF.snapshot_state(onlycraft(high),origin,origin+Hour(1))
    @test_throws ArgumentError SF.snapshot_state(onlycraft(high),origin+Hour(1),origin+Day(1))
    @test_throws ArgumentError SF.snapshot_state(onlycraft(high),origin,origin+Day(1);state=seed)
    # The next day can introduce a new spacecraft while an earlier
    # one is absent. History remains available for settlement alone.
    seed = SF.snapshot_state(Dict(:ACE=>plain(1440)),old,midnight)
    fresh = SF.snapshot_wind(onlycraft(plain(5)),midnight,midnight+Minute(10);state=seed)
    @test fresh.names==["ACE","DSCOVR"] && fresh.field_from==fresh.plasma_from==[2,0]
    @test_throws ArgumentError SF.snapshot_wind(onlycraft(high),midnight,midnight+Minute(20);
                                               state=seed,known=SF.KnownUntil(-1,1,0,-1))
    # Neither state creation nor the next call may look beyond its
    # own boundary. Measurement limits stay relative to the new origin.
    a=plain(1460)
    a.b[1441:end].=100.
    a.v[1441:end].=1800.
    state = SF.snapshot_state(onlycraft(a),old,midnight)
    q = SF.snapshot_wind(onlycraft(plain(20)),midnight,midnight+Minute(20);
                         state,known=SF.KnownUntil(2,1,0,-1))
    @test q.field_from==[1,1,0,0] && q.plasma_from==[1,0,0,0] && isfinite(q.p[1])
    @test q.v[1]==400. && q.b[1]==5.
    @test isempty(SF.snapshot_wind(empty_pages,midnight,midnight;state).p)
    # Raw speed, before sensor-specific scaling, sets the retained
    # particle fluxes. The first rise is just below the spike limit.
    solar = SF.snapshot_state(Dict(:SOLAR1=>plain(1440)),old,midnight)
    r=plain(5)
    r.n.=9.9
    q = SF.snapshot_wind(Dict(:SOLAR1=>r),midnight,midnight+Minute(10);state=solar)
    @test q.v[1] ≈ 410. && isfinite(q.p[1])
end

@testset "NOAA feed" begin
    origin = DateTime(2026, 12, 22); row(; k...) = Dict{Symbol,Any}(k...)
    mag = [row(time_tag="2026-12-22T00:03:00", source="ACE", bx_gsm=1.0, by_gsm=2.0, bz_gsm=-3.0, bt=3.8, overall_quality=0), row(time_tag="2026-12-22T00:04:00", source="ACE", bx_gsm=1.0, by_gsm=nothing, bz_gsm=-3.0, bt=3.8, overall_quality=0),
           row(time_tag="nonsense", source="ACE"), row(time_tag="2026-12-23T00:04:00", source="ACE")]
    wind = [row(time_tag="2026-12-22T00:03:00", source="SOLAR1", proton_speed=400.0, proton_density=5.0, proton_temperature=1e5, overall_quality=0), row(time_tag="2026-12-22T00:03:00", source="ACE", proton_speed=410.0, proton_density=5.0, proton_temperature=1e5, overall_quality=1)]
    records = Dict{String,SF.SensorRecords}(); @test SF.read_noaa_records!(records, mag, wind, origin, 60) == (4, 2)
    r = records["ACE"]; @test r.bz[4] == -3 && isnan(r.by[5]) && r.field_good[4] && r.v[4] == 410 && !r.plasma_good[4] && r.plasma_sent[5] && !r.plasma_good[5] && records["SOLAR1"].v[4] == 400
    # the measured speeds were 0.974 and 0.976 of those of the archive, and ACE needs no factor
    @test isapprox(0.974 * SF.SPEED_SCALE["SOLAR1"], 1; atol=0.003) && isapprox(0.976 * SF.SPEED_SCALE["IMAP"], 1; atol=0.003) && !haskey(SF.SPEED_SCALE, "ACE")
    # A parser returning ordinary JSON string keys must give the same arrays.
    stringkeys(r) = Dict(String(k) => v for (k, v) in r)
    string_records = Dict{String,SF.SensorRecords}()
    @test SF.read_noaa_records!(string_records, stringkeys.(mag), stringkeys.(wind), origin, 60) == (4, 2)
    @test keys(string_records) == keys(records)
    for name in keys(string_records), key in fieldnames(SF.SensorRecords)
        @test isequal(getfield(string_records[name], key), getfield(records[name], key))
    end
    @test SF.record_time("2026-12-22T00:03") == origin + Minute(3)
    @test SF.record_time("2026-12-22T00:03:42.810Z") == origin + Minute(3)
    @test SF.record_time("2026-12-22T02:03:00+02:00") == origin + Minute(3)
    @test SF.record_time("2026-12-21T19:03:00-05:00") == origin + Minute(3)
    for bad in ("2026-12-22T00:03junk", "2026-12-22T00:03:61", "2026-02-29T12:00",
                "2026-12-22T00:03:00+35:00", "2026-12-22T00:03:00Z ", nothing)
        @test isnothing(SF.record_time(bad))
    end
    edge = (source="ACE", time_tag="2026-12-22T00:00Z", overall_quality=0, bz_gsm=-4.)
    @test SF.read_noaa_records!(records, [edge], [], origin, 60) == (1, 0)
    @test records["ACE"].bz[1] == -4.
    @test SF.read_noaa_records!(records, [merge(edge, (source="  ",))], [], origin, 60) == (0, 1)
    @test_throws ArgumentError SF.read_noaa_records!(records, [], [], origin + Second(1), 60)
    @test_throws DimensionMismatch SF.read_noaa_records!(records, [edge], [], origin, 61)
end

import JSON
@testset "NOAA product cutoffs, source selection and retransmissions" begin
    base = DateTime(2015)
    mag = [(source=name,time_tag=string(base+Minute(i),".000Z"),overall_quality=0,
            bx_gsm=0.,by_gsm=1.,bz_gsm=-2.,bt=5.) for i in 0:4 for name in ("ACE"," imap ")]
    wind = [(source=x.source,time_tag=x.time_tag,overall_quality=0,proton_speed=450.,
             proton_density=3.,proton_temperature=1e5) for x in mag]
    for (field,plasma) in ((mag,wind),(JSON.parse(JSON.json(mag)),JSON.parse(JSON.json(wind))))
        records = Dict{String,SF.SensorRecords}()
        @test SF.read_noaa_records!(records,field,plasma,base,5;
                                     field_minutes=2,plasma_minutes=1,sources=(:IMAP,)) == (3,17)
        @test collect(keys(records))==["IMAP"]
        r = records["IMAP"]
        @test findall(r.field_good)==findall(r.plasma_sent)==[1,2] && findall(r.plasma_good)==[1]
        @test r.bz[2]==-2. && isnan(r.bz[3]) && r.v[1]==450. && isnan(r.v[2])
        @test SF.read_noaa_records!(records,field,plasma,base,5;
                                     field_minutes=0,plasma_minutes=0) == (0,20)
        @test !haskey(records,"ACE") && records["IMAP"]===r
        @test SF.read_noaa_records!(records,field,plasma,base,5;sources=()) == (0,20)
        @test_throws ArgumentError SF.read_noaa_records!(records,field,plasma,base,5;field_minutes=-1)
        @test_throws ArgumentError SF.read_noaa_records!(records,field,plasma,base,5;plasma_minutes=6)
        @test_throws ArgumentError SF.read_noaa_records!(records,field,plasma,base,5;sources=("ACE"," ace "))
        @test r.bz[2]==-2. && isnan(r.v[2])
    end
    # Conflict detection uses the UTC minute after offset correction.
    a = first(mag)
    b = merge(a,(source="ace",time_tag="2015-01-01T01:00:59.123+01:00",bz_gsm=2.))
    for rows in ([a,b,a],JSON.parse(JSON.json([a,b,a])))
        r = SF.SensorRecords(5)
        old = r.bz
        records = Dict(" ace "=>r)
        @test SF.read_noaa_records!(records,rows,[],base,5;field_minutes=1,sources=("ACE",))==(0,3)
        @test collect(keys(records))==[" ace "] && records[" ace "].bz===old && isnan(old[1])
        @test r.plasma_sent[1] && !r.field_good[1]
        @test SF.read_noaa_records!(records,[a],[],base,5)==(1,0)
        @test r.field_good[1] && old[1]==-2.
    end
    # A row beyond its product limit must not allocate a sensor.
    @test SF.read_noaa_records!(Dict{String,SF.SensorRecords}(),mag,wind,base,5;
                                 field_minutes=0,plasma_minutes=3,sources=SF.FIELD_ORDER)==(6,14)
    for tag in ("2000-02-29T23:59:59.999Z","1900-02-29T00:00:00.000Z","2015-01-01T00:00",
                "2015-01-01T23:59:00","2015-01-01T24:00:00Z","2015-01-01T01:00:00+01:00",
                "2015-01-01T01:00:00+14:01","2015-01-01T00:00:60.000Z","2015-01-01T00:00:00.12xZ")
        @test isequal(SF.feed_time(tag),SF.record_time(tag))
    end
    # Preserve the original arrays and measurements if a page fails
    # partway through iteration, after field records have been read.
    r = SF.SensorRecords(5)
    r.bz .= 9.
    before = r.bz
    records = Dict("ACE"=>r)
    interrupted = (i==2 ? error("incomplete feed") : wind[i] for i in 1:2)
    @test_throws ErrorException SF.read_noaa_records!(records,mag,interrupted,base,5)
    @test length(records)==1 && records["ACE"].bz===before && all(==(9.),before)
    @test_throws ArgumentError SF.read_noaa_records!(records,mag,wind,base,5;sources="ACE")
    @test_throws ArgumentError SF.read_noaa_records!(records,mag,wind,base,5;sources=1)
    @test SF.read_noaa_records!(records,mag,wind,base,5;sources=(:other,))==(0,20)
    @test length(records)==1 && all(==(9.),before)
end

@testset "Private NOAA receipts preserve revisions within product limits" begin
    o=DateTime(2015)
    a=(time_tag="2015-01-01T00:00:00.000Z",source="ACE",overall_quality=0,
       bx_gsm=0.,by_gsm=1.,bz_gsm=-10.,bt=11.)
    b=merge(a,(time_tag="2015-01-01T02:00+02:00",source=" ace ",bz_gsm=10.))
    w=(time_tag=a.time_tag,source="IMAP",overall_quality=0,
       proton_speed=430.,proton_density=3.,proton_temperature=8e4)
    alt=merge(w,(proton_speed=750.,))
    seed=SF.SensorRecords(10)
    seed.n[4]=5.
    seed.bz[2]=-15.
    original=seed.bz
    private=Dict(" ace "=>seed)
    r=SF.feed_receipts(o,10;sources=("ACE","IMAP"),records=private)
    skip=merge(a,(source="DSCOVR",))
    mag=Iterators.flatten(([a],[b,a],[skip]))
    @test SF.read_noaa_receipt!(r,mag,[w,w])==(1,5)
    out=SF.received_records(r)
    @test out===private && sort!(collect(keys(out)))==[" ace ","IMAP"]
    @test out[" ace "].bz===original && isnan(original[1]) && original[2]==-15.
    @test out["IMAP"].v[1]==430. && seed.n[4]==5.
    # The second receipt can restore the field and dispute the plasma.
    @test SF.read_noaa_receipt!(r,[a],Iterators.flatten(([w],[alt,w])))==(1,3)
    @test original[1]==-10. && isnan(out["IMAP"].v[1])
    @test SF.read_noaa_receipt!(r,[b],[w];field_minutes=0,plasma_minutes=1)==(1,1)
    @test original[1]==-10. && out["IMAP"].v[1]==430.
    @test SF.read_noaa_receipt!(r,[b],[alt];field_minutes=1,plasma_minutes=0)==(1,1)
    @test original[1]==10. && out["IMAP"].v[1]==430.
    for i in 1:300
        field=isodd(i) ? a : b
        SF.read_noaa_receipt!(r,[field],[w])
        @assert original[1]==field.bz_gsm
    end
    @test SF.read_noaa_receipt!(r,[],[])==(0,0)
    # Excluded spacecraft in an existing cache cannot receive updates.
    excluded=SF.feed_receipts(o,10;sources=(:DSCOVR,),records=deepcopy(private))
    @test SF.read_noaa_receipt!(excluded,[a],[alt])==(0,2)
    @test SF.received_records(excluded)["IMAP"].v[1]==430.
    @test_throws DimensionMismatch SF.feed_receipts(o,11;records=private)
    @test_throws ArgumentError SF.feed_receipts(o,10;records=Dict("ACE"=>seed,"IMAP"=>seed))
    @test_throws ArgumentError SF.feed_receipts(o,10;records=Dict("ACE"=>seed,"ace"=>deepcopy(seed)))
    interrupted=(i==2 ? error("missing page") : w for i in 1:2)
    @test_throws ErrorException SF.read_noaa_receipt!(r,[a],interrupted)
    @test_throws ArgumentError SF.received_records(r)
    @test_throws ArgumentError SF.read_noaa_receipt!(r,[],[])
end

@testset "Invalid receipt cutoffs and public error ordering" begin
    o=DateTime(2015)
    # A public call with two bad arguments should still reject the
    # invalid product cutoff before inspecting the record lengths.
    damaged=Dict("ACE"=>SF.SensorRecords(4))
    @test_throws ArgumentError SF.read_noaa_records!(damaged,[],[],o,5;field_minutes=6)
    held=SF.feed_receipts(o,5)
    @test_throws ArgumentError SF.read_noaa_receipt!(held,[],[];plasma_minutes=-1)
    @test_throws ArgumentError SF.received_records(held)
end

@testset "NOAA malformed timestamps and retransmitted zeros" begin
    origin = DateTime(2015)
    a = (source="ACE", time_tag="2015-01-01T00:00Z", overall_quality=0,
         bx_gsm=0., by_gsm=1., bz_gsm=-19., bt=20.)
    b = merge(a, (bx_gsm=-0.,))
    # Zero can change sign when the same field is rounded again.
    for rows in ([a,b], [b,a])
        records = Dict{String,SF.SensorRecords}()
        @test SF.read_noaa_records!(records,rows,[],origin,5) == (1,1)
        s = SF.checked_means(records["ACE"])
        @test s.bx == [0.] && s.bz == [-19.]
        h = SF.StormHistory(origin,s.bx,s.by,s.bz,s.b,s.v,s.n,s.t,[NaN],[NaN],0,Float64[])
        @test !isnothing(SF.forecast_if_current(SF.equation_only_model(),h,10))
    end

    # A malformed tag must neither raise an exception nor count as a correction.
    for tag in ("2015-01-01T02:00+０２:00", "2015-01-01T00:00:1١Z",
                "2015-01-01T00:00:00.١Z")
        records = Dict{String,SF.SensorRecords}()
        @test isnothing(SF.record_time(tag))
        invalid = merge(a, (time_tag=tag,bz_gsm=19.))
        @test SF.read_noaa_records!(records,[invalid,a],[],origin,5) == (1,1)
        @test haskey(records,"ACE") && records["ACE"].bz[1] == -19.
    end

    # The columns are ordinary mutable vectors. Check all lengths before
    # overwriting the first component of a corrected measurement.
    r = SF.SensorRecords(5)
    empty!(r.by)
    records = Dict("ACE"=>r)
    @test_throws DimensionMismatch SF.read_noaa_records!(records,[a],[],origin,5)
    @test all(isnan,r.bx) && !any(r.field_good)
    @test_throws DimensionMismatch SF.checked_means(r)
end

@testset "A field update preserves only received plasma" begin
    origin = DateTime(2015)
    field = (time_tag="2015-01-01T00:00:00Z",source="ACE",overall_quality=0,
             bx_gsm=0.,by_gsm=1.,bz_gsm=-5.,bt=6.)
    plasma = (time_tag=field.time_tag,source="ACE",overall_quality=0,
              proton_speed=450.,proton_density=4.,proton_temperature=8e4)
    for private in (false,true), sent in (false,true), good in (false,true)
        r = SF.SensorRecords(5)
        r.v[1],r.n[1],r.t[1] = 440.,5.,8e4
        r.plasma_good[1],r.plasma_sent[1] = good,sent
        records = Dict("ACE"=>r)
        batch = private ? SF.feed_receipts(origin,5;records) : nothing
        update(mag,wind) = private ? SF.read_noaa_receipt!(batch,mag,wind) :
            SF.read_noaa_records!(records,mag,wind,origin,5)
        @test update([field],[])==(1,0)
        @test r.plasma_sent[1] && r.plasma_good[1]==(sent && good)
        @test SF.usable_plasma(r)[1]==(sent && good)
        if sent
            @test (r.v[1],r.n[1],r.t[1])==(440.,5.,8e4)
        else
            @test all(isnan,(r.v[1],r.n[1],r.t[1]))
        end
        @test update([field],[plasma])==(2,0)
        @test r.plasma_good[1] && r.v[1]==450. && r.n[1]==4.
        # A missing or conflicting speed cannot be repaired by a field.
        @test update([],[merge(plasma,(proton_speed=nothing,))])==(1,0)
        @test update([field],[])==(1,0)
        @test !SF.usable_plasma(r)[1] && isnan(r.v[1])
        @test update([],[plasma,merge(plasma,(proton_speed=600.,))])==(0,2)
        @test update([field],[])==(1,0)
        @test !r.plasma_good[1] && all(isnan,(r.v[1],r.n[1],r.t[1]))
    end
end

@testset "NOAA measurements require independent destination columns" begin
    a = (source="ACE",time_tag="2015-01-01T00:00Z",overall_quality=0,
         bx_gsm=1.,by_gsm=1.,bz_gsm=-19.,bt=20.)
    b = merge(a,(source="IMAP",bz_gsm=19.))
    # fill repeats a reference, so a correction for either spacecraft
    # would overwrite the other and manufacture agreement.
    shared = Dict(zip(["ACE","IMAP"],fill(SF.SensorRecords(5),2)))
    @test_throws ArgumentError SF.read_noaa_records!(shared,[a,b],[],DateTime(2015),5)
    @test all(isnan,shared["ACE"].bz)
    r = SF.SensorRecords(5)
    bad = SF.SensorRecords(r.bx,r.by,r.bz,r.b,r.v,r.n,r.t,r.field_good,
                           r.field_good,r.plasma_sent)
    @test_throws ArgumentError SF.read_noaa_records!(Dict("ACE"=>bad),[a],[],DateTime(2015),5)
    @test !any(r.plasma_sent)
end

@testset "Unsent plasma cannot leave a stale measurement" begin
    r = SF.SensorRecords(20)
    r.v .= 420.
    r.n .= 3.
    r.t .= 70_000.
    r.plasma_good .= true
    r.field_good .= true
    r.bx .= 0.
    r.by .= 1.
    r.bz .= -2.
    r.b .= 3.
    s = SF.checked_means(r)
    @test all(isnan,s.v) && all(isnan,s.n) && all(isnan,s.t)
    @test s.bz[1]==-2.
    # Stale slots cannot make the first actual report look stuck.
    r.plasma_sent[16:20] .= true
    s = SF.checked_means(r)
    @test findall(isfinite,s.v)==[4] && s.v[4]==420. && s.n[4]==3. && s.t[4]==70_000.
    # A bad or absent temperature still disqualifies a received record.
    r.t[16:20] .= NaN
    @test all(isnan,SF.checked_means(r).v)
    r.field_good .= false
    @test all(isnan,SF.checked_means(r).bz)
end

@testset "Missing speed cannot certify another record" begin
    # Three flagged reports, one incomplete update, then one good
    # speed. A missing speed is flagged in the real-time replay.
    rows = [(source="ACE",time_tag=string(DateTime(2015)+Minute(i-1)),
             overall_quality=i<=3 ? 1 : 0,
             proton_speed=i==4 ? nothing : 450., proton_density=5.,
             proton_temperature=1e5) for i in 1:5]
    records = Dict{String,SF.SensorRecords}()
    @test SF.read_noaa_records!(records,[],rows,DateTime(2015),5) == (5,0)
    r = records["ACE"]
    @test isnan(only(SF.checked_means(r).v))
    # A finite fill in the speed column cannot certify the subsequent
    # record either. Retain valid boundary values in the flag count.
    for speed in (-9999.,0.,120.,prevfloat(200.),nextfloat(4000.),99999.)
        r.v[4] = speed
        @test !SF.usable_plasma(r)[5]
        @test isnan(only(SF.checked_means(r).v))
    end
    for speed in (200.,275.,450.,4000.)
        r.v[4] = speed
        @test SF.usable_plasma(r)[5]
    end
    r.v[4] = 440.
    @test isfinite(only(SF.checked_means(r).v))
    r.v[4] = NaN
    r.plasma_good[4] = false
    @test isnan(only(SF.checked_means(r).v))
end

@testset "NOAA retransmissions and conflicting readings" begin
    origin = DateTime(2015,1,1)
    a = (source="ACE", time_tag="2015-01-01T00:00Z", overall_quality=0,
         bx_gsm=1., by_gsm=2., bz_gsm=-12., bt=12.3)
    b = merge(a, (time_tag="2015-01-01T01:00:00+01:00", bz_gsm=12.))
    wind = (source="ACE", time_tag=a.time_tag, overall_quality=0,
            proton_speed=450., proton_density=4., proton_temperature=1e5)
    fast = merge(wind, (proton_speed=800.,))
    other = merge(a, (source="IMAP",))
    for rows in ([a,b,a], [b,a,a], [a,a,b])
        records = Dict{String,SF.SensorRecords}()
        @test SF.read_noaa_records!(records, [rows; other], [wind,wind], origin, 5) == (2,4)
        r = records["ACE"]
        @test !r.field_good[1] && all(isnan, (r.bx[1],r.by[1],r.bz[1],r.b[1]))
        @test records["IMAP"].bz[1] == -12.
        bins = SF.checked_means(r)
        @test isnan(bins.bz[1]) && bins.v[1] == 450.
        # A later feed may revise an earlier minute. New conflicts invalidate old values.
        @test SF.read_noaa_records!(records, [a,a], [wind,fast,wind], origin, 5) == (1,4)
        @test r.field_good[1] && r.bz[1] == -12.
        @test r.plasma_sent[1] && !r.plasma_good[1] && all(isnan, (r.v[1],r.n[1],r.t[1]))
        @test SF.read_noaa_records!(records, [], [fast], origin, 5) == (1,0)
        @test r.plasma_good[1] && r.v[1] == 800.
        @test SF.read_noaa_records!(records, [a,merge(a,(overall_quality=1,))], [], origin, 5) == (0,2)
        @test !r.field_good[1] && isnan(r.bz[1])
    end
end

@testset "order of the spacecraft" begin
    names = ["ACE", "DSCOVR", "IMAP", "NEW", "SOLAR1"]; n = 288 * 24; from_day(d) = (x = fill(NaN, n); x[Int(288d)+1:end] .= 1; x); order(preference, days; since=1) = names[SF.order_of_use(names, preference, from_day.(days); since)]
    @test order(SF.FIELD_ORDER, zeros(Int, 5)) == ["SOLAR1", "DSCOVR", "IMAP", "ACE", "NEW"] && order(SF.PLASMA_ORDER, zeros(Int, 5)) == ["SOLAR1", "IMAP", "ACE", "DSCOVR", "NEW"]
    # values in nine of the twenty days before the present one (day 23) are too few, ten are enough; the present day does not count
    @test last(order(SF.FIELD_ORDER, [0, 0, 0, 0, 13.5])) == "SOLAR1"
    @test order(SF.FIELD_ORDER, [0, 0, 0, 0, 14]) == ["DSCOVR", "IMAP", "ACE", "NEW", "SOLAR1"] && first(order(SF.FIELD_ORDER, [0, 0, 0, 0, 13])) == "SOLAR1" && order(SF.FIELD_ORDER, [0, 23, 0, 0, 23])[4:5] == ["SOLAR1", "DSCOVR"]
    # days before `since` say nothing: only one spacecraft has them
    @test first(order(SF.FIELD_ORDER, [0, 21, 21, 21, 21]; since=288 * 21 + 1)) == "SOLAR1" && first(order(SF.FIELD_ORDER, [0, 21, 21, 21, 21])) == "ACE" && first(order(SF.FIELD_ORDER, [0, 23, 23, 23, 23]; since=n - 287)) == "SOLAR1"
    @test SF.order_of_use(["ACE", "SOLAR1"], SF.FIELD_ORDER, [ones(100), ones(100)]) == [2, 1]                           # less than two days of data
    # together: a newcomer fills the gaps of the settled ones; after ten days its speed is used first and its field in the mean
    craft(v; from=0, gap=0:0) = (x(value) = (y = from_day(from) .* value; y[filter(>(0), gap)] .= NaN; y); (bx=x(1.0), by=x(0.0), bz=x(-3.0), b=x(3.2), v=x(v), n=x(5.0), t=x(8e4)))
    m = SF.merge_spacecraft(["ACE", "SOLAR1"], [craft(400.0; gap=n-20:n-10), craft(402.0; from=15)]); @test all(==(1), m.plasma_from[n-9:n]) && all(==(2), m.plasma_from[n-20:n-10]) && all(==(2), m.field_from[n-20:n-10]) && m.plasma_order == [1, 2]
    m = SF.merge_spacecraft(["ACE", "SOLAR1"], [craft(400.0), craft(402.0; from=12)]); @test m.plasma_from[n] == 2 && m.field_from[n] == SF.SEVERAL_SPACECRAFT && m.field_from[288*12] == 1 && m.field_order == [2, 1]
end

"Bytes of one ensemble. A tree is the value of its single leaf or (inputs, thresholds, rules for missing values, left, right, leaves)."
function ensemble_bytes(name, base, trees...)
    io = IOBuffer(); write(io, UInt8(ncodeunits(name)), name, htol(Int32(length(trees))), htol(Float64(base)), [UInt8(t isa Number ? 1 : length(t[6])) for t in trees])
    for (k, T) in enumerate((Int16, Float32, UInt8, Int8, Int8)), t in trees; t isa Number || write(io, htol.(T.(collect(t[k])))); end
    for t in trees; write(io, htol.(Float32.(t isa Number ? [t] : collect(t[6])))); end
    return take!(io)
end
tree_file(path, ensembles...) = open(io -> (write(io, "STORMTR1"); foreach(e -> write(io, e), ensembles)), path, "w")

@testset "trees" begin
    # tree 1: x1 <= 1.5 ? (x2 <= -1 ? 10 : 20) : 30, missing x1 to the right, missing x2 to the left; tree 2: one leaf
    tree = ((1, 2), (1.5, -1), (0, 1), (1, -1), (-3, -2), (10, 20, 30)); changed(k, v) = Base.setindex(tree, v, k); one(t...) = SF.read_ensemble(IOBuffer(ensemble_bytes("test", 0.5, t...)))
    m = one(tree, 0.25); value(x...) = m(Float32[x...]) - 0.75
    @test value(1.5, -1) == 10 && value(1.0, 0) == 20 && value(2, -5) == 30 && value(NaN, -5) == 30 && value(0, NaN) == 10
    @test one(tree, tree)(Float32[1, 0]) == 40.5 && one(0.25, tree)(Float32[2, 0]) == 30.75
    @test one(changed(3, (2, 2)), 0.25)(Float32[NaN, NaN]) - 0.75 == 20       # never missing in training: counts as zero
    for wrong in (changed(2, (Inf, 1)), changed(1, (0, 1)), changed(3, (0, 3)), changed(4, (2, -1)), changed(4, (0, -1)), changed(4, (1, 0)), changed(5, (-4, -2)), changed(6, (1, NaN, 2)))
        @test_throws ArgumentError one(wrong)
    end
    @test_throws DimensionMismatch m(Float32[1])
    @test_throws DimensionMismatch SF.evaluate(m,Float32[1])
    for z in (Inf32,-Inf32)
        @test_throws ArgumentError m(Float32[z,0])
        @test_throws ArgumentError SF.evaluate(m,Float32[2,z])
    end
    @test_throws ArgumentError one(changed(5, (-3, -1)))  # duplicate leaf
    @test_throws ArgumentError one(changed(5, (1, -2)))   # duplicate node
    too_many = ensemble_bytes("test", 0., 1.)
    too_many[1 + ncodeunits("test") + 4 + 8 + 1] = 129  # signed child index
    @test_throws ArgumentError SF.read_ensemble(IOBuffer(too_many))
    # Detect a short body from the leaf counts, before consuming a node array.
    truncated = ensemble_bytes("short", 0., tree)
    pop!(truncated)
    io = IOBuffer(truncated)
    @test_throws EOFError SF.read_ensemble(io)
    @test position(io) == 1 + ncodeunits("short") + 4 + 8 + 1
    mktemp() do _, stream
        write(stream, truncated)
        seekstart(stream)
        @test_throws EOFError SF.read_ensemble(stream)
        @test position(stream) == position(io)
    end
    mktempdir() do folder
        path = joinpath(folder, "x.trees"); e = ensemble_bytes("a", 0, tree)
        tree_file(path, e, ensemble_bytes("b", 1, 2.0)); found = SF.read_tree_file(path); @test sort(collect(keys(found))) == ["a", "b"] && found["b"](Float32[]) == 3
        tree_file(path, e, e); @test_throws ArgumentError SF.read_tree_file(path)
        tree_file(path, e[1:end-1]); @test_throws ArgumentError SF.read_tree_file(path)
        write(path, "ensemble a 1 0"); @test_throws ArgumentError SF.read_tree_file(path)
    end
end

@testset "A seven-hour threshold crossing is a union" begin
    marginal = SF.ErrorDistribution([-1.,0.,1.],[-20.,-15.,-10.],0.)
    extreme = SF.ErrorDistribution([-1.,0.,1.],[-65.,-55.,-45.],0.)
    d = [fill(marginal,7);extreme]
    @test SF.probability_below(extreme,-50.) > .69
    # Directed rounding preserves both the exact rational upper bound
    # and monotonicity, including at subnormal and adjacent inputs.
    for a in (0., nextfloat(0.), floatmin(), 2.0^-54, 1/7, .1, .5, 1.)
        for b in (0., nextfloat(0.), prevfloat(1.), 1/7, .03, .5, 1.)
            total = SF.add_probability_bound(a,b)
            exact = Rational{BigInt}(a) + Rational{BigInt}(b)
            @test max(a,b) <= total
            @test Rational{BigInt}(total) <= exact < Rational{BigInt}(nextfloat(total))
            @test SF.add_probability_bound(a,nextfloat(b)) >= total
        end
    end
    @test SF.chance_of_lowest(d,-50.) <= 7 * SF.probability_below(marginal,-50.)
    @test 0 < SF.chance_of_lowest(d,-50.) < 9e-12
    @test SF.chance_of_lowest(d,-Inf) == 0
    @test SF.chance_of_lowest(d,Inf) == 1
    @test_throws DimensionMismatch SF.chance_of_lowest(d[1:7],-50.)
    @test_throws DomainError SF.chance_of_lowest(d,NaN)
    # With identical hourly CDFs and an active upper bound, Q(p/7)
    # of one hour is the exact crossing quantile, up to normal inversion.
    for p in (.05,.5,.95)
        limits = SF.quantile_of.(d,p)
        q = SF.lowest_limit(d,limits,p)
        @test limits[end] < q < limits[1]
        @test q ≈ SF.quantile_of(marginal,p/7) atol=2e-8 rtol=0
        @test SF.chance_of_lowest(d,q) ≈ p atol=2e-14 rtol=0
    end
    # Clipping the minimum independently at each threshold passes
    # both pointwise bounds, yet spends more probability than exists
    # in the seven (−100,−50] intervals.
    risk(a,b) = SF.ErrorDistribution(SF.normal_quantile.([a,b]),[-100.,-50.],0.)
    pair = [fill(risk(.0002,.006),7);risk(.00055,.055)]
    mass(x) = sum(h->SF.probability_below(pair[h],x),1:7)
    clipped(x) = min(mass(x),SF.probability_below(pair[8],x))
    increase = mass(-50.) - mass(-100.)
    @test clipped(-50.) - clipped(-100.) > increase + .0008
    @test SF.chance_of_lowest(pair,-50.) - SF.chance_of_lowest(pair,-100.) <= increase + 1e-14

    z = SF.normal_quantile.([.01,.05,.25,.5,.75,.95,.99])
    rng = MersenneTwister(7913)
    for _ in 1:32
        curves = [SF.ErrorDistribution(z, (1+19rand(rng)).*z .- 100rand(rng),rand(rng)) for _ in 1:8]
        levels = -300:3:60
        odds = SF.chance_of_lowest.(Ref(curves),levels)
        prob = [SF.probability_below(c,x) for c in curves, x in levels]
        lo = vec(maximum(prob[1:7,:];dims=1))
        hi = min.(1.,vec(sum(prob[1:7,:];dims=1)))
        @test issorted(odds) && all(lo .<= odds .<= hi .+ 2eps())
        @test all(diff(odds) .<= vec(sum(diff(prob[1:7,:];dims=2);dims=1)) .+ 2e-14)
        # The smallest nondecreasing overlap S-C at the anchors is
        # the running maximum of S-B, including zero at minus infinity.
        anchors = sort!(unique!([collect(SF.STORM_LEVELS_NT);
            [minimum(SF.quantile_of.(curves,p)) for p in (.01,.05,.25,.5,.75,.95,.99)]]))
        overlap = 0.
        for x in anchors
            prob_at = SF.probability_below.(curves,x)
            total = sum(prob_at[1:7])
            overlap = max(overlap,total-maximum(prob_at))
            @test SF.chance_of_lowest(curves,x) ≈ total-overlap atol=8e-15 rtol=0
        end
        for p in (.05,.5,.95)
            v = SF.quantile_of.(curves,p)
            q = SF.lowest_limit(curves,v,p)
            @test minimum(v) <= q <= minimum(v[1:7])
            @test SF.chance_of_lowest(curves,q) ≈ p atol=1e-9 rtol=0
        end
    end
end

@testset "Width of the reported seven-hour minimum" begin
    z = SF.normal_quantile.([.01,.05,.25,.5,.75,.95,.99])
    hour = SF.ErrorDistribution(z,[-115,-105,-45,-25,0,20,35],0)
    fitted = SF.ErrorDistribution(z,[-150,-130,-105,-90,-87,-82,-78],0)
    d = [fill(hour,7); fitted]
    interval(d,g) = map(p -> SF.lowest_limit(d,SF.quantile_of.(d,p),p,g),(.05,.5,.95))
    q = interval(d,SF.crossing_grid(d))
    c = SF.RangeControl()
    SF.learn!(c,8,q[1],q[3],q[3]+1)
    w = SF.range_widths(c)[8]
    expanded = interval(d,SF.controlled_grid(d,w))
    # Scaling the raw eighth curve used to lower both median and upper
    # bound here. The lower bound already uses all seven hourly tails.
    @test expanded[1] ≈ SF.quantile_of(hour,.05/7) atol=1e-11 rtol=0
    @test expanded[2] == q[2]
    @test expanded[3] > q[3]
    @test expanded[3] ≈ q[2]+w*(q[3]-q[2]) atol=1e-11 rtol=0
    @test SF.controlled_grid(d,1.) == SF.crossing_grid(d)
    # With identical hourly laws H the clipping points are known.
    # S=7H, M=H and the overlap at the fixed median is 7H(m)-1/2.
    overlap = 7 * SF.probability_below(hour,q[2]) - .5
    for w in (.1,exp(-.5),exp(-.001),1.,exp(.009),exp(.9),4.)
        g = SF.controlled_grid(d,w)
        values = interval(d,g)
        @test values[2] == q[2]
        for (i,p) in ((1,.05),(3,.95))
            # Below the median, S-C cannot exceed the median overlap.
            # Above the median it cannot be smaller than that overlap.
            x = q[2]+w*(q[i]-q[2])
            bound = (p+overlap)/7
            a,b = i == 1 ? (p/7,min(p,bound)) : (max(p/7,bound),p)
            @test values[i] ≈ clamp(x,SF.quantile_of(hour,a),SF.quantile_of(hour,b)) atol=1e-10 rtol=0
        end
    end
    for bad in (0.,1e-50,Inf,NaN,-1.,floatmax())
        @test_throws ArgumentError SF.controlled_grid(d,bad)
    end
    scale = (fitted.values[6]-fitted.values[2])/(2z[6])
    @test SF.minimum_width(2.,fitted,scale) ≈ sqrt(5/2)
    @test SF.minimum_width(.5,fitted,scale) ≈ sqrt(5/8)

    rng = MersenneTwister(176)
    for _ in 1:32
        curves = [SF.ErrorDistribution(z, (1+19rand(rng)).*z .- 100rand(rng),rand(rng)) for _ in 1:8]
        levels = -300:3:60
        prob = [SF.probability_below(curves[i],x) for i in 1:7, x in levels]
        mass = vec(sum(prob;dims=1))
        floor = vec(maximum(prob;dims=1))
        values = map((.45,exp(-.001),1.,exp(.009),2.5)) do w
            g = SF.controlled_grid(curves,w)
            odds = [SF.crossing_probability(curves,g,x) for x in levels]
            @test all(floor .<= odds .<= min.(1.,mass .+ 4eps()))
            @test all(-1e-14 .<= diff(odds) .<= diff(mass) .+ 2e-14)
            x = interval(curves,g)
            @test all(isapprox(SF.crossing_probability(curves,g,a),p; atol=1e-11,rtol=0)
                      for (a,p) in zip(x,(.05,.5,.95)))
            x
        end
        @test all(==(values[3][2]),getindex.(values,2))
        @test maximum(diff(collect(first.(values)))) <= 1e-10
        @test minimum(diff(collect(last.(values)))) >= -1e-10
    end
end

@testset "uncertainty scaling preserves a separately calibrated lower tail" begin
    scores = SF.normal_quantile.([.01, .05, .25, .50, .75, .95, .99])
    levels = [-22., -18., -12., -10., -6., -3., 2.]
    base = SF.ErrorDistribution(scores, levels, .2)
    custom = SF.ErrorDistribution(scores, levels, .2; lower_slope=19.)
    lagged = SF.dst_lag_distribution(base, 3, 1., 0.)
    @test lagged !== base && lagged.lower_slope == base.lower_slope
    for original in (custom, lagged), sd in (0.3, 7., 25.)
        wide = SF.with_added_error(original, sd)
        width = original.values[6] - original.values[2]
        factor = hypot(1., 2 * sd * SF.normal_quantile(.95) / width)
        pivot = original.values[4]
        @test wide.lower_slope ≈ factor * original.lower_slope
        for z in (-4., -3., -2.5, -1., 0., 1., 3.)
            x = pivot + factor * (SF.quantile_at_score(original, z) - pivot)
            @test SF.quantile_at_score(wide, z) ≈ x atol=1e-12 rtol=1e-13
            @test SF.probability_below(wide, x) ≈ SF.normal_probability(z) atol=1e-14 rtol=1e-10
        end
        twice = SF.with_added_error(wide, 4.)
        joint = SF.with_added_error(original, hypot(sd, 4.))
        @test twice.values ≈ joint.values && twice.lower_slope ≈ joint.lower_slope
    end
    # With a default tail, preserve exact odds at existing alert thresholds.
    width = levels[6] - levels[2]
    factor = hypot(1., 14 * SF.normal_quantile(.95) / width)
    expected = SF.ErrorDistribution(scores, -10 .+ factor .* (levels .+ 10.), .2)
    scaled = SF.with_added_error(base, 7.)
    @test scaled.lower_slope == expected.lower_slope
    @test all(x -> SF.probability_below(scaled, x) == SF.probability_below(expected, x),
              SF.STORM_LEVELS_NT)
    # Reuse the input arrays after construction, including the lower pair.
    old = SF.probability_below(custom, -50.)
    levels[1], scores[1] = -35., -4.
    @test SF.probability_below(custom, -50.) == old
    @test SF.quantile_of(base, .01) == -22.
    @test SF.quantile_of(lagged, .01) == -22.
end

@testset "distribution" begin
    @test isapprox(SF.normal_quantile(0.975), 1.959963984540054; rtol=2e-9) && SF.normal_quantile(0.5) == 0 && isapprox(SF.normal_quantile(0.001), -3.090232306167813; rtol=2e-9)
    @test isapprox(SF.normal_probability(1.0), 0.8413447460685429; rtol=1e-14) && isapprox(SF.normal_probability(-5.0), 2.866515718791939e-7; rtol=1e-12) && SF.normal_probability(0.0) == 0.5
    scores = SF.normal_quantile.([0.05, 0.5, 0.95]); d = SF.ErrorDistribution(scores, [-30.0, 0.0, 10.0], 0.4)
    @test SF.quantile_of(d, 0.05) ≈ -30 && SF.quantile_of(d, 0.95) ≈ 10 && SF.probability_below(d, 0.0) ≈ 0.5
    @test all(p -> isapprox(SF.probability_below(d, SF.quantile_of(d, p)), p; rtol=1e-6), (1e-5, 0.003, 0.2, 0.6, 0.97, 0.9999))
    # beyond the outermost point: slope 30/1.6449 for each unit of the score, growing by 0.4 for each unit
    w = 1.0; @test SF.quantile_of(d, SF.normal_probability(scores[1] - w)) ≈ -30 - 30 / -scores[1] * w * 1.4 rtol = 1e-6
    @test issorted(SF.probability_below(d, x) for x in -500:7:300)
    # an independent error added to a normal distribution: the variances add, the median stays
    z = SF.normal_quantile.([0.01, 0.05, 0.5, 0.95, 0.99]); g = SF.with_added_error(SF.ErrorDistribution(z, 7 .+ 3 .* z, 0.0), 4)
    @test g.values ≈ 7 .+ 5 .* z && SF.with_added_error(d, 0) === d
    for sd in (NaN, Inf, -1.)
        @test_throws ArgumentError SF.with_added_error(d, sd)
    end
    for v in ([0.], [1., 2., 2.], [-Inf, 0., 3.], [0., NaN, 3.], [0., 5., 4.])
        @test_throws ArgumentError SF.ErrorDistribution(scores, v, 0.)
    end
    @test_throws ArgumentError SF.ErrorDistribution([0., 0.], [1., 2.], 0.)
    @test_throws ArgumentError SF.ErrorDistribution([0.], [1.], 0.)
    @test_throws ArgumentError SF.ErrorDistribution(scores, d.values, -0.1)
    @test_throws ArgumentError SF.ErrorDistribution(scores, d.values, Inf)
end

@testset "Changing fallback width preserves the location of each forecast" begin
    # For a -40 nT forecast with 10 nT scale, the fitted median error is -2.1 nT.
    # Doubling distances from that median moves the endpoints by -22.6 and +19.2 nT.
    m = SF.equation_only_model()
    for width in (0.5, 1., 2.)
        d = SF.error_distribution(m, Float32[], 1, -40., 0., 0., 10., width)
        # The endpoint calculations involve only a few Float64 operations in nT.
        @test SF.quantile_of(d, 0.50) ≈ -42.1 atol=1e-12
        @test SF.quantile_of(d, 0.05) ≈ -42.1 - 22.6width atol=1e-12
        @test SF.quantile_of(d, 0.95) ≈ -42.1 + 19.2width atol=1e-12
    end
    h = history(sample_history())
    issue = 60 * 24 * 37
    original = SF.forecast(m, h, issue)
    changed = SF.forecast(m, h, issue; widths=fill(2., 8))
    @test original.hourly == changed.hourly && original.lowest == changed.lowest
    @test original.median == changed.median
    for w in (.6,1.3,2.5)
        adjusted = SF.forecast(m,h,issue;widths=[ones(7);w])
        @test adjusted.median == original.median
        @test adjusted.low[1:7] == original.low[1:7] && adjusted.high[1:7] == original.high[1:7]
        @test adjusted.odds[:,1:7] == original.odds[:,1:7]
        @test adjusted.minimum_grid.knots == original.minimum_grid
        raw = original.distributions[end]
        center = SF.quantile_of(raw,.5)
        @test adjusted.distributions[end].values == center .+ adjusted.minimum_width .* (raw.values .- center)
        @test adjusted.minimum_width ≈ w
        @test adjusted.odds[:,8] == [SF.chance_of_lowest(adjusted,x) for x in SF.STORM_LEVELS_NT]
        @test (adjusted.low[8]-original.low[8])*(w-1) <= 1e-11
        @test (adjusted.high[8]-original.high[8])*(w-1) >= -1e-11
    end
    @test all(changed.low .< original.low) && all(changed.high .> original.high)
    # Rounding away a quantile gap would make the inverse CDF undefined.
    known = SF.known_at(issue; level_error=10.)
    for width in (1e-25, floatmax())
        @test_throws ArgumentError SF.forecast(m, h, issue; known, widths=fill(width, 8))
    end
    @test_throws ArgumentError SF.forecast(m, h, issue; known=SF.known_at(issue; level_error=floatmax()))
    huge = SF.forecast(m, h, issue; known=SF.known_at(issue; level_error=1e200))
    @test huge.median == original.median
    @test all(huge.low .<= huge.median .<= huge.high)
    @test all(0 .<= huge.odds .<= 1)
    @test all(d -> all(isfinite, d.values), huge.distributions)
end

@testset "Invalid timing and uncertainty cannot masquerade as good data" begin
    for bad in (-1., NaN, Inf, -Inf)
        @test_throws ArgumentError SF.known_at(60; level_error=bad)
        @test_throws ArgumentError SF.KnownUntil(11, 11, 11, 0, bad)
    end
    for key in (:wind_delay, :plasma_delay, :index_delay, :dst_delay_hours)
        @test_throws ArgumentError SF.known_at(60; key => -1)
    end
    control = SF.RangeControl()
    @test_throws ArgumentError SF.learn!(control, 1, 10., -10., 0.)
    @test control.log_width == zeros(8)
end

@testset "uncertain start values" begin
    # a start value that is more uncertain than any of the training widens the ranges of all hours
    s = sample_history(); h = history(s); m = SF.equation_only_model(Q0); issue = 60 * 24 * 37 + 360; f = SF.forecast(m, h, issue)
    half(x, k) = (x.high[k] - x.low[k]) / 2 / 1.6448536269514722; doubt(e) = SF.forecast(m, h, issue; known=SF.known_at(issue; level_error=e))
    @test doubt(4.0).high == f.high && doubt(4.0).low == f.low
    half(d) = (SF.quantile_of(d, 0.95) - SF.quantile_of(d, 0.05)) / 2 / 1.6448536269514722
    u = doubt(20.0); @test u.hourly == f.hourly && u.lowest == f.lowest && all(k -> isapprox(half(u, k)^2, half(f, k)^2 + 20^2 - 4^2), 1:7) && isapprox(half(u.distributions[8])^2, half(f.distributions[8])^2 + 20^2 - 4^2) && u.low[8] < f.low[8]
    lost = SF.KnownUntil(SF.known_at(issue).field, SF.known_at(issue).plasma, SF.NO_DATA, SF.NO_HOUR, 20.0); @test SF.forecast(m, h, issue; known=lost).high == SF.forecast(m, h, issue; known=SF.KnownUntil(lost.field, lost.plasma, SF.NO_DATA, SF.NO_HOUR)).high
end

@testset "the last two inputs of the ranges" begin
    # first the depth of the forecast below the zero level, then its change from the present level. The trees look at one of the two.
    tree(input, left, cut) = SF.read_ensemble(IOBuffer(ensemble_bytes("r", 0, ((input,), (cut,), (1,), (-1,), (-2,), (left, left + 10)))))
    model(input, cut=-50) = SF.StormModel("", Q0, SF.TreeEnsemble[], SF.TreeEnsemble[], nothing, SF.TreeEnsemble[], SF.DEFAULT_OPINION, reshape([tree(input, left, cut) for left in (-3.0, -2.0, -1.0)], 1, 3), [0.05, 0.5, 0.95], ones(3), 0.4)
    values_(input) = SF.error_distribution(model(input), Float32[0], 1, -60.0, 10.0, -55.0, 2.0).values               # 70 nT below the zero level, 5 nT below the present level
    @test values_(2) ≈ -60 .+ 2 .* [-3, -2, -1] && values_(3) ≈ -60 .+ 2 .* [7, 8, 9]
    # The input columns are stored separately before subtraction. A single
    # rounding at the end selects the other leaf at these two boundaries.
    v, level, zero = -13.899175808884976, -11.988603909810385, 8.99721465637996
    for (index, ref) in ((3,level), (2,zero))
        stored = Float32(v) - Float32(ref)
        raw = Float32(v - ref)
        @test raw != stored
        d = SF.error_distribution(model(index, min(raw,stored)), Float32[0], 1, v, zero, level, 2.)
        @test d.values == v .+ 2 .* (stored < raw ? [-3, -2, -1] : [7, 8, 9])
    end
end

@testset "the lowest hour" begin
    # a correction that raises only the lowest value cannot lift it above the hours, and one that lowers it counts in full
    h = history(sample_history()); issue = 60 * 24 * 37 + 360; m = SF.equation_only_model(Q0); plain = SF.forecast(m, h, issue)
    corrected(x) = SF.forecast(SF.StormModel("", Q0, m.wind, m.pressure, m.spread, [SF.read_ensemble(IOBuffer(ensemble_bytes("c", k == 8 ? x : 0.0, 0.0))) for k in 1:8], m.second, m.quantiles, m.probabilities, m.widening, m.tail), h, issue)
    @test corrected(40.0).lowest == minimum(corrected(40.0).hourly) && corrected(40.0).hourly == plain.hourly && corrected(-40.0).lowest ≈ plain.lowest - 40
end

"Writes a small model whose trees are constants, except one split of the correction on the level."
function small_model(folder; identity="small", second="0,-40,0.8,-2000")
    wind_names, input_names = SF.input_name_lists(); prob = [0.05, 0.5, 0.95]; level = findfirst(==("level"), input_names)
    tree_file(joinpath(folder, "wind.trees"), (ensemble_bytes("wind_$k", 0, 0.3) for k in 1:7)...)
    tree_file(joinpath(folder, "pressure.trees"), (ensemble_bytes("pressure_$k", 0, sqrt(1 + 0.1k)) for k in 1:7)...)
    tree_file(joinpath(folder, "corrections.trees"), (ensemble_bytes("correction_$k", 0, ((level,), (-40,), (1,), (-1,), (-2,), (-6, 2))) for k in 1:8)...)
    tree_file(joinpath(folder, "range.trees"), (ensemble_bytes("range_$(k)_$i", 0, (-1.0, 0.5, 2.0)[i]) for i in 1:3 for k in 1:8)...)
    write(joinpath(folder, "model.txt"), "identity=$identity\nequation=$(join((getfield(Q0, k) for k in 1:11), ','))\nsecond_opinion=$second\nprobabilities=$(join(prob, ','))\nwidening=2.0,1.0,1.0\ntail=0.4\nwind_inputs=$(join(wind_names, ','))\ninputs=$(join(input_names, ','))\n")
    write(joinpath(folder, "wind_spread.txt"), spread_text(simple_spread(factors=(0, 1, 2))))
    sums(names=("model.txt", "wind_spread.txt", "wind.trees", "pressure.trees", "corrections.trees", "range.trees")) = write(joinpath(folder, "SHA256SUMS"), join((bytes2hex(open(sha256, joinpath(folder, n))) * "  " * n for n in names), '\n')); sums()
    return sums
end

@testset "Overflow cannot select a fitted branch or masquerade as missing wind" begin
    mktempdir() do folder
        sums = small_model(folder)
        h = SF.StormHistory(DateTime(1995),(fill(x,600) for x in (2.,.5,-3.,4.,400.,5.,1e5,2.,-10.))...,0,fill(-10.,50))
        model = SF.load_storm_model(folder)
        @test all(isfinite,SF.forecast(model,h,3000).hourly)
        @test_throws "infinite tree predictor" SF.forecast(model,h,3000;known=SF.known_at(3000;level_error=1e40))
        # Every number in each replacement tree is finite and the
        # checksums match. The derived quantity overflows after load.
        for (file,prefix,n,base,leaf,msg) in (
            ("wind","wind",7,0.,floatmax(Float32),"invalid wind prediction"),
            ("wind","wind",7,floatmax(),0.,"invalid wind prediction"),
            ("pressure","pressure",7,0.,floatmax(Float32),"invalid pressure prediction"),
            ("pressure","pressure",7,floatmax(),0.,"invalid pressure prediction"),
            ("corrections","correction",8,floatmax(),0.,"invalid fitted point forecast"))
            path = joinpath(folder,"$file.trees")
            before = read(path)
            tree_file(path,(ensemble_bytes("$(prefix)_$k",base,leaf) for k=1:n)...)
            sums()
            replacement = SF.load_storm_model(folder)
            @test_throws msg SF.forecast(replacement,h,3000)
            write(path,before)
        end
        sums()
        @test all(isfinite,SF.forecast(SF.load_storm_model(folder),h,3000).hourly)
    end
end

@testset "Interpolation belongs to the fitted model" begin
    mktempdir() do folder
        sums = small_model(folder)
        file = joinpath(folder,"model.txt")
        text = read(file,String)
        function with_curve(key)
            write(file,replace(text,"wind_inputs="=>key))
            sums()
            return SF.load_storm_model(folder)
        end
        original = SF.load_storm_model(folder)
        @test original.hourly_curve==SF.OriginalCurve
        new = with_curve("hourly_curve=midpoints\nwind_inputs_v2=")
        @test new.hourly_curve==SF.Midpoints
        for key in ("hourly_curve=midpoints\nwind_inputs=", "wind_inputs_v2=",
                    "hourly_curve=midpoints\nwind_inputs=any\nwind_inputs_v2=",
                    "hourly_curve=future\nwind_inputs_v2=", "wind_inputs_v3=")
            @test_throws ArgumentError with_curve(key)
        end
        h = history(sample_history())
        t = 60*24*37+360
        k = SF.known_at(t;wind_delay=180)
        function issue(m)
            ws = SF.Workspace()
            f = SF.forecast(m,h,t;known=k,workspace=ws)
            return (f,ws.runs.base)
        end
        a,x = issue(original)
        b,y = issue(new)
        @test a.driver==b.driver
        @test x[1:3]==y[1:3]
        @test maximum(abs.(x.-y))>1e-7
        @test a.hourly!=b.hourly
        # Loading another package cannot switch an already loaded model.
        @test issue(original)[1].hourly==a.hourly
        @test issue(with_curve("wind_inputs="))[1].hourly==a.hourly
        @test issue(new)[1].hourly==b.hourly
    end
end

@testset "Rapid storm fall with delayed plasma" begin
    point = [fill(-190., 7); -200.]
    equation = [-210.; fill(-150., 6)]
    recover(ages; sd=4., change=-40., level=-150.) =
        SF.plasma_recovery!(copy(point), equation, level, sd, ages, change)
    @test recover((10, 810, 10, 0)) == [-190.; fill(-180., 6); -200.]
    @test recover((0, 1440, 0, 0); sd=2.) == [-190.; fill(-182., 6); -200.]
    @test recover((0, 7200, 0, 0); sd=1e200) == [-190.; fill(-170., 6); -200.]
    for dt in 0:4
        @test recover((0, 7200+dt, 0, 0)) == [-190.; fill(-170., 6); -200.]
    end
    @test recover((0, 7205, 0, 0)) == point
    for ages in ((0, 180, 0, 0), (11, 240, 0, 0), (0, 240, 11, 0))
        @test recover(ages) == point
    end
    @test recover((0, 1440, 0, 0); change=NaN) == point
    @test recover((0, 1440, 0, 0); sd=0.) == point
    @test recover((0, 1440, 0, 0); level=-149.99) == point
    @test recover((0, 1440, 0, 0); level=-149.9999999, change=-39.9999999) ==
          [-190.; fill(-170., 6); -200.]
    @test recover((0, 1440, 0, 0); level=nextfloat(-150f0)) == point
    @test recover((0, 1440, 0, 0); change=nextfloat(-40f0)) == point
    @test_throws DimensionMismatch SF.plasma_recovery!(point, equation[2:end], -180., 4., (0, 200, 0, 0), -50.)
    issue = 10 * 1440
    h = constant_history() do x
        x.index[issue÷5-11:issue÷5] .= -170.
        x.dst[issue÷60] = -164.
    end
    known = SF.known_at(issue; plasma_delay=810, index_delay=0, level_error=4.)
    mktempdir() do folder
        small_model(folder; second="0,-40,0,-2000")
        m = SF.load_storm_model(folder)
        f = SF.forecast(m, h, issue; known)
        g = SF.forecast(m, h, issue; known, plasma_recovery=true)
        @test f.level == -164 && f.identity == "small" && g.identity == "small+plasma-recovery"
        @test all(f.equation .> f.hourly)
        @test g.hourly ≈ f.hourly + (f.equation - f.hourly)/4
        @test g.equation == f.equation && g.lowest == f.lowest <= minimum(g.hourly)
        @test g.odds == f.odds && g.low == f.low && g.median == f.median && g.high == f.high
        # Hold the last usable plasma bin fixed. The correction stays active
        # across the partial bin and when the stream becomes missing.
        lastbin = SF.known_at(issue; plasma_delay=7200, index_delay=0, level_error=4.)
        for dt in 0:5
            raw = SF.forecast(m, h, issue+dt; known=lastbin)
            opt = SF.forecast(m, h, issue+dt; known=lastbin, plasma_recovery=true)
            @test raw.ages[2] == (dt==5 ? 7200 : 7200+dt)
            @test all(raw.equation .> raw.hourly)
            @test opt.hourly ≈ (raw.hourly + raw.equation)/2
            @test opt.odds == raw.odds && opt.lowest == raw.lowest
        end
        # Neither future levels nor the unreceived plasma can affect the result.
        h.dst[known.hour+2:end] .= 50.
        h.index[known.index+1:end] .= 50.
        h.v[known.plasma+1:end] .= 2000.
        repeat = SF.forecast(m, h, issue; known, plasma_recovery=true)
        @test repeat.hourly == g.hourly && repeat.odds == g.odds
        # Rounding the independent start column must not move this
        # forecast to a different branch from the live call.
        h.dst[known.hour+1] = -149.9999999
        edge = SF.forecast(m, h, issue; known)
        live = SF.forecast(m, h, issue; known, plasma_recovery=true)
        @test edge.level > -150 && Float32(edge.level) == -150
        @test live.hourly ≈ edge.hourly + (edge.equation - edge.hourly)/4
        fallback = SF.equation_only_model()
        raw = SF.forecast(fallback, h, issue; known)
        opt = SF.forecast(fallback, h, issue; known, plasma_recovery=true)
        @test opt.identity == raw.identity && opt.hourly == raw.hourly
    end
end

@testset "A refresh cannot change the checked model bytes" begin
    mktempdir() do folder
        small_model(folder; identity="previous")
        checked, missing = SF.checked_model_files(folder, :error)
        @test isempty(missing)
        @test length(checked) == 6
        # Replace a deployment between verification and parsing. The first
        # load must finish using its original snapshot, the next uses the new one.
        small_model(folder; identity="replacement")
        @test SF.parse_storm_model!(checked).identity == "previous"
        @test isempty(checked)
        @test SF.load_storm_model(folder).identity == "replacement"
        # All checked bytes must remain usable even if the old paths disappear.
        snapshot, _ = SF.checked_model_files(folder, :error)
        for name in keys(snapshot)
            write(joinpath(folder, name), UInt8[])
        end
        @test SF.parse_storm_model!(snapshot).identity == "replacement"
        @test_throws ArgumentError SF.load_storm_model(folder; on_missing=:equation)
    end
end

@testset "Missing storm model files require explicit fallback" begin
    h = history(sample_history())
    issue = 60 * 24 * 37 + 360
    expected = SF.forecast(SF.equation_only_model(), h, issue)
    mktempdir() do root
        folder = joinpath(root, "model")
        load() = SF.load_storm_model(folder; on_missing=:equation)
        missing = (:warn, r"Missing storm model files")
        @test_throws ArgumentError SF.load_storm_model(folder; on_missing=:silent)
        @test_throws ArgumentError SF.load_storm_model(""; on_missing=:equation)
        @test (@test_logs missing load()).identity == expected.identity
        mkdir(folder)
        small_model(folder)
        @test load().identity == "small"
        files = readdir(folder)
        @test length(files) == 7
        for name in files
            path = joinpath(folder, name)
            original = read(path)
            rm(path)
            @test_throws Union{SystemError,Base.IOError} SF.load_storm_model(folder)
            m = @test_logs missing load()
            f = SF.forecast(m, h, issue)
            @test f.identity == expected.identity == "storm-equation"
            @test f.hourly == expected.hourly && f.low == expected.low && f.high == expected.high
            @test f.odds == expected.odds
            write(path, original)
            @test load().identity == "small"
        end
        # A missing tree must not conceal a damaged sibling or bad manifest.
        rm(joinpath(folder, "pressure.trees"))
        write(joinpath(folder, "range.trees"), "damaged")
        @test_throws ArgumentError load()
        small_model(folder)
        write(joinpath(folder, "SHA256SUMS"), "malformed")
        @test_throws ArgumentError load()
        small_model(folder)
        rm(joinpath(folder, "pressure.trees"))
        mkdir(joinpath(folder, "pressure.trees"))
        @test_throws ArgumentError load()
        @test !still_open(folder)
    end
end

@testset "unambiguous model files and probability levels" begin
    mktempdir() do folder
        sums = small_model(folder)
        path = joinpath(folder, "model.txt")
        text = read(path, String)
        for (original, invalid) in (
            "0.05,0.5,0.95" => "0.5,0.5,0.95",
            "probabilities=0.05,0.5,0.95\nwidening=2.0,1.0,1.0" => "probabilities=0.5\nwidening=1.0",
            "0.05,0.5,0.95" => "0.05,0.5,0.5",
            "0.05,0.5,0.95" => "0.05,0.6,0.95",
            "widening=2.0" => "widening=Inf",
            "identity=small" => "identity=  ",
            "identity=small" => "identity=small\nidentity=other",
            "tail=0.4" => "tail=1\n tail =0.4",
        )
            changed = replace(text, original => invalid)
            @test changed != text
            write(path, changed)
            sums()
            @test_throws ArgumentError SF.load_storm_model(folder)
        end
        write(path, text)
        sums()
        spread = joinpath(folder, "wind_spread.txt")
        original = read(spread, String)
        write(spread, original * "\n" * first(split(original, '\n')))
        sums()
        @test_throws ArgumentError SF.load_storm_model(folder)
        write(spread, original)
        sums()
        manifest = joinpath(folder, "SHA256SUMS")
        receipts = read(manifest, String)
        for extra in (first(split(receipts, '\n')), "bad line without a valid receipt", "truncated", repeat("0", 64) * "  extra.csv")
            write(manifest, receipts * "\n" * extra)
            @test_throws ArgumentError SF.load_storm_model(folder)
        end
        sums()
        @test SF.load_storm_model(folder).identity == "small"
    end
end

import SpecialFunctions
@testset "Normal quantiles from the calibration grid to the smallest tail" begin
    for (p,z) in SF.CALIBRATION_SCORES
        @test SF.normal_quantile(p)===z
    end
    for p in (0.,1.,-1.,NaN,-Inf,Inf)
        @test_throws DomainError SF.normal_quantile(p)
    end
    rng = Xoshiro(2167)
    probabilities = sort!([rand(rng,192); nextfloat(0.); floatmin(); prevfloat(1.);
                           prevfloat(.5); .5; nextfloat(.5); ldexp.(1.,-1073:31:-2);
                           first.(SF.CALIBRATION_SCORES)...; .9; .02425; .97575])
    q = SF.normal_quantile.(probabilities)
    @test issorted(q)
    @test all(isfinite,q)
    for (p,z) in zip(probabilities,q)
        # Evaluate the nearer tail at higher precision. Divide by
        # the normal density to measure the residual in score units.
        x = BigFloat(abs(z))
        delta = abs(SpecialFunctions.erfc(x/sqrt(BigFloat(2)))/2 - min(p,1-p))
        @test delta*sqrt(2big(pi))*exp(x*x/2) <= 7e-14*max(1.,abs(z))
        @test abs(SF.normal_probability(z)-p) <= 5e-15
    end
    moment(a,x) = 13a - 9exp(-x^2/2)/sqrt(2pi)
    for (p,z) in ((.1,-1.2815515655446004),(.5,0.),(.9,1.2815515655446004))
        # The first partial moment of N(13, 9²) at the p quantile.
        x = SF.normal_quantile(p)
        @test moment(SF.normal_probability(x),x) ≈ moment(p,z) atol=1e-13 rtol=0
    end
end

@testset "Stored knots, signed zero and a small active crossing correction" begin
    curve = SF.ErrorDistribution([-1.,0.,1.],[-1e16,-.5,4.],0.)
    @test SF.quantile_at_score(curve,-0.)==-.5
    @test SF.quantile_at_score(curve,0.)==-.5
    @test SF.quantile_of(curve,.5)==-.5
    inverse = SF.ErrorDistribution([-1e16,-.5,1.],[-1e16,0.,1.],0.)
    @test SF.probability_below(inverse,-0.)==SF.normal_probability(-.5)
    @test SF.probability_below(inverse,0.)==SF.normal_probability(-.5)

    # At the raw median, even disjoint hourly events do not contain
    # enough probability. A small shortfall still moves the median.
    p = .5
    z = SF.normal_quantile((p-2e-10)/7)
    function linear(s)
        SF.ErrorDistribution([s-1.,s,s+1.],[-110.,-100.,-90.],0.)
    end
    d = [fill(linear(z),7);linear(0.)]
    raw = SF.quantile_of.(d,p)
    @test raw[end]==-100.
    @test SF.chance_of_lowest(d,raw[end])<p-1e-10
    q = SF.lowest_limit(d,raw,p)
    @test raw[end] < q < minimum(raw[1:7])
    @test SF.chance_of_lowest(d,q) ≈ p atol=2e-14 rtol=0
end

@testset "Representable Gaussian tails" begin
    # Integration by parts bounds Q(x) between two consecutive partial
    # sums of the alternating Mills expansion, for every positive x.
    function bounds(t)
        x = BigFloat(t)
        term = exp(-x^2/2)/(sqrt(2big(pi))*x)
        value = term
        for k in 1:8
            term *= -(2k-1)/x^2
            value += term
        end
        return Float64(value-term),Float64(value)
    end
    d = SF.ErrorDistribution([-1.,0.,1.],[-1.,0.,1.],0.)
    for x in (37.,37.8,38.,38.01,38.1,38.2,38.4,38.5,39.)
        lo, hi = bounds(x)
        q = SF.normal_probability(-x)
        @test lo-5eps(hi) <= q <= hi+5eps(hi)
        @test iszero(q)==iszero(hi)
        @test SF.probability_below(d,-x)==q
    end
    @test SF.normal_probability(SF.normal_quantile(nextfloat(0.)))==nextfloat(0.)
    @test SF.normal_probability(-38.1) > SF.normal_probability(-38.2) > 0
    @test issorted(SF.normal_probability.(-39.:.001:-37.))
end

@testset "Tail probabilities remain ordered at the ends of Float64" begin
    scores = SF.normal_quantile.([0.01,0.5,0.99])
    d = SF.ErrorDistribution(scores,scores,1.2)
    @test SF.probability_below(d,-floatmax()) == 0.
    @test SF.probability_below(d,floatmax()) == 1.
    @test SF.probability_below(d,big"-50") == SF.probability_below(d,-50.)
    @test SF.probability_below(d,big"0.25") ≈ SF.probability_below(d,0.25)
    tiny = SF.ErrorDistribution(scores,3e-307 .* scores,1.2)
    @test SF.probability_below.(Ref(tiny),[-100.,-50.,-25.,25.,50.,100.]) ==
          [0.,0.,0.,1.,1.,1.]
    # The scaled distance can overflow even when the score is small.
    curve = SF.ErrorDistribution([-1.,0.,1.],[-1e-308,0.,1e-308],1e308)
    @test SF.probability_below(curve,4.) ≈ SF.normal_probability(3.)
    # Subtracting two finite values may overflow before division.
    wide = SF.ErrorDistribution([0.,1.],[1e308,1.5e308],0.)
    @test SF.probability_below(wide,-1e308) ≈ SF.normal_probability(-4.)
end

@testset "tail probabilities approach the linear limit" begin
    scores = SF.normal_quantile.([0.05, 0.5, 0.95])
    for tail in (0.0, 1e-18, 1e-12, 1e-8, 0.2, 1.2), p in (0.001, 0.03, 0.97, 0.999)
        d = SF.ErrorDistribution(scores, [-30.0, 0.0, 10.0], tail)
        @test isapprox(SF.probability_below(d, SF.quantile_of(d, p)), p; atol=1e-8)
    end
end

@testset "A fitted width stretches the repaired distribution about its median" begin
    mktempdir() do folder
        small_model(folder)
        m = SF.load_storm_model(folder)
        dist(w) = SF.error_distribution(m, Float32[], 1, -40., 0., 0., 10., w)
        # The nominal knot gaps are 30 and 15 nT. The model's minimum
        # spacing must not shift the median when the requested range is narrow.
        narrow = dist(1e-4)
        @test narrow.values ≈ [-35.003, -35., -34.9985]
        @test SF.quantile_of(narrow, 0.5) == -35.
        @test_throws ArgumentError dist(1e-25)
        # Duplicate tree outputs require a spacing repair at nominal width.
        # RangeControl must then stretch those same repaired gaps.
        m.quantiles[1, 1] = m.quantiles[1, 2]
        m.quantiles[1, 3] = m.quantiles[1, 2]
        nominal = dist(1.)
        @test nominal.values ≈ [-35., -34.99, -34.98]
        for width in (exp(-0.5), 1.2, exp(0.9))
            stretched = dist(width)
            @test stretched.values[2] == nominal.values[2]
            @test diff(stretched.values) ≈ width .* diff(nominal.values)
        end
    end
end

@testset "a trained model from files" begin
    mktempdir() do folder
        sums = small_model(folder); m = SF.load_storm_model(folder); s = sample_history(); h = history(s); issue = 60 * 24 * 37 + 360
        z = SF.zero_at(SF.prepare!(SF.Workspace(), h, Q0, SF.WindRun(Q0, h), issue, SF.known_at(issue)).zero, issue); ws = SF.Workspace(); f = SF.forecast(m, h, issue; workspace=ws); w = copy(ws.runs.spread); second = copy(ws.second); alone = SF.SecondOpinion(0, -40, 0.8, -2000); e = SF.forecast(SF.equation_only_model(Q0, alone), h, issue; workspace=SF.Workspace())
        @test abs(z) > 1 && f.level - z < -40 && f.hourly ≈ f.equation .- 6 && f.lowest < minimum(f.equation) - 6 && f.identity == "small" && f.level == e.level
        k = SF.known_at(issue); vb = sum(s.b[k.field-5:k.field]) / 6 * sum(s.v[k.field-5:k.field]) / 6 / 1000; @test all(x -> isapprox(x, 0.3vb; rtol=1e-6), f.driver)
        # ranges: value + size * (0.5 + widening * (q - 0.5)) with the size of storm_size; the depth is counted from the zero level z
        unit(k, f=f, w=w) = sqrt((2.2 + 0.45k)^2 + (1.3w[k])^2 + (0.45w[7])^2 + (0.5 * (f.equation[k] - f.level))^2 + (0.07 * (f.equation[k] - z))^2)
        @test all(>(0), w) && w[7] > 5
        @test all(k -> isapprox(f.median[k], f.hourly[k] + 0.5unit(k)) && isapprox(f.low[k], f.hourly[k] - 2.5unit(k)) && isapprox(f.high[k], f.hourly[k] + 2unit(k)), 1:7)
        @test all(k -> isapprox(e.high[k] - e.hourly[k], 1.71unit(k, e, zeros(8))) && isapprox(e.low[k] - e.hourly[k], -2.47unit(k, e, zeros(8))), 1:7)        # without drawn winds their spread counts as zero
        @test all(f.odds[i, 8] >= maximum(f.odds[i, 1:7]) for i in 1:4) && issorted(f.odds[:, 3]; rev=true)
        @test f.odds[:, 8] == [SF.chance_of_lowest(f, level) for level in SF.STORM_LEVELS_NT] && issorted([SF.chance_of_lowest(f, level) for level in -400:10:50])
        # the limits of the lowest hour agree with its chances and never lie above those of a single hour, whatever the widths of the ranges
        for widths in (ones(8), [2.5, 1, 1, 1, 1, 1, 1, 0.6], [0.6, 0.6, 0.6, 2.5, 0.6, 0.6, 0.6, 1])
            r = SF.forecast(m, h, issue; widths)
            for (x, p) in ((r.low, 0.05), (r.median, 0.5), (r.high, 0.95)); @test x[8] <= minimum(x[1:7]) && isapprox(SF.chance_of_lowest(r, x[8]), p; atol=1e-9); end
        end
        # the predicted pressure is the present one times the square of the trees' value
        p = SF.measured_pressure(ws.window); @test p > 5 && all(k -> isapprox(ws.pressures[k], p * (1 + 0.1k); rtol=1e-6), 1:7)
        # without the total field of the last three hours no driving is predicted, but the pressure still is, as in the training
        total = copy(s.b); total[10689:10728] .= NaN; SF.forecast(m, history(altered(s; b=total)), issue; workspace=ws)
        p = SF.measured_pressure(ws.window); @test all(isnan, ws.hours) && p > 5 && all(k -> isapprox(ws.pressures[k], p * (1 + 0.1k); rtol=1e-6), 1:7)
        # the second equation: weight 0.2 (k - 1)/6 per 100 nT below -40 nT, never more than the limit, none for the lowest value; the ranges move with the forecast
        small_model(folder; second="0.2,-40,0.8,-2000"); g = SF.forecast(SF.load_storm_model(folder), h, issue); depth = (-40 - (f.level - z)) / 100; weight = 0.2 * depth .* (0:6) ./ 6
        @test 0 < weight[7] < 0.8 && g.hourly ≈ f.hourly .+ weight .* (second[1:7] .- f.hourly) && g.lowest ≈ min(f.lowest, minimum(g.hourly)) && g.equation == f.equation
        @test g.high[1:7] .- g.hourly ≈ f.high[1:7] .- f.hourly && second[8] == minimum(second[1:7]) && maximum(abs.(second[1:7] .- f.hourly)) > 3
        small_model(folder; second="60,-40,0.8,-2000"); g = SF.forecast(SF.load_storm_model(folder), h, issue); @test g.hourly[1] == f.hourly[1] && g.hourly[2:7] ≈ (0.2 .* f.hourly .+ 0.8 .* second[1:7])[2:7]
        # a storm beyond the training: the model knows levels down to 20 nT above this one, so the weight for the seventh hour is 0.8 * 20/50; from 50 nT on it is 0.8
        for (beyond, last) in ((20, 0.32), (60, 0.8))
            small_model(folder; second="0,-40,0.8,$(f.level - z + beyond)"); g = SF.forecast(SF.load_storm_model(folder), h, issue)
            @test g.hourly ≈ f.hourly .+ last .* (0:6) ./ 6 .* (second[1:7] .- f.hourly) && g.equation == f.equation && g.hourly[7] != f.hourly[7]
        end
        for wrong in ("-0.6,-40,0.8,-300", "0.6,-40,1.2,-300", "0.6,-40,0.8"); small_model(folder; second=wrong); @test_throws ArgumentError SF.load_storm_model(folder); end; small_model(folder)
        calm = SF.forecast(m, h, 60 * 24 * 30); @test calm.level > -30 && calm.hourly ≈ calm.equation .+ 2
        # a width of 1.5 stretches the range of its target around the median and changes nothing else
        wide = SF.forecast(m, h, issue; widths=[1, 1, 1.5, 1, 1, 1, 1, 1]); @test wide.hourly == f.hourly && wide.median == f.median && wide.low[[1, 2, 4]] == f.low[[1, 2, 4]]
        @test wide.median[3] - wide.low[3] ≈ 1.5 * (f.median[3] - f.low[3]) && wide.high[3] - wide.median[3] ≈ 1.5 * (f.high[3] - f.median[3])
        @test_throws ArgumentError SF.forecast(m, h, issue; widths=ones(7))
        @test_throws ArgumentError SF.forecast(m, h, issue; widths=[0; ones(7)])
        # a changed file, a missing ensemble and other input names are refused
        tree_file(joinpath(folder, "wind.trees"), (ensemble_bytes("wind_$k", 0, 0.4) for k in 1:7)...); @test_throws ArgumentError SF.load_storm_model(folder); sums(); @test isapprox(SF.forecast(SF.load_storm_model(folder), h, issue).driver, f.driver ./ 0.3 .* 0.4; rtol=1e-6)
        text = read(joinpath(folder, "model.txt"), String); write(joinpath(folder, "model.txt"), replace(text, "level_minus_dst" => "other")); sums(); @test_throws ArgumentError SF.load_storm_model(folder)
        write(joinpath(folder, "model.txt"), text); sums(("model.txt", "wind.trees", "pressure.trees", "corrections.trees", "range.trees")); @test_throws ArgumentError SF.load_storm_model(folder)
        sums(("model.txt", "wind_spread.txt", "wind.trees", "corrections.trees", "range.trees")); @test_throws ArgumentError SF.load_storm_model(folder); sums(); @test SF.load_storm_model(folder) isa SF.StormModel
        tree_file(joinpath(folder, "corrections.trees"), ensemble_bytes("correction_1", 0, 0.0)); sums(); @test_throws ArgumentError SF.load_storm_model(folder)
        small_model(folder); write(joinpath(folder, "wind_spread.txt"), "damaged"); @test_throws ArgumentError SF.load_storm_model(folder); @test !still_open(folder)
    end
end

@testset "Edits obey the same physical limits as a new history" begin
    t = 18*1440
    m = SF.equation_only_model(Q0)
    trained = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    function compare_inputs(h,clean)
        a,b = SF.Workspace(), SF.Workspace()
        f = SF.forecast(m,h,t;workspace=a)
        ref = SF.forecast(m,clean,t;workspace=b)
        @test same(f,ref)
        for key in (:wind_inputs,:inputs)
            x,y = getfield(a,key),getfield(b,key)
            @test isequal(x.values[1:x.count],y.values[1:y.count])
        end
        @test same(SF.forecast(trained,h,t),SF.forecast(trained,clean,t))
    end
    for (key,bad) in ((:bx,9999.),(:by,-10000.),(:bz,-9999.),(:b,9999.),(:v,0.),(:v,99999.),
                      (:n,-2.),(:t,-1.),(:p,-1.),(:p,5001.),(:index,9999.),(:dst,-9999.))
        bins = key == :dst ? (t÷60-11:t÷60) : (t÷5-72:t÷5-1)
        h = constant_history()
        view(getproperty(h,key),bins) .= bad
        clean = constant_history(x -> (getproperty(x,key)[bins] .= NaN))
        compare_inputs(h,clean)
    end
    for (key,col) in ((:bz,3),(:b,4),(:v,5),(:p,8))
        h = constant_history()
        run = SF.WindRun(Q0,h)
        data = getproperty(h,key)
        lo,hi = SF.VALID_RANGE[col]
        data[1:6] .= (lo,hi,prevfloat(lo),nextfloat(hi),Inf,-Inf)
        @test data[1:2] == [lo,hi]
        @test all(isnan,data[3:6])
        @test_throws ArgumentError SF.forecast(m,h,t;wind_run=run)
    end
end

include("outage_wind.jl")

@testset "Seven hourly wind speeds when plasma has stopped" begin
    t = 32*1440
    stop = t÷5 - 27*288
    h = constant_history(days=36)
    h.v[stop-71:stop+84] .= 500.
    window = SF.WindWindow()
    k = SF.known_at(t;plasma_delay=48*60)
    predict() = SF.forecast_outage_speed(h,t;known=k,window)
    a = predict()
    @test a.issue == h.origin + Minute(t)
    @test a.field_age == 5 && a.plasma_age == 2880
    # Constant weak field and a last speed of 400 km/s. The six speeds
    # end one five-minute bin before issue and decay at two different rates.
    base = sum(420 - 20exp(-j/720) - 26*(1-exp(-j/144)) for j in 570:575)/6
    @test a.baseline ≈ base
    @test all(x -> x ≈ .75base + .25*500, a.hourly)
    @test all(==(:rotation),a.source)
    h.v[k.plasma+1:end] .= 1800.
    h.b[k.field+1:end] .= 110.
    h.bz[k.field+1:end] .= -100.
    @test predict() == a
    h.v[k.plasma+1:end] .= NaN
    @test SF.forecast_outage_speed(h,t) == a
    # Exactly 44 out of 72 readings meet the 60% requirement.
    h.v[stop-59:stop+12] .= NaN
    h.v[stop-59:stop-17] .= 500.
    @test predict().source[1] === :insufficient_history
    h.v[stop-16] = 500.
    @test predict().source[1] === :rotation
    # An unavailable rotation, or a blend crossing the speed threshold,
    # leaves the baseline unchanged. Check both crossing directions.
    hidden = SF.known_at(t;plasma_delay=28*1440)
    blind = SF.forecast_outage_speed(h,t;known=hidden)
    @test isnothing(blind.plasma_age)
    @test all(==(:insufficient_history),blind.source)
    @test all(==(blind.baseline),blind.hourly)
    h.v[stop-71:stop+84] .= 1600.
    high = predict()
    @test high.baseline < 600 && all(==(:threshold),high.source)
    @test all(==(high.baseline),high.hourly)
    h.v[k.plasma] = 900.
    h.v[stop-71:stop+84] .= 250.
    low = predict()
    @test low.baseline >= 600 && all(==(:threshold),low.source)
    @test all(==(low.baseline),low.hourly)
    h.v[k.plasma+1] = 400.
    @test isnothing(SF.forecast_outage_speed(h,t))
    @test isnothing(SF.forecast_outage_speed(h,t;known=SF.known_at(t;wind_delay=15,plasma_delay=2880)))
    h.b[k.field-11:k.field] .= NaN
    @test isnothing(predict())
    @test_throws ArgumentError SF.forecast_outage_speed(h,t+1)
    @test_throws ArgumentError SF.forecast_outage_speed(h,-5)
    short = constant_history()
    f = SF.forecast_outage_speed(short,18*1440;known=SF.known_at(18*1440;plasma_delay=96*60))
    @test all(==(:insufficient_history),f.source)
end

@testset "Search for the last wind sample covers the Dst fit" begin
    t = 40*1440 + 55
    now = t÷5
    h = constant_history(days=44)
    wind = SF.WindRun(Q0,h)
    for key in (:v,:bz), missing_hours in (336,337,350,455,456,648)
        stop = now - 12missing_hours
        k = SF.KnownUntil(key == :bz ? stop : now, key == :v ? stop : now, now, t÷60-1)
        hidden = constant_history(x -> (getproperty(x,key)[stop+1:end] .= NaN);days=44)
        alt = SF.WindRun(Q0,hidden)
        full = SF.known_at(t;wind_delay=0)
        for late in (0,1,24,119)
            hour = t÷60 - 1 - late
            a = SF.zero_level!(zeros(5,6),h,wind,k,hour)
            b = SF.zero_level!(zeros(5,6),hidden,alt,full,hour)
            # Only complete hours with wind propagated by ten bins are eligible.
            ends = (hour-335:hour) .+ 1
            have = any(e -> 12 * e - 10 <= stop,ends)
            @test (a.hours > 0) == have
            @test (b.hours > 0) == have
            @test a == b
        end
    end
end

@testset "A partially received rotation uses only known speeds" begin
    t = 32*1440
    stop = t÷5 - 27*288 + 12
    first = stop - 71
    for count in (0,43,44,45,71,72), extended in (false,true)
        cutoff = first + count - 1
        h = constant_history(days=36)
        h.v[first:cutoff] .= 520.
        h.v[cutoff+1:end] .= 1400.
        k = SF.known_at(t;plasma_delay=t-5cutoff)
        f = SF.forecast_outage_speed(h,t;known=k,extended_memory=extended)
        @test f.source[1] == (count >= 44 ? :rotation : :insufficient_history)
        target = count >= 44 ? 0.75 * f.baseline + 0.25*520 : f.baseline
        @test f.hourly[1] ≈ target
        h.v[cutoff+1:end] .= NaN
        @test f == SF.forecast_outage_speed(h,t;extended_memory=extended)
        @test f == SF.forecast_outage_speed(h,t;known=k,extended_memory=extended)
    end
end

@testset "Optional wind history beyond day five" begin
    t = 35*1440
    now = t÷5
    h = constant_history(days=36)
    stop = now - 27*288
    h.v[stop-72:stop+84] .= 500.
    window = SF.WindWindow()
    pred(age,extended=true) = SF.forecast_outage_speed(h,t;
        known=SF.known_at(t;plasma_delay=5age),window,extended_memory=extended)
    for age in (1441,1728,2016,2592,2879)
        h.v[now-age] = 800.
        ordinary = pred(age,false)
        f = pred(age)
        @test ordinary.baseline == f.baseline && isnothing(ordinary.plasma_age)
        @test f.plasma_age == 5age
        # Field is quiet. The newest bin is five minutes before issue.
        warm = sum(420 + 380exp(-j/720) - 26*(1-exp(-j/144)) for j in age-6:age-1)/6
        weight = (2880-age)/1440
        expected = .75*(weight*warm + (1-weight)*ordinary.baseline) + .25*500
        @test all(x -> x ≈ expected,f.hourly)
        @test all(==(:extended_rotation),f.source)
        h.v[now-age+1:end] .= 1450.
        @test pred(age) == f
        h.v[now-age+1:end] .= NaN
        @test SF.forecast_outage_speed(h,t;extended_memory=true) == f
    end
    h = constant_history(days=36)
    for age in (576,1440,2880,2881,27*288,28*288)
        @test pred(age) == pred(age,false)
    end
    h.b[now-12:now-1] .= 15.
    @test pred(1728) == pred(1728,false)
    h.b[now-12:now-1] .= 5.
    h.v[stop-72:stop+84] .= NaN
    f = pred(1728)
    @test all(==(:extended_memory),f.source)
    @test all(x -> isfinite(x) && x < f.baseline,f.hourly)
    h.v[now-1441] = 5000.
    h.v[stop-72:stop+84] .= 500.
    # The older value would change the fast-wind class. Revert to the
    # ordinary rotation blend, including its original per-lead source.
    @test pred(1441).hourly == pred(1441,false).hourly
    @test pred(1441).source == pred(1441,false).source
    @test pred(1441).baseline < 600
    # The previous rotation must still be hidden by the original receipt limit.
    @test all(==(:insufficient_history),pred(28*288).source)
end

@testset "Wind-only initialization when both ground indices are missing" begin
    t = 18*1440
    q = Q0
    plain = SF.equation_only_model(q)
    trained = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    @test trained.equation == q
    for before in (1.,9.,36.), after in (1.,9.,36.)
        # No injection and no earlier ring current. Pressure changes halfway
        # through the last day. The start value must contain only its final term.
        h = constant_history() do x
            x.bz .= 5.
            x.b .= 6.
            x.p .= before
            x.p[t÷5-143:end] .= after
            x.index .= NaN
            x.dst .= NaN
        end
        wr = SF.WindRun(q,h)
        ws = SF.Workspace()
        expected = q.pressure_term*sqrt(after) - q.offset
        f = SF.forecast(plain,h,t;wind_run=wr,workspace=ws)
        @test f.level ≈ expected atol=1e-10
        @test f.ages[3:4] == (7200,7200)
        @test all(isfinite,f.hourly) && f.lowest<=minimum(f.hourly)
        # Stored training inputs use the issue-time pressure to initialize
        # the state. The resulting difference decays over exactly 288 steps.
        decay = (1-1/(12*(q.decay_floor+q.decay_extra)))^288
        old = expected + q.pressure_term*(sqrt(after)-sqrt(before))*decay
        g = SF.forecast(trained,h,t;wind_run=wr,workspace=ws)
        @test g.level ≈ old atol=1e-10
        @test same(f,SF.forecast(plain,h,t;wind_run=wr,workspace=ws))
    end
    # A real level takes precedence through the last eligible step. Once
    # stale, only the pressure and the estimated zero level should remain.
    t += 30
    h = constant_history() do x
        x.bz .= 5.
        x.b .= 6.
        x.index .= NaN
        x.dst .= NaN
        x.dst[17*24+1] = -72.
        x.p .= 1.
        x.p[t÷5-143:end] .= 9.
    end
    k = SF.known_at(t)
    measured = SF.forecast(plain,h,t;known=k)
    @test measured.level == SF.forecast(trained,h,t;known=k).level
    stale = SF.forecast(plain,h,t+5;known=k)
    s = SF.prepare!(SF.Workspace(),h,q,SF.WindRun(q,h),t+5,k;fitted_inputs=false)
    @test measured.level != stale.level
    @test stale.level ≈ 3q.pressure_term-q.offset+SF.zero_at(s.zero,t+5) atol=1e-10
    # Even a short history with no boundary pressure must give a finite forecast.
    short = SF.forecast(plain,h,60)
    @test all(isfinite,short.hourly) && isfinite(short.level)
end

@testset "Quiet baseline with an expired hourly index" begin
    t = 18*1440
    h = constant_history() do x
        x.bz .= 5.
        x.b .= 6.
        x.p .= 1.
        x.dst .= 18.
    end
    fit = SF.equation_only_model(Q0)
    wr = SF.WindRun(Q0,h)
    # The five-day reporting cutoff must not reset the clock of the fit.
    # Once the forecast runs on wind alone, the window always ends at issue.
    for age in (24,48,118,119,120,121), offset in (0,59)
        instant = t + offset
        k = SF.known_at(instant;index_delay=10*1440,dst_delay_hours=age)
        state = SF.prepare!(SF.Workspace(),h,Q0,wr,instant,k;fitted_inputs=false)
        @test (state.known.hour == SF.NO_HOUR) == (age >= 120)
        expected = SF.zero_level!(zeros(5,6),h,wr,k,t÷60-1)
        @test state.zero == expected
        point = SF.forecast(fit,h,instant;known=k,wind_run=wr)
        @test point.level ≈ 2 + SF.zero_at(expected,instant) atol=1e-10
        earlier = SF.StormHistory(h,copy(h.dst))
        earlier.dst[1:4*24] .= -240.
        @test same(point,SF.forecast(fit,earlier,instant;known=k,wind_run=wr))
        # The trained path must reproduce the clock used by the saved tables.
        trained_state = SF.prepare!(SF.Workspace(),h,Q0,wr,instant,k)
        @test trained_state.zero == SF.zero_level!(zeros(5,6),h,wr,k,trained_state.known.hour)
    end
    limit = SF.known_at(t;index_delay=10*1440,dst_delay_hours=240)
    s = SF.prepare!(SF.Workspace(),h,Q0,wr,t,limit;fitted_inputs=false)
    @test s.known.hour == SF.NO_HOUR && s.zero.hours > 0
    @test s.level ≈ 2 + SF.zero_at(s.zero,t) atol=1e-10
    @test 2 < s.level < 18
    f = SF.forecast(fit,h,t;known=limit,wind_run=wr)
    @test f.level == s.level
    @test f.ages[3:4] == (7200,7200)
    # Neither values after the receipt cutoff nor values outside the
    # two-week window may change any forecast output.
    h.dst[limit.hour+2:end] .= -256.
    h.dst[1:4*24] .= 88.
    @test same(f,SF.forecast(fit,h,t;known=limit,wind_run=wr))
    h.dst[limit.hour+2:end] .= NaN
    h.index[limit.index+1:end] .= NaN
    @test same(f,SF.forecast(fit,h,t;wind_run=wr))
    first = SF.known_at(t;index_delay=15*1440,dst_delay_hours=336)
    outside = SF.forecast(fit,h,t;known=first,wind_run=wr)
    @test outside.level ≈ 2. atol=1e-10
    inside = SF.known_at(t;index_delay=15*1440,dst_delay_hours=335)
    @test SF.forecast(fit,h,t;known=inside,wind_run=wr).level > 2.
    # The calibration window and data cutoff are independent. A direct
    # regression on an earlier cutoff cannot see a later observation.
    ref = SF.zero_level!(zeros(5,6),h,wr,limit,t÷60-1)
    @test ref == s.zero
    trained = mktempdir(dir -> (small_model(dir); SF.load_storm_model(dir)))
    @test SF.forecast(trained,h,t;known=limit,wind_run=wr).level ≈ 2. atol=1e-10
end

@testset "The uncertainty uses the same 24-hour cutoff as the initial level" begin
    t = 18*1440
    m = SF.equation_only_model(Q0)
    h = constant_history()
    run = SF.WindRun(Q0,h)
    ws = SF.Workspace()
    for lag in (23,24,25), dt in (0,30,34,35,55), wind in (5,1500)
        issue = t+dt
        k = SF.known_at(issue;wind_delay=wind,index_delay=10*1440,dst_delay_hours=lag)
        state = SF.prepare!(ws,h,Q0,run,issue,k;fitted_inputs=false)
        measured, _ = SF.newest_level(h,issue,state.known,state.storm)
        haslevel = 60lag + 30 + dt < 1445
        @test isfinite(measured) == haslevel
        expected = haslevel ? SF.old_level_error(lag+fld(dt,5)/12,min(lag+fld(dt,5)/12,wind/60)) : 8.
        @test SF.old_level_error(state) ≈ expected
    end
    # The provided uncertainty belongs to the minute index. It cannot
    # widen equation-only intervals if Dst or wind supplied the start.
    for (delay,lag) in ((180,0),(3000,48))
        k = SF.known_at(t;index_delay=delay,dst_delay_hours=lag)
        state = SF.prepare!(ws,h,Q0,run,t,k;fitted_inputs=false)
        @test isfinite(state.storm.level)
        reference = SF.forecast(m,h,t;known=k,wind_run=run)
        noisy = SF.KnownUntil(k.field,k.plasma,k.index,k.hour,100.)
        @test same(reference,SF.forecast(m,h,t;known=noisy,wind_run=run))
    end
end

@testset "ranges from an old start value" begin
    # Without the trees the ranges grow with the age of the storm level, and with the hours in which neither the level nor the wind was known.
    @test SF.old_level_error(0, 0) == 0 && SF.old_level_error(1e6, 0) ≈ 4.2 && SF.old_level_error(3.0log(4), 0) ≈ 4.2sqrt(0.75) && SF.old_level_error(3.0log(4), 2) ≈ sqrt(4.2^2 * 0.75 + 3.2^2)
    h = history(sample_history()); issue = 60 * 24 * 37 + 360; k = SF.known_at(issue); half(d) = (SF.quantile_of(d, 0.95) - SF.quantile_of(d, 0.05)) / 2 / 1.6448536269514722; plain = SF.equation_only_model(Q0)
    lost = 999; known(index, dst, wind) = SF.KnownUntil(k.field - 12wind, k.plasma - 12wind, index == lost ? SF.NO_DATA : k.index - 12index, dst == lost ? SF.NO_HOUR : k.hour - dst); grown(hours) = 4.2sqrt(1 - exp(-hours / 3.0))
    trained = mktempdir(folder -> (small_model(folder); SF.load_storm_model(folder)))
    @test trained.hourly_curve === SF.OriginalCurve
    m0 = trained
    midpoint = SF.StormModel(m0.identity,m0.equation,m0.wind,m0.pressure,m0.spread,
                             m0.corrections,m0.second,m0.quantiles,m0.probabilities,
                             m0.widening,m0.tail; hourly_curve=SF.Midpoints)
    # Either the index or the hourly value is enough to know the level. An index without any hourly value is not, because nothing ties it to the scale of Dst.
    for (index, dst, wind, more) in ((1, 1, 0, grown(1)), (5, 5, 3, hypot(grown(5), 4.8)), (2, 2, 6, hypot(grown(2), 3.2)), (30, 30, 0, 8.0), (lost, lost, 0, 8.0), (lost, 3, 0, grown(3)), (3, 20, 0, grown(3)), (0, lost, 0, 8.0)), m in (plain, trained, midpoint)
        now = known(index, dst, wind); f = SF.forecast(m, h, issue; known=now); wind_run = SF.WindRun(m.equation, h); ws = SF.Workspace(); state = SF.prepare!(ws, h, m.equation, wind_run, issue, now; fitted_inputs=!isempty(m.corrections)); zero = SF.zero_at(state.zero, issue)
        @test isapprox(SF.old_level_error(state), more; atol=0.15)                                                      # the newest index is a few minutes old at the time of issue
        SF.predict_wind!(ws, m, state); SF.main_inputs!(ws, h, m.equation, wind_run, state, m.spread, m.hourly_curve); x = view(ws.inputs.values, 1:ws.inputs.count); all_ = [f.hourly; f.lowest]
        own = [half(SF.error_distribution(m, x, i, all_[i], zero, state.level, SF.storm_size(i, state.level - zero, ws.runs.base[i] - zero, ws.runs.spread[i], ws.runs.spread[7]))) for i in 1:8]
        @test all(i -> isapprox(half(f.distributions[i])^2, own[i]^2 + (m === plain ? SF.old_level_error(state)^2 : 0.0); rtol=1e-6), 1:8)
    end
end

@testset "correction of the range width" begin
    c = SF.RangeControl(); @test SF.range_widths(c) == ones(8)
    SF.learn!(c, 3, -20, 10, -25); @test c.log_width ≈ [0, 0, 0.009, 0, 0, 0, 0, 0]
    SF.learn!(c, 3, -20, 10, 10); SF.learn!(c, 4, -20, 10, NaN); SF.learn!(c, 5, NaN, 10, 3); @test c.log_width ≈ [0, 0, 0.008, 0, 0, 0, 0, 0]
    foreach(_ -> SF.learn!(c, 1, 0, 1, 2), 1:1000); foreach(_ -> SF.learn!(c, 2, 0, 1, 0.5), 1:1000); @test c.log_width[1:2] == [0.9, -0.5]
    # errors twice as wide as stated: the width finds the factor two and one outcome in ten is missed
    c = SF.RangeControl(); r = MersenneTwister(3); missed = 0
    for i in 1:40_000
        w = SF.range_widths(c)[1]; y = 2randn(r); i > 10_000 && (missed += abs(y) > 1.6449w); SF.learn!(c, 1, -1.6449w, 1.6449w, y)
    end
    @test isapprox(missed / 30_000, 0.1; atol=0.004) && isapprox(SF.range_widths(c)[1], 2; atol=0.25)
    @test_throws ArgumentError SF.RangeControl(zeros(7))
end

@testset "real-time start value" begin
    s = sample_history(); h = history(s); issue = 60 * 24 * 37; q = Q0; wind_run = SF.WindRun(q, h); at = findfirst(==("level_error"), SF.input_name_lists()[2])
    input(known) = (ws = SF.Workspace(); state = SF.prepare!(ws, h, q, wind_run, issue, known); SF.main_inputs!(ws, h, q, wind_run, state); ws.inputs.values[at])
    @test input(SF.known_at(issue)) == 0 && input(SF.known_at(issue; level_error=2.5)) == 2.5f0
    k = SF.known_at(issue; level_error=2.5); @test isnan(input(SF.KnownUntil(k.field, k.plasma, k.index - 3000, k.hour, 2.5)))
    # other hourly values with the same five-minute series
    other = copy(s.dst); other[24 * 37] -= 7; g = SF.StormHistory(h, other); @test g.bz === h.bz && SF.hourly_dst(g, 24 * 37 - 1) == s.dst[24 * 37] - 7 && SF.hourly_dst(h, 24 * 37 - 1) == s.dst[24 * 37]
    m = SF.equation_only_model(q); @test SF.forecast(m, g, issue).level ≈ SF.forecast(m, h, issue).level - 7
end

@testset "storms far beyond the measured ones" begin
    s = sample_history(); m = SF.equation_only_model(); issue = 60 * 24 * 37 + 360; k = SF.known_at(issue); lowest = Float64[]
    for factor in (0.5, 1, 2, 4, 8, 16)
        x = altered(s); r = k.field-23:length(x.bz); x.bz[r] .*= factor; x.by[r] .*= factor; x.bx[r] .*= factor; x.b[r] .= max.(x.b[r] .* factor, 0.1); f = SF.forecast(m, history(x), issue)
        push!(lowest, f.lowest); @test all(isfinite, f.hourly) && all(SF.LOWEST_DST_NT .<= f.low .<= f.high .<= SF.HIGHEST_DST_NT)
    end
    # every stronger field gives a deeper storm, and none passes the level that the largest possible input could keep up. (No field at
    # all is not the weakest case here: at -330 nT the loss that comes with weak driving is larger than its input.)
    @test all(<(-5), diff(lowest))
    q = m.equation; largest = (0.95 * q.decay_floor + 0.05 * 7) * SF.injection(q, 1e6, maximum(s.p)) + minimum(x -> isfinite(x) ? x : 0.0, s.index)
    @test lowest[end] > largest
    # an index and hourly values that are wrong by the same amount: the present level keeps the limits of the forecast, and values of several thousand nT count as missing
    shifted(shift, t) = SF.forecast(m, history(altered(s; index=s.index .+ shift, dst=s.dst .+ shift)), t)
    f = shifted(-2500, issue); @test f.level == f.hourly[1] == SF.LOWEST_DST_NT && all(>=(SF.LOWEST_DST_NT), f.low)
    f = shifted(400, 60 * 24 * 30); @test f.level == SF.HIGHEST_DST_NT && all(<=(SF.HIGHEST_DST_NT), f.high)
    @test shifted(-9000, issue).level == shifted(3000, issue).level && -300 < shifted(3000, issue).level < -50
end

@testset "First-hour uncertainty when hourly Dst is late" begin
    m = SF.load_storm_model(joinpath(@__DIR__, "..", "deploy", "storm_forecaster"))
    issue = 18 * 1440
    h = constant_history(s -> (s.dst[issue÷60-5] -= 6))
    k = SF.known_at(issue; dst_delay_hours=5, index_delay=0)
    a = SF.forecast(m, h, issue; known=k)
    b = SF.forecast(m, h, issue; known=k, dst_lag=true)
    @test b.identity == a.identity * "+dst-lag"
    @test b.hourly == a.hourly && b.lowest == a.lowest && b.equation == a.equation
    @test b.low[2:7] == a.low[2:7] && b.high[2:7] == a.high[2:7]
    @test b.odds[:,2:7] == a.odds[:,2:7]
    # Current offset 0 nT, six-hour mean 5 nT. Move 4/10 of the difference.
    @test b.median[1] ≈ a.median[1] + 2
    d, e = a.distributions[1], b.distributions[1]
    @test e.scores == d.scores && e.tail == d.tail
    @test e.values[1] == d.values[1] && d.lower_slope == e.lower_slope
    @test b.odds == a.odds
    @test all(p -> SF.quantile_of(e,p) == SF.quantile_of(d,p), (.0001,.001,.01))
    for j in 2:length(d.scores)
        z = d.scores[j]
        @test e.values[j] ≈ b.median[1] + sign(z)*sqrt((d.values[j]-a.median[1])^2 + 5z^2)
    end
    @test b.low[1] ≈ SF.quantile_of(e,.05)
    @test b.high[1] ≈ SF.quantile_of(e,.95)
    @test b.low[end] <= minimum(b.low[1:7]) && b.high[end] <= minimum(b.high[1:7])
    for (i,z) in pairs(SF.STORM_LEVELS_NT)
        @test b.odds[i,1] == SF.probability_below(e,z)
        @test b.odds[i,end] == SF.chance_of_lowest(b,z) >= b.odds[i,1]
    end
    for limits in (SF.known_at(issue), SF.known_at(issue; dst_delay_hours=6, index_delay=15),
                   SF.known_at(issue; dst_delay_hours=6, level_error=2.))
        f = SF.forecast(m, h, issue; known=limits)
        g = SF.forecast(m, h, issue; known=limits, dst_lag=true)
        @test f.low == g.low && f.high == g.high && f.odds == g.odds
    end
    @test SF.dst_lag_hours(0., (5,5,10,59)) == 0
    @test SF.dst_lag_hours(0., (5,5,10,60)) == 1
    @test SF.dst_lag_hours(0., (5,5,10,7199)) == 6
    @test SF.dst_lag_hours(0., (5,5,11,60)) == 0
    @test SF.dst_lag_hours(NaN, (5,5,10,60)) == 0
    for x in (NaN,Inf,0.,-1.)
        @test_throws ArgumentError SF.ErrorDistribution(d.scores,d.values,d.tail; lower_slope=x)
    end
    # No change for a storm at the first knot, or an adjustment that crosses it.
    for cutoff in (-50.,-51.)
        severe = SF.ErrorDistribution([-1.,0.,1.],[cutoff,-42.,-30.],.2)
        @test SF.dst_lag_distribution(severe, 2, 5., 6.) === severe
    end
    @test SF.dst_lag_distribution(d, 6, 1e3, 0.) === d
    @test SF.dst_lag_distribution(d, 6, NaN, 3.) === d
    @test_throws ArgumentError SF.dst_lag_distribution(d, -1, 0., 0.)
    fallback = SF.equation_only_model()
    @test same(SF.forecast(fallback,h,issue; known=k), SF.forecast(fallback,h,issue; known=k,dst_lag=true))
    h.dst[k.hour+2:end] .= 100.
    @test same(b, SF.forecast(m,h,issue; known=k,dst_lag=true))
end

@testset "Burton relaxation under long plasma loss" begin
    ages = (10,1805,10,0)
    @test SF.use_relaxation(-50.,prevfloat(2f0),ages)
    @test SF.use_relaxation(-49.9999999,1.,ages) # Same training precision.
    for v in ((-50.,2.,ages),(-49.,1.,ages),(-50.,NaN,ages),
              (-60.,1.,(10,1800,10,0)),(-60.,1.,(15,1805,10,0)),(-60.,1.,(10,1805,15,0)))
        @test !SF.use_relaxation(v...)
    end

    # With constant pressure, no injection and no measured bins ahead,
    # the pressure-corrected level is an exponential with a 7.7 h time constant.
    w = SF.WindWindow()
    now = SF.PresentWind(.35,2.,2.,0,0.,SF.WINDOW_BINS+1)
    term = .2*sqrt(6241.5*2)-20
    exact = [sum(k->(-80-term)*exp(-k/(12*7.7))+term,12h-11:12h)/12 for h in 1:7]
    base = fill(-10.,8)
    b = SF.burton_relaxing(w,now,-80.)
    @test b ≈ exact
    SF.mix_relaxation!(base,b)
    @test base[2:5] ≈ (-50 .+ exact[2:5])./6
    @test base[[1,6,7]]==fill(-10.,3)
    @test base[end]==minimum(base[1:7])
    bad=copy(base)
    @test_throws ArgumentError SF.mix_relaxation!(bad,[0.,1.,2.,3.,NaN,0.,0.])
    @test bad==base
    @test_throws DimensionMismatch SF.mix_relaxation!(bad,zeros(6))
    # A constant superthreshold electric field also has a closed form.
    fill!(w.driver,2.)
    fill!(w.pressure,2.)
    driven=SF.PresentWind(2.,2.,2.,84,420.,SF.WINDOW_BINS-83)
    eq=-5.4*(2-.5)*7.7
    target=[sum(k->eq+(-80-term-eq)*exp(-k/(12*7.7))+term,12h-11:12h)/12 for h in 1:7]
    @test SF.burton_relaxing(w,driven,-80.) ≈ target
    mktempdir() do dir
        small_model(dir)
        m=SF.load_storm_model(dir)
        t=10*1440
        h=constant_history() do x
            x.index .= -86.
            x.dst .= -80.
            x.bz .= 1.
        end
        known=SF.known_at(t;plasma_delay=2*1440,index_delay=0)
        f=SF.forecast(m,h,t;known)
        g=SF.forecast(m,h,t;known,plasma_relaxation=true)
        @test g.identity==f.identity*"+plasma-relaxation"
        @test g.hourly[2:5] ≈ (5 .* f.hourly[2:5] .+ exact[2:5])./6
        @test g.hourly[[1,6,7]]==f.hourly[[1,6,7]]
        @test g.lowest==min(f.lowest,minimum(g.hourly))
        @test g.odds==f.odds && g.high==f.high && g.low==f.low && g.median==f.median
        h.index[known.index+1:end] .= -225.
        h.dst[known.hour+2:end] .= 90.
        h.v[known.plasma+1:end] .= 2500.
        h.p[known.plasma+1:end] .= 80.
        h.bz[known.field+1:end] .= -50.
        @test same(SF.forecast(m,h,t;known,plasma_relaxation=true),g)
        normal=SF.known_at(t;index_delay=0)
        @test SF.forecast(m,h,t;known=normal,plasma_relaxation=true).hourly==SF.forecast(m,h,t;known=normal).hourly
        eqonly=SF.equation_only_model()
        @test same(SF.forecast(eqonly,h,t;known,plasma_relaxation=true),SF.forecast(eqonly,h,t;known))
    end
end

@testset "Seventh-hour partition with weak driving" begin
    valid = (10,1801,10,59)
    @test SF.use_partition(-50.,prevfloat(2f0),0.,valid)
    @test !SF.use_partition(-50.,2.,0.,valid)
    @test !SF.use_partition(nextfloat(-50f0),1.,0.,valid)
    @test !SF.use_partition(-50.,1.,.01,valid)
    for ages in ((11,1801,5,0),(0,1800,0,0),(0,1801,11,0),(0,1801,0,60))
        @test !SF.use_partition(-60.,1.,0.,ages)
    end
    # For a unit Hessian, the two coordinates clip independently.
    @test SF.partition_fit(1.,0.,1.,-25.,2.,-50.) == (-25.,2.)
    @test SF.partition_fit(1.,0.,1.,-80.,9.,-50.) == (-50.,6.)
    @test SF.partition_fit(1.,.5,1.,10.,2.,-50.) == (0.,2.)
    @test_throws ArgumentError SF.partition_fit(1.,2.,1.,0.,0.,-50.)

    h = constant_history() do a
        a.index .= -86.
        a.dst .= -80.
        a.bz .= NaN
    end
    # Without input during the fit, the prior puts half the initial
    # disturbance in each current. A northward field adds no injection.
    n = 300
    h.bz[n-9:n] .= 1.
    level(k) = -11-34.5*(exp(-k/36)+exp(-k/288))
    projection = sum(k->(level(k-1)+level(k))/24,73:84)
    @test SF.partition_seventh(h,n,n,-80.,0) ≈ projection rtol=1e-12
    @test isnothing(SF.partition_seventh(h,80,80,-80.,0))
    @test_throws ArgumentError SF.partition_seventh(h,n,n+12,-80.,0)
    # One southward pulse seen at L1 is injected ten bins later. The
    # driver then returns to zero because the last six bins are northward.
    h.bz[n-9] = -3.
    injected(k) = -6*(.8*3*(1-exp(-1/36))*exp(-(k-1)/36) +
                       .2*24*(1-exp(-1/288))*exp(-(k-1)/288))
    expected = projection + sum(k->(injected(k-1)+injected(k))/24,73:84)
    @test SF.partition_seventh(h,n,n,-80.,0) ≈ expected rtol=1e-12
    @test_throws ArgumentError SF.partition_seventh(h,n,n,-80.,11)
    # Advance from the end of the freshest ground bin to the issue.
    # At either field cutoff, a pulse in bin n-9 enters the next step.
    for (field,age) in ((n,5),(n-1,5),(n+1,10))
        h.bz[n+1] = 1.
        steps = age÷5
        l(k) = level(k)+injected(k)
        advanced = sum(k->(l(k-1)+l(k))/24,73+steps:84+steps)
        @test SF.partition_seventh(h,field,n,-80.,age) ≈ advanced rtol=1e-12
    end
    h.bz[n-9] = 1.
    p = fill(-80.,8)
    # The nominal 5% tail can be used even with no six-hour field history.
    @test SF.partition_point!(p,h,60,60,-80.,-100.,-90.,5)
    @test p[7] == -80-20/32
    p = fill(-80.,8)
    @test !SF.partition_point!(p,h,60,60,-80.,nextfloat(-100f0),-90.,5)
    @test p==fill(-80.,8)
    @test SF.partition_point!(p,h,60,60,-80.,nextfloat(-100.),-90.,5)
    h.bz[n-9] = 1.
    for (ref,share) in ((-45.,3/8),(-35.,3/16))
        p = fill(-40.,8)
        @test SF.partition_point!(p,h,n,n,-80.,-99.,ref,0)
        @test p[7] ≈ -40+share*(projection+40)
        @test p[8]==min(-40.,p[7])
    end
    p = fill(-80.,8)
    @test SF.partition_point!(p,h,n,n,-80.,-100.,-70.,0)
    @test p[7]==p[8]==-80-20/32
    for threshold in SF.STORM_LEVELS_NT
        p = fill(threshold+.1,8)
        @test !SF.partition_point!(p,h,n,n,-80.,min(-100.,threshold-20),-70.,0)
        @test p==fill(threshold+.1,8)
    end
    @test_throws DimensionMismatch SF.partition_point!(zeros(7),h,n,n,-80.,-100.,-70.,0)
    @test_throws ArgumentError SF.partition_point!(zeros(8),h,n,n,-80.,NaN,-70.,0)

    mktempdir() do dir
        small_model(dir)
        model = SF.load_storm_model(dir)
        h = constant_history() do a
            a.index .= -86.
            a.dst .= -80.
            a.bz .= 1.
        end
        t = 10*1440
        k = SF.known_at(t;plasma_delay=2880)
        options = (;known=k,plasma_relaxation=true)
        @test_throws ArgumentError SF.forecast(model,h,t;known=k,plasma_partition=true)
        # The fixed shares fit data through 2013. Gate on the issue instant,
        # not the origin of the history or the end of the forecast.
        boundary = constant_history(;origin=DateTime(2014)-Day(10)) do a
            a.index .= -86.
            a.dst .= -80.
            a.bz .= 1.
        end
        held = (;plasma_relaxation=true,plasma_partition=true)
        early = SF.known_at(t-5;plasma_delay=2880)
        @test_throws ArgumentError SF.forecast(model,boundary,t-5;held...,known=early)
        @test_throws ArgumentError SF.forecast_if_current(model,boundary,t-5;held...,known=early)
        current = SF.forecast(model,boundary,t;held...,known=k)
        @test current.time == DateTime(2014)
        @test endswith(current.identity,"+plasma-partition")
        ordinary = SF.forecast(model,h,t;options...)
        f = SF.forecast_if_current(model,h,t;options...,plasma_partition=true)
        @test f.identity==ordinary.identity*"+plasma-partition"
        @test f.hourly[1:6]==ordinary.hourly[1:6] && f.hourly[7]!=ordinary.hourly[7]
        @test f.lowest==min(ordinary.lowest,f.hourly[7])
        @test f.low==ordinary.low && f.high==ordinary.high && f.odds==ordinary.odds
        @test !SF.changes_storm_class(f.hourly[7],ordinary.hourly[7])
        for width in (.5,10.)
            other = SF.forecast(model,h,t;options...,plasma_partition=true,widths=fill(width,8))
            @test other.hourly==f.hourly && other.lowest==f.lowest
        end
        fallback = SF.equation_only_model()
        @test same(SF.forecast(fallback,h,t;options...,plasma_partition=true),
                   SF.forecast(fallback,h,t;options...))
        h.index[k.index+1:end] .= -230.
        h.dst[k.hour+2:end] .= 90.
        h.bz[k.field+1:end] .= -50.
        h.v[k.plasma+1:end] .= 1700.
        h.p[k.plasma+1:end] .= 90.
        @test same(f,SF.forecast(model,h,t;options...,plasma_partition=true))
    end
end

@testset "Ground history during a long plasma outage" begin
    t = 18*1440 + 30
    k = SF.known_at(t;plasma_delay=2160)
    h = constant_history() do x
        x.index .= -70.
        x.dst .= -70.
        x.index[k.index] = -64.
        # Last hourly offset is zero. One hour back it was 3 nT.
        x.dst[k.hour] += 3
        # Yesterday at the two clock hours entering the next moving mean.
        x.dst[k.hour-22] += 4
        x.dst[k.hour-21] += 8
    end
    z = SF.ground_features(h,t,k.index,k.hour)
    @test length(z)==26
    @test collect(z[1:7]) ≈ [3,1,.5,.25,15/24,15/48,15/168]
    @test collect(z[8:11]) ≈ [.5*3,.5,.25,.125]
    @test collect(z[12:14]) ≈ [6,2,6/7]
    @test collect(z[15:20]) ≈ [-2.5,-2,-1.5,-1.25,-1,-.75]
    @test z[21] == 6 && all(==(-3),z[22:26])
    @test_throws ArgumentError SF.ground_features(h,t,k.index+2,k.hour)
    @test_throws ArgumentError SF.ground_features(h,t,k.index,k.hour+1)
    @test SF.ground_contrast(NaN)==0 && SF.ground_contrast(-55)==-35 && SF.ground_contrast(70)==35
    b = zeros(26)
    b[21] = -1.
    instant = h.origin + Minute(t)
    model = SF.GroundModel(instant,200,b)
    b[21] = 0.
    @test model.coefficients[21] == -1.
    @test_throws ArgumentError SF.GroundModel(instant,25,b)
    @test_throws ArgumentError SF.GroundModel(instant,200,fill(Inf,26))
    @test_throws DimensionMismatch SF.GroundModel(instant,200,zeros(25))
    for (level,start,sd,ages,ok) in (
        (-50.,-99.,0.,(10,1801,10,59),true),(-99.,-51.,0.,(5,7200,5,30),true),
        (-100.,-65.,0.,(5,2160,5,30),false),(-49.,-65.,0.,(5,2160,5,30),false),
        (-70.,-100.,0.,(5,2160,5,30),false),(-70.,-65.,1.,(5,2160,5,30),false),
        (-70.,-65.,0.,(5,1800,5,30),false),(-70.,-65.,0.,(11,2160,5,30),false),
        (-70.,-65.,0.,(5,2160,11,30),false),(-70.,-65.,0.,(5,2160,5,60),false))
        @test SF.use_ground(level,start,sd,ages)==ok
    end
    p = fill(-68.,8)
    ages = (5,2160,5,30)
    @test SF.ground_point!(p,model,h,t,-67.,0.,ages)
    @test p == [-74.;fill(-68.,6);-74.]
    @test_throws ArgumentError SF.ground_point!(p,model,h,t-1,-67.,0.,ages)
    @test_throws DimensionMismatch SF.ground_point!(zeros(7),model,h,t,-67.,0.,ages)
    missing_anchor = SF.StormHistory(h,fill(NaN,length(h.dst)))
    @test !SF.ground_point!(p,model,missing_anchor,t,-67.,0.,ages)
    mktempdir() do dir
        small_model(dir)
        fitted = SF.load_storm_model(dir)
        a = SF.forecast(fitted,h,t;known=k)
        f = SF.forecast(fitted,h,t;known=k,ground_model=model)
        @test a.level == -67 && a.hourly[1]>-100
        @test f.hourly[1] ≈ a.hourly[1]-6
        @test f.hourly[2:end]==a.hourly[2:end]
        @test f.lowest==min(a.lowest,f.hourly[1])
        @test f.odds==a.odds && f.low==a.low && f.median==a.median && f.high==a.high
        @test f.identity==a.identity*"+ground-"*model.checksum[1:16]
        @test_throws ArgumentError SF.forecast(fitted,h,t-1;ground_model=model)
        h.index[k.index+1:end] .= 90.
        h.dst[k.hour+2:end] .= -400.
        h.v[k.plasma+1:end] .= 1000.
        @test z==SF.ground_features(h,t,k.index,k.hour)
        @test same(f,SF.forecast(fitted,h,t;known=k,ground_model=model))
        @test SF.forecast(fitted,h,t;known=SF.known_at(t),ground_model=model).hourly ==
              SF.forecast(fitted,h,t;known=SF.known_at(t)).hourly
    end
end

@testset "Second-hour activity through the most recent ground sample" begin
    # A ramp of 0.25 nT every five minutes has the same RMS at every window.
    data = collect(1.:500.) ./ 4
    x = SF.ground_activity(data,400,-70.,-65.)
    @test collect(x[1:6]) ≈ [fill(1/12,3);fill(.25,3)]
    @test x[7] ≈ (1/6-1)*(-70expm1(-1/6)-5)
    data[401:end] .= -1000.
    @test x==SF.ground_activity(data,400,-70.,-65.)
    data[399] = NaN
    @test x==SF.ground_activity(data,400,-70.,-65.)
    @test SF.ground_activity(data,1,-70.,-65.)[1:6]==ntuple(_->0.,6)
    @test_throws ArgumentError SF.ground_activity(data,501,-70.,-65.)
    upper = [i==j ? .001 : 0. for j in 1:7 for i in 1:j]
    b = [12.;zeros(6)]
    fit = SF.GroundActivity(b,upper)
    @test SF.activity_change(fit,x) ≈ 1-1.96*.001sqrt(sum(abs2,x))
    @test SF.activity_change(SF.GroundActivity(-b,upper),x) ≈ -SF.activity_change(fit,x)
    @test SF.activity_change(SF.GroundActivity(zeros(7),upper),x)==0
    @test_throws ArgumentError SF.GroundActivity(b,zeros(28))
    @test_throws ArgumentError SF.GroundActivity(fill(Inf,7),upper)
    @test_throws DimensionMismatch SF.GroundActivity(b,upper[1:end-1])
    t = 18*1440 + 30
    k = SF.known_at(t;plasma_delay=2160)
    h = constant_history() do c
        c.index .= -70.
        c.dst .= -70.
        c.index[k.index] = -64.
    end
    m = SF.GroundModel(h.origin+Minute(t),200,zeros(26),fit)
    ages = (5,2160,5,30)
    p = fill(-65.,8)
    @test_throws ArgumentError SF.ground_point!(p,m,h,t,-67.,0.,ages)
    @test SF.ground_point!(p,m,h,t,-67.,0.,ages;plasma_relaxation=true)
    @test -65 < p[2] < -50 && p[[1,3,4,5,6,7,8]]==fill(-65.,7)
    for sign in (-1.,1.)
        # A change of 6 nT in the newest two samples. Only the one-hour
        # version may move this point across the −50 nT threshold.
        beta = zeros(26)
        beta[21] = sign
        legacy = SF.GroundModel(m.available,200,beta)
        guarded = SF.GroundModel(m.available,200,beta,fit)
        a = fill(-50.0 - 3sign,8)
        c = copy(a)
        @test SF.ground_point!(a,legacy,h,t,-67.,0.,ages)
        @test a[1]==-50+3sign
        SF.ground_point!(c,guarded,h,t,-67.,0.,ages;plasma_relaxation=true)
        @test c[1]==-50-3sign
        @test c[8]<=minimum(c[1:7])
    end
    for limit in SF.STORM_LEVELS_NT
        v = fill(limit-.1,8)
        @test !SF.activity_point!(v,fit,h,k.index,limit-1)
        @test v==fill(limit-.1,8)
    end
    @test !SF.activity_point!(fill(-75.,8),fit,h,k.index,-60.)
    # This proposed change is nearly 7 nT. It would erase the −100 nT
    # crossing from −105, whereas −110 remains below the threshold.
    @test 6 < SF.activity_change(fit,SF.ground_activity(h.index,k.index,-100.,-105.)) < 7
    @test !SF.activity_point!(fill(-105.,8),fit,h,k.index,-100.)
    @test SF.activity_point!(fill(-110.,8),fit,h,k.index,-100.)
    neg = fill(-65.,8)
    @test SF.activity_point!(neg,SF.GroundActivity(-b,upper),h,k.index,-70.)
    @test neg[2]==neg[end]<-65
    for a in ((11,2160,5,30),(5,1800,5,30),(5,2160,11,30),(5,2160,5,60))
        @test !SF.ground_point!(copy(p),m,h,t,-67.,0.,a;plasma_relaxation=true)
    end
    mktempdir() do dir
        small_model(dir)
        model = SF.load_storm_model(dir)
        opts = (;known=k,plasma_relaxation=true)
        @test_throws ArgumentError SF.forecast(model,h,t;known=k,ground_model=m)
        normal = SF.forecast(model,h,t;opts...)
        corrected = SF.forecast(model,h,t;opts...,ground_model=m)
        @test corrected.hourly[[1,3,4,5,6,7]]==normal.hourly[[1,3,4,5,6,7]]
        @test all(l->(corrected.hourly[1]<=l)==(normal.hourly[1]<=l),SF.STORM_LEVELS_NT)
        @test corrected.identity==normal.identity*"+ground-"*m.checksum[1:16]
        @test corrected.odds==normal.odds && corrected.median==normal.median
        @test corrected.low==normal.low && corrected.high==normal.high
        @test all(l->(corrected.hourly[2]<=l)==(normal.hourly[2]<=l),SF.STORM_LEVELS_NT)
        h.index[k.index+1:end] .= -500.
        h.dst[k.hour+2:end] .= 99.
        h.v[k.plasma+1:end] .= 1010.
        @test same(corrected,SF.forecast(model,h,t;opts...,ground_model=m))
    end
end

@testset "Pressure at the start of a crossing with old wind" begin
    # Quiet driving leaves only exponential decay of the pressure-corrected
    # index. The newest hour averages 5 nPa, the last half hour 9 nPa when
    # at least three of its six pressure measurements are available.
    w = SF.WindWindow()
    decay = 2.4exp(9.74/(4.69+.35))
    obrien(p) = 7.26sqrt(p)-11
    burton(p) = .2sqrt(6241.5p)-20
    for gap in (1,24), count in (0,2,3,6)
        w.pressure[end-11:end-6] .= 5 - 4count/6
        w.pressure[end-5:end] .= NaN
        w.pressure[end-count+1:end] .= 9
        @test SF.measured_pressure(w) ≈ 5
        pressure(k) = 2 + 3exp(-5(gap+k)/600)
        now = SF.PresentWind(.35,5.,pressure(0),12,60.,SF.WINDOW_BINS+gap+1)
        expected(p,term,tau) = [sum(k -> (-40-term(p))*exp(-k/(12tau)) + term(pressure(k)),
                                    12j-11:12j)/12 for j in 1:7]
        p0 = count>=3 ? 9. : 5.
        predicted = SF.run_second!(zeros(8),w,now,-40.;driving=fill(.35,7))
        @test predicted[1:7] ≈ expected(p0,obrien,decay)
        @test predicted[end] == minimum(predicted[1:7])
        @test SF.burton_relaxing(w,now,-40.) ≈ expected(p0,burton,7.7)
        @test SF.run_second!(zeros(8),w,now,-40.)[1:7] ≈ expected(pressure(0),obrien,decay)
    end
end

@testset "Predicted crossing while hourly Dst is delayed" begin
    pts = [-20.,-50.,-60.,-75.,-90.,-100.,-120.,-125.]
    @test SF.predicted_crossing(pts,-49.,0.,(5,5,10,60))
    for args in ((-50.,0.,(5,5,10,60)),(-49.,2.,(5,5,10,60)),(-49.,0.,(5,5,11,60)),(-49.,0.,(5,5,10,59)))
        @test !SF.predicted_crossing(pts,args...)
    end
    @test !SF.predicted_crossing([fill(-40.,7); -90.],-20.,0.,(5,5,5,60))
    mixed = SF.mix_crossing!(copy(pts),fill(-150.,7))
    @test mixed ≈ [-20.,-50.,-69.,-93.75,-114.,-125.,-135.,-135.]
    for minute in 0:4
        for gap in (175,180,185,1115)
            field = 5 + minute
            ages = (field,field+gap,field,180+minute)
            old = [-60.,-75.,-60.,-60.,-60.,-60.,-60.,-75.]
            out = SF.mix_crossing!(copy(old),fill(-150.,7),ages)
            @test out[2] ≈ (gap>=180 ? -75. : -93.75)
            @test out[end] == minimum(out[1:7])
            @test all(==(-69.),out[[1,3,4,5,6,7]])
        end
    end
    @test_throws DimensionMismatch SF.mix_crossing!(copy(pts),zeros(6))
    @test_throws ArgumentError SF.mix_crossing!(copy(pts),fill(NaN,7))
    w = SF.WindWindow()
    now = SF.PresentWind(3.,2.,2.,0,0.,SF.WINDOW_BINS+1)
    for bad in (zeros(6),fill(-1.,7),fill(Inf,7))
        @test_throws ArgumentError SF.run_second!(zeros(8),w,now,-40.;driving=bad)
    end
    # Uniform driving and pressure give the analytic constant-forcing solution.
    tau = 2.4exp(9.74/(4.69+3))
    eq = -4.4*(3-.49)*tau
    p = 7.26sqrt(2.)-11
    exact = [sum(k->eq+(-40-p-eq)*exp(-k/(12tau))+p,12j-11:12j)/12 for j in 1:7]
    @test SF.run_second!(zeros(8),w,now,-40.;driving=fill(3.,7))[1:7] ≈ exact

    t = 18 * 1440
    h = constant_history() do x
        x.bz[t÷5-36:end] .= -35.
        x.b[t÷5-36:end] .= 36.
        x.v[t÷5-36:end] .= 700.
    end
    k = SF.known_at(t; dst_delay_hours=4, index_delay=0)
    m = SF.load_storm_model(joinpath(@__DIR__,"..","deploy","storm_forecaster"))
    a = SF.forecast(m,h,t; known=k)
    b = SF.forecast(m,h,t; known=k,station_response=true)
    @test a.level > -50 && minimum(a.hourly) < -50
    @test a.hourly != b.hourly && a.odds==b.odds && a.low==b.low && a.high==b.high
    @test b.lowest==min(a.lowest,minimum(b.hourly))
    for delay in (180,185,360,1120)
        cutoff = SF.known_at(t; dst_delay_hours=4, index_delay=0, plasma_delay=delay)
        raw = SF.forecast(m,h,t; known=cutoff)
        opt = SF.forecast(m,h,t; known=cutoff,station_response=true)
        @test raw.hourly[2] < -50
        @test (raw.hourly[2] == opt.hourly[2]) == (delay>=185)
        @test raw.hourly[3:7] != opt.hourly[3:7]
        @test raw.odds==opt.odds && raw.low==opt.low && raw.high==opt.high
        @test opt.lowest==min(raw.lowest,minimum(opt.hourly))
    end
    h.dst[k.hour+2:end] .= -210.
    h.bz[k.field+1:end] .= 80.
    h.v[k.plasma+1:end] .= 4000.
    @test same(b,SF.forecast(m,h,t;known=k,station_response=true))
end

@testset "Station response to delayed field and strong forcing" begin
    m = SF.load_storm_model(joinpath(@__DIR__, "..", "deploy", "storm_forecaster"))
    t = 18 * 1440
    h = constant_history()
    fit = SF.StationModel(DateTime(2014), 200, [-10.;zeros(14)])
    for (field, index, error, change) in ((420,10,2.,false), (425,10,2.,true), (7200,5,2.,true),
                                         (425,15,2.,false), (425,5,0.,false))
        limits = SF.known_at(t; wind_delay=field, plasma_delay=5, index_delay=index, level_error=error)
        a = SF.forecast(m,h,t; known=limits, station_model=fit)
        b = SF.forecast(m,h,t; known=limits, station_model=fit, station_response=true)
        @test b.identity == a.identity * "+station-response"
        @test b.hourly[1] == (change ? (a.hourly[1]+(a.level-10))/2 : a.hourly[1])
        @test a.hourly[2:end] == b.hourly[2:end]
        @test b.lowest == min(a.lowest,b.hourly[1])
        @test a.odds==b.odds && a.low==b.low && a.high==b.high
    end
    # During a complete outage the station model stays at full weight.
    limits = SF.known_at(t; wind_delay=7200, level_error=2.)
    @test SF.forecast(m,h,t; known=limits,station_model=fit,station_response=true).hourly[1] == -24.
    @test SF.station_driving(-50.,2.,2.,(10,10,10,60))
    for args in ((-49.,2.,2.,(5,5,5,60)),(-51.,1.,2.,(5,5,5,60)),(-51.,3.,0.,(5,5,5,60)),
                 (-51.,3.,NaN,(5,5,5,60)),(-80.,2.,1.,(11,5,5,60)),(-80.,2.,1.,(5,11,5,60)),
                 (-80.,2.,1.,(5,5,11,60)))
        @test !SF.station_driving(args...)
    end
    @test !SF.station_driving(-80.,Inf,2.,(5,5,5,60))
    @test !SF.station_driving(-Inf,3.,2.,(5,5,5,60))
    @test_throws DimensionMismatch SF.station_pressure!(zeros(7),5,.5,-100.,-110.)
    @test_throws ArgumentError SF.station_pressure!(fill(Inf,8),5,.5,-100.,-110.)
    @test SF.station_pressure_weight(NaN,2.,3.) == 0.
    @test SF.station_pressure_weight(2.,2.,2.) ≈ 7/25
    @test SF.station_pressure_weight(1.,1.,1.) ≈ -.8
    point = fill(-100.,8)
    for j in 5:7
        SF.station_pressure!(point,j,.6,-100., -100. - 10*1.6448536269514722)
        @test point[j] ≈ -100 - (j-4)*2/sqrt(2pi)
        @test point[8] == point[j]
    end
    @test_throws ArgumentError SF.station_pressure!(point,7,.5,-100.,-100.)
    @test_throws ArgumentError SF.station_pressure!(point,4,.5,-100.,-110.)

    storm = constant_history() do x
        x.dst .= -88.
        x.index .= -94.
        x.bz .= -8.
        x.b .= 9.
        x.p .= 4.
    end
    k = SF.known_at(t; level_error=3.)
    base = SF.forecast(m,storm,t; known=k)
    amended = SF.forecast(m,storm,t; known=k,station_response=true)
    @test amended.hourly[1:4]==base.hourly[1:4]
    @test amended.odds==base.odds && amended.low==base.low && amended.high==base.high
    @test amended.equation==base.equation && amended.lowest==min(base.lowest,minimum(amended.hourly))
    for j in 5:7
        scale = (base.median[j]-base.low[j])/1.6448536269514722
        shift = (j-4)/3*(7/25)*scale*exp(-.5*((-100-base.median[j])/scale)^2)/sqrt(2pi)
        @test amended.hourly[j] ≈ base.hourly[j]-shift
        @test amended.hourly[j] < base.hourly[j]
    end
    wider = SF.forecast(m,storm,t; known=k,widths=fill(1.5,8),station_response=true)
    @test wider.hourly==amended.hourly && wider.low!=amended.low
    # The largest stored station error in 2012 and 2013 was 18.541033f0 nT.
    # The next representable error is outside the supported pressure fit.
    limit = 18.541033f0
    @test SF.station_driving(-80.,3.,prevfloat(limit),(5,5,5,5))
    @test SF.station_driving(-80.,3.,limit,(5,5,5,5))
    @test !SF.station_driving(-80.,3.,nextfloat(limit),(5,5,5,5))
    for pressure in (1.,4.,12.)
        noisy = constant_history() do x
            x.dst .= -88.
            x.index .= -94.
            x.bz .= -8.
            x.b .= 9.
            x.p .= pressure
        end
        ceiling = SF.known_at(t;level_error=limit)
        at_limit = SF.forecast(m,noisy,t;known=ceiling,station_response=true)
        control = SF.forecast(m,noisy,t;known=ceiling)
        @test at_limit.hourly[7]!=control.hourly[7]
        for sd in (nextfloat(limit),50.,500.,50000.)
            cutoff = SF.known_at(t;level_error=sd)
            original = SF.forecast(m,noisy,t;known=cutoff)
            trial = SF.forecast(m,noisy,t;known=cutoff,station_response=true)
            @test trial.hourly==original.hourly && trial.lowest==original.lowest
            @test trial.low==original.low && trial.high==original.high && trial.odds==original.odds
            @test trial.hourly==SF.forecast(m,noisy,t;known=cutoff,station_response=true,widths=fill(1.5,8)).hourly
            sd >= 500 && @test trial.low!=at_limit.low
        end
    end
    k0 = SF.known_at(t)
    @test SF.forecast(m,storm,t;known=k0,station_response=true).hourly == SF.forecast(m,storm,t;known=k0).hourly
    stale = SF.known_at(t; wind_delay=425,level_error=3.)
    @test SF.forecast(m,storm,t;known=stale,station_model=fit,station_response=true).hourly ==
          SF.forecast(m,storm,t;known=stale).hourly
    storm.p[k.plasma+1:end] .= 100.
    storm.bz[k.field+1:end] .= 80.
    @test same(amended,SF.forecast(m,storm,t; known=k,station_response=true))
    fallback = SF.equation_only_model()
    @test same(SF.forecast(fallback,h,t;known=k),SF.forecast(fallback,h,t;known=k,station_response=true))
end

@testset "Station carry during a complete wind outage" begin
    t = DateTime(2016)
    beta = zeros(15)
    beta[1] = -4
    model = SF.StationModel(t,30,beta;carry=true)
    original = SF.StationModel(t,30,beta)
    @test model.checksum!=original.checksum && model.carry && !original.carry
    cols = Tuple(1:13)
    # With level −60 the station gives −64. Preserving the original +2 nT
    # change gives −62 and moving halfway to the station gives −61.
    function predict(;fit=model,level=-60.,ages=(7200,7200,10,0),sd=2.,first=-60.,second=-58.,partial=false)
        x = ones(13)
        x[11] = sd
        point = [first,second,-58.,-56.,-54.,-52.,-50.,min(first,second,-58.)]
        used = SF.station_point!(point,fit,t,level,ages,x,cols;partial)
        return used,point
    end
    used,base = predict(fit=original)
    @test used && base[1:2]==[-64.,-58.]
    for age in (7200,7201,7204), partial in (true,false)
        used,p = predict(ages=(7200,age,5,0),partial=partial)
        @test used && p[1:2]==[-64.,-61.5] && p[3:8]==base[3:8]
    end
    @test predict(second=-74.)[2][2]==-73.5
    @test predict(first=-51.,second=-80.)[2][end]==-82.5
    @test predict(level=-50.)[2][2]==-54.
    @test predict(level=nextfloat(-50f0))[2][2]==-58.
    for cut in SF.STORM_LEVELS_NT
        # A move to or across a threshold would change an alert.
        @test predict(first=cut-1,second=cut+1,level=min(-60.,cut-6))[2][2]==cut+1
        @test SF.changes_storm_class(cut+1,cut)
    end
    @test predict(first=-97.,second=-97.,level=-97.)[2][2]==-97.
    @test predict(first=-60.,second=-99.,level=-110.)[2][2]==-99.
    @test predict(first=-60.,second=-100.)[2][2]==-100.
    for ages in ((7200,7199,5,0),(7200,7200,11,0),(2880,7200,5,0))
        @test !predict(;ages)[1]
    end
    @test predict(ages=(7200,5,5,0),level=-40.,partial=true)[2][2]==-58.
    for st in (model,original)
        @test predict(fit=st,sd=18.541033f0)[1]
        for sd in (0.,NaN,Inf,nextfloat(18.541033f0),50_000.)
            used,p = predict(fit=st,sd=sd)
            @test !used && p[1:2]==[-60.,-58.] && p[end]==-60.
        end
    end
end

@testset "Station model for the first hour without either wind feed" begin
    mktempdir() do dir
        small_model(dir)
        m = SF.load_storm_model(dir)
        h = history(sample_history())
        t = 60*24*37+15
        instant = h.origin + Minute(t)
        b = zeros(15)
        b[1], b[2], b[11] = -30, .5, 4
        fit = SF.StationModel(instant,200,b)
        @test_throws DimensionMismatch SF.StationModel(instant,200,b[1:14])
        @test_throws ArgumentError SF.StationModel(instant,200,fill(NaN,15))
        @test_throws ArgumentError SF.StationModel(instant,2,b)
        known = SF.known_at(t;wind_delay=25*1440,level_error=2.)
        normal = SF.forecast(m,h,t;known)
        f = SF.forecast(m,h,t;known,station_model=fit)
        @test f.ages[1]==f.ages[2]==7200
        @test f.hourly[1] ≈ 1.5*Float64(Float32(f.level))-29
        @test f.hourly[2:7] == normal.hourly[2:7]
        @test f.lowest == min(normal.lowest,f.hourly[1])
        @test f.odds==normal.odds && f.low==normal.low && f.high==normal.high && f.median==normal.median
        @test f.identity==normal.identity*"+station-"*fit.checksum[1:16]
        carry = SF.StationModel(instant,200,b;carry=true)
        for sd in (nextfloat(18.541033f0),50_000.)
            k = SF.known_at(t;wind_delay=25*1440,level_error=sd)
            baseline = SF.forecast(m,h,t;known=k)
            for model in (fit,carry)
                g = SF.forecast(m,h,t;known=k,station_model=model)
                @test g.hourly == baseline.hourly && g.lowest == baseline.lowest
                @test g.odds == baseline.odds && g.low == baseline.low && g.high == baseline.high
            end
        end
        storm = constant_history(;origin=h.origin,days=40) do x
            x.dst .= -80.
            x.index .= -86.
        end
        before = SF.forecast(m,storm,t;known)
        tuned = SF.StationModel(instant,200,[-3.;zeros(14)];carry=true)
        after = SF.forecast(m,storm,t;known,station_model=tuned)
        @test after.hourly[1] == -83.
        @test after.hourly[2] ≈ 0.75*(before.hourly[2]-83.) - 0.5*before.hourly[1]
        @test after.hourly[2] != before.hourly[2]
        @test after.hourly[3:7] == before.hourly[3:7]
        @test after.lowest == min(before.lowest,after.hourly[1],after.hourly[2])
        @test after.odds==before.odds && after.low==before.low && after.high==before.high
        @test after.identity == before.identity*"+station-"*tuned.checksum[1:16]
        storm.dst[known.hour+2:end] .= 100.
        storm.index[known.index+1:end] .= -110.
        @test same(after,SF.forecast(m,storm,t;known,station_model=tuned))
        later = SF.StationModel(instant+Minute(1),200,b)
        @test_throws ArgumentError SF.forecast(m,h,t;known,station_model=later)
        # Station model needs both missing feeds, a fresh index and positive uncertainty.
        for (field,plasma,index,err) in ((0,7200,5,2.),(7200,5,5,2.),(7200,7200,15,2.),(7200,7200,5,0.))
            k = SF.known_at(t;wind_delay=field,plasma_delay=plasma,index_delay=index,level_error=err)
            @test SF.forecast(m,h,t;known=k,station_model=fit).hourly == SF.forecast(m,h,t;known=k).hourly
        end
        # Hold the same plasma bin fixed across the last four partial minutes
        # before it becomes missing. The field has already aged out at two days.
        limits=SF.known_at(t;wind_delay=2885,plasma_delay=7200,index_delay=0,level_error=2.)
        for dt in 0:6
            g=SF.forecast(m,h,t+dt;known=limits,station_model=fit)
            @test g.ages[1:2]==(7200,dt<5 ? 7200+dt : 7200)
            @test g.hourly[1] ≈ 1.5*Float64(Float32(g.level))-30+4*minute(g.time)/60
        end
        for (field,plasma) in ((2880,7200),(2885,7195))
            limits=SF.known_at(t;wind_delay=field,plasma_delay=plasma,index_delay=0,level_error=2.)
            @test SF.forecast(m,h,t;known=limits,station_model=fit).hourly ==
                  SF.forecast(m,h,t;known=limits).hourly
        end
        # Information beyond the issue cutoffs is unavailable to both estimates.
        h.dst[known.hour+2:end] .= 100.
        h.index[known.index+1:end] .= -110.
        h.bz[known.field+1:end] .= 40.
        h.v[known.plasma+1:end] .= 2000.
        @test same(SF.forecast(m,h,t;known,station_model=fit),f)
        fallback = SF.equation_only_model()
        @test same(SF.forecast(fallback,h,t;known),SF.forecast(fallback,h,t;known,station_model=fit))
        a = ones(13)
        a[5] = NaN
        points = fill(-15.,8)
        @test !SF.station_point!(points,fit,instant,-60.,(7200,7200,10,0),a,Tuple(1:13))
        @test points == fill(-15.,8)
        a[5] = 1
        @test SF.station_point!(points,fit,instant,-60.,(7200,7200,10,0),a,Tuple(1:13))
        @test points[1] == points[end] == -119.
        @test points[2:7]==fill(-15.,6)
    end
end

include("wind_gap.jl")
include("delay_consensus.jl")
include("plasma_injection.jl")
include("index_trend.jl")
include("driver_forecast.jl")
include("silence_alignment.jl")
include("dst_offset.jl")
include("ground_decline.jl")
include("test_stored_storm.jl")
@testset "training versus Julia on a stored storm" begin
    check_storm_fixture(SF, joinpath(@__DIR__, "reference", "storm_forecaster"),
                        joinpath(@__DIR__, "..", "deploy", "storm_forecaster"))
end
end
