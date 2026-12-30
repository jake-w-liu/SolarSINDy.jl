# Tests of the present storm level from magnetic observatories.
module DstNowTests
# Tests of DstNow with expected values that do not come from the module itself: hand calculations, a synthetic ring current whose hourly
# means are known exactly, invariances, and a real storm issue with the numbers of the separate reference implementation in Python (only stations of the
# U.S. Geological Survey, whose data are in the public domain).
using Test, Dates, Random
using SolarSINDy.DstNow
const N = DstNow
const PAR = load_parameters(joinpath(@__DIR__, "..", "deploy", "dst_now", "dstnow_parameters.txt"))
@testset "Reject incomplete or inconsistent station fits before use" begin
    raw = read(joinpath(@__DIR__, "..", "deploy", "dst_now", "dstnow_parameters.txt"), String)
    txt = replace(raw, "\r\n" => "\n")
    mktempdir() do dir
        file = joinpath(dir, "candidate.txt")
        function candidate(input)
            write(file, input)
            return load_parameters(file)
        end
        fit = candidate("# test copy\n\n" * txt)
        @test fit.stations == PAR.stations && fit.core == PAR.core
        @test fit.scalar == PAR.scalar && fit.array == PAR.array
        @test isfinite(N.relative_variance(fit, [1, 2, 3], :sym))
        for (old, new) in (
                ("KNY ASP", "KNY KNY"), ("core HON", "core HON HON"),
                ("matrix lon 1 12", "matrix lon 1 12 0"),
                ("matrix b_dst 1 60", "matrix b_other 1 60"),
                ("scalar tau 5", "scalar tau NaN"), ("scalar r0 30", "scalar r0 0"),
                ("scalar q90_sym 1.621818119", "scalar q90_sym -1"),
                ("scalar n_sym 364099", "scalar n_sym 0"),
                ("scalar ridge 0.0003", "scalar ridge -1"),
                ("scalar yy_dst 2510040.242", "scalar yy_dst 0.001"),
                ("1 2 3 4 6 9 12 18", "1 1 3 4 6 9 12 18"),
                ("1 2 4 8\n", "1 4 2 8\n"),
                ("21.6 27.9 5.6", "Inf 27.9 5.6"),
                ("21.6 27.9 5.6", "91 27.9 5.6"),
                ("matrix var_sym", "matrix extra"),
                ("matrix hour_sd 10 5", "matrix hour_sd 11 5"),
                ("symmetric A_dst 60", "symmetric A_dst 61"))
            @test occursin(old, txt)
            @test_throws ArgumentError candidate(replace(txt, old => new; count=1))
        end
        for extra in ("stations X", "core X", "matrix m 0 1", "scalar tau 5", "scalar lon 30",
                      "matrix m 1 9000000000\n1", "symmetric m 9000000000", "matrix m 1 2\n1 a")
            @test_throws ArgumentError candidate(txt * "\n" * extra * "\n")
        end
        @test_throws ArgumentError candidate(first(txt, first(findfirst("matrix hour_sd", txt)) - 1))
    end
end

@testset "Centred spikes and interpolated hours" begin
    # Directly sort the original neighbours. Suppressing one spike must
    # never affect the next minute's median.
    function reference(x, limit)
        out = copy(x)
        for i in eachindex(x)
            usable = sort!(filter(isfinite, x[max(1,i-2):min(end,i+2)]))
            length(usable) < 3 && continue
            lo = (length(usable) + 1) ÷ 2
            hi = length(usable) ÷ 2 + 1
            middle = (usable[lo] + usable[hi]) / 2
            abs(x[i] - middle) > limit && (out[i] = NaN)
        end
        return out
    end
    choices = (NaN, -61., 0., 60., 61.)
    for row in Iterators.product(ntuple(_ -> choices, 5)...)
        x = collect(row)
        @test isequal(N.discard_spikes!(copy(x), 60.), reference(x, 60.))
    end
    for x in (Float64[], [NaN], [0., 60.], [0., NaN, 61., 61., 0., 0., 0.])
        @test isequal(clean_dst4(x), reference(x, 40.))
        @test isequal(clean_station(x), reference(x, 60.))
    end
    @test N.fill_gaps([NaN, -2., NaN, NaN, -8., NaN], 7.) == [-2., -2., -4., -6., -8., -8.]
    @test N.fill_gaps(fill(NaN, 60), 7.) == fill(7., 60)
    @test isempty(N.fill_gaps(Float64[], 7.))
end

@testset "Order, receipt times and gaps in the input feeds" begin
    t = DateTime(2016, 1, 1)
    at = t + Hour(3)
    h = t + Hour(1)
    q = QuickLookStore()
    update!(q, at, [t, t, h, at], Any[-7, -7, true, missing])
    @test length(q.values) == 1 && q.values[t][1] == -7 && N.received_at(q, t) == at
    original = deepcopy(q)
    for page in ([t, h, h], [h, t, h])
        @test_throws ArgumentError update!(q, at + Minute(1), page, [-1., -3., -50.])
        @test q.values == original.values && q.received == original.received
    end
    @test_throws ArgumentError update!(q, at, [h, t], [1, -80])
    @test q.values == original.values && q.received == original.received
    update!(q, at + Minute(1), [t, h], [-60, -3])
    @test q.values[t][1] == -60 && q.values[h][1] == -3
    update!(q, at, [h, t], [17, 28])
    @test q.values[t][1] == -60 && q.values[h][1] == -3
    @test_throws DimensionMismatch update!(q, at, [t], Int[])

    stamps = t .+ Second.([44, 8, 44, 51, 85, 90])
    data = [2., -250., 2., NaN, -3., -14.]
    for order in (1:6, 6:-1:1, [6, 1, 5, 2, 4, 3])
        @test minute_grid(t, t + Second(89), stamps[order], data[order]) == [2., -3.]
        @test minute_grid(t, t + Second(43), stamps[order], data[order]) == [-250.]
    end
    @test_throws ArgumentError minute_grid(t, at, [t, t], [1., -100.])
    @test_throws DimensionMismatch minute_grid(t, at, [t, h], [1.])
    @test_throws ArgumentError minute_grid(t, t - Millisecond(1), DateTime[], Float64[])
    @test_throws ArgumentError minute_grid(t + Second(1), at, [h], [1.])
    @test all(isnan, minute_grid(t, h, [t, h, missing], Any[true, missing, 7]))
    @test minute_grid(t, t, [t, h, h], [5., -11., 40.]) == [5.]

    # A separate plasma packet may have the same clock as the field packet.
    samples = [t, t, t + Minute(15), t + Minute(15) + Millisecond(1), t + Day(5)]
    v = [400., NaN, NaN, NaN, NaN]
    density = [5., NaN, 8., 8., 8.]
    bz = [NaN, -10., -12., -50., -80.]
    w = wind_arrivals(t, samples, v, density, bz; distance=1.44e6)
    @test w[1] == [60., 75.]
    @test w[2] ≈ [4., 4.8]
    @test w[3][1] ≈ sqrt(1.6726e-6 * 1.16 * 5.) * 400 && isnan(w[3][2])
    @test isequal(w, wind_arrivals(t, reverse(samples), reverse(v), reverse(density), reverse(bz); distance=1.44e6))
    @test wind_arrivals(t, samples, v, density, bz; asof=t)[2] == [4.]
    for (speed, dens, field) in (([400., 700.], [5., 5.], [-1., -1.]),
                                 ([400., 400.], [5., 7.], [-1., -1.]),
                                 ([400., 400.], [5., 5.], [-1., -4.]))
        @test_throws ArgumentError wind_arrivals(t, [t, t], speed, dens, field)
    end
    @test_throws DimensionMismatch wind_arrivals(t, [t], [300., 200.], [1.], [-20.])
    for d in (NaN, Inf, -1., 0., true)
        @test_throws ArgumentError wind_arrivals(t, [t], [400.], [5.], [-20.]; distance=d)
    end
end

@testset "The numerical interface keeps each hour once at the latest visible receipt" begin
    state(h, v, a) = N.State(PAR, 360, String[], Vector{Float64}[], nothing, h, v, a)
    for order in (1:6, 6:-1:1, [5, 4, 1, 3, 2, 6])
        h = [1, 1, 1, 1, 1, 1]
        v = [-14., -230., -80., -81., -14., 999.]
        age = [160., 140., 110., 110., 160., 360.]
        s = state(h[order], v[order], age[order])
        @test s.newest == 2 && s.ref[2] == -14. && isempty(s.young)
    end
    @test_throws ArgumentError state([1, 1], [-230., -14.], [140., 140.])
    @test_throws DimensionMismatch state([1, 1], [-14.], [160., 140.])
    @test_throws ArgumentError nowcast(PAR, Inf, String[], Vector{Float64}[], nothing, Int[], Float64[], Float64[])
    s = state([0, 1, 1, 1, 1], [-2., -12., -20., -20., -45.], [300., 80., 100., 100., 301.])
    @test s.ref[1] == -2 && s.young == [(2, -20., 100.)]
    s = state([0, 1, 1, 1, 1], Any[-2., true, NaN, missing, -5.], [300., 300., 160., 90., 301.])
    @test s.newest == 1 && isnan(s.ref[2]) && isempty(s.young)
end

const T0 = DateTime(2030, 3, 1)
const CORE = PAR.core
lat(s) = PAR.glat[findfirst(==(s), PAR.stations)]

# ---- a ring current that is known at every minute -----------------------------------------------------------------------------------------
"quiet level -10 nT with a slow wave; optional storm that begins `onset` minutes after T0 (6 h main phase to -130 nT, recovery time 10 h)"
function ring(t; onset=Inf)
    x = -10 + 6sin(2pi * t / (1440 * 6.3))
    t > onset && (d = (t - onset) / 60; x += d < 6 ? -120d / 6 : -120exp(-(d - 6) / 10))
    return x
end
"H of a station: base value, quiet day (24 h and 12 h waves), ring current times cos(latitude)"
function station(name, minutes; D, base=20000.0)
    k = Float64(sum(Int, name) % 7); g = cosd(lat(name))
    return [base + 100k + (15 + k) * cos(2pi * (t / 1440 + k / 7)) + 6sin(4pi * (t / 1440 + k / 5)) + g * D(t) for t in minutes]
end
hour_mean(D, h) = sum(D(t) for t in 60h:60h+59) / 60
"inputs of one issue: station minutes up to now-3, quick-look values (whole nT) of a feed polled at `now`"
function world(now; D, names=CORE, silent=0, noise=0.0)
    rng = MersenneTwister(4); n = floor(Int, now) + 1; hr = floor(Int, now / 60)
    series = Dict(s => [t <= now - 3 ? x + noise * randn(rng) : NaN for (t, x) in zip(0:n-1, station(s, 0:n-1; D))] for s in names)
    store = QuickLookStore(); hours = 0:hr-1-silent; update!(store, T0 + Minute(floor(Int, now)) - Hour(silent), T0 .+ Hour.(hours), [round(hour_mean(D, h)) for h in hours])
    return series, store, hr
end
issue(now; D, use=nothing, names=CORE, silent=0, noise=0.0, kw...) =
    ((series, store, hr) = world(now; D, names, silent, noise); (nowcast(PAR, T0 + Millisecond(round(Int, 60000now)), T0, series, store; use, kw...), hr))

const QUIET = t -> ring(t)
const STORM = t -> ring(t; onset=26 * 1440 + 420.0)
const NOW_Q = 26 * 1440 + 13 * 60 + 25.5           # day 26, 13:25:30
const NOW_S = 26 * 1440 + 12 * 60 + 40.5           # in the main phase of the storm

@testset "DstNow" begin
    @testset "Discarded days cannot change a station estimate" begin
        t = floor(Int, NOW_S)
        observations, store, _ = world(t; D=STORM)
        issue_time = T0 + Minute(t)
        base = nowcast(PAR, issue_time, T0, observations, store)
        @test base.status == "ok"
        for days in (20, 100)
            padded = Dict(s => [fill(NaN, days * 1440); x] for (s, x) in observations)
            r = nowcast(PAR, issue_time, T0 - Day(days), padded, store)
            @test r.status == base.status
            @test r.hour == base.hour + 24days
            @test r.minutes == base.minutes .+ 1440days
            @test isequal(r.index_dst, base.index_dst)
            @test isequal(r.index_sym, base.index_sym)
            @test isequal(r.last, base.last)
            @test isequal(r.running, base.running)
            @test r.sd_sym == base.sd_sym && r.half90_sym == base.half90_sym
        end
    end
    @testset "small tools, by hand" begin
        @test N.nanmedian([3.0, NaN, 1.0, 10.0]) == 3.0
        @test N.nanmedian([4.0, 1.0, 3.0, 2.0]) == 2.5
        @test isnan(N.nanmean([NaN, NaN]))
        @test N.interp(1.5, [1.0, 2.0], [10.0, 20.0]) == 15.0 && N.interp(9.0, [1.0, 2.0], [10.0, 20.0]) == 20.0
        @test N.table_row([10.0i + j for i in 0:11, j in 1:2], 2.25) ≈ [23.5, 24.5] && N.table_row([10.0i + j for i in 0:11, j in 1:2], 11.0) == [111.0, 112.0]
        # outage: beyond the table (336 hours) only the monthly change of the zero level is left, 45 nT^2 in 720 hours, for 60 days at most
        for mode in ("st", "d4"); v(h) = N.outage_variance(PAR, mode, h); @test v(2) == 0; @test v(1120) - v(400) ≈ 45 atol = 1e-9; @test v(5000) == v(1442) > v(1000); end
        t, vb, sp = wind_arrivals(T0, [T0 + Minute(30)], [400.0], [5.0], [-10.0]; distance=1.44e6)
        @test t[1] ≈ 30 + 1.44e6 / 400 / 60                          # 90 minutes after midnight
        @test vb[1] ≈ 4.0                                            # 400 km/s * 10 nT = 4 mV/m
        @test sp[1]^2 ≈ 1.16 * 1.67262e-27 * 5e6 * (4e5)^2 * 1e9 rtol = 1e-4        # rho v^2 in nPa
        @test wind_arrivals(T0, [T0], [400.0], [5.0], [3.0])[2][1] == 0.0
        @test N.limit_innovation([zeros(10); 30.0], fill(-100.0, 11))[11] == 6 + 0.1 * 100
        # by hand: a quick-look value of -500 nT while the stations say -10 nT (comparison -490): the limit follows the own value, 6 + 0.1 * (10 + 50)
        wrong = [zeros(10); -490.0], [fill(-10.0, 10); -500.0]; @test N.limit_innovation(wrong...)[11] == -12 && N.limit_innovation(wrong...; f=2.0)[11] == -24
        @test N.limit_innovation(wrong...; f=Inf)[11] == -490                       # one or two stations: no limit
        @test N.limit_innovation([zeros(70); fill(30.0, 30)], fill(-10.0, 100))[100] == 7       # shifted for 30 hours: kept out (median of 72 hours is 0)
        @test N.limit_innovation([zeros(60); fill(30.0, 40)], fill(-10.0, 100))[100] == 30      # shifted for 40 hours: accepted
    end
    @testset "quality control, by hand" begin
        x = fill(20000.0, 3 * 1440); x[2000] = 20100.0; x[3000:3100] .= -25.0; y = clean_station(x)
        @test isnan(y[2000]) && all(isnan, y[3000:3100]) && count(isnan, y) == 102
        lon = [0.0, 45.0, 180.0, 230.0]
        @test N.unsupported([-10.0, -12.0, -8.0, 150.0], lon) == [false, false, false, true]
        @test N.unsupported([-160.0, -150.0, -20.0, -30.0], lon) == falses(4)      # two neighbours agree: asymmetric ring current
        # by hand: median -22.5; station 1: 377.5 from it, limit 70 + 13.5 + 277.5 = 361, but only 100 (less than 0.6 * 361) from station 2 -> kept
        six = [0.0, 45.0, 180.0, 230.0, 270.0, 300.0]
        @test N.unsupported([-400.0, -300.0, -20.0, -10.0, -15.0, -25.0], six) == falses(6)
        @test N.unsupported([-400.0, -20.0, -10.0, -15.0, -25.0, -30.0], six) == [true; falses(5)]   # the same value without support
        # strong storm, by hand: median 100; San Juan 150 from it, limit 70 + 60 + 400 = 530 -> kept (it is one of the four stations of Dst);
        # Tucson 400 from it, limit 70 + 60 + 150 = 280, next stations 250 and 390 away (more than 0.6 * 280) -> dropped
        order = ["SJG", "GUA", "TUC", "KAK", "GUI", "HYB"]; east = [PAR.lon[findfirst(==(q), PAR.stations)] for q in order]
        @test N.unsupported([-50.0, 90.0, -300.0, 120.0, 110.0, 170.0], east) == [false, false, true, false, false, false]
        H = repeat(100.0 .+ (1:24)', 4, 20) |> x -> reshape(x, 4, :); ref = zeros(480); H[2, 301:480] .+= 80
        @test N.baseline_steps(H, ref, ones(4)) == [Int[], [301], Int[], Int[]]
        @test N.baseline_steps(H[1:2, :], ref, ones(2)) == [Int[], [301]] && N.baseline_steps(H[2:2, :], ref, ones(1)) == [[301]]      # also with two stations or one
    end
    @testset "answer of the regression to a uniform ring current" begin
        # Limiting case: when the condition "a uniform ring current is returned with factor one" is enforced, every station set must return 100 nT for
        # 100 nT at every UT hour.  Without it least squares answers with less (the local part of the disturbance acts like noise in the
        # regressors).  The soft weight of the parameter file must lie between the two; the quick-look comparison supplies the rest.
        with_unit(u) = Parameters(PAR.stations, PAR.core, PAR.glat, PAR.lon, merge(PAR.scalar, Dict("unit_dst" => u)), PAR.array, Dict{Any,Any}(), ReentrantLock())
        free, hard = with_unit(0.0), with_unit(30.0)
        answer(par, ix, ut) = -N.combine(N.weights(par, ix), [-100cosd(PAR.glat[i]) for i in ix], ut)
        for (S, low) in ((CORE, 95), (["HON", "SJG", "GUA"], 80), (["HON", "KAK"], 75)), ut in 0.5:3:23.5
            ix = sort([findfirst(==(s), PAR.stations) for s in S])
            @test answer(hard, ix, ut) ≈ 100 atol = 1
            @test answer(free, ix, ut) < answer(PAR, ix, ut) < 100.5 && answer(PAR, ix, ut) > low
        end
    end
    @testset "known ring current" begin
        for (D, now, tol) in ((QUIET, NOW_Q, 1.2), (STORM, NOW_S, 3.5))
            r, hr = issue(now; D, noise=0.3); @test r.status == "ok" && r.hour == hr
            @test r.last.value ≈ hour_mean(D, hr - 1) atol = tol
            k = [i for (i, m) in enumerate(r.minutes) if isfinite(r.index_dst[i])]
            @test maximum(abs(r.index_dst[i] - D(r.minutes[i])) for i in k) < tol + 1
            @test r.newest_minute == floor(Int, now) - 3 && Set(r.stations) == Set(CORE)
        end
        r, hr = issue(NOW_Q; D=QUIET); @test r.running.value ≈ hour_mean(QUIET, hr) atol = 2.0
        @test 0 < r.last.sd < r.running.sd && r.last.half90 > r.last.sd
    end
    @testset "missing inputs" begin
        full, hr = issue(NOW_S; D=STORM); truth = hour_mean(STORM, hr - 1)
        for s in CORE
            r, _ = issue(NOW_S; D=STORM, names=setdiff(CORE, [s])); @test r.last.value ≈ truth atol = 5
            @test !(s in r.stations)
        end
        r, _ = issue(NOW_S; D=STORM, names=["HON", "SJG"]); @test r.last.value ≈ truth atol = 9
        @test r.last.half90 > full.last.half90                                      # fewer stations: wider range
        r, _ = issue(NOW_Q; D=QUIET, silent=72); @test r.status == "ok" && r.quicklook_gap >= 72
        @test r.last.value ≈ hour_mean(QUIET, hr) atol = 4
        @test r.last.half90 > issue(NOW_Q; D=QUIET)[1].last.half90                  # old comparison: wider range
        r, _ = issue(NOW_Q; D=QUIET, names=String[]); @test r.status == "no stations" && isnan(r.last.value)
        series, _, _ = world(NOW_Q; D=QUIET); @test nowcast(PAR, T0 + Minute(floor(Int, NOW_Q)), T0, series, QuickLookStore()).status == "no quick-look value"
    end
    @testset "Dst4 index and its level steps" begin
        inn = zeros(60); ref = fill(-10.0, 60); same = zeros(60); both(x) = N.jumped(x, ref, 60, x); @test !both(inn)
        inn[45] = 12.9; @test !both(inn)                                            # limit 12 + 0.1 * 10 = 13 nT
        inn[45] = 13.1; @test both(inn) && !N.jumped(inn[1:44], ref[1:44], 44, inn[1:44])
        @test !N.jumped(inn, ref, 60, same) && N.jumped(inn, ref, 60, fill(NaN, 60))      # Dst4 and stations still agree: the quick-look value is at fault; no station: Dst4 rests
        inn[45] = 0.0; inn[30] = 40.0; @test !both(inn)                               # more than 24 hours ago
        inn[50] = 40.0; ref[50] = -80.0; @test !both(inn)                             # only quiet hours count
        dst4(now, D; at=Inf, size=0.0) = [t <= now - 16 ? D(t) + 9 + 4cos(2pi * t / 1440) + (t >= at ? size : 0.0) : NaN for t in 0:floor(Int, now)]
        for (D, now) in ((QUIET, NOW_Q), (STORM, NOW_S))
            truth = hour_mean(D, floor(Int, now / 60) - 1); none, _ = issue(now; D)
            good, _ = issue(now; D, dst4=dst4(now, D)); @test good.dst4_age ≈ now - floor(Int, now - 16); @test good.last.value ≈ truth atol = 1.5
            @test good.last.half90 < none.last.half90                                # a good index narrows the range
            old, _ = issue(now; D, dst4=dst4(now, D; at=now - 300, size=40.0))        # step five hours before the issue
            @test abs(old.last.value - truth) < 3.5
            new, _ = issue(now; D, dst4=dst4(now, D; at=now - 60, size=-40.0))        # step within the last hour, no quick-look value has seen it
            @test abs(new.last.value - truth) < 3.5 && abs(new.running.value - none.running.value) < 3
        end
        old, _ = issue(NOW_Q; D=QUIET, dst4=dst4(NOW_Q, QUIET; at=NOW_Q - 300, size=40.0)); none, _ = issue(NOW_Q; D=QUIET)
        @test isnan(old.dst4_age) && old.last.value == none.last.value               # Dst4 rests
        r24, _ = issue(NOW_Q; D=QUIET, silent=24, dst4=dst4(NOW_Q, QUIET)); r72, _ = issue(NOW_Q; D=QUIET, silent=72, dst4=dst4(NOW_Q, QUIET))
        @test isfinite(r24.dst4_age) && isnan(r72.dst4_age) && r72.last.half90 > r24.last.half90     # quick-look feed silent for one and for three days
    end
    @testset "share of Dst4 by the errors of the last 24 hours" begin
        # hand calculation: both indices miss the quick-look value by +-A and +-B nT, alternating from hour to hour.  The comparison one hour ahead uses
        # w1 (last hour) + w2 (hour before) + w3 (two hours before) + w4 (mean of 24 hours = 0), so its error is A (1 + w1 - w2 + w3).
        series, store, hr = world(NOW_Q; D=QUIET); now = NOW_Q; qh = [round(Int, (h - T0) / Hour(1)) for h in keys(store.values)]; qv = [v[1] for v in values(store.values)]
        qa = [(now - 60.0 * h) for h in qh]; names = CORE; st = N.State(PAR, now, names, [series[s] for s in names], zeros(length(series["HON"])), qh, qv, qa)
        N.offset_curves!(st); S = N.stations_in_use(st); @test length(S) == length(CORE)
        # factor of the limit of sudden changes: one for all core stations, larger for fewer, no limit for two stations or one
        @test N.limit_factor(st, S) ≈ 1 atol = 1e-6; @test 1 < N.limit_factor(st, S[1:3]) <= 4 && N.limit_factor(st, S[1:2]) == Inf && N.limit_factor(st, S[1:1]; few=4.0) == 4
        W = N.weights(PAR, st.set[S]); wave(A) = [A * (-1)^i for i in 1:st.n]; ns = length(st.set)
        put!(A, B; shift=0.0) = for i in 1:st.n
            st.U[ns+1, i] = st.ref[i] - A * (-1)^i - shift; k = N.combine(W, ones(length(S)), N.ut_hour(st, i))
            for s in S; st.U[s, i] = (st.ref[i] - B * (-1)^i) / k; end
        end
        c4, cs = N.innovation_weights(PAR, 1, "d4"), N.innovation_weights(PAR, 1, "dst"); f(c) = 1 + c[1] - c[2] + c[3]
        for (A, B) in ((1.0, 1.0), (1.0, 2.0), (3.0, 1.0))
            put!(A, B); v4, vs = (A * f(c4))^2, (B * f(cs))^2; @test N.dst4_share(st) ≈ vs^2 / (vs^2 + v4^2) atol = 1e-9
        end
        put!(1.0, 1.0); st.U[ns+1, st.newest-4:end] .= NaN; st.U[ns+1, 1:st.newest-24] .= NaN; a = N.dst4_share(st); @test 0 < a < 1
        put!(0.0, 0.0); for i in 1:st.n; st.U[ns+1, i] = st.ref[i]; end; b = N.dst4_share(st); @test 0 <= b <= 1            # (nearly) no error at all: still a number
        st.U[ns+1, :] .= NaN; @test N.dst4_share(st) == 0.5                          # nothing to compare
        st.U[1:ns, :] .= NaN; @test N.dst4_share(st) == 1.0                          # no station
        # limiting cases: exact stations and a Dst4 that has shifted by 9 nT nine hours ago; exact Dst4 and stations with errors of several nT
        truth = hour_mean(QUIET, hr - 1); shifted = [t <= now - 16 ? QUIET(t) + (t > now - 540 ? 9.0 : 0.0) : NaN for t in 0:floor(Int, now)]
        none, _ = issue(now; D=QUIET); x, _ = issue(now; D=QUIET, dst4=shifted); @test isfinite(x.dst4_age) && abs(x.last.value - none.last.value) < 1 && abs(x.last.value - truth) < 1.5
        rng = MersenneTwister(11); rough = Dict(s => v .+ [7sin(2pi * t / (60 * (3.1 + k)) + 6.28r) for t in 0:length(v)-1] for (k, r, (s, v)) in zip(0.1:0.37:9, rand(rng, 9), sort(collect(series); by=first)))
        good = [t <= now - 16 ? QUIET(t) : NaN for t in 0:floor(Int, now)]; run(d) = nowcast(PAR, T0 + Millisecond(round(Int, 60000now)), T0, rough, store; dst4=d)
        y, z = run(good), run(nothing); @test abs(z.last.value - truth) > 1.5 && abs(y.last.value - truth) < 0.7 * abs(z.last.value - truth)
    end
    @testset "faulty quick-look values" begin
        # the newest three final values are 40 nT too low: limit of a sudden change 6 nT + 10 % of the shown value; the rest is a conflict and widens the range
        now = T0 + Millisecond(round(Int, 60000NOW_Q)); series, store, hr = world(NOW_Q; D=QUIET); a = nowcast(PAR, now, T0, series, store); @test a.conflict == 0
        wrong = QuickLookStore(copy(store.values)); H = sort([h for h in keys(store.values) if (now - h) >= Minute(125)])[end-2:end]
        for h in H; wrong.values[h] = (store.values[h][1] - 40, store.values[h][2]); end
        b = nowcast(PAR, now, T0, series, wrong); shown = [wrong.values[h][1] for h in H]; @test b.conflict ≈ maximum(40 .- (6 .+ 0.1abs.(shown))) atol = 1.5
        @test b.last.half90 > sqrt(0.5) * b.conflict && abs(b.last.value - a.last.value) < 6 + 0.1 * 55 && N.lower(b.last) < a.last.value < N.upper(b.last)
        # the update 90 to 125 minutes after the start of an hour moves this hour by at most 1.5 nT and the next one by 0.9 of it; a younger value does not count
        for (minute, first_, second_) in ((40.5, 1.5, 1.35), (10.5, 0.0, 0.0))
            k = 26 * 1440 + 13 * 60; u = T0 + Millisecond(round(Int, 60000(k + minute))); x, q, _ = world(k + minute; D=QUIET); h = T0 + Minute(k - 60); delete!(q.values, h); delete!(q.values, h + Hour(1))
            p = nowcast(PAR, u, T0, x, q); q.values[h] = (round(p.last.value) + 10, u); r = nowcast(PAR, u, T0, x, q); d = r.index_dst .- p.index_dst
            @test r.last.value - p.last.value ≈ first_ atol = 1e-6
            @test all(abs.(filter(isfinite, d[1:60]) .- first_) .< 1e-6) && all(abs.(filter(isfinite, d[61:end]) .- second_) .< 1e-6) && any(isfinite, d[61:end])
        end
        # faults of many hours, as on 30 June 2020 (27 nT too low for 25 hours).  Up to 24 hours only the limit counts; then the first day of the fault is also in the
        # offset curves, with the share 1 - exp(-1/5) of an exponential mean over 5 days
        hours = sort([h for h in keys(store.values) if (now - h) >= Minute(125)])
        for (L, extra) in ((18, 0.0), (25, 27 * (1 - exp(-1 / 5))))
            long = QuickLookStore(copy(store.values)); for h in hours[end-L+1:end]; long.values[h] = (store.values[h][1] - 27, store.values[h][2]); end
            limit = 6 + 0.1 * maximum(abs(long.values[h][1]) for h in hours[end-L+1:end])
            c = nowcast(PAR, now, T0, series, long); @test 0 < a.last.value - c.last.value < limit + extra && c.conflict > 27 - limit - extra - 1 && N.lower(c.last) < a.last.value < N.upper(c.last)      # 1 nT: rounding of the shown values
        end
        # one absurd value: the estimate moves by at most 6 + 0.1 (own value + 50), the conflict stops at 30 nT
        absurd = QuickLookStore(copy(store.values)); absurd.values[hours[end]] = (-500.0, store.values[hours[end]][2])
        d = nowcast(PAR, now, T0, series, absurd); @test d.conflict == 30 && abs(d.last.value - a.last.value) < 6 + 0.1 * (20 + 50) && 30 * sqrt(0.5) < d.last.sd < 30
    end
    @testset "late or missing minutes" begin
        m0 = 26 * 1440 + 13 * 60; now = m0 + 12.5; t(x) = T0 + Millisecond(round(Int, 60000x)); series, store, hr = world(now; D=QUIET); a = nowcast(PAR, t(now), T0, series, store); truth = hour_mean(QUIET, hr - 1)
        cut(k) = Dict(s => [i <= k ? v : NaN for (i, v) in zip(0:length(x)-1, x)] for (s, x) in series)
        b = nowcast(PAR, t(now), T0, cut(m0 - 25), store); @test b.status == "ok" && b.newest_minute == m0 - 25        # only 36 minutes of the last finished hour
        @test b.last.value ≈ truth atol = 2
        @test b.last.half90 > 1.2a.last.half90 && b.running.half90 > a.running.half90
        @test b.running.value ≈ hour_mean(QUIET, hr) atol = 4
        @test nowcast(PAR, t(now), T0, cut(m0 - 33), store).status == "no stations"                                    # newest minute more than 45 minutes old
        hole = Dict(s => [m0 - 50 <= i < m0 - 20 ? NaN : v for (i, v) in zip(0:length(x)-1, x)] for (s, x) in series)
        c = nowcast(PAR, t(now), T0, hole, store); @test c.last.value ≈ truth atol = 1.2; @test c.last.half90 > a.last.half90
        @test c.running.value ≈ a.running.value atol = 0.5
        # invariance: what is said at 12:12 about the hour from 11:00 on with minutes up to 11:35 is what was said about it as the running hour at 11:37 with the same minutes
        n0 = 26 * 1440 + 12 * 60; ss, _, _ = world(n0 + 12.5; D=STORM); _, qs, _ = world(n0 - 22.5; D=STORM); same = Dict(s => [i <= n0 - 25 ? v : NaN for (i, v) in zip(0:length(x)-1, x)] for (s, x) in ss)
        early, late = nowcast(PAR, t(n0 - 22.5), T0, same, qs), nowcast(PAR, t(n0 + 12.5), T0, same, qs); @test early.hour + 1 == late.hour
        @test late.last.value ≈ early.running.value atol = 0.05
        @test late.last.half90 ≈ early.running.half90 atol = 0.05
        # 53 of 60 minutes seen: the last value stands for the other seven; in the main phase (-20 nT per hour) this costs 7/60 * 20 * 4/60 = 0.16 nT
        ss, qs, _ = world(n0 + 2.5; D=STORM); some = Dict(s => [i <= n0 - 8 ? v : NaN for (i, v) in zip(0:length(x)-1, x)] for (s, x) in ss)
        full_, held = nowcast(PAR, t(n0 + 2.5), T0, ss, qs), nowcast(PAR, t(n0 + 2.5), T0, some, qs); @test full_.last.value < -60; @test held.last.value ≈ full_.last.value atol = 1
        # by hand: the variance of an hour that nothing has been seen of grows by 1/60 for every minute of delay beyond 15: 14 minutes -> 1, 39 minutes -> 1 + 24/60
        q0 = world(m0 + 2.5; D=QUIET)[2]; p, q = nowcast(PAR, t(m0 + 2.5), T0, cut(m0 - 15), q0), nowcast(PAR, t(m0 + 2.5), T0, cut(m0 - 40), q0); @test q.running.sd / p.running.sd ≈ sqrt(1 + 24 / 60) atol = 0.05
        # two stations, one of them with a baseline step of 1181 nT three days before (as San Juan on 24 February 2021)
        two = Dict("SJG" => [x + (i >= m0 - 4320 ? 1181.0 : 0.0) for (i, x) in zip(0:length(series["SJG"])-1, series["SJG"])], "TUC" => series["TUC"])
        d = nowcast(PAR, t(now), T0, two, store); @test haskey(d.steps, "SJG") && !haskey(d.steps, "TUC")
        @test d.last.value ≈ truth atol = 6
    end
    @testset "damaged inputs" begin
        rng = MersenneTwister(5); now = NOW_S; series, store, hr = world(now; D=STORM); n = length(series["HON"]); d4 = [t <= now - 16 ? STORM(t) : NaN for t in 0:n-1]
        function spoil(x)
            y = copy(x); r = (a = rand(rng, 1:n); a:min(n, a + rand(rng, (3, 600, n)))); k = rand(rng, 1:7)
            k == 1 ? (y[r] .= NaN) : k == 2 ? (y[r] .= 99999.0) : k == 3 ? (y[r] .= Inf) : k == 4 ? (y[r] .+= 1000randn(rng)) : k == 5 ? (y[r] .= y[1]) : k == 6 ? (y[r] .*= -1) : (y[r] .+= 300 .* randn(rng, length(r)))
            return y
        end
        for trial in 1:60
            x = Dict(s => rand(rng) < 0.4 ? spoil(v) : v for (s, v) in series if rand(rng) < 0.85); q = QuickLookStore(copy(store.values)); for h in keys(store.values); rand(rng) < 0.03 && (q.values[h] = (rand(rng, (-500.0, 0.0, 300.0)), q.values[h][2])); end
            r = nowcast(PAR, T0 + Millisecond(round(Int, 60000now)), T0, x, q; dst4=rand(rng, (nothing, d4, spoil(d4))))
            numbers = (r.last.value, r.last.sd, r.last.half90, r.running.value, r.running.sd, r.running.half90)
            (r.status == "ok" ? all(isfinite, numbers) && r.last.half90 > 0 && r.running.half90 > 0 : r.status == "no stations" && all(isnan, numbers)) || (println("trial ", trial, " ", r.status, " ", numbers); global DAMAGED = true)
        end
        @test !@isdefined(DAMAGED)
    end
    @testset "invariances" begin
        now = T0 + Millisecond(round(Int, 60000NOW_S)); series, store, hr = world(NOW_S; D=STORM); a = nowcast(PAR, now, T0, series, store)
        moved = copy(series); moved["SJG"] = series["SJG"] .+ 750.0                 # another baseline of one station
        b = nowcast(PAR, now, T0, moved, store); @test b.last.value ≈ a.last.value atol = 1e-6
        @test b.running.value ≈ a.running.value atol = 1e-6
        higher = QuickLookStore(Dict(h => (v[1] + 12, v[2]) for (h, v) in store.values))     # another zero level of the quick-look values
        c = nowcast(PAR, now, T0, series, higher); @test c.last.value - a.last.value ≈ 12 atol = 1.5
        late = Dict(s => [x; fill(1e4, 60)] for (s, x) in series)                   # minutes after the issue must not matter
        d = nowcast(PAR, now, T0, late, store); @test d.last.value == a.last.value && d.running.value == a.running.value
        broken = copy(series); x = copy(series["HYB"]); x[end-200:end] .-= 400.0; broken["HYB"] = x
        e = nowcast(PAR, now, T0, broken, store); @test e.last.value ≈ a.last.value atol = 4
        @test !("HYB" in e.stations)
    end
    @testset "zero level of the quick-look version" begin
        kp = fill(3.0, 8, 25); for (d, v) in zip((4, 9, 13, 20, 24), (0.1, 0.2, 0.3, 0.4, 0.5)); kp[:, d] .= v; end; kp[3, 7] = NaN
        @test sort(quietest_days(kp)) == [4, 9, 13, 20, 24]
        D = t -> 0.0; now = T0 + Millisecond(round(Int, 60000NOW_Q)); series, store, hr = world(NOW_Q; D)       # no ring current at all ...
        shifted = QuickLookStore(Dict(h => (v[1] + 10 + 4cos(2pi * (hour(h) + 0.5) / 24), v[2]) for (h, v) in store.values))    # ... and a wrong zero level
        z = zero_level(PAR, now, T0, series, shifted, Date(T0) .+ Day.([5, 9, 13, 20, 24]); scaled=false)
        @test maximum(abs(z[u] - (10 + 4cos(2pi * (u - 0.5) / 24))) for u in 1:24) < 1.0
        w = zero_level(PAR, now, T0, series, shifted, Date(T0) .+ Day.([5, 9, 13, 20, 24])); @test sum(w) / 24 ≈ 0.8 * sum(z) / 24
        @test all(isnan, zero_level(PAR, now, T0, series, shifted, [Date(T0) + Day(5)]))                       # one day is not enough
    end
    @testset "quick-look feed" begin
        s = QuickLookStore(); h = T0 .+ Hour.(0:5); update!(s, T0 + Hour(12), h, [1.0, 2, 3, 4, 5, 6])      # newest hour 05:00, received 12:00: stuck feed
        @test s.values[T0+Hour(5)][2] == T0 + Hour(5) + Minute(95)                 # treated as seen 95 minutes after 05:00
        update!(s, T0 + Hour(13), T0 .+ Hour.(5:12), fill(-7.0, 8)); @test s.values[T0+Hour(5)] == (-7.0, T0 + Hour(13)) && s.values[T0+Hour(4)][1] == 5.0
        update!(s, T0 + Hour(14), [T0 + Hour(12)], [9999.0]); @test s.values[T0+Hour(12)][1] == -7.0        # fill value
    end
    # ---- damaged inputs, few stations ----------------------------------------------------------------------------------------------------
    at_(now) = T0 + Millisecond(round(Int, 60000now)); three = ["HON", "SJG", "GUA"]; said(r, text) = any(contains(text), r.notes)
    final_hours(store, now) = sort([h for h in keys(store.values) if at_(now) - h >= Minute(125)])
    with_values(store, pairs...) = (q = QuickLookStore(copy(store.values)); for (h, v) in pairs; q.values[h] = (v, haskey(store.values, h) ? store.values[h][2] : h + Hour(3)); end; q)
    without_hours(store, hours) = QuickLookStore(Dict(h => v for (h, v) in store.values if !(h in hours)))
    same(a, b) = a.last == b.last && a.running == b.running && a.status == b.status
    @testset "quick-look values that cannot be right" begin
        good, bad = [0.0, -50.0, 200.0, -2000.0], [200.5, 999.0, 9999.0, 99999.0, -999.0, -2000.5, -9999.0, NaN, Inf, -Inf, missing]
        @test all(N.plausible, good) && !any(N.plausible, bad)
        s = QuickLookStore(); update!(s, T0 + Hour(20), T0 .+ Hour.(0:length(bad)), [-7.0; bad]); @test collect(keys(s.values)) == [T0]
        # a caller that writes into the store itself: such values are left out, as if they had not come
        for (now, D) in ((NOW_Q, QUIET), (NOW_S, STORM)), names in (CORE, three)
            series, store, _ = world(now; D, names); H = final_hours(store, now)[end-9:end]; run(q) = nowcast(PAR, at_(now), T0, series, q)
            @test same(run(with_values(store, (H .=> collect(skipmissing(bad)))...)), run(without_hours(store, H)))
        end
        # by hand: five values of about -10 nT shown as -90 nT: farther from all stations and from the value before than 35 + 0.35 * 90 = 66 nT
        for names in (CORE, three, ["HON", "SJG"], ["GUA"])
            series, store, hr = world(NOW_Q; D=QUIET, names); H = final_hours(store, NOW_Q); a = nowcast(PAR, at_(NOW_Q), T0, series, store); truth = hour_mean(QUIET, hr - 1)
            b = nowcast(PAR, at_(NOW_Q), T0, series, with_values(store, (H[end-4:end] .=> [store.values[h][1] - 80 for h in H[end-4:end]])...))
            @test b.status == "ok" && abs(b.last.value - truth) < 4 && b.conflict == 30 && b.last.half90 > 30 && said(b, "refused") && !said(a, "refused") && a.conflict == 0 && b.quicklook_gap == a.quicklook_gap + 5
        end
        # a storm that the values and all stations show is no fault, whatever its size
        big = t -> ring(t) + (t > 26 * 1440 + 420 ? -4.0 * min(t - 26 * 1440 - 420, 120) : 0.0); series, store, hr = world(NOW_S; D=big, names=["HON", "SJG"]); r = nowcast(PAR, at_(NOW_S), T0, series, store)
        @test !said(r, "refused") && isapprox(r.last.value, hour_mean(big, hr - 1); atol=30)
        # all values of 25 days 70 nT too high: no quiet level of the index is that high
        lively = t -> ring(t) + 4sin(2pi * t / 310); series, store, _ = world(NOW_Q; D=lively); up(z) = nowcast(PAR, at_(NOW_Q), T0, series, QuickLookStore(Dict(h => (v[1] + z, v[2]) for (h, v) in store.values)))
        @test up(70).status == "no quick-look value" && up(-70).status == "no quick-look value" && said(up(70), "level") && isapprox(up(20).last.value - up(0).last.value, 20; atol=1)
        # 300 of 600 values are there: the level is still looked at
        half(z) = nowcast(PAR, at_(NOW_Q), T0, series, QuickLookStore(Dict(h => (v[1] + z, v[2]) for (h, v) in store.values if h >= T0 + Hour(330)))); @test half(70).status == "no quick-look value" && half(0).status == "ok"
        # a feed in which every fourth value is impossible is broken: the rest is not believed either; a few impossible values are only left out
        spoilt(k) = nowcast(PAR, at_(NOW_Q), T0, series, with_values(store, (h => 999.0 for (i, h) in enumerate(sort(collect(keys(store.values)))) if i % k == 0)...))
        @test spoilt(3).status == "no quick-look value" && said(spoilt(3), "too many") && spoilt(10).status == "ok" && isapprox(spoilt(10).last.value, up(0).last.value; atol=1)
    end
    @testset "wrong blocks of quick-look values" begin
        for (names, n, z) in ((CORE, 30, -80.0), (CORE, 60, 90.0), (["HON"; three[2:3]; "TUC"], 40, -80.0), (three, 50, 120.0), (["HON", "SJG"], 45, 90.0))       # hours, nT
            series, store, hr = world(NOW_Q; D=QUIET, names); H = final_hours(store, NOW_Q); r = nowcast(PAR, at_(NOW_Q), T0, series, with_values(store, (H[end-n+1:end] .=> [store.values[h][1] + z for h in H[end-n+1:end]])...))
            @test r.status != "ok" || abs(r.last.value - hour_mean(QUIET, hr - 1)) < 60 || r.last.half90 > 30
            length(names) >= 4 && @test r.status == "ok" && abs(r.last.value - hour_mean(QUIET, hr - 1)) < 8 && said(r, "$n quick-look values refused")
        end
        series, store, hr = world(NOW_Q; D=QUIET, names=["HON", "TUC"]); H = final_hours(store, NOW_Q); r = nowcast(PAR, at_(NOW_Q), T0, series, with_values(store, (H[end-29:end] .=> -73.0)...))
        @test r.status == "ok" && abs(r.last.value - hour_mean(QUIET, hr - 1)) < 12 && said(r, "one and the same")                                          # a feed that repeats one value
    end
    @testset "times that cannot be right" begin
        s = QuickLookStore(); H = T0 .+ Hour.(11:13); update!(s, T0 + Hour(14), H, [-30.0, -40.0, -50.0]); update!(s, T0 + Hour(13), H[1:2], [-90.0, -90.0]); @test [s.values[h][1] for h in H] == [-30, -40, -50]     # an older response after a newer one
        update!(s, T0 + Hour(14), T0 .+ Hour.(15:18), fill(-80.0, 4)); @test sort(collect(keys(s.values))) == H                                      # hours later than their reception
        for names in (CORE, three)
            series, store, hr = world(NOW_S; D=STORM, names); H = final_hours(store, NOW_S); at_issue(x, q) = nowcast(PAR, at_(NOW_S), T0, x, q); a = at_issue(series, store); now = at_(NOW_S)
            q = QuickLookStore(copy(store.values)); q.values[H[end]] = (-300.0, now + Minute(3)); q.values[T0+Hour(hr + 1)] = (-300.0, now); q.values[T0+Hour(hr)] = (-300.0, T0 + Hour(hr) - Minute(5))
            @test same(at_issue(series, q), at_issue(series, without_hours(store, [H[end], T0 + Hour(hr)])))                       # received after the issue, later than the issue, received before the hour
            long = Dict(s => [x; fill(20100.0, 90)] for (s, x) in series); r = at_issue(long, store); @test same(r, a) && said(r, "later than the time of issue") && !said(a, "later than the time of issue")
            short = copy(series); short["SJG"] = series["SJG"][1:end-300]; r = at_issue(short, store); @test "SJG" in a.stations && !("SJG" in r.stations) && isapprox(r.last.value, hour_mean(STORM, hr - 1); atol=10)
            @test at_issue(Dict(s => x[1:end-60] for (s, x) in series), store).status == "no stations"
        end
        # by hand, core routine: a value counts from the 125th minute after the beginning of its hour on; ages of 0 or less, or beyond the time of issue, are impossible
        series, store, hr = world(NOW_S; D=STORM); names = CORE; x = [clean_station(series[s]) for s in names]; qh = collect(0:hr-4); qv = [hour_mean(STORM, h) for h in qh]; qa = [NOW_S - 60h for h in qh]
        gap(age) = nowcast(PAR, NOW_S, names, x, nothing, [qh; hr - 3], [qv; -80.0], [qa; age]).quicklook_gap; @test [gap(a) for a in (124.0, 125.0, 0.0, -10.0, NaN, NOW_S - 60(hr - 3) + 30, 1e9)] == [3, 2, 3, 3, 3, 3, 3]
        # several storms in the history: arrays that are shifted against the clock, of the wrong sign or unit do not fit the quick-look values
        ACTIVE = t -> ring(t) + sum(t > 1440d + 300 ? -80 * min((t - 1440d - 300) / 240, exp(-(t - 1440d - 540) / 700)) : 0.0 for d in (4, 9, 15, 21)); now = NOW_Q
        series, store, hr = world(now; D=ACTIVE, names=[three; "TUC"]); run(x, q=store) = nowcast(PAR, at_(now), T0, x, q); a = run(series); truth = hour_mean(ACTIVE, hr - 1); @test !said(a, "history") && isapprox(a.last.value, truth; atol=3)
        moved(x, k) = [1 <= i - k <= length(x) ? x[i-k] : NaN for i in eachindex(x)]
        for f in (x -> moved(x, 420), x -> moved(x, -300), x -> 40000 .- x, x -> 10 .* x)
            y = copy(series); y["GUA"] = f(series["GUA"]); r = run(y); @test said(r, "history") && !("GUA" in r.stations) && isapprox(r.last.value, truth; atol=4)
            r = run(Dict(s => f(x) for (s, x) in series)); @test r.status == "no stations" && said(r, "all stations")
        end
        for f in (0.1, 0.5, 2.0); r = run(series, QuickLookStore(Dict(h => (f * v[1], v[2]) for (h, v) in store.values))); @test r.status == "no stations" && said(r, "history"); end        # a tenth, half and twice the values
        late = QuickLookStore(Dict(h + Hour(5) => (v[1], v[2]) for (h, v) in store.values if h + Hour(5) < at_(now) - Hour(1))); r = run(series, late); @test r.status == "no stations" && said(r, "history")   # wrong labels of the hours
    end
    @testset "arriving wind" begin
        feed(; vb=8.0, sp=3.0, last=NOW_S + 40, wave=0.2) = (t = collect(NOW_S-600:5.0:last); (t, fill(vb, length(t)), sp .+ wave .* sin.(t ./ 30)))
        for names in (CORE, three)
            series, store, hr = world(NOW_S; D=STORM, names); run(w) = nowcast(PAR, at_(NOW_S), T0, series, store; wind=w); none, fresh = run(nothing), run(feed())
            @test fresh.wind && !none.wind && fresh.running.value < none.running.value && !said(fresh, "wind") && !said(none, "wind")
            for w in (feed(; last=NOW_S - 45), feed(; vb=100.0), feed(; sp=30.0), feed(; wave=0.0), feed(; vb=-3.0), feed(; vb=NaN), feed(; sp=Inf), (Float64[], Float64[], Float64[]))
                r = run(w); @test !r.wind && same(r, none) && said(r, "wind not used")
            end
            w = feed(); hole = deepcopy(w); k = length(w[1]) - 6; hole[2][k] = 5000.0; less = map(x -> deleteat!(copy(x), k), w); @test same(run(hole), run(less)) && run(hole).wind       # one absurd value: only this one is left out
        end
        # expectation, closed form for a constant wind: dx/dt = Q - x / tau from the centre of the newest final hour on, Q = -4.4 (VBs - 0.49), tau = 2.40 exp(9.74 / (4.69 + VBs)), x = Dst - 7.26 sqrt(P) + 11
        series, store, hr = world(NOW_S; D=STORM, names=three); now, nm, x, d4, qh, qv, qa = N.plain_input(at_(NOW_S), T0, series, store, nothing); st = N.State(PAR, now, nm, x, d4, qh, qv, qa); t0 = 60hr - 300; b = 60hr + 60
        for (vb, sp) in ((6.0, 2.0), (0.0, 1.2))
            e = N.expected(st, feed(; vb, sp, wave=0.0, last=b + 0.0), t0, b); m = 60(st.lo + st.newest - 1) + 30; Q, tau = vb > 0.49 ? -4.4(vb - 0.49) : 0.0, 2.40exp(9.74 / (4.69 + vb)); x0 = st.ref[st.newest] - 7.26sp + 11
            @test all(abs(e[t-t0+1] - (Q * tau + (x0 - Q * tau) * exp(-(t - m) / 60 / tau) + 7.26sp - 11)) < 0.2 for t in m:b-1) && e[m-60-t0+1] ≈ st.ref[st.newest-1]
        end
        still = N.expected(st, nothing, t0, b); @test still[end] > still[60*(st.lo + st.newest - 1)+30-t0+1] && all(isfinite, still)                    # without wind the disturbance decays
    end
    @testset "quick-look values against the stations: parts, by hand" begin
        c = N.contradicted
        @test !c([NaN, NaN], -20.0, -18.0) && !c([80.0], -20.0, -18.0) && c([80.0], -100.0, -10.0)       # one station: 35 + 0.35 * 100 = 70 nT, from the station and from the value before
        @test !c([69.0], -100.0, -10.0) && !c([80.0], -100.0, -31.0) && !c([80.0, 60.0], -100.0, -10.0) && c([80.0, 75.0], -100.0, -10.0) && !c([80.0, -80.0], -100.0, -10.0)
        @test !c([144.0, 150.0], -100.0, -90.0) && c([146.0, 150.0], -100.0, -90.0) && !c([146.0, -150.0], -100.0, -90.0)                               # two without that: 45 + 100
        @test !c([59.0, 70.0, 80.0], -100.0, -90.0) && c([61.0, 70.0, 80.0], -100.0, -90.0) && c([-61.0, -70.0, -80.0], -100.0, -90.0)                 # three: 30 + 30
        @test c([46.0, 47.0, 48.0, 49.0], -100.0, -90.0) && !c([44.0, 47.0, 48.0, 49.0], -100.0, -90.0)                                                 # four: 25 + 20
        @test c([46.0, 47.0, 48.0, 49.0, 0.0, -60.0, 23.0], -100.0, -90.0) && !c([46.0, 47.0, 48.0, 0.0, 0.0, -60.0, 10.0], -100.0, -90.0)               # four of seven, three of seven
        # two others within half of the limit of 45 nT confirm the value, whatever the rest says
        @test !c([46.0, 47.0, 48.0, 49.0, 0.0, -60.0, 22.0], -100.0, -90.0) && N.confirmed([146.0, 0.0, -22.0], -100.0) && !N.confirmed([146.0, 0.0, -23.0, NaN], -100.0)
        # a limit that grows with the largest distance among the others. Whoever falls below it joins them and raises it further
        b = N.beyond_scatter; @test b([100.0, 10.0, -20.0], Bool[1, 0, 0], 70.0) == [1, 0, 0] && !any(b([100.0, 10.0, -40.0], Bool[1, 0, 0], 70.0))                       # 70 + 20 and 70 + 40
        @test b([200.0, 100.0, -40.0, NaN], Bool[1, 1, 0, 0], 70.0) == [1, 0, 0, 0] && !any(b([-160.0, 100.0, -40.0], Bool[1, 1, 0], 70.0)) && b([100.0, -90.0], Bool[1, 1], 70.0) == [1, 1]        # 110, then 170; nobody is left
        # four of seven are wrong: farther than 45 + 22 nT on the same side, and two others confirm the value
        m = N.refuted_majority; four_ = [68.0, 69.0, 70.0, 71.0, 0.0, -20.0, 22.0]; @test m(four_, -100.0) == [1, 1, 1, 1, 0, 0, 0] && m(-four_, -100.0) == [1, 1, 1, 1, 0, 0, 0]
        @test !any(m([66.0, 69.0, 70.0, 71.0, 0.0, -20.0, 22.0], -100.0)) && !any(m([168.0, 169.0, 170.0, 171.0, 0.0, -60.0, 23.0], -100.0))                              # one of the four within the scatter; only one confirms
        @test !any(m([44.0, 147.0, 148.0, 149.0, 0.0, 10.0, 5.0], -100.0)) && !any(m([146.0, 147.0, -148.0, -149.0, 0.0, 10.0, 5.0], -100.0))                             # three of seven, two on each side
        @test m([51.0, 52.0, 53.0, 0.0, 5.0, NaN], -100.0) == [1, 1, 1, 0, 0, 0] && !any(m([49.0, 52.0, 53.0, 0.0, 5.0, NaN], -100.0)) && !any(m([146.0, 147.0, 0.0, 5.0, NaN], -100.0)) && !any(m([146.0, 147.0, 148.0, 0.0], -100.0)) && !any(m(fill(NaN, 3), -100.0))        # three of five; without a majority nobody
        x = -20.0 .+ mod.(1:40, 3); x[11:21] .= -30.0; y = N.drop_stuck!(copy(x), N.VALUE_SAME); @test isequal(x, y); x[11:22] .= -30.0; y = N.drop_stuck!(copy(x), N.VALUE_SAME); @test findall(isnan, y) == 12:22          # twelve equal hours
    end
    @testset "who is at fault: parts, by hand" begin
        lon = [0.0, 45.0, 180.0, 230.0, 300.0]; five, four = [-10.0, -12.0, -8.0, 150.0, -11.0], [-10.0, -12.0, -8.0, 150.0, NaN]; fourth = [false, false, false, true, false]
        @test N.judged(five, lon) == fourth == N.unsupported(four, lon) && N.judged(four, lon) == falses(5)                     # five stations judge by majority, four do not
        x = [20000 + 0.1k for k in 1:300]; x[51:80] .= x[51]; y = N.drop_stuck!(copy(x)); @test findall(isnan, y) == 52:80            # 30 equal minutes: only the first is kept
        x[80] = 1.0; @test !any(isnan, N.drop_stuck!(copy(x)))                                                                    # 29
        whole = [20000.0 + k for k in 1:300]; whole[51:169] .= 7.0; @test !any(isnan, N.drop_stuck!(copy(whole))); whole[170] = 7.0; @test count(isnan, N.drop_stuck!(whole)) == 119      # whole nT: 120
        rng = MersenneTwister(3)
        for n in (12, 40, 90), first_ in (1, 9)                                                                                  # best division into two levels, by trying all
            d = [randn(rng, n ÷ 2); 2 .+ randn(rng, n - n ÷ 2)]; cost(i) = sum(abs2, d[1:i-1] .- sum(d[1:i-1]) / (i - 1)) + sum(abs2, d[i:end] .- sum(d[i:end]) / (n - i + 1)); I = max(first_, 4):n; @test N.split_point(d, first_) == I[argmin(cost.(I))]
        end
        # evidence: a sudden change speaks for a fault, a storm that wind and first quick-look values expect speaks against it, large changes are common in storms
        e(; peak=-120.0, jump=-10.0, storm=60.0, w=NTuple{4,Float64}[]) = N.evidence(peak, jump, storm, w); f = N.FAULT
        @test e() ≈ f.rate + f.size * log(120 / (f.quiet + 60f.storm)) + f.sharp * log(1 + 10 / f.jump) && e(; peak=120.0, jump=10.0) == e()
        @test e(; jump=-120.0) > e() + 2 && e(; peak=-15.0) < e() - 2 && e(; storm=200.0) < e() - 1
        @test e(; w=[(-100.0, -110.0, -10.0, 20.0)]) < e() - 2 && e(; w=[(-12.0, -110.0, -10.0, 20.0)]) > e() + 2 && e(; w=[(NaN, -110.0, -10.0, 20.0)]) == e()
        @test e(; w=[(-100.0, -100.0, -60.0, 20.0)]) - e() ≈ -2.5log(1 + 2.0^2 / 4)
        # share of the expectation, by hand: three stations (relative variance 4), no wind, one hour after the value: 4 / (4 + 18.5), half of it when the stations are
        # 37 nT lower; six hours after the value the variance of the expectation has doubled
        series, store, hr = world(NOW_Q; D=QUIET, names=three); now, nm, x, d4, qh, qv, qa = N.plain_input(at_(NOW_Q), T0, series, store, nothing); st = N.State(PAR, now, nm, x, d4, qh, qv, qa); t = 60(st.lo + st.newest - 1) + 90
        a = N.TRUST_STILL; @test N.expected_share(st, t, 4.0, false, -5.0) ≈ 4 / (4 + a) && N.expected_share(st, t, 4.0, false, N.TRUST_BELOW) ≈ 2 / (4 + a)
        @test N.expected_share(st, t + 300, 4.0, false, 0.0) ≈ 4 / (4 + 2a) && N.expected_share(st, t, 4.0, true, 0.0) > N.expected_share(st, t, 4.0, false, 0.0)
    end
    @testset "few stations: a storm that one station sees, a fault, and what cannot be told apart" begin
        extra(series, s, z) = (y = copy(series); y[s] = series[s] .+ [cosd(lat(s)) * z(t) for t in 0:length(series[s])-1]; y); rng = MersenneTwister(8)
        now = NOW_Q; hr = floor(Int, now / 60); truth = hour_mean(QUIET, hr - 1); wind(vb) = (t = collect(now-600:5.0:now+30); (t, fill(vb, length(t)), 3 .+ 0.2 .* sin.(t ./ 30)))
        noisy(z) = (k = 0.0; w = [(k = 0.7k + 1.5randn(rng)) for _ in 1:40000]; t -> z(t) == 0 ? 0.0 : z(t) + w[round(Int, t)+1])
        for names in (three, ["HON", "SJG", "TUC"], ["SJG", "GUA"])
            s = "SJG"; series, store, _ = world(now; D=QUIET, names); run(x; w=nothing, d=nothing) = nowcast(PAR, at_(now), T0, x, store; wind=w, dst4=d); clean = run(series)
            alone = extra(series, s, noisy(t -> t > now - 100 ? -2.0 * min(t - now + 100, 70) : 0.0))                                 # sinks by 140 nT within 70 minutes, the others stay quiet
            storm = run(alone; w=wind(14.0)); L = storm.index_dst[findlast(isfinite, storm.index_dst)]; share = length(names) == 2 ? 0.4 : 0.2
            @test storm.status == "ok" && get(storm.faulty, s, 0.0) < 0.3 && L < truth - 140share && storm.expected < -50                 # the wind expects a storm: the station is believed
            both = extra(series, s, noisy(t -> t > now - 100 ? -40.0 - 2.0 * min(t - now + 100, 50) : 0.0))                            # 40 nT at once and 100 nT within 50 minutes: storm or fault?
            for o in names; o == s || (both = extra(both, o, t -> t > now - 100 ? -0.1 * min(t - now + 100, 70) : 0.0)); end                 # the others sink by 7 nT, and nothing expects it
            open_ = run(both); p = get(open_.faulty, s, 0.0); without = run(Dict(o => x for (o, x) in both if o != s))
            @test 0.2 < p < 0.8 && open_.running.value < without.running.value - 10 && open_.running.value > truth - 60 && open_.running.half90 > 4clean.running.half90    # in between, and the range says so
            @test N.upper(open_.running) > without.running.value - 3 && N.lower(open_.running) < without.running.value - 140share + 5
            for size in (-140.0, 140.0, 380.0), length_ in (25, 80, 900)                                                                # the same size within one minute
                r = run(extra(series, s, t -> t > now - length_ ? size : 0.0)); @test !(s in r.stations) && (length_ == 900 ? said(r, "$s is not used") : r.faulty[s] > 0.9 && said(r, "$s is probably at fault"))
                @test abs(r.last.value - truth) < 2 && abs(r.running.value - hour_mean(QUIET, hr)) < 2 && r.last.half90 < 8 && r.running.half90 < (length_ == 25 && size != 380 ? 31 : 15)
            end
            # beginning in the last 15 minutes of the newest compared hour, which it shifts by 35 nT: a quarter of that may be left, and at most 2.5 standard deviations
            for size in (-140.0, 140.0)
                r = run(extra(series, s, t -> t > now - 100 ? size : 0.0)); @test r.faulty[s] > 0.9 && abs(r.last.value - truth) < min(35 / 4, 2.5r.last.sd) && abs(r.running.value - hour_mean(QUIET, hr)) < min(35 / 4, 2.5r.running.sd)
            end
            # Dst4 contains two of these stations: from the beginning of the fault on it is no witness
            d4 = [t <= now - 16 ? QUIET(t) + (t > now - 60 ? 140 / 3.65 : 0.0) : NaN for t in 0:floor(Int, now)]; r = run(extra(series, s, t -> t > now - 60 ? 140.0 : 0.0); d=d4); @test abs(r.running.value - hour_mean(QUIET, hr)) < 8
            # a fault of ten hours that is over leaves the offsets of the following days as they were
            r = run(extra(series, s, t -> now - 1860 < t < now - 1260 ? 160.0 : 0.0)); @test abs(r.last.value - clean.last.value) < 1.5 && isempty(r.faulty)
        end
        # the same storm in all stations: nobody is suspected
        series, store, hs = world(NOW_S; D=STORM, names=three); r = nowcast(PAR, at_(NOW_S), T0, series, store); @test isempty(r.faulty) && isapprox(r.last.value, hour_mean(STORM, hs - 1); atol=6)
        # five or more stations: the majority decides as before
        series, store, _ = world(now; D=QUIET); r = nowcast(PAR, at_(now), T0, extra(series, "HYB", t -> t > now - 100 ? -200.0 : 0.0), store); @test !("HYB" in r.stations) && r.faulty == Dict("HYB" => 1.0) && said(r, "HYB is not used") && abs(r.last.value - truth) < 3
    end
    @testset "a station that a value or the majority has refuted stays out" begin
        four, truth = [three; "TUC"], (hour_mean(QUIET, 26 * 24 + 12), hour_mean(QUIET, 26 * 24 + 13)); series, store, hr = world(NOW_Q; D=QUIET, names=[four; "KAK"]); newest, stop = 60hr - 120, floor(Int, NOW_Q) - 2
        part(names, x=series) = Dict(s => x[s] for s in names); run(x, q=store) = nowcast(PAR, at_(NOW_Q), T0, x, q); near(r, z=1.0) = abs(r.last.value - truth[1]) < z && abs(r.running.value - truth[2]) < z
        jump(x, s, z; from, to=Inf) = (y = copy(x); y[s] = [v + (from <= t < to ? z : 0.0) for (t, v) in zip(0:length(y[s])-1, y[s])]; y)
        rests(x, q=store) = (st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, x, q, nothing)...); [PAR.stations[i] for (i, r) in zip(st.set, st.rest) if r])
        # four stations, one jumps in the newest hour with a final value (11:00 to 12:00): it rests, and the three others count as if they were alone, whatever the size
        for (s, z, from) in (("TUC", 150.0, 10), ("SJG", 70.0, 10), ("SJG", -70.0, 5), ("GUA", -150.0, 40))
            x = jump(part(four), s, z; from=newest + from); r, alone = run(x), run(part(filter(!=(s), four)))
            @test rests(x) == [s] && r.faulty == Dict(s => 1.0) && !(s in r.stations) && near(r) && r.last.half90 < 1.1alone.last.half90 && r.running.half90 < 1.1alone.running.half90
        end
        x = jump(jump(part(four), "TUC", 150.0; from=newest + 5), "GUA", -130.0; from=newest + 5); r = run(x); @test sort(rests(x)) == ["GUA", "TUC"] && r.stations == ["HON", "SJG"] && near(r)      # two of them
        @test isempty(rests(part(four))) && isempty(rests(jump(part(four), "TUC", 150.0; from=newest - 200, to=newest - 5)))                                  # no fault; a fault that is over: the newest value confirms the station
        @test isempty(rests(jump(series, "HYB" in keys(series) ? "HYB" : "KAK", 150.0; from=newest + 10)) ∩ four)                                            # the others never rest
        H = final_hours(store, NOW_Q); low = with_values(store, H[end] => store.values[H[end]][1] - 90); @test isempty(rests(part(four), low))                  # all stations contradict the value: the value is wrong
        v = [-10.0, -12.0, 150.0, -11.0, NaN]; st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, series, store, nothing)...); st.out[:, st.newest] .= [false, false, true, false, false]
        @test N.resting(st, v) == [false, false, true, false, false] && N.resting(st, [v[1:4]; -9.0]) == [false, false, true, false, false]                  # by hand, with four and with five stations
        @test N.out_of_use(st, st.newest) == N.out_of_use(st, st.newest + 1) == [false, false, true, false, false]; st.ref[st.newest] = NaN; st.out[:, st.newest-1] .= [true, false, false, false, false]
        @test N.out_of_use(st, st.newest) == N.out_of_use(st, st.newest + 1) == [true, false, false, false, false]; st.ref[st.newest] = -10.0                    # a missing value: the one before it counts
        st.out[:, st.newest] .= true; @test !any(N.resting(st, v)) && !any(N.out_of_use(st, st.newest + 1))                                                 # nobody is right
        # a fifth station without a level of its own makes no majority: the four others are examined as if they were alone
        young = copy(series); young["KAK"] = [t < stop - 360 ? NaN : v for (t, v) in zip(0:length(young["KAK"])-1, young["KAK"])]
        a, b = (run(jump(y, "SJG", 150.0; from=stop - 60)) for y in (young, part(four))); @test a.faulty == b.faulty && a.faulty["SJG"] > 0.99 && a.stations == b.stations && isapprox(a.last.value, b.last.value; atol=0.1) && near(a)
        st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, young, store, nothing)...); t0, u, last_, _ = N.disturbances(st, 60hr - 250, stop + 1); @test all(isnan, u[findfirst(==("KAK"), PAR.stations[st.set]), :]) && last_ == t0 - 1
        # the fifth station ends 5 to 28 minutes before the others, as those of INTERMAGNET do. Whom the majority had rejected until then, for 3 to 20 minutes, stays out
        for late in (5, 20, 28), d in (3, 8, 20), z in (150.0, -150.0)
            x = jump(series, "SJG", z; from=stop - late - d); x["KAK"] = [t >= stop - late ? NaN : v for (t, v) in zip(0:length(x["KAK"])-1, x["KAK"])]; r = run(x); @test near(r) && r.last.half90 < 4 && r.running.half90 < 6
        end
        # stations with the same fault support each other. The newest final value decides, also against a majority, when two others confirm it
        full, store7, _ = world(NOW_Q; D=QUIET, names=["GUA", "GUI", "HON", "HYB", "KAK", "SJG", "TUC"]); silent7 = world(NOW_Q; D=QUIET, silent=30)[2]; at_fault(r) = sort!([s for (s, p) in r.faulty if p > 0.5]); group(who, z, x=full; from, to=Inf) = foldl((y, s) -> jump(y, s, z; from, to), who; init=x)
        for who in (["GUI", "HYB", "KAK"], ["GUA", "HON", "SJG", "TUC"], ["GUA", "HYB", "KAK"], ["GUI", "HON", "SJG", "TUC"]), z in (-150.0, 100.0), begun in (0, 3, 30, 72, 240)
            r = run(group(who, z; from=newest - 60begun), store7); @test near(r, 0.5) && r.last.half90 < 2.5 && r.running.half90 < 4.5 && !any(contains("quick-look values refused"), r.notes)
            @test begun >= 72 ? length(r.stations) == 7 : sort([r.stations; who]) == sort(collect(keys(full)))                                              # they stay out until their new base level is known
            @test begun <= 3 ? at_fault(r) == who && isempty(r.steps) : isempty(at_fault(r)) && sort(collect(keys(r.steps))) == who                          # after a day it is a step of the base level
        end
        # every pair, and every group of three, four and five, also when the feed has been silent for 30 hours, so that own values stand in for the quick-look values of a day
        for hours in (0, 30), z in (-150.0, 60.0), b in 1:126
            who = [s for (i, s) in enumerate(sort(collect(keys(full)))) if b >> (i - 1) & 1 == 1]; 2 <= length(who) <= 5 || continue
            r = run(group(who, z; from=newest - 60hours), hours == 0 ? store7 : silent7); @test near(r, hours == 0 ? 0.5 : 2.0) && at_fault(r) == who && isempty(intersect(r.stations, who))
        end
        r = run(group(["GUI", "HYB", "KAK"], -150.0; from=newest - 600, to=newest - 60), store7); @test near(r, 2.5) && isempty(at_fault(r))                      # over, and the newest value confirms them
        # A fault from 8:00 to 10:00. The value of the next hour confirms the stations, and they are used again at once. A station that has sent nothing since then is not confirmed: it rests
        for (who, z) in ((["TUC"], 66.0), (["TUC"], -75.0), (["GUI", "HYB", "KAK"], 66.0), (["GUA", "HON", "SJG", "TUC"], -66.0))
            x = group(who, z; from=newest - 180, to=newest - 60); r = run(x, store7); @test near(r, 0.5) && isempty(r.faulty) && length(r.stations) == 7
            for s in who; x[s] = [newest - 60 <= t < newest + 90 ? NaN : v for (t, v) in zip(0:length(x[s])-1, x[s])]; end
            r = run(x, store7); @test near(r, 1.5) && at_fault(r) == who && isempty(intersect(r.stations, who))
        end
        # by hand: the limit grows by the largest distance among the stations that are not suspected, and whoever is inside then counts among them
        beyond(d, limit=50.0) = findall(N.beyond_scatter(d, abs.(d) .> limit, limit))
        @test beyond([-78.0, 0, 5, -5, 3, 2, NaN]) == [1] && beyond([-78.0, -35, -30, 10, 34, 38, 34]) == [] && beyond([-120.0, -60, 5, 3, -2, 0, 1]) == [1, 2]
        @test beyond([-130.0, -60, 20, 3, -2, 0, 1]) == [1] && beyond([-100.0, -60, 20, 3, -2, 0, 1]) == []
        # by hand: four of seven lie on the same side beyond 25 nT + 0.2 * 8 nT, and two others confirm the value. With a large scatter only one of the four is left, which is no majority: nobody is refuted
        @test findall(N.refuted_majority([-55.0, -60, -62, -120, 5, -5, 4], -8.0)) == 1:4 && !any(N.refuted_majority([-55.0, -60, -62, -120, 5, -5, 40], -8.0)) && !any(N.refuted_majority([-55.0, -60, -62, -120, 5, -25, 24], -8.0))
        # a fault from 11:10 to 12:50 is over, but the newest value (11:00 to 12:00) still refutes the stations: their good minutes and their bad ones stay out until the next value
        for who in (["GUA", "HON", "TUC"], ["GUI", "HYB", "KAK"], ["HON", "HYB", "KAK", "TUC"]), z in (-150.0, 90.0)
            r = run(group(who, z; from=newest + 10, to=newest + 110), store7); @test near(r, 1.5) && at_fault(r) == who && isempty(intersect(r.stations, who))
        end
        for who in (["GUA", "HON", "TUC"], ["GUI", "HYB", "KAK"]), z in (-90.0, 90.0)                                                                          # ... also one that ends 28 minutes after the beginning of that hour
            r = run(group(who, z; from=newest - 90, to=newest + 28), store7); @test near(r, 0.5) && at_fault(r) == who && isempty(intersect(r.stations, who))
        end
        # two of three share a fault for hours. The third seems to have stepped, and the values refute the two others: no estimate instead of a wrong one
        for right in ("HON", "TUC"), begun in (480, 560)
            who = filter(!=(right), ["GUA", "HON", "TUC"]); @test run(group(who, -60.0, Dict(s => full[s] for s in ("GUA", "HON", "TUC")); from=stop - begun), store7).status == "no stations"
        end
        six = Dict(s => full[s] for s in keys(full) if s != "GUI"); r = run(group(["GUA", "HON", "SJG", "TUC"], -150.0, six; from=newest), store7); @test near(r, 2.5) && at_fault(r) == ["GUA", "HON", "SJG", "TUC"]           # four of six
        five = Dict(s => full[s] for s in ("GUA", "HON", "SJG", "KAK", "GUI")); r = run(group(["GUA", "HON", "SJG"], -150.0, five; from=newest), store7); @test near(r, 2.5) && at_fault(r) == ["GUA", "HON", "SJG"]            # three of five
        r = run(group(["GUA", "HON", "SJG", "TUC"], -150.0, Dict(s => full[s] for s in ("GUA", "HON", "SJG", "TUC", "KAK")); from=newest), store7); @test r.status != "ok" || r.last.half90 > 30 && r.running.half90 > 30      # only one confirms it: nobody knows
        # A storm that is much stronger on one side of the Earth. In the newest final hour Kakioka lies 84 nT below Dst, beyond the limit of 45 + 4 nT, and the stations of the other side lie up to 42 nT above it. That is no
        # fault, and all of them stay in use. The same distance is a fault while the six others agree. The third case is a storm in its main phase with twice these distances
        sides = Dict("KAK" => -78.0, "GUA" => -35.0, "HYB" => -30.0, "HON" => 10.0, "TUC" => 34.0, "SJG" => 38.0, "GUI" => 34.0)
        function one_sided(D, now, scale, who)
            y, q, h = world(now; D, names=collect(keys(sides))); st = N.State(PAR, N.plain_input(at_(now), T0, y, q, nothing)...); middle = 60(st.lo + st.newest - 1) + 30
            x = Dict(s => s in who ? [v + scale * sides[s] * exp(-((t - middle) / 60)^2 / 2) for (t, v) in zip(0:length(z)-1, z)] : z for (s, z) in y)
            st = N.State(PAR, N.plain_input(at_(now), T0, x, q, nothing)...); named(b) = [PAR.stations[i] for (i, v) in zip(st.set, b) if v]; r = nowcast(PAR, at_(now), T0, x, q)
            return named(st.wrong[:, st.newest]), named(st.out[:, st.newest]), named(st.rest), r, abs(r.last.value - hour_mean(D, h - 1)), abs(r.running.value - hour_mean(D, h))
        end
        for (D, now, scale) in ((QUIET, NOW_Q, 1.0), (QUIET, NOW_Q, -1.0), (STORM, NOW_S, 2.0))
            wrong, out, rest, r, a, b = one_sided(D, now, scale, keys(sides)); @test wrong == ["KAK"] && isempty(out) && isempty(rest) && isempty(at_fault(r)) && a < r.last.half90 && b < r.running.half90
            D === QUIET && @test length(r.stations) == 7
            wrong, out, rest, r, a, b = one_sided(D, now, scale, ["KAK"]); @test wrong == out == rest == at_fault(r) == ["KAK"] && a < 1 && b < 4
        end
        # four stations: the limit does not grow with the scatter of the others
        merge!(empty!(sides), Dict("GUA" => -66.0, "HON" => 10.0, "SJG" => 38.0, "TUC" => 34.0)); wrong, out, rest, _ = one_sided(QUIET, NOW_Q, 1.0, keys(sides)); @test wrong == out == rest == ["GUA"]
        # after 35 minutes there is no majority any more, and the four are examined
        x = jump(series, "SJG", -150.0; from=stop - 45); x["KAK"] = [t >= stop - 35 ? NaN : v for (t, v) in zip(0:length(x["KAK"])-1, x["KAK"])]; r = run(x); @test near(r) && r.faulty["SJG"] > 0.99 && r.running.half90 < 15
    end
    @testset "a fault since the last minute with a majority" begin
        # KAK ends 5 to 28 minutes before the four others, as the stations of INTERMAGNET do.  No majority judges what begins after that
        four, truth = [three; "TUC"], (hour_mean(QUIET, 26 * 24 + 12), hour_mean(QUIET, 26 * 24 + 13)); series, store, _ = world(NOW_Q; D=QUIET, names=[four; "KAK"]); stop = floor(Int, NOW_Q) - 3         # 13:22, the newest minute
        run(x; kw...) = nowcast(PAR, at_(NOW_Q), T0, x, store; kw...); near(r) = abs(r.last.value - truth[1]) < 0.5 && abs(r.running.value - truth[2]) < 0.5
        change(f, x, s) = (y = copy(x); y[s] = [f(t, v) for (t, v) in zip(0:length(y[s])-1, y[s])]; y); early(late) = change((t, v) -> t > stop - late ? NaN : v, series, "KAK")
        clean = run(early(12)); @test near(clean) && isempty(clean.faulty); alone = Dict(s => run(early(12); use=setdiff([four; "KAK"], [s])).last.half90 for s in four)      # range of the four others
        for late in (5, 12, 28), k in (2, 4, late - 1), s in four, z in (150.0, -150.0, 900.0)                                                       # one station steps k minutes before the end
            r = run(change((t, v) -> t > stop - k ? v + z : v, early(late), s)); @test near(r) && r.faulty[s] > 0.95 && !(s in r.stations) && said(r, "$s is probably at fault") && r.running.half90 < 8 && isapprox(r.last.half90, alone[s]; rtol=0.05)
        end
        for k in (1, 3, 5), z in (400.0, -400.0), names in ([four; "KAK"], four)                                                                      # back with a wrong level after three hours, with a majority until then and without any
            x = Dict(s => early(12)[s] for s in names); r = run(change((t, v) -> t > stop - k ? v + z : t > stop - 200 ? NaN : v, x, "SJG")); @test near(r) && r.faulty["SJG"] > 0.99 && !("SJG" in r.stations) && r.running.half90 < 8
        end
        r = run(change((t, v) -> t > stop - 7 ? v + 300 : v, change((t, v) -> t > stop - 5 ? v - 200 : v, early(12), "GUA"), "SJG")); @test near(r) && r.faulty["SJG"] > 0.95 && r.faulty["GUA"] > 0.95           # two at once
        r = run(change((t, v) -> t > stop - 11 ? v - 12 * (t - stop + 11) : v, early(12), "SJG")); @test near(r) && r.faulty["SJG"] > 0.5                                       # a fault that grows by 12 nT a minute: all of it is left out
        for f in ((t, v) -> t == stop ? v + 150 : v, (t, v) -> t > stop - 11 && t % 3 == 0 ? v + 250 : v)                                              # single wrong minutes: the filter takes them out
            r = run(change(f, early(12), "SJG")); @test near(r) && isempty(r.faulty) && isapprox(r.running.half90, clean.running.half90; atol=0.5)
        end
        r = run(change((t, v) -> t > stop - 6 ? v + 60 : v, early(12), "SJG")); @test near(r) && 0.5 < r.faulty["SJG"] < 0.95 && r.running.half90 > 30 && said(r, "not clear")                      # probably a fault: the range says that it is not clear
        r = run(change((t, v) -> t > stop - 6 ? v + 30 : v, early(12), "SJG")); @test isempty(r.faulty) && abs(r.running.value - truth[2]) < min(15, r.running.half90)                       # too small for a judgement: it stays in, and the range covers it
        # storms and sudden changes that all stations see, and a storm that one station sees and the wind expects: nobody is suspected
        for size in (45.0, -80.0)
            D(t) = QUIET(t) + (t > stop - 8 ? size : 0.0); x, q, hr = world(NOW_Q; D, names=[four; "KAK"]); r = nowcast(PAR, at_(NOW_Q), T0, change((t, v) -> t > stop - 12 ? NaN : v, x, "KAK"), q); @test isempty(r.faulty) && abs(r.running.value - hour_mean(D, hr)) < 6
        end
        # a shock moves all stations in the same minute, but not equally far.  One that moves twice as far is not suspected, although the same difference alone is a fault
        for (size, more, s) in ((90.0, 100.0, "TUC"), (60.0, 60.0, "TUC"), (60.0, 100.0, "HON"), (60.0, -100.0, "TUC"))
            shock(t) = QUIET(t) + (t > stop - 8 ? size : 0.0); x, q, hr = world(NOW_Q; D=shock, names=[four; "KAK"]); x = change((t, v) -> t > stop - 8 ? v + more : v, change((t, v) -> t > stop - 12 ? NaN : v, x, "KAK"), s)
            r = nowcast(PAR, at_(NOW_Q), T0, x, q); @test isempty(r.faulty) && abs(r.running.value - hour_mean(shock, hr)) < r.running.half90
            r = nowcast(PAR, at_(NOW_Q), T0, Dict(n => x[n] for n in four), q); @test get(r.faulty, s, 0.0) < 0.3
            r = run(change((t, v) -> t > stop - 8 ? v + more : v, early(12), s)); @test near(r) && r.faulty[s] > 0.8
        end
        # what the index does while a station is silent is no shock: back after an hour in which it has risen by 60 nT, a station with a wrong level is suspected
        rising(t) = QUIET(t) + 60 * clamp((t - stop + 64) / 60, 0, 1); x, q, hr = world(NOW_Q; D=rising, names=[four; "KAK"])
        x = change((t, v) -> t > stop - 4 ? v + 60 : t > stop - 64 ? NaN : v, change((t, v) -> t > stop - 12 ? NaN : v, x, "KAK"), "SJG")
        for names in ([four; "KAK"], four); r = nowcast(PAR, at_(NOW_Q), T0, Dict(n => x[n] for n in names), q); @test 0.5 < r.faulty["SJG"] < 0.95; end
        # wrong since before the minutes that are examined, and no quick-look value for half a day
        x, _, hr = world(NOW_Q; D=QUIET, names=four); _, q, _ = world(NOW_Q - 720; D=QUIET, names=["HON"])
        for hours in (8, 11, 15)
            r = nowcast(PAR, at_(NOW_Q), T0, change((t, v) -> t > stop - 60hours ? v + 400 : v, x, "SJG"), q); @test r.status == "ok" && r.faulty["SJG"] > 0.99 && abs(r.last.value - truth[1]) < 1.5 && abs(r.running.value - truth[2]) < 1.5
        end
        x, q, hr = world(NOW_S; D=STORM, names=[four; "KAK"]); r = nowcast(PAR, at_(NOW_S), T0, change((t, v) -> t > floor(Int, NOW_S) - 15 ? NaN : v, x, "KAK"), q); @test isempty(r.faulty) && isapprox(r.running.value, hour_mean(STORM, hr); atol=6)
        t = collect(NOW_Q-600:5.0:NOW_Q+30); wind = (t, fill(14.0, length(t)), 3 .+ 0.2 .* sin.(t ./ 30)); r = run(change((t, v) -> t > stop - 28 ? v - 2.1 * (t - stop + 28) : v, early(29), "SJG"); wind); @test isempty(r.faulty) && r.running.value < truth[2] - 15
        # by hand: what is examined.  A fault of less than 31 nT cannot be found, even when the expectation and a first quick-look value agree exactly with the other stations
        @test N.moved.(([5.0, 5, 5], [5.0, 5, 5, NaN], [5.0, 5, 5, 19.9], [5.0, 5, 5, 20], [5.0, 5, NaN, 5]), 3) == (false, false, false, true, true) && !N.moved([-20.0; fill(5.0, 11)], 11)
        odds(z, w, v) = N.evidence(z, z, abs(v), [(v, w * z, 0.0, N.FAULT.tail), (v, w * z, 0.0, hypot(N.first_error(v, 65), N.FAULT.tail))])          # the others say 0, the witnesses v, all together w * z
        best(z) = maximum(odds(z, w, v) for w in 0:0.1:1, v in -60.0:60); @test all(z -> best(z) < 0, 1.0:30) && best(31.0) > 0
    end
    @testset "ranges: parts, by hand" begin
        # variance of few stations at -150 nT, full storm: a set of twice the usual relative variance counts sqrt(2);
        # two explanations at -150 and -50 nT that are both possible: both count one half, 50^2 between them
        c = (usual=0.7, away=0.1, still=0.05, slope=0.2, depart=0.03, between=1.5); base = 0.7 * 4 * sqrt(2)
        function fv(; level=-150.0, away=0.0, slope=0.0, depart=0.0, v=[-150.0], p=[1.0], wind=true)
            x = fill(level, 60); x[46:50] .-= slope; cases = [N.Case(0, 0, 1.0, fill(z, 60), Vector{Int}[]) for z in v]                   # minutes 45 to 49: ten minutes before the newest five
            pic = N.Picture(0, 60, x, x, x, wind ? ([0.0], [0.0], [0.0]) : nothing, true, true, cases, p, 2N.FEW_RHO, level, 0.0, NaN, 1.0, 0.0, depart, false)
            return N.few_variance(c, 4.0, pic, away, 55, 60)
        end
        @test fv() ≈ base && fv(; away=20.0) ≈ base + 40 && fv(; away=20.0, wind=false) ≈ base + 20 && fv(; slope=-10.0) ≈ base + 20 && fv(; depart=30.0) ≈ base + 27 && fv(; level=0.0) ≈ 2.8
        @test fv(; v=[-150.0, -50.0], p=[0.9, 0.1]) ≈ base + 1.5 * 2500 && fv(; v=[-150.0, -50.0], p=[0.1, 0.9]) ≈ base + 1.5 * 2500 && fv(; v=[-150.0, NaN], p=[0.9, 0.1]) ≈ base
        q = N.DOUBT * 0.001 / (0.999 + N.DOUBT * 0.001); @test fv(; v=[-150.0, -50.0], p=[0.999, 0.001]) ≈ base + 1.5 * q * (1 - q) * 100^2                  # a rare fault counts DOUBT times as much
        @test [N.unsafe(k, r) for (k, r) in (("last", 5.0), ("last", 9.0), ("run", 5.0), ("run", 9.0))] == [12.0, 11.0, 13.0, 10.0]
        @test [N.safe_half(h, 12.0, w) for (h, w) in ((11.0, false), (13.0, false), (11.0, true), (31.0, true), (31.0, false))] == [11.0, N.WIDE, N.WIDE, 31.0, 31.0]
        # the factor of the UT hour, a row each for finished and running hours: many stations, few with Guam, few without, both once more for storms; issue at 13:25, so the
        # centres are 12:30 and 13:30; at -10 nT only the rows for quiet days count, at -35 nT the logarithms are halfway between both
        own(M) = Parameters(PAR.stations, PAR.core, PAR.glat, PAR.lon, PAR.scalar, merge(PAR.array, Dict("hour_sd" => M)), Dict{Any,Any}(), ReentrantLock()); a = 2pi / 24
        rows = [0.1 0.2 0 0 0; 0 0 0.3 0 0; 0 0 0 0.2 0; -0.1 0 0 0 0.25; 0 0.15 0 0 0; 0.05 0 0.1 0 0; 0.5 0 0 0 0; 0.6 0 0 0 0; 0.7 0 0 0 0; 0.8 0 0 0 0]; flat, curved = own(zeros(10, 5)), own(rows)
        factor(kind, few, sector, level, lost=1.0) = N.hour_factor(curved, kind, few, sector, level, 720.0, lost)
        @test factor("last", true, true, -35.0) ≈ exp(0.2cos(25a) / 2 + 0.25) && factor("run", true, true, -60.0) ≈ exp(0.6) && factor("last", true, false, -300.0) ≈ exp(0.7)
        @test factor("run", true, false, -20.0) ≈ exp(0.05 + 0.1sin(12.5a)) && factor("last", false, true, -300.0) == factor("last", false, false, 0.0) ≈ exp(0.1 + 0.2cos(12.5a))
        for (names, last_, run_) in ((CORE, exp(0.1 + 0.2cos(12.5a)), exp(0.3sin(13.5a))), (three, exp(0.2cos(25a)), exp(-0.1 + 0.25sin(27a))), (["HON", "SJG", "TUC"], exp(0.15cos(12.5a)), exp(0.05 + 0.1sin(13.5a))))
            series, store, _ = world(NOW_Q; D=QUIET, names); x, y = nowcast(flat, at_(NOW_Q), T0, series, store), nowcast(curved, at_(NOW_Q), T0, series, store)
            @test (y.last.value, y.running.value) == (x.last.value, x.running.value) && y.last.sd / x.last.sd ≈ last_ && y.running.sd / x.running.sd ≈ run_ && y.last.half90 / x.last.half90 ≈ last_ && y.running.half90 / x.running.half90 ≈ run_
        end
        # with Dst4 and many stations a constant stands in for the curve; while Dst4 is getting old the logarithms of both are mixed; few stations keep their curves
        @test factor("last", false, true, -10.0, 0.0) ≈ N.DST4_RANGE.last && factor("run", false, false, -90.0, 0.0) ≈ N.DST4_RANGE.run && factor("last", true, true, -35.0, 0.0) == factor("last", true, true, -35.0)
        @test factor("last", false, true, -10.0, 0.25) ≈ exp(0.25 * (0.1 + 0.2cos(12.5a))) * N.DST4_RANGE.last^0.75 && factor("run", false, true, -10.0, 0.25) ≈ exp(0.25 * 0.3sin(12.5a)) * N.DST4_RANGE.run^0.75
        d4(old) = [t <= NOW_Q - old ? QUIET(t) + 9 : NaN for t in 0:floor(Int, NOW_Q)]; series, store, _ = world(NOW_Q; D=QUIET); widths(r) = [r.last.sd, r.last.half90, r.running.sd, r.running.half90]
        for (old, part) in ((16, 0.0), (90, 1 - exp(-2 * 60.5 / N.TAU_HAND)))                                                    # 13:25:30: the newest value of Dst4 is 16.5 and 90.5 minutes old
            x, y = nowcast(flat, at_(NOW_Q), T0, series, store; dst4=d4(old)), nowcast(curved, at_(NOW_Q), T0, series, store; dst4=d4(old)); @test x.dst4_age ≈ old + 0.5
            @test widths(y) ≈ widths(x) .* exp.(part .* [0.1 + 0.2cos(12.5a), 0.1 + 0.2cos(12.5a), 0.3sin(13.5a), 0.3sin(13.5a)])
        end
        # the newest three final values 40 nT lower: one or two stations follow them (no limit), but the range knows of it
        for names in (["HON", "SJG"], ["GUA"])
            series, store, _ = world(NOW_Q; D=QUIET, names); H = final_hours(store, NOW_Q)[end-2:end]; lower_ = with_values(store, (H .=> [store.values[h][1] - 40 for h in H])...)
            away(q) = (st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, series, q, nothing)...); N.departure(st, collect(eachindex(st.set)))); @test away(store) < 3 && isapprox(away(lower_), 40; atol=3)
            x, y = nowcast(PAR, at_(NOW_Q), T0, series, store), nowcast(PAR, at_(NOW_Q), T0, series, lower_); @test y.last.value < x.last.value - 25 && y.last.sd > 2.5x.last.sd
        end
        # five stations, one of them fails: the majority rejects it, and what is left has the range of four stations
        five = [three; "TUC"; "KAK"]; series, store, hr = world(NOW_Q; D=QUIET, names=five); look(x) = N.picture(N.State(PAR, N.plain_input(at_(NOW_Q), T0, x, store, nothing)...), nothing, hr); @test !look(series).few
        series["KAK"][end-100:end] .-= 300; four = nowcast(PAR, at_(NOW_Q), T0, Dict(s => series[s] for s in five[1:4]), store); r = nowcast(PAR, at_(NOW_Q), T0, series, store); pic = look(series)
        @test pic.few && length(pic.cases) == 5 && r.faulty == Dict("KAK" => 1.0) && r.stations == five[1:4] && isapprox(r.last.value, four.last.value; atol=0.2) && isapprox(r.last.half90, four.last.half90; rtol=0.05)      # the four are examined as if they were alone
    end
    @testset "sources that contradict each other: no narrow range" begin
        # all stations jump by the same 45 nT, half an hour before the last finished hour is over: no majority sees it, but the first value of that hour and the expectation do
        for names in (CORE, three)
            series, store, hr = world(NOW_Q; D=QUIET, names); run(x, q=store) = nowcast(PAR, at_(NOW_Q), T0, x, q); clean = run(series); from = 60hr - 90
            up = Dict(s => [x + (t >= from ? 70cosd(lat(s)) : 0.0) for (t, x) in zip(0:length(v)-1, v)] for (s, v) in series); r = run(up); truth = hour_mean(QUIET, hr - 1)
            @test clean.last.half90 < 8 && clean.conflict == 0 && r.last.half90 > 30 && r.running.half90 > 30 && (length(names) < 5 || r.last.value > truth + 50)
        end
        # by hand: a first value of the last hour that is 2.5 times (6 + 0.1 * 40) = 25 nT and more away from the estimate; one that is nearer changes the estimate by 1.5 nT at most
        series, store, hr = world(NOW_Q; D=QUIET); st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, series, store, nothing)...); t0 = 60hr - 250; i = hr - st.lo
        first_(v, age) = (empty!(st.young); push!(st.young, (i, v, age)); x = fill(-15.0, 280); d = N.first_values!(x, st, t0, hr); (d, x[60hr-60-t0+1] + 15, x[1] + 15))
        @test first_(-40.0, 80.0) == (0.0, 0.0, 0.0) && first_(-41.0, 80.0)[1] == 26 && first_(-90.0, 80.0)[1] == N.CONFLICT_MAX && first_(-16.0, 100.0) == (0.0, -1.0, 0.0) && first_(-25.0, 100.0) == (0.0, -1.5, 0.0) && first_(-60.0, 100.0)[1] == 30
        # the index has sunk by 60 nT since the middle of the last hour: its mean cannot be called safe
        steep = t -> ring(t) - (t > 26 * 1440 + 730 ? 1.6 * min(t - 26 * 1440 - 730, 100) : 0.0); r, _ = issue(NOW_Q; D=steep, names=three); L = r.index_dst[findlast(isfinite, r.index_dst)]; @test r.last.value - L > N.APART && r.last.half90 >= N.WIDE
    end
    @testset "unusual states: no narrow range" begin
        state(names, store) = N.State(PAR, N.plain_input(at_(NOW_Q), T0, world(NOW_Q; D=QUIET, names)[1], store, nothing)...); wide(r) = r.last.half90 >= N.WIDE && r.running.half90 >= N.WIDE && said(r, "range widened")
        for names in (CORE, three)
            series, store, hr = world(NOW_Q; D=QUIET, names); H = final_hours(store, NOW_Q); q(k, z) = with_values(store, H[end-k] => store.values[H[end-k]][1] + z); run(x) = nowcast(PAR, at_(NOW_Q), T0, series, x); few = length(names) <= 4
            @test !wide(run(store)) && wide(run(q(10, -90.0))) && !wide(run(q(30, -90.0)))                     # a value that all stations contradict, 10 and 30 hours ago
            quiet(k, z) = (st = state(names, store); st.ref .= -15; st.ref[st.newest-k] += z; N.unusual(st, few, -15.0, 20.0, 3.0) === nothing); @test quiet(0, -29.0) && quiet(0, -31.0) == quiet(0, 31.0) == !few            # the newest value has moved by 30 nT
            @test quiet(3, 39.0) && quiet(3, 41.0) == quiet(5, 41.0) == !few && quiet(6, 41.0) && quiet(3, -39.0) && quiet(3, -41.0) == quiet(6, -41.0) == !few                 # a rise by 40 nT within the last six hours
            st = state(names, store); @test N.unusual(st, few, -10.0, 66.0, 3.0) === nothing && (N.unusual(st, few, -10.0, 68.0, 3.0) === nothing) == !few && N.unusual(st, few, -20.0, 68.0, 3.0) === nothing         # stations: 60 nT + 0.7 * 10 nT
            @test N.unusual(st, few, 44.0, 20.0, 3.0) === nothing && contains(N.unusual(st, few, 46.0, 20.0, 3.0), "above 45")
            st.wrong[1:end-1, st.newest] .= true; @test N.unusual(st, few, -15.0, 20.0, 3.0) === nothing; st.misfit[end] = true; @test contains(N.unusual(st, few, -15.0, 20.0, 3.0), "contradicted")   # a station whose history does not fit says nothing for the value
        end
        high = t -> ring(t) + (t > 26 * 1440 + 200 ? min(t - 26 * 1440 - 200, 300) / 4 : 0.0); r, _ = issue(NOW_Q; D=high); @test r.last.value > 45 && wide(r)       # an index that nature hardly ever reaches
        series, store, _ = world(NOW_Q; D=QUIET, names=["GUA"]); H = final_hours(store, NOW_Q); silent(k) = nowcast(PAR, at_(NOW_Q), T0, series, without_hours(store, [H[end-k+1:end]; [h for h in keys(store.values) if h > H[end]]]))
        age(k) = (x = without_hours(store, [H[end-k+1:end]; [h for h in keys(store.values) if h > H[end]]]); st = N.State(PAR, N.plain_input(at_(NOW_Q), T0, series, x, nothing)...); st.n - st.newest)
        @test age(0) in (2, 3) && [wide(silent(k)) for k in 0:8] == [age(k) >= N.ALONE for k in 0:8] && [age(k) for k in 0:8] == age(0) .+ (0:8)                      # one station alone, and nothing confirms it for six hours
        @test wide(silent(26)) && isapprox(silent(26).last.value, hour_mean(QUIET, floor(Int, NOW_Q / 60) - 1); atol=6)
        x = N.Range(1.0, 2.0, N.WIDE); r = silent(8).last; @test r.sd >= r.half90 / 1.645 - 1e-9 && N.safe_sd(2.0, 3.0, 3.0) == 2.0 && N.safe_sd(2.0, 3.0, 32.9) ≈ 20 && N.safe_sd(25.0, 3.0, 32.9) == 25   # the error fits a widened range
    end
    @testset "one station or two: the result says so" begin
        for (names, text) in ((["GUA"], "only GUA carries"), (["HON", "SJG"], "only HON and SJG carry"), (three, ""))
            r, hr = issue(NOW_Q; D=QUIET, names); @test r.status == "ok" && Set(r.stations) == Set(names) && (text == "" ? !said(r, "only") : said(r, text)) && isapprox(r.last.value, hour_mean(QUIET, hr - 1); atol=4)
        end
        series, store, hr = world(NOW_Q; D=QUIET, names=["GUA"]); series["GUA"][end-80:end] .+= 200; r = nowcast(PAR, at_(NOW_Q), T0, series, store)
        @test r.status == "ok" && isempty(r.stations) && said(r, "no station carries") && isapprox(r.last.value, hour_mean(QUIET, hr - 1); atol=5)                       # nobody is left: wind and quick-look value alone
    end
    @testset "random damages: no estimate is far off and calls itself sure" begin
        rng = MersenneTwister(12); names = [three; "TUC"]; wrong = 0; count_ = 0
        for (D, now) in ((QUIET, NOW_Q), (STORM, NOW_S)), set in (names, three, ["SJG", "TUC"], CORE), trial in 1:25
            series, store, hr = world(now; D, names=set, noise=0.3); n = length(series[set[1]]); H = final_hours(store, now)
            for _ in 1:rand(rng, 1:2)
                if rand(rng) < 0.6
                    s = rand(rng, set); L = round(Int, 5exp(rand(rng) * log(500))); r = n-L:n; z = rand(rng, (-1, 1)) * 40exp(rand(rng) * log(10)); k = rand(rng, 1:7); x = series[s]; m = x[n-L-10]
                    k <= 2 ? (x[r] .+= z) : k == 3 ? (x[r] .= m) : k == 4 ? (x[r] .+= z .* (0:L) ./ L) : k == 5 ? (x[r] .= 2m .- x[r]) : k == 6 ? (x[r] .+= z / 2 .* randn(rng, L + 1)) : (x .*= 10)
                else
                    m = rand(rng, 1:12); z = rand(rng, (-1, 1)) * 30exp(rand(rng) * log(10)); k = rand(rng, 1:4); for h in H[end-m+1:end]; store.values[h] = (k == 1 ? 999.0 : k == 2 ? -store.values[h][1] : k == 3 ? store.values[h][1] + z : z, store.values[h][2]); end
                end
            end
            r = nowcast(PAR, at_(now), T0, series, store); r.status == "ok" || continue; count_ += 1
            wrong += (abs(r.last.value - hour_mean(D, hr - 1)) > 60 && r.last.half90 < 30) + (abs(r.running.value - hour_mean(D, hr)) > 60 && r.running.half90 < 30)
        end
        @test count_ > 150 && wrong == 0
    end
    file = joinpath(@__DIR__, "reference", "dst_now", "test_case.bin")
    @testset "real storm with the four USGS stations against the reference implementation" begin
        io = IOBuffer(read(file)); line() = split(readline(io)); names = String.(line()); base = parse.(Float64, line()); now = parse(Float64, line()[1]); nt, nq, nw = parse.(Int, line())
        truth = parse.(Float64, line()); expected = parse.(Float64, line()); @test names == ["HON", "SJG", "GUA", "TUC"]
        col(b) = (z = Vector{Int16}(undef, nt); read!(io, z); [v == typemin(Int16) ? NaN : b + v / 10 for v in z])
        series = [col(b) for b in base]; f64(n) = read!(io, Vector{Float64}(undef, n)); qh, qv, qa = Int.(f64(nq)), f64(nq), f64(nq); wind = (f64(nw), f64(nw), f64(nw))
        # the station estimate, before wind and quick-look values are added to it: the numbers of the reference for six minutes, for Dst and for SYM-H
        st = N.State(PAR, now, names, series, nothing, qh, qv, qa); m0 = 60floor(Int, now / 60); t0, u = N.disturbances(st, m0 - 250, floor(Int, now) + 1); k = m0 - t0 + 1 .+ [-240, -120, -60, -30, -1, 36]
        @test [N.station_estimate(st, t0, u, :dst)[1][k]; N.station_estimate(st, t0, u, :sym)[1][k]] ≈ expected atol = 1e-4
        for w in (wind, nothing)
            r = nowcast(PAR, now, names, series, nothing, qh, qv, qa; wind=w); @test r.status == "ok" && r.wind == (w !== nothing) && r.stations == names && isnan(r.dst4_age)
            @test abs(r.last.value - truth[1]) <= r.last.half90 && abs(r.running.value - truth[2]) <= r.running.half90
        end
        nowcast(PAR, now, names, series, nothing, qh, qv, qa; wind); t = minimum(@elapsed(nowcast(PAR, now, names, series, nothing, qh, qv, qa; wind)) for _ in 1:5); println("one issue takes ", round(1000t; digits=1), " ms"); @test t < 0.2
    end
end
end
include("test_start_timing.jl")
