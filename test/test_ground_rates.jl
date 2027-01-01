# Tests of the limits for the ground field with independent expected values.
module GroundRateTests
# Reference values: inputs from a separate implementation (pandas, position vectors, almanac formulae), forecasts from LightGBM,
# all other numbers from hand calculation or from properties that must hold.
using Test, Dates, Random, Statistics
using SolarSINDy.GroundRate; const GR = GroundRate
const MODEL = joinpath(@__DIR__, "..", "deploy", "ground_rates", "model.txt"); const HERE = joinpath(@__DIR__, "reference", "ground_rates")
const f = load_forecaster(MODEL)

const BACK, LENGTH = 1600, 1640
cases = [(split(l)[1], DateTime(split(l)[2])) for l in readlines(joinpath(HERE, "cases.txt")) if !startswith(l, "#")]
ground_raw = reshape(reinterpret(Int32, read(joinpath(HERE, "ground.bin"))), LENGTH, 2, length(GR.STATIONS), length(cases))
wind_raw = reshape(reinterpret(Float32, read(joinpath(HERE, "wind.bin"))), LENGTH, 8, length(cases))
nt(v) = v == typemin(Int32) ? NaN : v/100
function station_data(k; until=LENGTH)
    d = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    for (j, s) in enumerate(GR.STATIONS); x = nt.(ground_raw[1:until, 1, j, k]); y = nt.(ground_raw[1:until, 2, j, k]); any(isfinite, x) && (d[s] = (x, y)); end
    return d
end
wind_data(k; until=LENGTH) = (w = Float64.(wind_raw[1:until, :, k]); (bx=w[:,1], by=w[:,2], bz=w[:,3], bt=w[:,4], v=w[:,5], n=w[:,6], t=w[:,7], x=w[:,8]))
start_of(k) = cases[k][2] - Minute(BACK)
table(file) = [split(l, ',') for l in readlines(joinpath(HERE, file))[2:end]]

@testset "ground-rate forecast" begin
    @testset "inputs against a separate implementation" begin
        want = Dict((r[1], r[2], r[3]) => parse(Float64, r[4]) for r in table("inputs.csv")); names = GR.feature_names()
        # Differences of the order of 1e-5 come from Float32 storage. The minute of the largest rate may differ when two minutes tie.
        ties = ("since",)
        # Local time and tilt use a shorter solar formula than the reference: 0.02 h and 0.6 deg are its stated accuracy.
        tolerance(n, v) = n == "mlt" ? 0.02 : n == "tilt" ? 0.6 : 2e-4*max(1, abs(v)); worst = 0.0; compared = 0
        for (k, (c, issue)) in enumerate(cases)
            i = BACK + 1; W = wind_data(k); F = zeros(Float32, length(GR.wind_names())); GR.wind_features!(F, GR.Wind(W.bx, W.by, W.bz, W.bt, W.v, W.n, W.x, W.t), i, 5)
            index = Dict(s => j for (j, s) in enumerate(GR.STATIONS)); G = zeros(Float32, length(GR.ground_names()), length(GR.STATIONS)); D = station_data(k)
            for (j, s) in enumerate(GR.STATIONS)
                x, y = get(D, s, (fill(NaN, LENGTH), fill(NaN, LENGTH))); d = Float32[NaN32; hypot.(diff(x), diff(y))]; GR.ground_features!(view(G, :, j), d, x, y, i-1, Float64[])
            end
            for (j, s) in enumerate(GR.STATIONS)
                N = zeros(Float32, length(GR.network_names())); GR.network_features!(N, G, index, j, Float32[]); S = zeros(Float32, 6); GR.site_features!(S, s, dayofyear(issue), 60hour(issue) + minute(issue))
                for (n, v) in zip(names, [G[:, j]; N; S; F])
                    e = want[(c, s, n)]; compared += 1; n in ties && continue
                    ok = (isnan(e) && isnan(v)) || (n == "mlt" ? abs(mod(v - e + 12, 24) - 12) : abs(v - e)) <= tolerance(n, e); ok || println("input ", (c, s, n), " got ", v, " want ", e); @test ok
                end
            end
        end
        @test compared == length(want)
    end
    @testset "forecasts against LightGBM" begin
        rows = table("forecasts.csv"); names = GR.feature_names(); given = Dict((r[1], r[2], r[3]) => parse(Float32, r[4]) for r in table("inputs.csv"))
        for (k, (c, issue)) in enumerate(cases)
            D = station_data(k); O = Dict(o.station => o for o in outlooks(f, D, wind_data(k), start_of(k), issue)); mine = [r for r in rows if r[1] == c]; @test length(mine) == length(O)
            for r in mine
                s = r[2]; v = parse.(Float64, r[3:end])
                # Trees, table and probabilities alone: the inputs are those that LightGBM has seen.
                o = GR.outlook(f, s, issue, Float32[given[(c, s, n)] for n in names]); @test o.centre ≈ v[1] atol=1e-6; @test o.spread ≈ v[2] rtol=1e-6
                for (q, e) in zip((0.5, 0.9, 0.95, 0.99), v[3:6]); @test limit(f, o, q) ≈ e rtol=1e-5; end
                for (t, e) in zip((18, 42, 66, 90), v[7:10]); @test probability(f, o, t) ≈ e atol=1e-5; end
                # The whole chain from raw minutes. Field values are multiples of 0.01 nT, so an input can lie exactly on a split point, and
                # a rounding error in its last bit (or the shorter solar formula) then selects the neighbouring leaf. One such crossing
                # moved the centre by up to 0.009 in these cases; 0.03 allows three of them and is a tenth of a typical spread.
                @test O[s].centre ≈ v[1] atol=0.03
                y = GR.outcome(GR.minute_rates(D[s]...), start_of(k), issue); @test isequal(isnan(y), isnan(v[11])); isnan(y) || @test y ≈ v[11] rtol=1e-6
            end
        end
    end
    @testset "nothing later than the stated delay is read" begin
        for (k, (_, issue)) in enumerate(cases)
            a = outlooks(f, station_data(k), wind_data(k), start_of(k), issue); D = station_data(k); W = wind_data(k)
            for (x, y) in values(D); x[BACK+1:end] .= 1e5; y[BACK+1:end] .= -1e5; end                   # minutes I, I+1, ...
            for v in W; v[BACK-3:end] .= 500; end                                                       # minutes I-4, I-3, ...
            b = outlooks(f, D, W, start_of(k), issue); @test [(o.station, o.centre, o.spread, o.class) for o in a] == [(o.station, o.centre, o.spread, o.class) for o in b]
            W.bz[BACK-4] = isfinite(W.bz[BACK-4]) ? W.bz[BACK-4] - 30 : -30                             # minute I-5 is read
            c = outlooks(f, D, W, start_of(k), issue); @test [o.centre for o in c] != [o.centre for o in b]
            D["CMO"][1][BACK] += 200; e = outlooks(f, D, W, start_of(k), issue); @test only(o for o in e if o.station == "CMO").centre > only(o for o in c if o.station == "CMO").centre     # minute I-1 is read
        end
    end
    @testset "missing data" begin
        k = 3; issue = cases[k][2]; D = station_data(k); full = outlooks(f, D, wind_data(k), start_of(k), issue); n0 = length(full)
        W = map(v -> fill(NaN, length(v)), wind_data(k)); o = outlooks(f, D, W, start_of(k), issue); @test length(o) == n0 && all(q -> isfinite(q.centre) && q.spread > 0 && q.wind_age == -1, o)
        W = wind_data(k); W.v .= NaN; W.n .= NaN; @test all(q -> isfinite(limit(f, q, 0.9)), outlooks(f, D, W, start_of(k), issue))
        x, y = D["BOU"]; x[BACK-34:end] .= NaN; o = outlooks(f, D, wind_data(k), start_of(k), issue); @test length(o) == n0 - 1 && !any(q -> q.station == "BOU", o)      # silent for more than half an hour
        only_one = outlooks(f, Dict("FRD" => D["FRD"]), wind_data(k), start_of(k), issue); @test length(only_one) == 1 && isfinite(only_one[1].centre)
        @test isempty(outlooks(f, Dict{String,Tuple{Vector{Float64},Vector{Float64}}}(), wind_data(k), start_of(k), issue))
    end
    @testset "isolated jumps of one station" begin
        k = 2; issue = cases[k][2]; D = station_data(k); W = wind_data(k); at = BACK - 200; before = Dict(o.station => o for o in outlooks(f, D, W, start_of(k), issue))
        rates(d) = Dict(s => GR.minute_rates(x, y) for (s, (x, y)) in d); @test all(s -> isempty(GR.isolated_jumps(D, rates(D), s, 160, BACK)), keys(D))
        E = deepcopy(D); E["FRD"][1][at:end] .+= 100; r = rates(E); @test r["FRD"][at] > 95 && GR.isolated_jumps(E, r, "FRD", 160, BACK) == [at] && all(s -> isempty(GR.isolated_jumps(E, r, s, 160, BACK)), setdiff(keys(E), ["FRD"]))
        after = outlooks(f, E, W, start_of(k), issue); @test all(o -> abs(o.centre - before[o.station].centre) < 0.02, after)      # the step leaves no trace in any forecast
        clean = GR.without_jumps(E, 160, BACK); t(minutes) = start_of(k) + Minute(at - 1 + minutes); true_rates = GR.minute_rates(D["FRD"]...)
        @test all(m -> isnan(GR.outcome(clean["FRD"][3], start_of(k), t(m))), -30:-1)       # windows with the faulty minute have no outcome ...
        @test all(m -> GR.outcome(clean["FRD"][3], start_of(k), t(m)) == GR.outcome(true_rates, start_of(k), t(m)), (-31, 0))   # ... their neighbours keep the true one
        @test isequal(clean["BOU"][3], GR.minute_rates(D["BOU"]...))                          # and other stations are left alone
        @test E["FRD"][1][at] - D["FRD"][1][at] == 100                                       # the caller's data are not changed
        for (x, y) in values(D); x[at:end] .+= 60; end; r = rates(D); @test all(s -> isempty(GR.isolated_jumps(D, r, s, 160, BACK)), keys(D))      # a sudden commencement moves all stations and is kept
        now_all = Dict(o.station => o for o in outlooks(f, D, W, start_of(k), issue)); @test now_all["FRD"].centre > before["FRD"].centre
    end
    @testset "faults that fill several minutes" begin
        # Quiet night: no other station changes by more than 1 nT/min in the minutes used here, so 10 and 80 times the others are at most 10 and 80 nT/min.
        k = 2; issue = cases[k][2]; D = station_data(k); W = wind_data(k); at = BACK - 200; rates(d) = Dict(s => GR.minute_rates(x, y) for (s, (x, y)) in d)
        stepped(d, s, pairs...) = (q = deepcopy(d); for (m, v) in pairs; q[s][1][m:end] .+= v; end; q); found(E, s="FRD"; last=BACK) = GR.isolated_jumps(E, rates(E), s, 100, last)
        centres(E) = Dict(o.station => o.centre for o in outlooks(f, E, W, start_of(k), issue)); before = centres(D); same(E) = (c = centres(E); keys(c) == keys(before) && all(s -> abs(c[s] - before[s]) < 0.03, keys(c)))
        E = stepped(D, "FRD", at => 40, at+1 => 60); @test found(E) == [at, at+1] && same(E)                                       # a step seen through the filter of the one-minute values
        # The instrument at Newport on 4 December 2025: down by 9831 nT within three minutes, back ten minutes later within two.
        failure = (at => -83, at+1 => -9077, at+2 => -671, at+3 => 74, at+4 => -74, at+10 => 4106, at+11 => 5725); E = stepped(D, "FRD", failure...); @test found(E) == [at, at+1, at+2, at+3, at+4, at+10, at+11] && same(E)
        @test all(m -> found(E; last=m) == filter(<=(m), found(E)), at-1:at+12)                                                    # every minute is judged without the later ones
        x, y, d = GR.without_jumps(E, 100, BACK)["FRD"]; @test maximum(filter(isfinite, d[at-20:at+20])) < 1 && maximum(abs, x[at-20:at+20] .- x[BACK]) < 40      # neither false rates nor false levels stay
        E = stepped(D, "FRD", at => 5, at+1 => 40, at+2 => 900, at+3 => -300); @test found(E) == [at+2, at+3]                      # 40 is eight times the minute before and less than 80 times the others: it stays; 900 goes although 40 went before
        # Thirty minutes after a jump the look at the station's own last minutes begins again: 20 nT/min after 5 nT/min.
        @test found(stepped(D, "FRD", at => 100, at+29 => 5, at+30 => 20)) == [at, at+30] && found(stepped(D, "FRD", at => 100, at+30 => 5, at+31 => 20)) == [at]
        # The first jump lies before the day that the inputs look at, the second inside: the largest rate of the day stays the true one.
        largest(d) = ((names, X) = GR.station_inputs(d, W, start_of(k), issue); expm1(X[findfirst(==("max1440"), GR.feature_names()), findfirst(==("FRD"), names)])); @test largest(D) < 5 && largest(stepped(D, "FRD", BACK-1441 => 100, BACK-1439 => 12)) ≈ largest(D)      # 12 is less than 80 times the others: only the search from the first jump on finds it
        # A series of jumps every five minutes that begins an hour before that day. In these minutes FRD changes by at most 1.0, the others by 0.22 to 0.8 nT/min: the first jump of 30 nT is clear (more than
        # 20 times the own minutes before), those of 12 nT are not (another jump lies in the ten minutes before, and they are less than 80 times the others). They can only be found from the first one on.
        @test largest(stepped(D, "FRD", BACK-1500 => 30, (m => 12 for m in BACK-1495:5:BACK-1400)...)) ≈ largest(D)
        # A new level after a gap of twenty minutes: found at the first minute after it; all inputs are those of the same gap without the new level.
        gap(d) = (q = deepcopy(d); q["FRD"][1][at:at+19] .= NaN; q["FRD"][2][at:at+19] .= NaN; q); E = gap(stepped(D, "FRD", at+5 => 5000)); plain = gap(D); @test found(E) == [at+20] && isempty(found(plain)) && E["FRD"][1][at+20] - plain["FRD"][1][at+20] == 5000
        a, b = (GR.station_inputs(q, W, start_of(k), issue)[2] for q in (E, plain)); @test isequal(isnan.(a), isnan.(b)) && 0 < maximum(abs, filter(isfinite, a .- b)) < 3      # the true change of 2.6 nT across the gap goes with the jump
        for (x, y) in values(D); x[at+5:end] .+= 60; end; @test isempty(found(gap(D)))                                              # all stations moved while one was silent
        # A strong onset at one station after first signs of it, up to 44 times stronger than elsewhere, is kept.
        D = station_data(1); @test isempty(found(stepped(D, "NEW", at => -4, at+1 => -30, at+2 => -120), "NEW"))
    end
    @testset "a noisy instrument" begin
        # Field that changes by a and b [nT] in turn: every rate is hypot(a, b). FRN with 0.3 and 0.4 (rate 0.5) against others with 0.12 and 0.16 (rate 0.2).
        zigzag(a, b, n=1500) = ([20000 + a*isodd(k) for k in 1:n], [5000 + b*isodd(k) for k in 1:n]); calm() = Dict(s => zigzag(0.12, 0.16) for s in ("BOU", "FRD", "TUC", "NEW", "CMO"))
        g = calm(); g["FRN"] = zigzag(0.3, 0.4); @test GR.noisy_stations(g, 1500) == ["FRN"]
        g["FRN"] = zigzag(0.234, 0.312); @test isempty(GR.noisy_stations(g, 1500))                                          # 0.39 is less than twice 0.2
        g["FRN"] = zigzag(0.3, 0.4); foreach(s -> g[s] = zigzag(0.72, 0.96), ("BOU", "FRD", "TUC", "NEW")); g["FRN"] = zigzag(3.0, 4.0); @test isempty(GR.noisy_stations(g, 1500))      # 5 against 1.2 nT/min: storm, nothing is judged
        g = calm(); g["NEW"] = zigzag(0.33, 0.44); @test isempty(GR.noisy_stations(g, 1500)); g["NEW"] = zigzag(0.39, 0.52); @test GR.noisy_stations(g, 1500) == ["NEW"]      # 2.75 and 3.25 times
        g = calm(); g["CMO"] = zigzag(30, 40); @test isempty(GR.noisy_stations(g, 1500))                                    # auroral stations are not judged
        g = calm(); delete!(g, "TUC"); delete!(g, "NEW"); g["FRN"] = zigzag(3.0, 4.0); @test isempty(GR.noisy_stations(g, 1500))      # two others are not enough
        g = calm(); x, y = zigzag(3.0, 4.0); x[1:800] .= NaN; g["FRN"] = (x, y); @test isempty(GR.noisy_stations(g, 1500))      # less than half a day of data
    end
    @testset "limits and probabilities belong together" begin
        for (k, (_, issue)) in enumerate(cases), o in outlooks(f, station_data(k), wind_data(k), start_of(k), issue), s in (0.0, 0.2)
            L = [limit(f, o, q; shift=s) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)]; @test issorted(L) && L[1] >= 0
            P = [probability(f, o, t; shift=s) for t in (0, 1, 18, 42, 66, 90, 1e6)]; @test issorted(P; rev=true) && all(p -> 0 <= p <= 1, P)
            for q in (0.5, 0.9, 0.99); u = limit(f, o, q; shift=s); u > 0 && @test probability(f, o, u; shift=s) ≈ 1 - q atol=1e-6; end
            for q in (0.9998, 0.99999); @test probability(f, o, limit(f, o, q; shift=s); shift=s) ≈ 1 - q rtol=1e-6; end        # inside the exponential tail
        end
        # Tail by hand: a table with residual 1 at level 0.995 and 3 at the last level 0.9995 loses a factor of ten in probability per two units of the spread.
        flat = GR.Ensemble[f.centre, f.spread]; hand = Forecaster(f.inputs, flat[1], flat[2], [0.5, 0.995, 0.9995], repeat([0.0 1.0 3.0], size(f.residual, 1)), f.class_edges, f.shock, f.shock_rows, f.rate, ""); o = Outlook("BOU", DateTime(2024), 0.0, 1.0, 1, 1, 5)
        @test probability(hand, o, expm1(3.0)) ≈ 5e-4 rtol=1e-9; @test probability(hand, o, expm1(5.0)) ≈ 5e-5 rtol=1e-9; @test probability(hand, o, expm1(7.0)) ≈ 5e-6 rtol=1e-9; @test limit(hand, o, 0.99995) ≈ expm1(5.0) rtol=1e-6
    end
    @testset "hand calculations" begin
        n = 1700; c(v) = fill(Float64(v), n); W = GR.Wind(c(0), c(0), c(-5), c(5), c(400), c(5), c(235), c(6e4))
        @test W.tau[end] ≈ (235 - 14)*6371.2/(60*400) rtol=1e-6                 # 58.67 min
        @test W.phi[end] ≈ 0.861774 rtol=1e-5                                   # 1e-4 * 400^(4/3) * 5^(2/3) * sin(90 deg)^(8/3)
        @test W.p[end] ≈ 1.6726e-6*5*400^2 rtol=1e-6                            # 1.338 nPa
        @test GR.Wind(c(0), c(0), c(5), c(5), c(400), c(5), c(235), c(6e4)).phi[end] ≈ 0 atol=1e-6         # northward field: no coupling
        jump = [fill(400.0, 1600); fill(520.0, 100)]; field = [fill(5.0, 1600); fill(17.0, 100)]; S = GR.Wind(c(0), c(0), c(0), field, jump, c(5), c(235), c(6e4))
        @test maximum(filter(isfinite, S.sb)) ≈ 12 && maximum(filter(isfinite, S.sv)) ≈ 120
        # An issue ten minutes after a step at minute 1601: the median of five minutes shows it from minute 1603 on; travel time 45.1 min at 520 km/s.
        F = zeros(Float32, length(GR.wind_names())); GR.wind_features!(F, S, 1615, 5); at(name) = F[findfirst(==(name), GR.wind_names())]
        @test at("s_b") ≈ 12 && at("s_v") ≈ 120 && 28 < at("s_t") < 47
        # Dipole latitude of Boulder with the 2020 pole (80.65 N, 72.68 W) by spherical trigonometry: 47.95 deg.
        @test GR.dipole_coordinates(40.137, -105.237)[1] ≈ asind(sind(40.137)*sind(80.65) + cosd(40.137)*cosd(80.65)*cosd(-105.237 + 72.68)) atol=1e-9
        @test GR.dipole_coordinates(80.65, -72.68)[1] ≈ 90 atol=1e-5
        # Sun at the June solstice 2024 (day 173, 12:00 UTC): declination 23.44 deg, equation of time -1.8 min, so longitude +0.45 deg.
        lat, lon = GR.subsolar(173, 720); @test lat ≈ 23.44 atol=0.1; @test lon ≈ 0.45 atol=0.15
    end
    @testset "a blinded plasma instrument" begin
        # Usual proton temperature at 290 km/s: 1000(0.031*290 - 5.1)^2 = 15132 K; three times that is 45396 K.
        slow = fill(290.0, 200); T = fill(15132.0, 200); clean(v, t) = GR.trusted_plasma(v, fill(5.0, length(v)), t)
        @test all(isfinite, clean(slow, T)[1])                                                          # genuine slow wind stays
        T[100] = 45390; @test all(isfinite, clean(slow, T)[1]); T[100] = 45410; r = clean(slow, T); @test findall(isnan, r[1]) == [100] && findall(isnan, r[2]) == [100]
        T[[80, 90]] .= 7e4; @test findall(isnan, clean(slow, T)[1]) == [80; 90; 100:139]                # the third false reading within an hour makes every slow one false, until the first is an hour old
        slow[110:120] .= 316; @test !any(isnan, clean(slow, T)[1][110:120]); slow[110:120] .= 314; @test all(isnan, clean(slow, T)[1][110:120])      # after three false ones the limit is 315 km/s
        slow[150:160] .= 314; @test !any(isnan, clean(slow, T)[1][150:160]); T[150] = 7e4; @test !any(isnan, clean(slow, T)[1][150:160])      # otherwise a reading above 300 km/s stays, however hot
        @test all(isfinite, clean(fill(290.0, 200), fill(NaN, 200))[1])                                 # unknown temperature: no judgement
        # A field step of 12 nT at minute 1601, seen from minute 1603 on, while all speeds are false. Travel times over (235 - 14) Re by hand.
        c(x) = fill(Float64(x), 1700); travel(speed) = (235 - 14)*6371.2/(60speed); names = GR.wind_names(); inputs(W, i) = (F = zeros(Float32, length(names)); GR.wind_features!(F, W, i, 5); n -> F[findfirst(==(n), names)])
        field(step) = [fill(5.0, 1600); fill(5.0 + step, 100)]; blinded(step; v=c(290), t=c(7e4)) = GR.Wind(c(0), c(0), c(-1), field(step), v, c(5), c(235), t)
        W = blinded(12); @test W.tau[1602] ≈ travel(420) rtol=1e-6; @test W.tau[1603] ≈ travel(850) rtol=1e-6; at = inputs(W, 1615)
        @test at("s_b") ≈ 12 && isnan(at("s_v")) && isnan(at("s_vnew")) && at("s_age") == 12; @test at("s_t") ≈ 1603 - 1615 + travel(850) rtol=1e-5
        @test blinded(7.9).tau[1603] ≈ travel(420) rtol=1e-6                                            # too small a step
        W = blinded(12; v=[fill(290.0, 1604); fill(900.0, 96)], t=[fill(7e4, 1604); fill(3e5, 96)]); @test W.tau[1606] ≈ travel(850) rtol=1e-6; @test W.tau[1607] ≈ travel(900) rtol=1e-6      # the third reading behind the front counts
        # From minute 1607 on the minutes 1603 to 1606 count with the measured speed, before that with the assumed one (coupling for Bz = -1 nT, By = 0).
        @test GR.travel_time(W, 1603, 1606) ≈ travel(850) rtol=1e-6; @test GR.travel_time(W, 1603, 1607) ≈ travel(900) rtol=1e-6; @test GR.travel_time(W, 1602, 1607) ≈ travel(420) rtol=1e-6
        @test GR.coupling(W, 1604, 1606) ≈ 1e-4*850^(4/3) rtol=1e-5; @test GR.coupling(W, 1604, 1607) ≈ 1e-4*900^(4/3) rtol=1e-5
        early, late = inputs(W, 1611), inputs(W, 1612); @test early("s_t") ≈ 1603 - 1611 + travel(850) rtol=1e-5; @test late("s_t") ≈ 1603 - 1612 + travel(900) rtol=1e-5; @test isnan(early("s_vnew")) && late("s_vnew") ≈ 900
        W = blinded(12; v=c(500), t=c(8e4)); @test W.since[1603] == 1604; @test GR.travel_time(W, 1603, 1604) ≈ travel(500) rtol=1e-6; @test W.tau[1604] ≈ travel(500) rtol=1e-6; @test inputs(W, 1615)("s_v") ≈ 0 atol=1e-6      # a complete record: one minute after the step the speed is known, and a steady speed means no shock
        # Few readings around the front: 400 km/s until minute 1598, then 700, 720 and 710 km/s at the minutes 1605, 1612 and 1618. Until the third one the speed step is unknown, not zero; then it is
        # the middle one of the three minus the speed before the front.
        few(pairs...; until=1598) = (v = fill(NaN, 1700); v[1:until] .= 400; for (i, x) in pairs; v[i] = x; end; v)
        W = blinded(12; v=few(1605 => 700, 1612 => 720, 1618 => 710), t=c(1e5)); at = inputs(W, 1615); @test at("s_b") ≈ 12 && isnan(at("s_v")) && isnan(at("s_q")) && at("s_t") ≈ 1603 - 1615 + travel(850)
        at = inputs(W, 1623); @test at("s_v") ≈ 310 && at("s_vnew") ≈ 710 && at("s_t") ≈ 1603 - 1623 + travel(710)
        @test GR.travel_time(blinded(12; v=few(1604 => 900, 1605 => 600, 1606 => 910), t=c(1e5)), 1603, 1606) ≈ travel(900) rtol=1e-6      # one odd reading among the three does not matter
        W = blinded(12; v=few(1604 => 900, 1605 => 900, 1606 => 900; until=1601), t=c(1e5)); @test GR.travel_time(W, 1603, 1605) ≈ travel(850) rtol=1e-6; @test GR.travel_time(W, 1603, 1606) ≈ travel(900) rtol=1e-6      # the reading of the front minute 1601 does not count
        # The same for a step too small for the assumed speed: without a reading from behind the front (minute 1601) its speed step is unknown.
        for until in (1598, 1601); at = inputs(blinded(6; v=few(; until), t=c(1e5)), 1625); @test at("s_b") ≈ 6 && at("s_t") ≈ 1603 - 1625 + travel(400) && isnan(at("s_v")); end; @test inputs(blinded(6; v=few(1603 => 460, 1604 => 460, 1605 => 460), t=c(1e5)), 1615)("s_v") ≈ 60
        # A field that rises in two stages (8, 13, 14.5 nT) has its largest step at minute 1609, eight minutes behind the front. The speed step of the front, seen by the readings of the minutes 1601 to 1606, belongs to it.
        B = [fill(8.0, 1600); fill(13.0, 6); fill(14.5, 94)]; W = GR.Wind(c(0), c(0), c(-1), B, few((i => 560 for i in 1601:1606)...; until=1600), c(5), c(235), c(1e5)); at = inputs(W, 1617)
        @test at("s_b") ≈ 6.5 && at("s_age") == 8 && at("s_v") ≈ 160
        # No reading during the last 90 minutes: the speed is carried forward, but its step and that of the pressure are unknown, not zero. The field shows its own steps (none here).
        quiet = [fill(400.0, 1610); fill(NaN, 90)]; W = GR.Wind(c(0), c(0), c(-1), field(0), quiet, c(5), c(235), c(6e4)); at = inputs(W, 1700); @test at("l_v5") ≈ 400 && at("jb_t") == 0 && at("l_jb30") == 0 && all(q -> isnan(at(q)), ("jv_t", "jp_t", "l_jv30", "l_jp30"))
        # The rule for a shock ahead: field step and speed step, or a large field step while the speed is unknown.
        x = zeros(Float32, length(GR.feature_names())); flagged(b, v) = (x[f.shock_rows[1]] = b; x[f.shock_rows[2]] = v; k = GR.class_of(f, "FRD", 1.0, x); shock_ahead(f, Outlook("FRD", DateTime(2024), 1.0, 0.3, k, 1, 5)))
        @test [flagged(b, v) for (b, v) in ((4, 15), (3.9, 100), (4, 14.9), (8, 0), (8, NaN), (7.9, NaN), (NaN, NaN))] == [true, false, false, false, true, false, false]
        # The shock of 19 January 2026, 19:19 UTC (191 nT/min at Newport), as the ACE real-time record showed it eleven minutes earlier: a steady 270 to 311 km/s (more than 900 km/s once the instrument had recovered).
        w = Float64.(reshape(reinterpret(Float32, read(joinpath(HERE, "blind.bin"))), LENGTH, 8)); W = GR.Wind(w[:,1], w[:,2], w[:,3], w[:,4], w[:,5], w[:,6], w[:,8], w[:,7]); at = inputs(W, BACK + 1); speeds = filter(isfinite, w[BACK-184:BACK-4, 5]); @test length(speeds) > 30 && median(speeds) < 300 && maximum(speeds) < 320      # three hours of false speeds
        for r in table("blind.csv"); e = parse(Float64, r[2]); @test (isnan(e) && isnan(at(r[1]))) || abs(at(r[1]) - e) <= 2e-4*max(1, abs(e)); end
        @test flagged(at("s_b"), at("s_v")) && 5 < at("s_t") < 25                                       # recognised, and expected within the forecast window
    end
    @testset "outcome" begin
        t0 = DateTime(2024); issue = t0 + Minute(100); i = 101; flat() = (zeros(200), zeros(200))
        for (at, want) in ((i, 0.0), (i+1, 5.0), (i+30, 5.0), (i+31, 0.0))      # a step of (3, 4) nT at one minute counts for the centres I+1 ... I+30 only
            x, y = flat(); x[at:end] .= 3; y[at:end] .= 4; @test GR.outcome(GR.minute_rates(x, y), t0, issue) == want
        end
        x, y = flat(); x[i+12] = NaN; @test isnan(GR.outcome(GR.minute_rates(x, y), t0, issue)); @test isnan(GR.outcome(GR.minute_rates(zeros(120), zeros(120)), t0, issue))
    end
    @testset "trees of a hand-made ensemble" begin
        # tree 1: x1 <= 2 -> 1; else (x2 <= -1 -> 10, else 20), missing x2 goes left. tree 2: a single leaf 0.5. tree 3: missing counts as zero.
        lines = ["ensemble demo 3 100", "3", "1 2", "2 -1", "8 10", "-1 -2", "1 -3", "1 10 20", "1", "0.5", "2", "1", "-0.5", "0", "-1", "-2", "1000 2000"]
        name, e, next = GR.read_ensemble(lines, 1); @test name == "demo" && next == length(lines) + 1
        @test e([2.0, 0.0]) == 100 + 1 + 0.5 + 2000; @test e([2.1, -1.0]) == 100 + 10 + 0.5 + 2000; @test e([2.1, 0.0]) == 100 + 20 + 0.5 + 2000; @test e([2.1, NaN]) == 100 + 10 + 0.5 + 2000
        @test e([-1.0, 5.0]) == 100 + 1 + 0.5 + 1000; @test e([NaN, 0.0]) == 100 + 20 + 0.5 + 2000      # tree 1 sends a missing x1 right, tree 3 takes it as zero
    end
    @testset "online correction" begin
        o(station, issue, centre) = Outlook(station, issue, centre, 0.3, 1, 1, 5); t = DateTime(2024); c = Corrector(f); r = f.rate; @test r > 0
        a = o("FRD", t, log1p(1.0)); b = o("FRD", t + Minute(1), log1p(30.0)); u = record!(c, f, a); v = record!(c, f, b); @test u == limit(f, a, 0.9) && correction(c, a) == 0
        settle!(c, "FRD", t, u + 1); @test correction(c, a) ≈ 0.9r && correction(c, b) == 0      # exceeded: the quiet state moves up, the disturbed state does not
        settle!(c, "FRD", t + Minute(1), v - 1e-3); @test correction(c, b) ≈ -0.1r               # held: down
        settle!(c, "FRD", t, u + 1); @test correction(c, a) ≈ 0.9r                               # a second report of the same forecast changes nothing
        record!(c, f, o("FRD", t + Minute(2), log1p(1.0))); settle!(c, "FRD", t + Minute(2), NaN); @test correction(c, a) ≈ 0.9r && isempty(c.waiting)
        @test correction(c, o("CMO", t, log1p(1.0))) == 0
        c5 = Corrector(f; minutes=5); w = record!(c5, f, a); settle!(c5, "FRD", t, w + 1); @test correction(c5, a) ≈ 4.5r        # a forecast every five minutes: five times the step
        record!(c, f, o("CMO", t, log1p(9.0))); p = tempname(); save_corrector(p, c); d = load_corrector(p); @test d.shift == c.shift && d.waiting == c.waiting && d.rate == c.rate; rm(p)
        # Outcomes twice as widely spread as the model believes: the share of exceeded limits returns to one in ten.
        rng = MersenneTwister(1); c = Corrector(10r, Dict{Tuple{String,Bool},Float64}(), Dict{Tuple{String,DateTime},Tuple{Bool,Float64}}()); miss = Float64[]; y = Float64[]
        for i in 1:60000
            q = o("FRD", t + Minute(i), log1p(1.0)); w = record!(c, f, q); push!(y, expm1(q.centre + 0.6randn(rng))); push!(miss, y[end] > w); i > 31 && settle!(c, "FRD", t + Minute(i - 31), y[i-31])
        end
        @test mean(miss[1:200]) > 0.15; @test mean(miss[20001:end]) ≈ 0.1 atol=0.01              # three standard errors of 40000 draws are 0.0045
        # Thirty days of forecasts every five minutes. An instrument that stands still never exceeds a limit, and a noisy one always does.
        for (rate, bound) in ((0.0, -0.1), (1e6, 1.0))
            c = Corrector(f; minutes=5); q = o("FRD", t, log1p(1.0)); loud = o("FRD", t, log1p(30.0))
            for i in 1:8640, z in (o("FRD", t + Minute(5i), log1p(1.0)), o("FRD", t + Minute(5i + 1), log1p(30.0))); record!(c, f, z); settle!(c, "FRD", z.issue, rate); end
            @test correction(c, q) == correction(c, loud) == bound
            @test record!(c, f, q) == limit(f, q, 0.9; shift=bound)
            settle!(c, "FRD", t, rate > 0 ? 0.0 : 1e6); @test correction(c, q) ≈ bound + 5r*(rate > 0 ? -0.1 : 0.9)      # the next good outcome moves it back at once
        end
        # A state file from a version without bounds is brought within them, and one with a shift that is no number is refused.
        p = tempname(); write(p, "ground-rate-corrector 1\n0.005\nshift FRD 0 -3.2\nshift FRD 1 7.5\nshift BOU 0 0.25\n"); d = load_corrector(p)
        @test d.shift == Dict(("FRD", false) => -0.1, ("FRD", true) => 1.0, ("BOU", false) => 0.25); write(p, "ground-rate-corrector 1\n0.005\nshift FRD 0 NaN\n"); @test_throws ErrorException load_corrector(p); rm(p)
    end
    @testset "the ground correction rejects malformed restart records" begin
        mktempdir() do folder
            p = joinpath(folder, "correction.txt")
            function state(rows; rate="0.005")
                write(p, "ground-rate-corrector 1\n", rate, "\n", rows)
                return load_corrector(p)
            end
            stamp = "2026-01-01T00:05:00"
            opened = "open BOU $stamp 1 12.5\n"
            restored = state("shift BOU 0 0.1\r\n" * opened)
            @test restored.shift[("BOU", false)] == 0.1
            blocked = mkdir(joinpath(folder, "blocked"))
            marker = joinpath(blocked, "example")
            write(marker, "existing")
            @test_throws Base.IOError save_corrector(blocked, restored)
            @test isfile(marker) && read(marker, String) == "existing"
            save_corrector(p, restored)
            @test load_corrector(p).waiting == restored.waiting
            @test restored.waiting[("BOU", DateTime(stamp))] == (true, 12.5)
            for v in ("0", "-1", "Inf", "NaN", "absent")
                @test_throws ErrorException state(""; rate=v)
            end
            for text in ("shift BOU 2 0.1", "shift XYZ 0 0.1", "shift BOU 0 0.1 extra",
                         "shift BOU 0 0.1\nshift BOU 0 0.2", "shift BOU 1", "shift BOU 0 x",
                         "other BOU $stamp 1 12.5", "open XYZ $stamp 0 2", "open BOU $stamp 2 2",
                         "open BOU $stamp 0 -1", "open BOU $stamp 0 Inf", "open BOU $stamp 1 NaN",
                         "open BOU $stamp 0 2 extra", "open BOU tomorrow 0 2", "open BOU $stamp 1",
                         opened * "open BOU $stamp 0 2", "")
                @test_throws ErrorException state(text * "\n")
            end
            write(p, "ground-rate-corrector 1\n")
            @test_throws ErrorException load_corrector(p)
            write(p, "")
            @test_throws ErrorException load_corrector(p)
        end
    end
    @testset "rules that a planted mistake had passed" begin
        # Every field swings by `a` nT from minute to minute, so its rate is `a` nT/min in every minute.
        swing(a, n) = [isodd(k) ? 1000.0 + a : 1000.0 for k in 1:n]; flat(n) = fill(5000.0, n); others = ("NEW", "FRD", "TUC", "BSL")
        # A step of 30 nT at BOU is a fault when three quiet stations contradict it. Silent stations contradict nothing.
        for (silent, taken_out) in ((0, true), (1, true), (2, false), (4, false))
            n = 200; x = swing(1.0, n); x[151:end] .+= 30; ground = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}("BOU" => (x, flat(n)))
            for (j, s) in enumerate(others); z = swing(1.0, n); j <= silent && (z[140:165] .= NaN); ground[s] = (z, flat(n)); end
            rates = GR.without_jumps(ground, 100, n)["BOU"][3]; @test isnan(rates[151]) == taken_out && (taken_out || rates[151] >= 29)
        end
        # The age of the wind is that of its field. The speed may be newer or older.
        i = BACK + 1; W = wind_data(1); full = merge(W, (bz=fill(-2.0, LENGTH), v=fill(400.0, LENGTH))); old(v) = (z = copy(v); z[i-24:end] .= NaN; z); age(wind) = only(unique(o.wind_age for o in outlooks(f, station_data(1), wind, start_of(1), cases[1][2])))
        @test age(full) == 5 && age(merge(full, (bz=old(full.bz),))) == 25 && age(merge(full, (v=old(full.v),))) == 5
        # A station counts as disturbed above 8 nT/min in the auroral zone and above 2 nT/min elsewhere.
        disturbed(s, rate) = GR.isdisturbed(Outlook(s, DateTime(2026), log1p(rate), 0.3, 1, 1, 5))
        @test all(s -> !disturbed(s, 7.9) && disturbed(s, 8.1), GR.GROUPS.auroral) && all(s -> !disturbed(s, 1.9) && disturbed(s, 2.1), (GR.GROUPS.middle..., GR.GROUPS.low...))
        # An instrument is judged by its last day. Noise that ended a day ago no longer counts, and noise of the last day counts after two good days.
        n = 3 * 1440; day = 2 * 1440 + 1:n; record(before, after) = (z = swing(before, n); z[day] .= swing(after, n)[day]; Dict("FRN" => (z, flat(n)), (s => (swing(0.5, n), flat(n)) for s in others)...))
        @test isempty(noisy_stations(record(5.0, 0.5), n)) && noisy_stations(record(0.5, 5.0), n) == ["FRN"]
        # A missing value that the trees treat as zero goes to the left of a threshold of exactly zero, as zero itself does.
        _, tree, _ = GR.read_ensemble(["ensemble centre 1 0.0", "2", "1", "0.0", "0", "-1", "-2", "10 20"], 1); @test tree([NaN32]) == tree([0f0]) == 10 && tree([1f0]) == 20
    end
    @testset "alert cut-offs" begin
        # The cut-offs written by the cross-validation (results/q9f_cuts.json), first at any time, second while the threshold was not exceeded during the last half hour.
        for (stations, cuts) in ((("BRW", "DED", "CMO", "SIT"), ((0.44, 0.26), (0.40, 0.24), (0.34, 0.24), (0.32, 0.22))), (("SHU", "NEW", "BOU", "FRD", "FRN", "TUC", "BSL", "GUA", "HON", "SJG"), ((0.28, 0.16), (0.32, 0.22), (0.22, 0.20), (0.22, 0.20))))
            for s in stations, (t, (always, below)) in zip((18, 42, 66, 90), cuts); @test alert_cutoff(s, t, true) == always && alert_cutoff(s, t, false) == below; end
        end
    end
    include("ground_model_checks.jl")
    @testset "a damaged model file is refused" begin
        L = readlines(MODEL); p = tempname(); write(p, join([L[1:8]; "0 0 1"; L[10:end]], "\n")); @test_throws Exception load_forecaster(p)
        write(p, join(["something else"; L[2:end]], "\n")); @test_throws Exception load_forecaster(p); write(p, join(L[1:end-3], "\n")); @test_throws Exception load_forecaster(p)
        write(p, join([L[1:2]; L[3] * " unknown_input"; L[4:end]], "\n")); @test_throws Exception load_forecaster(p); rm(p)
    end
end
end
