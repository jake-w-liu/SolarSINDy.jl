using Test
using SolarSINDy
using SolarSINDy: BSON
using DataFrames
using Dates
using Random
using Statistics

# ---------------------------------------------------------------------------
# Synthetic hourly frame with closed-form records.
#
#   row i  <->  record tag  start + Hour(i - 1)
#   V(i)   = 300 + 10 i
#   Bz(i)  = 5 - i/2                (i <= 30)   northward for i <= 9
#          = -10 + (i - 30)         (i > 30)    northward again for i > 40
#   By(i)  = -3 + i/4
#   n(i)   = 1 + i/2
#   Dst(i) = -5 - 2 i
#
# Every oracle below is written as an explicit number or an explicit record
# index, never by re-running the builder's index arithmetic.
# ---------------------------------------------------------------------------

const _AnalogG_START = DateTime(2015, 3, 1, 0)
const _AnalogG_HOURS = 72

_gbm_speed(i) = 300.0 + 10.0 * i
_gbm_bz(i) = i <= 30 ? 5.0 - 0.5 * i : -10.0 + 1.0 * (i - 30)
_gbm_by(i) = -3.0 + 0.25 * i
_gbm_density(i) = 1.0 + 0.5 * i
_gbm_dst(i) = -5.0 - 2.0 * i

function _gbm_frame(hours::Int=_AnalogG_HOURS)
    rows = 1:hours
    speed = [_gbm_speed(i) for i in rows]
    density = [_gbm_density(i) for i in rows]
    return DataFrame(
        time_utc=[_AnalogG_START + Hour(i - 1) for i in rows],
        V=speed,
        Bz=[_gbm_bz(i) for i in rows],
        By=[_gbm_by(i) for i in rows],
        n=density,
        Pdyn=[dynamic_pressure(density[i], speed[i]) for i in rows],
        Dst=[_gbm_dst(i) for i in rows],
    )
end

"Record tag of row `i` of the synthetic frame."
_gbm_tag(i::Int) = _AnalogG_START + Hour(i - 1)

"Issue time whose latest Dst record is row `i`."
_gbm_issue(i::Int) = _gbm_tag(i)

function _gbm_additive_problem()
    rng = MersenneTwister(20260817)
    n_train, n_test, p = 20_000, 5_000, 5
    X = rand(rng, n_train + n_test, p) .* 4.0 .- 2.0
    signal(x) = 3.0 * sin(2.0 * x[1]) + 1.5 * x[2] + 2.0 * (x[3] > 0.3) -
                0.75 * x[4]^2 + 0.5 * abs(x[5])
    y = [signal(view(X, i, :)) for i in axes(X, 1)]
    return (
        X_train=X[1:n_train, :], y_train=y[1:n_train],
        X_test=X[n_train+1:end, :], y_test=y[n_train+1:end],
    )
end

_gbm_rmse(a, b) = sqrt(mean(abs2, a .- b))

@testset verbose=true "Operational analog ensemble boosted models" begin

    @testset "Direct-GBM schema constants" begin
        @test length(DIRECT_GBM_EXTRA_FEATURE_NAMES) == 11
        @test DIRECT_GBM_DST_LAG_HOURS == (1, 2, 3, 4, 5, 6, 12, 24)
        @test DIRECT_GBM_VBS_LAG_STEPS == (1, 2, 3)
        @test DIRECT_GBM_FEATURE_COUNT == 29
        @test DIRECT_GBM_FEATURE_COUNT == 18 + length(DIRECT_GBM_EXTRA_FEATURE_NAMES)
        @test allunique(DIRECT_GBM_EXTRA_FEATURE_NAMES)
        @test GBM_DEFAULT_SEED == 22022026
    end

    @testset "Direct extra features: hand-computed oracle" begin
        frame = _gbm_frame()
        issue = _gbm_issue(31)
        X, ok = direct_gbm_extra_features(frame, [issue])

        @test size(X) == (1, 11)
        @test ok isa BitVector
        @test ok[1]

        # Dst lags j in {1..6, 12, 24} read rows 30, 29, 28, 27, 26, 25, 19, 7,
        # i.e. Dst = -5 - 2i evaluated there.
        @test X[1, 1] == -65.0
        @test X[1, 2] == -63.0
        @test X[1, 3] == -61.0
        @test X[1, 4] == -59.0
        @test X[1, 5] == -57.0
        @test X[1, 6] == -55.0
        @test X[1, 7] == -43.0
        @test X[1, 8] == -19.0

        # VBs lag L reads driver record t-1-L, i.e. rows 29, 28, 27, with
        # VBs = V * max(0, -Bz) / 1000.
        @test X[1, 9] ≈ 590.0 * 9.5 / 1000.0 atol = 1e-12
        @test X[1, 10] ≈ 580.0 * 9.0 / 1000.0 atol = 1e-12
        @test X[1, 11] ≈ 570.0 * 8.5 / 1000.0 atol = 1e-12
        @test X[1, 9] ≈ 5.605 atol = 1e-12
        @test X[1, 10] ≈ 5.22 atol = 1e-12
        @test X[1, 11] ≈ 4.845 atol = 1e-12

        # Northward driver records rectify to exactly zero coupling: rows 42, 41
        # and 40 carry Bz = +2, +1 and 0.
        Xn, okn = direct_gbm_extra_features(frame, [_gbm_issue(44)])
        @test okn[1]
        @test Xn[1, 9] == 0.0
        @test Xn[1, 10] == 0.0
        @test Xn[1, 11] == 0.0
        @test Xn[1, 1] == -91.0   # Dst at row 43

        # Batched evaluation must equal single-issue evaluation row by row.
        issues = [_gbm_issue(i) for i in (31, 44, 60)]
        Xb, okb = direct_gbm_extra_features(frame, issues)
        @test okb == BitVector([true, true, true])
        @test Xb[1, :] == X[1, :]
        @test Xb[2, :] == Xn[1, :]
    end

    @testset "Direct extra features: incompleteness and gaps" begin
        frame = _gbm_frame()

        # Row 20 is not referenced by issue row 31 (lags hit 30..25, 19, 7), so
        # deleting it must leave the row untouched; deleting row 28 (Dst lag 3
        # and VBs lag 2) must invalidate it.
        reference, _ = direct_gbm_extra_features(frame, [_gbm_issue(31)])
        without_20 = frame[Not(20), :]
        X20, ok20 = direct_gbm_extra_features(without_20, [_gbm_issue(31)])
        @test ok20[1]
        @test X20[1, :] == reference[1, :]

        without_28 = frame[Not(28), :]
        X28, ok28 = direct_gbm_extra_features(without_28, [_gbm_issue(31)])
        @test !ok28[1]
        @test all(isnan, X28)

        # Dst lag 24 is unavailable before row 25.
        Xearly, okearly = direct_gbm_extra_features(frame, [_gbm_issue(24)])
        @test !okearly[1]
        @test all(isnan, Xearly)
        Xfirst, okfirst = direct_gbm_extra_features(frame, [_gbm_issue(25)])
        @test okfirst[1]
        @test Xfirst[1, 8] == _gbm_dst(1)

        # A NaN in any required record invalidates the row.
        for (row, label) in ((19, "Dst lag 12"), (7, "Dst lag 24"))
            holed = copy(frame)
            holed.Dst[row] = NaN
            Xh, okh = direct_gbm_extra_features(holed, [_gbm_issue(31)])
            @test !okh[1] || error("$label hole was ignored")
            @test all(isnan, Xh)
        end
        holed_speed = copy(frame)
        holed_speed.V[27] = NaN            # VBs lag 3
        Xs, oks = direct_gbm_extra_features(holed_speed, [_gbm_issue(31)])
        @test !oks[1]
        holed_bz = copy(frame)
        holed_bz.Bz[29] = NaN              # VBs lag 1
        Xz, okz = direct_gbm_extra_features(holed_bz, [_gbm_issue(31)])
        @test !okz[1]

        # Missing values expressed as `missing` behave like NaN.
        missing_frame = copy(frame)
        missing_frame.Dst = convert(Vector{Union{Missing,Float64}}, missing_frame.Dst)
        missing_frame.Dst[30] = missing
        Xm, okm = direct_gbm_extra_features(missing_frame, [_gbm_issue(31)])
        @test !okm[1]
    end

    @testset "Direct extra features: post-issue mutation invariance" begin
        frame = _gbm_frame()
        issue = _gbm_issue(31)
        reference, ok_reference = direct_gbm_extra_features(frame, [issue])
        @test ok_reference[1]

        # Every record tagged at or after the issue hour is future information.
        mutated = copy(frame)
        for row in 31:nrow(mutated)
            mutated.V[row] = 1.0e4 - 7.0 * row
            mutated.Bz[row] = -250.0 + row
            mutated.By[row] = 137.0 - row
            mutated.n[row] = 90.0 + row
            mutated.Pdyn[row] = 55.0
            mutated.Dst[row] = -900.0 + row
        end
        Xmut, okmut = direct_gbm_extra_features(mutated, [issue])
        @test okmut[1]
        @test Xmut[1, :] == reference[1, :]

        blanked = copy(frame)
        for row in 31:nrow(blanked)
            blanked.V[row] = NaN
            blanked.Bz[row] = NaN
            blanked.By[row] = NaN
            blanked.n[row] = NaN
            blanked.Pdyn[row] = NaN
            blanked.Dst[row] = NaN
        end
        Xblank, okblank = direct_gbm_extra_features(blanked, [issue])
        @test okblank[1]
        @test Xblank[1, :] == reference[1, :]

        # The invariance check is only meaningful if a pre-issue mutation does
        # move the features.
        earlier = copy(frame)
        earlier.Dst[30] += 1.0
        Xearlier, _ = direct_gbm_extra_features(earlier, [issue])
        @test Xearlier[1, 1] == reference[1, 1] + 1.0
        @test Xearlier[1, 2:end] == reference[1, 2:end]

        earlier_bz = copy(frame)
        earlier_bz.Bz[28] -= 1.0           # VBs lag 2 becomes more southward
        Xbz, _ = direct_gbm_extra_features(earlier_bz, [issue])
        @test Xbz[1, 10] ≈ 580.0 * 10.0 / 1000.0 atol = 1e-12
        @test Xbz[1, 10] > reference[1, 10]
    end

    @testset "Frame validation" begin
        frame = _gbm_frame()
        @test_throws ArgumentError direct_gbm_extra_features(
            select(frame, Not(:Pdyn)), [_gbm_issue(31)])
        @test_throws ArgumentError gbm_driver_targets(
            select(frame, Not(:By)), [_gbm_issue(31)], 3)

        duplicated = vcat(frame, frame[31:31, :])
        @test_throws ArgumentError direct_gbm_extra_features(duplicated, [_gbm_issue(31)])

        @test_throws ArgumentError gbm_driver_targets(frame, [_gbm_issue(31)], 0)
    end

    @testset "GDC targets: hand-computed oracle" begin
        frame = _gbm_frame()
        issue = _gbm_issue(31)

        # k = 1: target record is row 31, base record is row 30.
        bz, by, dlogv, dlogn = gbm_driver_targets(frame, [issue], 1)
        @test bz[1] == -9.0
        @test by[1] == 4.75
        @test dlogv[1] ≈ log(610.0) - log(600.0) atol = 1e-14
        @test dlogn[1] ≈ log(16.5) - log(16.0) atol = 1e-14

        # k = 3: target record is row 33.
        bz3, by3, dlogv3, dlogn3 = gbm_driver_targets(frame, [issue], 3)
        @test bz3[1] == -7.0
        @test by3[1] == 5.25
        @test dlogv3[1] ≈ log(630.0) - log(600.0) atol = 1e-14
        @test dlogn3[1] ≈ log(17.5) - log(16.0) atol = 1e-14
        @test dlogv3[1] > dlogv[1] > 0.0

        # k = 7 on a southward record.
        bz7, by7, dlogv7, dlogn7 = gbm_driver_targets(frame, [issue], 7)
        @test bz7[1] == -3.0               # row 37
        @test by7[1] == 6.25
        @test dlogv7[1] ≈ log(670.0) - log(600.0) atol = 1e-14
        @test dlogn7[1] ≈ log(19.5) - log(16.0) atol = 1e-14

        # Targets are reported as NaN when the target record is outside the
        # frame, and independently when a logarithm is undefined.
        bze, bye, dve, dne = gbm_driver_targets(frame, [_gbm_issue(72)], 3)
        @test all(isnan, (bze[1], bye[1], dve[1], dne[1]))

        nonpositive = copy(frame)
        nonpositive.V[33] = 0.0
        bzn, byn, dvn, dnn = gbm_driver_targets(nonpositive, [issue], 3)
        @test bzn[1] == -7.0
        @test byn[1] == 5.25
        @test isnan(dvn[1])
        @test dnn[1] ≈ log(17.5) - log(16.0) atol = 1e-14

        holed = copy(frame)
        holed.By[33] = NaN
        _, byh, dvh, _ = gbm_driver_targets(holed, [issue], 3)
        @test isnan(byh[1])
        @test dvh[1] ≈ log(630.0) - log(600.0) atol = 1e-14

        # Batched evaluation agrees with single-issue evaluation.
        issues = [_gbm_issue(i) for i in (31, 40, 55)]
        bzb, byb, dvb, dnb = gbm_driver_targets(frame, issues, 3)
        @test bzb[1] == bz3[1] && byb[1] == by3[1]
        @test dvb[1] == dlogv3[1] && dnb[1] == dlogn3[1]
        @test bzb[2] == _gbm_bz(42)
        @test dvb[3] ≈ log(_gbm_speed(57)) - log(_gbm_speed(54)) atol = 1e-14
    end

    @testset "Direct feature combiner" begin
        if isdefined(SolarSINDy, :analog_feature_matrix)
            frame = _gbm_frame()
            issues = [_gbm_issue(i) for i in (31, 44, 24)]
            X, ok = direct_gbm_features(frame, issues)
            adc, adc_ok = SolarSINDy.analog_feature_matrix(frame, issues)
            extra, extra_ok = direct_gbm_extra_features(frame, issues)

            @test size(X) == (3, DIRECT_GBM_FEATURE_COUNT)
            @test size(adc, 2) == 18
            @test ok == BitVector(adc_ok .& extra_ok)
            @test !ok[3]                    # issue 24 has no Dst lag 24
            @test all(isnan, X[3, :])
            for row in 1:2
                @test X[row, 1:18] == adc[row, :]
                @test X[row, 19:end] == extra[row, :]
            end
            @test length(direct_gbm_feature_names()) == DIRECT_GBM_FEATURE_COUNT
            @test allunique(direct_gbm_feature_names())

            # The combined block is causal: records strictly after the issue
            # hour cannot move any of the 29 columns.
            mutated = copy(frame)
            for row in 32:nrow(mutated)
                mutated.V[row] = 1.0e4 - 7.0 * row
                mutated.Bz[row] = -250.0 + row
                mutated.By[row] = 137.0 - row
                mutated.n[row] = 90.0 + row
                mutated.Pdyn[row] = 55.0
                mutated.Dst[row] = -900.0 + row
            end
            Xmut, okmut = direct_gbm_features(mutated, [_gbm_issue(31)])
            @test okmut[1]
            @test Xmut[1, :] == X[1, :]
        else
            @info "analog_feature_matrix is not defined; skipping the direct-feature combiner test"
            @test_throws ArgumentError direct_gbm_features(
                _gbm_frame(), [_gbm_issue(31)])
            @test_throws ArgumentError direct_gbm_feature_names()
        end
    end

    @testset "Boosted fit recovers a known additive function" begin
        problem = _gbm_additive_problem()
        signal_sd = std(problem.y_train)
        @test signal_sd > 2.0

        model = gbm_fit(
            problem.X_train, problem.y_train;
            max_depth=5, nrounds=1600, nbins=255,
        )
        train_rmse = _gbm_rmse(gbm_predict(model, problem.X_train), problem.y_train)
        test_rmse = _gbm_rmse(gbm_predict(model, problem.X_test), problem.y_test)

        @test train_rmse < 0.05 * signal_sd
        @test test_rmse < 0.05 * signal_sd

        # A single split cannot explain the function: this is what makes
        # the tolerance above informative rather than automatic.
        stump = gbm_fit(
            problem.X_train, problem.y_train; max_depth=2, nrounds=1, nbins=255,
        )
        @test length(stump.trees) == 1 && sum(only(stump.trees).split) == 1
        stump_rmse = _gbm_rmse(gbm_predict(stump, problem.X_test), problem.y_test)
        @test stump_rmse > 0.5 * signal_sd
        @test test_rmse < 0.1 * stump_rmse
    end

    @testset "Boosted fit determinism and hyper-parameter wiring" begin
        rng = MersenneTwister(4)
        X = rand(rng, 2_000, 4) .* 2.0 .- 1.0
        y = [2.0 * X[i, 1] - 1.0 * X[i, 2]^2 + 0.5 * (X[i, 3] > 0.0) for i in axes(X, 1)]

        base = gbm_fit(X, y; max_depth=4, nrounds=64)
        repeat = gbm_fit(X, y; max_depth=4, nrounds=64)
        @test gbm_predict(base, X) == gbm_predict(repeat, X)
        @test gbm_predict(base, X) isa Vector{Float64}

        deeper = gbm_fit(X, y; max_depth=6, nrounds=64)
        longer = gbm_fit(X, y; max_depth=4, nrounds=256)
        faster = gbm_fit(X, y; max_depth=4, nrounds=64, eta=0.30)
        coarser = gbm_fit(X, y; max_depth=4, nrounds=64, nbins=8)
        heavier = gbm_fit(X, y; max_depth=4, nrounds=64, min_weight=512)

        base_rmse = _gbm_rmse(gbm_predict(base, X), y)
        for other in (deeper, longer, faster, coarser, heavier)
            @test gbm_predict(other, X) != gbm_predict(base, X)
        end
        @test _gbm_rmse(gbm_predict(longer, X), y) < base_rmse
        @test _gbm_rmse(gbm_predict(faster, X), y) < base_rmse
        @test _gbm_rmse(gbm_predict(coarser, X), y) > base_rmse
        @test _gbm_rmse(gbm_predict(heavier, X), y) > base_rmse

        # Named features are carried into the fitted schema.
        named = gbm_fit(X, y; max_depth=4, nrounds=8,
                            feature_names=["a", "b", "c", "d"])
        @test named.names == ["a", "b", "c", "d"]
        @test gbm_predict(base, X) ==
              gbm_predict(gbm_fit(X, y; max_depth=4, nrounds=64,
                                      feature_names=["x1", "x2", "x3", "x4"]), X)
    end

    @testset "Boosted model persistence round trip" begin
        rng = MersenneTwister(11)
        X = rand(rng, 800, 3)
        y = [1.5 * X[i, 1] + (X[i, 2] > 0.5) - 0.25 * X[i, 3] for i in axes(X, 1)]
        model = gbm_fit(X, y; max_depth=3, nrounds=48)
        expected = gbm_predict(model, X)

        mktempdir() do dir
            path = joinpath(dir, "nested", "gdc-bz-step3.bson")
            @test gbm_save(model, path) == path
            @test isfile(path)
            restored = gbm_load(path)
            @test restored isa BoostedTrees
            @test gbm_predict(restored, X) == expected
            @test restored.names == model.names && restored.edges == model.edges

            link = joinpath(dir, "gdc-link.bson")
            # Windows requires Administrator/Developer Mode to create symlinks; when the OS
            # denies creation the symlink-rejection assertions cannot run here and are skipped.
            can_symlink = try
                symlink(path, link)
                true
            catch e
                e isa Base.IOError || rethrow()
                false
            end
            if can_symlink
                @test_throws ArgumentError gbm_load(link)
                @test_throws ArgumentError gbm_save(model, link)
            else
                @warn "symlink creation denied by the OS; skipping symlink evidence checks"
            end
            @test_throws ArgumentError gbm_load(joinpath(dir, "absent.bson"))

            # A file that holds something else is refused and creates nothing.
            other = joinpath(dir, "other.bson")
            BSON.bson(other, Dict(:format => "something else"))
            @test_throws ArgumentError gbm_load(other)
            wrong = joinpath(dir, "wrong.bson")
            document = BSON.parse(path)
            document[:trees][1][:value] = document[:trees][1][:feature]
            open(io -> BSON.bson(io, document), wrong, "w")
            @test_throws ArgumentError gbm_load(wrong)
        end
    end

    @testset "The served models predict what EvoTrees 0.18.7 predicted" begin
        # The reference was computed on 27 December 2026 with the library that had fitted the models. It
        # holds values at the bin limits and next to them, extreme values and 36 real designs.
        folder = joinpath(pkgdir(SolarSINDy), "deploy", "dst_superlearner")
        reference = read_table(joinpath(@__DIR__, "reference", "boosted_trees", "served_predictions.csv"); types=Float64)
        @test nrow(reference) == 60
        for step in (1, 2, 3, 4, 6, 7)
            model = gbm_load(joinpath(folder, "direct_gbm_step$step.bson"))
            @test Symbol.(model.names) == direct_gbm_feature_names() && length(model.trees) == 400
            X = Matrix(reference[:, model.names])
            @test gbm_predict(model, X) == reference[!, "prediction_step$step"]
            @test gbm_predict(model, X[7:7, :]) == reference[7:7, "prediction_step$step"]
        end
    end

    @testset "Depth and node order of the trees" begin
        # One input, three levels: x <= 1 and x <= 3 at the second level, by hand.
        tree = SolarSINDy.BoostedTree([1, 1, 1, 0, 0, 0, 0], UInt8[2, 1, 3, 0, 0, 0, 0],
            [true, true, true, false, false, false, false], Float32[0, 0, 0, 10, 20, 30, 40])
        model = BoostedTrees(["x"], [[1.0, 2.0, 3.0]], 0.5f0, [tree])
        # The bins are (-inf, 1], (1, 2], (2, 3] and (3, inf).
        X = reshape([0.0, 1.0, nextfloat(1.0), 2.0, nextfloat(2.0), 3.0, nextfloat(3.0), 99.0], :, 1)
        @test gbm_predict(model, X) == [10.5, 10.5, 20.5, 20.5, 30.5, 30.5, 40.5, 40.5]
        @test_throws ArgumentError BoostedTrees(["x"], [[2.0, 1.0]], 0f0, [tree])
        @test_throws ArgumentError BoostedTrees(["x"], [[1.0]], NaN32, [tree])
        @test_throws ArgumentError BoostedTrees(["x"], Vector{Float64}[], 0f0, [tree])
        @test_throws ArgumentError BoostedTrees(["x"], [[1.0]], 0f0,
            [SolarSINDy.BoostedTree([2, 0, 0], UInt8[1, 0, 0], [true, false, false], zeros(Float32, 3))])
        @test_throws ArgumentError BoostedTrees(["x"], [[1.0]], 0f0,
            [SolarSINDy.BoostedTree([1], UInt8[1], [true], zeros(Float32, 1))])
        # `max_depth` counts the levels with the leaves.
        x = reshape(collect(1.0:512.0), :, 1)
        for depth in 2:5
            fitted = gbm_fit(x, sin.(vec(x)); max_depth=depth, nrounds=2, min_weight=1)
            @test all(tree -> length(tree.split) == 2^depth - 1, fitted.trees)
            @test all(tree -> !any(tree.split[2^(depth-1):end]), fitted.trees)
            @test any(tree -> any(tree.split[2^(depth-2):2^(depth-1)-1]), fitted.trees)
        end
    end

    @testset "Boosted backend range rejects invalid fits and predictions" begin
        X = reshape(Float64.(1:128) ./ 128, 128, 1)
        y = 2 .* vec(X) .- 1
        options = (max_depth=2, nrounds=2, min_weight=1, nbins=8)
        model = gbm_fit(X, y; options...)
        expected = gbm_predict(model, X)
        @test all(isfinite, expected)
        @test maximum(expected) > minimum(expected)

        for name in (:eta, :min_weight, :lambda, :L2, :gamma), value in (Inf, -Inf, NaN)
            invalid = merge(options, NamedTuple{(name,)}((value,)))
            @test_throws ArgumentError gbm_fit(X, y; invalid...)
        end
        @test_throws ArgumentError gbm_fit(X, y; merge(options, (eta=1e100,))...)
        for factor in (1e40, 1e100, 1e-100)
            @test_throws ArgumentError gbm_fit(X, y .* factor; options...)
        end
        zero_model = gbm_fit(X, zeros(128); options...)
        @test all(iszero, gbm_predict(zero_model, X))

        nonfinite = deepcopy(model.trees)
        nonfinite[1].value[1] = Inf32
        @test_throws ArgumentError BoostedTrees(model.names, model.edges, model.bias, nonfinite)

        overflowing = deepcopy(model)
        for tree in overflowing.trees
            tree.value .= floatmax(Float32)
        end
        @test all(tree -> all(isfinite, tree.value), overflowing.trees)
        @test_throws ArgumentError gbm_predict(overflowing, X)
        @test gbm_predict(model, X) == expected
    end

    @testset "Boosted fit and prediction validation" begin
        rng = MersenneTwister(19)
        X = rand(rng, 128, 3)
        y = vec(sum(X; dims=2))

        @test_throws DimensionMismatch gbm_fit(X, y[1:end-1]; max_depth=3, nrounds=8)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=1, nrounds=8)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=13, nrounds=8)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=0)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=8, nbins=1)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=8, eta=0.0)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=8, lambda=-1.0)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=8, seed=-1)
        @test_throws ArgumentError gbm_fit(X, y; max_depth=3, nrounds=8, rowsample=0.0)
        @test_throws DimensionMismatch gbm_fit(
            X, y; max_depth=3, nrounds=8, feature_names=["a", "b"])
        @test_throws ArgumentError gbm_fit(
            X, y; max_depth=3, nrounds=8, feature_names=["a", "a", "b"])
        @test_throws ArgumentError gbm_fit(X[1:1, :], y[1:1]; max_depth=3, nrounds=8)

        holed = copy(X)
        holed[5, 2] = NaN
        @test_throws ArgumentError gbm_fit(holed, y; max_depth=3, nrounds=8)
        holed_target = copy(y)
        holed_target[9] = Inf
        @test_throws ArgumentError gbm_fit(X, holed_target; max_depth=3, nrounds=8)

        model = gbm_fit(X, y; max_depth=3, nrounds=8)
        @test_throws DimensionMismatch gbm_predict(model, X[:, 1:2])
        @test_throws ArgumentError gbm_predict(model, holed)
        @test_throws MethodError gbm_predict("not a model", X)
        @test_throws MethodError gbm_save("not a model", tempname())
    end
end
