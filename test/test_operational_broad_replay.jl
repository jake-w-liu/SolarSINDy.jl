module OperationalBroadReplayTests

using Test
using SolarSINDy: write_table
using DataFrames
using Dates

const BROAD_REPLAY_SCRIPT = normpath(joinpath(@__DIR__, "..", "validation", "operational",
                                              "operational_broad_replay.jl"))
include(BROAD_REPLAY_SCRIPT)
include(joinpath(dirname(BROAD_REPLAY_SCRIPT), "inertial_sindy_rate_guard_selection.jl"))

isdefined(Main, :LocalArtifactGate) ||
    Base.include(Main, normpath(joinpath(@__DIR__, "local_artifact_gate.jl")))
using Main.LocalArtifactGate: local_artifact_available

@testset "Operational broad historical replay helpers" begin
    @testset "catalog threshold selection has fixed independent counts" begin
        cat = load_storm_catalog()
        @test nrow(cat) == 714
        @test names(cat) == ["storm_id", "onset_time", "min_dst_star",
                             "min_dst_star_time", "recovery_end_time", "duration_hr",
                             "solar_cycle", "split", "onset_idx", "end_idx"]
        @test nrow(select_broad_storms(cat; threshold_dst_star_nt = -100.0)) == 193
        @test nrow(select_broad_storms(cat; threshold_dst_star_nt = -200.0)) == 30
        @test nrow(select_broad_storms(cat; threshold_dst_star_nt = -300.0)) == 8
        @test nrow(select_broad_storms(cat; threshold_dst_star_nt = -100.0, split = "test")) == 23

        may2024 = cat[Int.(cat.storm_id) .== 684, :][1, :]
        storm = _storm_from_row(may2024)
        @test storm.storm_id == 684
        @test storm.t0 == DateTime(2024, 5, 10, 18)
        @test storm.min_dst_star <= -400.0
        @test occursin("min Dst*", storm.name)
        @test !hasproperty(storm, :min_dst)

        legacy = select(cat, Not([:min_dst_star, :min_dst_star_time, :onset_idx, :end_idx]))
        legacy[!, :min_dst] = cat.min_dst_star
        legacy[!, :min_dst_time] = cat.min_dst_star_time
        mktempdir() do directory
            path = joinpath(directory, "legacy_catalog.csv")
            write_table(path, legacy)
            @test_throws ErrorException load_storm_catalog(path)
        end
    end

    @testset "row CRC catches causality and computes independent RMSE" begin
        toy = DataFrame(storm_id = [1, 1, 1, 1],
                        storm = fill("toy", 4),
                        storm_split = fill("test", 4),
                        storm_solar_cycle = fill(25, 4),
                        storm_min_dst_star_nt = fill(-120.0, 4),
                        storm_onset_utc = fill(DateTime(2024, 1, 1), 4),
                        storm_min_dst_star_utc = fill(DateTime(2024, 1, 1, 3), 4),
                        storm_recovery_end_utc = fill(DateTime(2024, 1, 2), 4),
                        issue_utc = fill(DateTime(2024, 1, 1), 4),
                        target_utc = DateTime(2024, 1, 1) .+ Hour.([1, 2, 3, 6]),
                        lead = [1, 2, 3, 6],
                        obs = [-10.0, -20.0, -30.0, -40.0],
                        inertial_sindy = [-11.0, -21.0, -29.0, -39.0],
                        inertial_sindy_pre_rate_guard = [-11.0, -21.0, -29.0, -39.0],
                        inertial_sindy_pre_one_hour_inertia = [-11.0, -21.0, -29.0, -39.0],
                        inertial_sindy_pre_state_inertia = [-11.0, -21.0, -29.0, -39.0],
                        sindy_core = [-12.0, -22.0, -32.0, -42.0],
                        inertial_sindy_frozen = [-11.5, -21.5, -31.5, -41.5],
                        persistence = [-8.0, -18.0, -33.0, -45.0],
                        rate = [NaN, -1.0, -2.0, -3.0])
        @test _validate_broad_rows(toy)
        sm = broad_summary(toy; threshold_dst_star_nt = -100.0)
        one = sm[(sm.cohort .== "all") .& (sm.lead_h .== 1), :][1, :]
        @test one.n_rows == 1
        @test one.n_storms == 1
        @test isapprox(one.rmse_inertial_sindy_nt, 1.0; atol = 1e-12)
        @test isapprox(one.rmse_sindy_core_nt, 2.0; atol = 1e-12)
        @test isapprox(one.rmse_persistence_nt, 2.0; atol = 1e-12)
        @test isapprox(one.improvement_vs_best_nt, 1.0; atol = 1e-12)
        @test isapprox(one.max_tail_effect_nt, 0.5; atol = 1e-12)
        @test isapprox(one.max_core_change_nt, 0.5; atol = 1e-12)
        @test one.threshold_dst_star_nt == -100.0
        @test :threshold_nt ∉ propertynames(sm)
        @test any(startswith.(String.(sm.cohort), "storm_min_dst_star<="))
        @test !any(startswith.(String.(sm.cohort), "storm_min_dst<="))

        legacy_labeled = rename(copy(toy), :storm_min_dst_star_nt => :storm_min_dst_nt)
        @test_throws ErrorException _validate_broad_rows(legacy_labeled)

        broken = copy(toy)
        broken.target_utc[1] = broken.issue_utc[1]
        @test_throws ErrorException _validate_broad_rows(broken)
    end
end

@testset "storms shared with the stress cohort are found from the issue hours" begin
    hour = DateTime(2024, 5, 10, 12)
    broad = DataFrame(storm_id=[7, 7, 8, 9], issue_utc=[hour, hour + Hour(1), hour + Hour(1), hour + Hour(9)])
    severe = DataFrame(issue_utc=[hour + Hour(1), hour + Hour(2)])
    @test _stress_cohort_storm_ids(broad, severe) == Set([7, 8])
    @test_throws ErrorException _stress_cohort_storm_ids(broad, DataFrame(issue_utc=[hour + Day(9)]))
end

@testset "Operational forecast-layer oracles (_operational_forecast)" begin
    # The forecast-layer oracles ship with the package replay scripts
    # (operational_broad_replay.jl -> operational_replay.jl) and deployed calibration.
    # Wire the shipped behavioral oracles (continuity to the primary inertial-SINDy path,
    # regime awareness, recovery relaxation, near-term extreme inertia) into Pkg.test.
    @test _selftest_operational()

    lib, ξ0, _ = _shadow_library()
    cal = read_inertial_sindy_calibration(
        operational_calibration_artifacts(OPERATIONAL_INERTIAL_SINDY_MODEL_VERSION).point_csv,
    )
    anchor = -150.0; latest = -148.0
    slow = (V = 300.0, Bz = -10.0, By = 1.0, n = 6.0, Pdyn = 2.0)      # Δ≈1.39 h ⇒ kΔ=1 (look-ahead fires at k=1)
    fast = (V = 800.0, Bz = -10.0, By = 1.0, n = 6.0, Pdyn = 2.0)      # Δ≈0.52 h ⇒ kΔ=0 (no look-ahead)
    fut_slow = (V = 320.0, Bz = -22.0, By = 0.0, n = 8.0, Pdyn = 3.0)  # slow, stronger southward ⇒ admissible at k=1
    fut_fast = (V = 800.0, Bz = -30.0, By = 0.0, n = 9.0, Pdyn = 4.0)  # fast (accelerated) ⇒ transit<1 h ⇒ rejected

    # CAUSALITY — fast wind (kΔ=0): no L1-known window, so the forecast is invariant to the future
    # closure. Shifting/replacing future drivers must not change the forecast.
    for h in (1, 2, 3, 6)
        f_a = _operational_forecast(lib, ξ0, anchor, fast, _ -> fut_slow, latest, cal, h, -5.0)
        f_b = _operational_forecast(lib, ξ0, anchor, fast, _ -> fut_fast, latest, cal, h, -5.0)
        f_0 = _operational_forecast(lib, ξ0, anchor, fast, _ -> nothing,  latest, cal, h, -5.0)
        @test f_a == f_b == f_0
    end

    # ACCELERATION GUARD — slow issue wind (kΔ=1) but the arrival-hour record is FAST (transit<1 h):
    # it left L1 after issue, so it is rejected and the forecast equals the no-look-ahead (frozen) case.
    for h in (1, 3, 6)
        leaked = _operational_forecast(lib, ξ0, anchor, slow, _ -> fut_fast, latest, cal, h, -5.0)
        frozen = _operational_forecast(lib, ξ0, anchor, slow, _ -> nothing,  latest, cal, h, -5.0)
        @test leaked == frozen
    end

    # ADMISSION — slow issue wind with a SLOW arrival record (transit≥1 h): the record is L1-known at
    # k=1, so a stronger incoming southward driver deepens the forecast below the no-look-ahead case.
    la1 = _operational_forecast(lib, ξ0, anchor, slow, _ -> fut_slow, latest, cal, 1, -5.0)[1]
    fr1 = _operational_forecast(lib, ξ0, anchor, slow, _ -> nothing,  latest, cal, 1, -5.0)[1]
    @test la1 < fr1

    # PERSISTENCE-LIMIT — once observed Dst is already in the extreme core, 1–2 h forecasts serve
    # persistence exactly; longer leads retain the model tail.
    @test _operational_forecast(lib, ξ0, -250.0, slow, _ -> nothing, -250.0, cal, 1, +10.0)[2] == -250.0
    @test _operational_forecast(lib, ξ0, -250.0, slow, _ -> nothing, -250.0, cal, 2, +10.0)[2] == -250.0
    @test _operational_forecast(lib, ξ0, -250.0, slow, _ -> nothing, -250.0, cal, 3, +10.0)[2] != -250.0

    # RATE GAP-GUARD neutrality — a non-finite recent rate is normalized to the
    # documented zero fallback before both the tail and every safeguard. Probe
    # several states because a quiet-state inertia rule can otherwise expose a
    # difference even when the tail itself is neutral.
    for state in (-5.0, -25.0, -60.0, -148.0), h in (1, 2, 3, 6)
        @test _operational_forecast(lib, ξ0, anchor, slow, _ -> nothing, state, cal, h, NaN) ==
              _operational_forecast(lib, ξ0, anchor, slow, _ -> nothing, state, cal, h, 0.0)
    end

    # The replay's explicit safeguard constants must reproduce the live forecaster's own chain, and
    # each constant must be the one that acts.
    grid = [(c, l, h, r) for c in (-300.0, -120.0, -45.0, -10.0, 20.0), l in (-260.0, -240.0, -90.0, -30.0, -12.0),
            h in (1, 2, 3, 6), r in (-80.0, -60.0, -20.0, -10.0, 0.0, 12.0)]
    @test all(_apply_legacy_safeguards(c, l, h, r, LEGACY_SAFEGUARDS) ==
              _apply_inertial_sindy_safeguards(c, l, h, r) for (c, l, h, r) in grid)
    other = merge(LEGACY_SAFEGUARDS, (max_drop_nt=30.0, extreme_max_h=0.0))
    @test _apply_legacy_safeguards(-60.0, -50.0, 6, -20.0, LEGACY_SAFEGUARDS) == -95.0   # -50 - 0.375*6*20
    @test _apply_legacy_safeguards(-60.0, -50.0, 6, -20.0, other) == -90.0               # capped 30 nT lower
    @test _apply_legacy_safeguards(-250.0, -245.0, 2, 0.0, LEGACY_SAFEGUARDS) == -245.0
    @test _apply_legacy_safeguards(-250.0, -245.0, 2, 0.0, other) == -250.0

    # Every causally filled replay tuple must preserve the exact proton-only
    # dynamic-pressure identity. V, density, and the source Pdyn column can have
    # different missingness, so pressure may not be forward-filled independently.
    # The lookups read the OMNI archive, which the offline data pipeline writes
    # and which a clean checkout does not carry; the oracle registers that
    # dependency rather than erroring out of the suite.
    if local_artifact_available("Operational replay driver lookups on the OMNI archive", OPERATIONAL_OMNI)
        for lookup in (_driver_lookup_range(2019, 2022), _driver_lookup(2022))
            @test !isempty(lookup)
            @test all(values(lookup)) do driver
                driver.Pdyn == dynamic_pressure(driver.n, driver.V)
            end
        end
    else
        @test_skip "OMNI archive absent at $(OPERATIONAL_OMNI); run the data pipeline or set " *
                   "SOLARSINDY_OMNI_EXTRACTED"
    end

    blended = _blend(0.4, fut_slow, slow)
    @test blended.Pdyn == dynamic_pressure(blended.n, blended.V)
end

end # module OperationalBroadReplayTests
