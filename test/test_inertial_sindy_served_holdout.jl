module InertialSindyServedHoldoutTests

using Test
using CSV
using DataFrames
using Dates

const SERVED_HOLDOUT_SCRIPT = normpath(joinpath(
    @__DIR__, "..", "validation", "operational", "inertial_sindy_served_holdout.jl",
))
include(SERVED_HOLDOUT_SCRIPT)

@testset "Complete-hour served-stack inertial-SINDy chronological holdout" begin
    @test _selftest_inertial_served_holdout()

    snapshot_dir = normpath(joinpath(@__DIR__, "..", "data", "operational_validation"))
    summary_path = joinpath(snapshot_dir, "inertial_sindy_served_holdout_summary.csv")
    audit_path = joinpath(snapshot_dir, "inertial_sindy_served_holdout_audit.csv")
    @test isfile(summary_path)
    @test isfile(audit_path)

    summary = CSV.read(summary_path, DataFrame)
    overall = summary[summary.cohort .== "overall", :]
    @test nrow(overall) == 1
    @test overall.n_rows[1] == 135_817
    @test overall.served_hits[1] == 117_575
    @test overall.served_coverage[1] == 117_575 / 135_817
    @test isapprox(overall.served_rmse_nt[1], 7.533793960278298; atol=1e-12)
    @test overall.frozen_tail_hits[1] == 116_890
    @test overall.frozen_tail_coverage[1] == 116_890 / 135_817
    @test overall.pooled_gate_applies[1]
    @test overall.pooled_gate_pass[1]

    lead_rows = summary[(summary.activity_regime .== "all") .& (summary.lead_h .> 0), :]
    by_lead = Dict(Int(r.lead_h) => r for r in eachrow(lead_rows))
    @test sort(collect(keys(by_lead))) == [1, 2, 3, 4, 6, 7]
    @test by_lead[1].n_rows == 22_639
    @test by_lead[2].n_rows == 22_638
    @test by_lead[3].n_rows == 22_637
    @test by_lead[4].n_rows == 22_636
    @test by_lead[6].n_rows == 22_634
    @test by_lead[7].n_rows == 22_633
    @test isapprox(by_lead[7].served_coverage, 0.837582291344497; atol=1e-15)

    storm = summary[summary.cohort .== "storm", :][1, :]
    @test storm.n_rows == 1_326
    @test storm.served_hits == 551
    @test storm.served_coverage == 551 / 1_326
    @test isapprox(storm.served_rmse_nt, 27.541780070063663; atol=1e-12)

    audit = CSV.read(audit_path, DataFrame)
    @test nrow(audit) == 1
    @test audit.model_version[1] == "inertial_sindy"
    @test audit.candidate_count[1] == 20
    @test audit.active_count[1] == 11
    @test audit.strict_forecast_origin_separation[1]
    @test audit.interval_policy[1] == "static_conformal_shifted_to_complete_hour_served_center"
    @test audit.holdout_residual_updates[1] == 0
    @test audit.heldout_promotion_evidence[1]
    @test audit.served_pooled_gate_pass[1]
    @test audit.supported_model_steps[1] == "1;2;3;4;6;7"
    @test audit.supported_model_step_count[1] == 6
    @test audit.support_validation_complete[1]
    @test isapprox(
        audit.minimum_supported_step_coverage[1],
        by_lead[7].served_coverage;
        atol=1e-15,
    )
    @test audit.point_calibration_sha256[1] ==
          "2ec2a57b385c0aa5ec85226b423be3d29d9f71e23d39fe60d55563d059663eae"
    @test audit.conformal_calibration_sha256[1] ==
          "d9215318e3ec93d49da64ec4e6fc21e20ff2770f4cf2575a6301e24c4df3f1ab"
    @test audit.calibration_scored_sha256[1] ==
          "52405451659e35e7ea2307ce06987fe030407e6fb5fa81044da288249e7aad4a"
    @test audit.omni_sha256[1] ==
          "5b9f068431fe3d5f4406360cd8176f6631d03d28417c99e0117e1058400fdb97"

    # The promotion gate is arithmetic, not a column: the frozen summary records
    # `pooled_gate_pass`, and reading it back proves only that the file says what
    # it says. The published pooled coverage sits between the promotion floor and
    # the nominal target, so the gate's verdict depends on the floor being the
    # declared 0.85 — raising it to the nominal 0.90 would flip the published
    # promotion to a refusal. The comparison is therefore recomputed here on
    # cohorts that straddle the floor.
    @test INERTIAL_SINDY_SERVED_HOLDOUT_FLOOR == 0.85
    @test INERTIAL_SINDY_SERVED_HOLDOUT_NOMINAL == 0.90
    published_coverage = 117_575 / 135_817
    @test overall.served_coverage[1] == published_coverage
    @test INERTIAL_SINDY_SERVED_HOLDOUT_FLOOR <= published_coverage < INERTIAL_SINDY_SERVED_HOLDOUT_NOMINAL
    @test overall.promotion_coverage_floor[1] == INERTIAL_SINDY_SERVED_HOLDOUT_FLOOR
    @test overall.nominal_coverage[1] == INERTIAL_SINDY_SERVED_HOLDOUT_NOMINAL
    @test overall.pooled_gate_pass[1] ==
          (overall.served_coverage[1] >= overall.promotion_coverage_floor[1])
    @test all(
        r -> r.pooled_gate_pass == (r.pooled_gate_applies &&
                                    r.served_coverage >= r.promotion_coverage_floor),
        eachrow(summary),
    )
    # Only the pooled cohort carries the gate; a per-lead cohort above the floor
    # must not be reported as promotion evidence.
    @test sum(Bool.(summary.pooled_gate_applies)) == 1

    toy_cohort(n::Int, hits::Int; storm::Bool=false) = DataFrame(
        model_step_hours=fill(1, n),
        observation_dst_nt=fill(storm ? -60.0 : 0.0, n),
        served_inertial_sindy_dst_nt=fill(storm ? -60.0 : 0.0, n),
        frozen_tail_dst_nt=fill(storm ? -60.0 : 0.0, n),
        served_interval_hit=[k <= hits for k in 1:n],
        frozen_tail_interval_hit=fill(true, n),
    )
    # (rows, hits, expected verdict at the declared 0.85 floor). 85/100 pins
    # the inclusive edge; 86/100 is a case a 0.90 floor would refuse.
    for (n, hits, expected) in ((100, 90, true), (100, 86, true), (100, 85, true),
                                (100, 84, false), (100, 0, false))
        gated = _inertial_summary_row(toy_cohort(n, hits), "toy", 1, "all";
                                 pooled_gate_applies=true)
        @test gated.n_rows == n
        @test gated.served_hits == hits
        @test gated.served_coverage == hits / n
        @test gated.promotion_coverage_floor == INERTIAL_SINDY_SERVED_HOLDOUT_FLOOR
        @test gated.pooled_gate_applies
        @test gated.pooled_gate_pass == expected
        # The same cohort without the pooled declaration never reports promotion
        # evidence, however high its coverage.
        @test !_inertial_summary_row(toy_cohort(n, hits), "toy", 1, "all").pooled_gate_pass
    end
    # V10-04: the served tail rate is the live `_freshest_dst_rate` over the Dst series, not the
    # calibration memory feature `dst_delta_1h_nt` (neutralised to 0 when a feature row is absent).
    t = DateTime(2021, 3, 1, 12)
    times = [t - Hour(3), t - Hour(2), t - Hour(1), t, t + Hour(1)]
    @test _inertial_issue_dst_rate(times, [0.0, 0.0, 0.0, -30.0, -500.0], t) == -30.0
    @test _inertial_issue_dst_rate(times, [0.0, 0.0, 0.0, -30.0, -500.0], t) ==
          _freshest_dst_rate(times, [0.0, 0.0, 0.0, -30.0, -500.0], t)
    gap_times = [t - Hour(3), t - Hour(2), t]           # Dst(t-1h) absent
    @test _inertial_issue_dst_rate(gap_times, [0.0, -10.0, -40.0], t) == -10.0
    @test _inertial_issue_dst_rate([t - Hour(9), t - Hour(8), t], [0.0, -20.0, -40.0], t) == 0.0

end

include(joinpath(dirname(SERVED_HOLDOUT_SCRIPT), "static_stack_development.jl"))

@testset "a replay built without a frozen file must reproduce the pinned bytes" begin
    table = DataFrame(
        issue_time_utc=[DateTime(2010, 1, 1, 1)], served_inertial_sindy_dst_nt=[4.25],
        frozen_inertial_sindy_dst_nt=[4.5], static_stack_pred_dst_nt=[-1.5],
        static_stack_label=["static_stack_primary_fit3"], obrien_dst_nt=[2.0],
    )
    recorded = "issue_time_utc,served_v2_1_dst_nt,frozen_v2_1_dst_nt,v2_2_pred_dst_nt,v2_2_stack_label,obrien_dst_nt\n" *
               "2010-01-01T01:00:00.0,4.25,4.5,-1.5,operational_v2_2_primary_fit3,2.0\n"
    mktempdir() do dir
        path = joinpath(dir, "replay.csv")
        @test_throws ErrorException _write_static_stack_replay(path, table, bytes2hex(sha256("other")))
        @test !isfile(path)
        _write_static_stack_replay(path, table, bytes2hex(sha256(recorded)))
        @test read(path, String) == recorded
        @test SolarSINDy.canonicalize_static_stack_frozen_table!(CSV.read(path, DataFrame)) == table
    end
end

end
