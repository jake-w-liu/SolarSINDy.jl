# Runs the tests of the package and of its dashboard.
#
#   julia --project=. -e 'using Pkg; Pkg.test()'                                    every file
#   julia --project=. -e 'using Pkg; Pkg.test(test_args=["test_conformal.jl"])'     only the named files
#
# Most of the time goes into compiling the tests, and one process can use only one processor for that.
# The files are therefore shared out to several processes (`SOLARSINDY_TEST_JOBS`, usually four): each
# takes the next file of the list that nobody has begun. Every file runs in a module of its own, so the
# result does not depend on which files share a process. The slowest files stand first.
using Test
include("worker_control.jl")

const FILES = [
    "../app/test/storm_service/test_faults.jl",
    "../app/test/storm_service/test_ground.jl",
    "../app/test/storm_service/test_cycle.jl",
    "../app/test/storm_service/test_outlook.jl",
    "../app/test/storm_service/test_quick_look.jl",
    "../app/test/storm_service/test_sources.jl",
    "test_live_forecast_verify.jl",
    "../app/test/runtests.jl",
    "../examples/experiments.jl",
    "test_real_discovery_helpers.jl",
    "test_versioned_shadow_trials.jl",
    "test_coupled_discovery.jl",
    "test_synthetic_equation_recovery.jl",
    "test_phase_discovery.jl",
    "test_realtime_monitor.jl",
    "test_superlearner_learn.jl",
    "test_superlearner_rolling.jl",
    "test_basics.jl",
    "test_adaptive_conformal_representation.jl",
    "test_analog.jl",
    "test_analog_base_table.jl",
    "test_analog_confirmatory.jl",
    "test_analog_features.jl",
    "test_analog_gbm.jl",
    "test_analog_kernel.jl",
    "test_analog_runners.jl",
    "test_analog_select.jl",
    "test_analog_serving.jl",
    "test_analog_stats.jl",
    "test_analog_t1r.jl",
    "test_archive_dst_timing.jl",
    "test_assimilation.jl",
    "test_assimilation_covariance.jl",
    "test_calibration_diagnosis.jl",
    "test_cli_smoke.jl",
    "test_cme_gsm_bootstrap.jl",
    "test_cme_live_inputs.jl",
    "test_cme_repairs.jl",
    "test_cme_storm_odds.jl",
    "test_conformal.jl",
    "test_conformal_endpoint_precision.jl",
    "test_conformal_precision.jl",
    "test_daily_review.jl",
    "test_data_pipeline_cleaning.jl",
    "test_discovery_provenance.jl",
    "test_dst_now.jl",
    "test_dst_verification.jl",
    "test_external_dst_receipt_timing.jl",
    "test_external_dst_snapshot_collector.jl",
    "test_finite_interpolation.jl",
    "test_forecast_alarm.jl",
    "test_forecast_decay_oracle.jl",
    "test_generate_ensemble_draws.jl",
    "test_ground_adaptive_calibration.jl",
    "test_ground_delay_check.jl",
    "test_ground_rates.jl",
    "test_inertial_sindy_calibration.jl",
    "test_inertial_sindy_features_and_ensemble.jl",
    "test_inertial_sindy_one_hour_inertia.jl",
    "test_inertial_sindy_served_holdout.jl",
    "test_inertial_sindy_state_inertia.jl",
    "test_jsoc_time.jl",
    "test_live_observation_evidence.jl",
    "test_live_observation_evidence_integration.jl",
    "test_live_receipt_maturity.jl",
    "test_lund_dst_2002.jl",
    "test_metric_precision.jl",
    "test_monitor_resources.jl",
    "test_noaa_kp_forecast_replay.jl",
    "test_operational_broad_replay.jl",
    "test_operational_gscale_replay.jl",
    "test_operational_readiness_selftest.jl",
    "test_paper_source_schemas.jl",
    "test_parameter_narrowing.jl",
    "test_performance_statistics.jl",
    "test_point_kernel_oracle.jl",
    "test_prototype_refit.jl",
    "test_serving_identity_oracles.jl",
    "test_static_stack.jl",
    "test_static_stack_projection_precision.jl",
    "test_static_stack_serving.jl",
    "test_storm_forecaster.jl",
    "test_storm_lambda_selection.jl",
    "test_storm_snapshot.jl",
    "test_subhourly_validation.jl",
    "test_superlearner_interval_upgrade.jl",
    "test_superlearner_live_calibration.jl",
    "test_superlearner_live_claim_audit.jl",
    "test_superlearner_point_evaluation.jl",
    "test_superlearner_point_upgrade.jl",
    "test_superlearner_serving.jl",
    "test_synthetic_robustness.jl",
    "test_tables.jl",
    "test_temerin_dst_archive_replay.jl",
    "test_tls_transport.jl",
    "test_validation_paths.jl",
    "test_worker_control.jl",
]

"Run one file in a module of its own. True when every test in it passed."
function passes(file)
    scope = Symbol(replace(file, r"\W+" => "_"))
    path = normpath(joinpath(@__DIR__, file))
    content = :(module $scope
        using DataFrames, LinearAlgebra, Random, SolarSINDy, Statistics, Test
        include($path)
    end)
    try
        @testset "$file" begin
            Core.eval(Main, Expr(:toplevel, content))
        end
        return true
    catch failure
        failure isa Test.TestSetException || showerror(stdout, failure, catch_backtrace())
        return false
    end
end

# Some oracles compare with large tables that are generated locally and not kept in the repository. A clean
# copy cannot run them, and it has to say so. SOLARSINDY_REQUIRE_LOCAL_ARTIFACTS=1 refuses any absence.
# The tests load the list of missing tables, so its functions are newer than the code that runs them. The callers
# therefore need `invokelatest`.
function report_missing_tables()
    isdefined(Main, :LocalArtifactGate) || return true
    gate = Main.LocalArtifactGate
    gate.report()
    unnamed = any(isempty(entry.artifact) || entry.present != ispath(entry.artifact) for entry in gate.LEDGER)
    return !unnamed && !(gate.require_local_artifacts() && !isempty(gate.skipped_oracles()))
end

"Take one file after the other until none is left. A folder that can be made only once marks a file as taken."
function work_through(folder)
    everything = true
    for (index, file) in enumerate(FILES)
        TestWorkers.claim(joinpath(folder, "$index")) || continue
        if get(ENV,"CI","") == "true"
            println("starting $file on worker $(getpid()), peak RSS $(Sys.maxrss()) bytes")
            flush(stdout)
        end
        log = joinpath(folder, "$index", "log.txt")
        seconds = @elapsed passed = redirect_stdio(() -> passes(file); stdout=log, stderr=log)
        summary = filter(line -> startswith(line, file), readlines(log))
        mark = passed ? "passed" : "FAILED"
        println(mark, "  ", rpad(string(round(Int, seconds), " s"), 7), isempty(summary) ? file : last(summary))
        flush(stdout)
        touch(joinpath(folder, "$index", mark))
        everything &= passed
    end
    return Base.invokelatest(report_missing_tables) && everything
end

"Share the files out to several processes and show the complete output of every file that failed."
function run_everything(jobs)
    TestWorkers.count_jobs(jobs,length(FILES))
    folder = mktempdir()
    command = TestWorkers.command(@__FILE__,folder)
    workers = Union{Base.Process,Base.ProcessChain}[]
    try
        for _ in 1:jobs
            push!(workers,run(pipeline(ignorestatus(command); stdout, stderr); wait=false))
        end
    finally
        # If a later spawn fails, wait for the children already sharing this folder.
        foreach(wait, workers)
    end
    failed = [index for index in eachindex(FILES) if !isfile(joinpath(folder, "$index", "passed"))]
    for index in failed
        log = joinpath(folder, "$index", "log.txt")
        println("\n", "="^30, " ", FILES[index], isfile(joinpath(folder, "$index", "FAILED")) ? "" : " did not finish", " ", "="^30)
        isfile(log) && write(stdout, read(log))
    end
    println("\n", length(FILES) - length(failed), " of ", length(FILES), " test files passed")
    isempty(failed) || println("not passed: ", join(FILES[failed], ", "))
    ended_well = all(success, workers)
    isempty(failed) && !ended_well && println("But a test process ended with an error. Its message stands above.")
    return isempty(failed) && ended_well
end

using LinearAlgebra
BLAS.set_num_threads(1)
if isempty(ARGS)
    # Leave about three gigabytes of memory to each process.
    usual = clamp(min(Sys.CPU_THREADS, Sys.total_memory() ÷ (3 * 2^30)), 1, 4)
    run_everything(parse(Int, get(ENV, "SOLARSINDY_TEST_JOBS", string(usual)))) || exit(1)
elseif first(ARGS) == "--share"
    work_through(ARGS[2]) || exit(1)
else
    unknown = setdiff(ARGS, FILES)
    isempty(unknown) || error("not in the list of tests: ", join(unknown, ", "))
    everything = all([passes(file) for file in ARGS])
    Base.invokelatest(report_missing_tables) && everything || exit(1)
end
