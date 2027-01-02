# Examples

## Realtime Forecasting Example

The dedicated forecasting example is:

- `examples/storm_monitor.jl`

Run it from the repository root:

```bash
julia --project=. examples/storm_monitor.jl
```

This example:

- pulls near-real-time solar wind data from NOAA SWPC
- loads the versioned inertial-SINDy discovery artifacts from the package `data/` directory
- advances rolling forecasts with ensemble intervals
- prints storm alarms based on configurable thresholds

This is the package's primary discovery-core forecasting example. The managed
live product uses `examples/live_monitor.jl`, which issues Operational super-learner at
1, 2, 3, and 6 h. The super-learner combines ten experts, including two forms of the inertial-SINDy
predecessor, and records any fallback stage explicitly.

## Live Verification Example

To issue a forecast now and verify it when the future Kyoto Dst observation
arrives:

```bash
julia --project=. examples/live_forecast_verify.jl --wait
```

The script writes locked prediction rows to
`var/monitor/live_forecast_log.csv` before the target observation exists,
then updates the same row with the observed Dst and residual after the target
hour is published. It also logs persistence, Burton, BurtonFull, and
O'Brien--McPherron baselines for the same target.

The default `--model=inertial-sindy` option (alias `operational`) selects the base operator used to construct
the served super-learner cycle. Pass `--model=sindy-core` only for an explicit uncalibrated-core
comparison. The served-model field, rather than the base-model option, identifies
which operational stage produced each row.

Other useful modes:

```bash
julia --project=. examples/live_forecast_verify.jl --issue
julia --project=. examples/live_forecast_verify.jl --verify-pending
julia --project=. examples/live_forecast_verify.jl --backfill-baselines
julia --project=. examples/live_forecast_verify.jl --summary
```

## Synthetic Discovery Example

```julia
using SolarSINDy

swd, _ = generate_synthetic_storm(seed=42)
data, dDst = prepare_sindy_data(swd, 1.0; smooth_window=5)
lib = build_minimal_library()

ξ, active_terms, _ = sindy_discover(data, lib, dDst; λ=0.01)
Dst_pred = simulate_sindy(ξ, lib, swd, 1.0)

println(active_terms)
println("PE = ", prediction_efficiency(Dst_pred, swd.Dst_star))
```

## Research Reproduction Scripts

The paper-style workflows live in `validation/`, not `examples/`. They write every
table and figure below one folder, which `SOLARSINDY_OUTPUT_ROOT` must name. Create a
new folder and copy the frozen OMNI extraction to
`<folder>/data/source/omni_extracted.csv`. The scripts stop when the SHA-256 of this
file differs from the value in `validation/canonical_provenance.jl`. Run them in this
order, because later scripts read the tables of earlier ones:

1. `validation/download_omni.jl`, which builds the storm catalog from this extraction
2. `validation/real_data_discovery.jl`
3. `validation/significance_tests.jl`
4. `validation/phase_dependent_discovery.jl`
5. `validation/coupled_discovery.jl`
6. `validation/phase_sensitivity.jl`
7. `validation/synthetic_equation_recovery.jl`
8. `validation/synthetic_robustness.jl`
9. `validation/generate_ensemble_draws.jl`, which writes the ensemble tables that the
   figures read
10. `validation/canonical_figure_generation.jl`
11. `validation/artifact_closure.jl`, which checks that every table and figure is present
    and comes from its script

The first two commands, from the repository root:

```bash
export SOLARSINDY_OUTPUT_ROOT=/path/to/new-folder
julia --project=. validation/download_omni.jl
julia --project=. validation/real_data_discovery.jl
```

The program that draws the figures needs the environment with the plotting library. Prepare it once and name it in the
command:

```bash
julia --project=validation -e 'using Pkg; Pkg.instantiate()'
julia --project=validation validation/canonical_figure_generation.jl
```

## Checks of the Hourly Monitor

Two scripts compute the stored forecasts of the monitor's method again and compare them with the forecasts that the
deployed files give:

```bash
julia --project=. validation/operational/superlearner_serving_identity.jl
julia --project=. validation/operational/static_stack_served_identity.jl
```

A third one checks a running monitor and its record:

```bash
julia --project=. validation/operational/operational_readiness_audit.jl \
  --write-report --require-api --require-fresh
```

They read tables that the repository does not contain. The scripts that write these tables are also in
`validation/operational/`. Most of them read an OMNI extraction, whose path `SOLARSINDY_OMNI_EXTRACTED` gives. Run them in
this order:

1. `analog_base_table.jl`, for both identity checks. Set `SOLARSINDY_ANALOG_STATIC_STACK=deploy/static_stack.csv`, because the
   script stops without the weights of the static stack.
2. `superlearner_rolling.jl`, `superlearner_learn.jl` and `superlearner_build_deploy.jl --folds=2025`, each with
   `JULIA_NUM_THREADS=8`, for the first check.
3. `operational_replay.jl`, `operational_broad_replay.jl`, `operational_gscale_replay.jl`, `noaa_kp_forecast_replay.jl`,
   `temerin_dst_archive_replay.jl` and `inertial_sindy_issue_identity.jl`, for the check of the running monitor. It also needs
   the logs of this monitor.
