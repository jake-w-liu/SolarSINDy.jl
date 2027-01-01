# SolarSINDy.jl

A Julia package for data-driven geomagnetic storm (Dst) forecasting, with a live
operational monitor and web dashboard. It has two layers:

1. **Discovery** — sparse identification of nonlinear dynamics (SINDy) recovers a
   compact solar-wind–magnetosphere coupling equation for Dst (20 candidate terms,
   11 active), alongside classical baselines (Burton, Burton-full,
   O'Brien–McPherron).
2. **Operational forecasting (super-learner)** — a nonnegative super learner combines ten
   causal experts with weights fitted per model step, issue-time regime, and
   ring-current depth, plus depth-stratified split-conformal intervals. Served
   identity:

   ```text
   dst-superlearner+sindyfloor+conformal
   ```

## Seven-hour Dst training in Julia

The [storm forecaster guide](research/storm_forecaster/README.md) covers raw wind and station inputs,
training, packaging and historical evaluation. New runs fit and export the trees in Julia.
The reference trainer is available with `STORM_TREE_ENGINE=lightgbm` for historical comparisons.
Both use the same Julia forecast reader. No Python installation is required.
To run one offline forecast, save the [example packet](docs/src/storm-receipts.md#forecast-from-a-packet-of-observations)
as `snapshot.json` and run `julia --project=. examples/storm_snapshot.jl snapshot.json`.
Use `--stream -` to process one JSON packet per line from standard input.
The reader checks observation and receipt times. It can use hourly ACE
positions received by the start of each field hour. An exit code of 2
means at least one forecast was withheld. Invalid input exits with code 1.

The [replay guide](docs/src/storm-receipts.md) shows how to capture NOAA responses,
reconstruct an issue offline and test range updates with delayed observations.

The seven-hour model remains experimental. It still loses some outage comparisons.

## CME storm odds in Julia

The [CME research guide](research/cme_storm_odds/README.md) covers collecting observations,
building windows, annual refitting, historical comparisons and service log replay. These programs
keep candidate models separate from the one in use. The Julia forecast service reads its TOML
parameters directly.

## Published one-hour reference

`SolarSINDy.LundDst2002` implements the fixed four-state recurrent network in
Lundstedt et al. (2002), Appendix A, alongside the existing empirical baselines.
`predict_next(state, bz_nt, density_cm3, speed_kms)` advances one hourly input;
`rollout` supports exact chunk continuation. It uses no observed Dst and adds no
imputation or future-driver policy. See [the source and timing contract](docs/LUND_DST_2002_CONTRACT.md).
A matched forecasting experiment is still required before any skill claim.

## New modules

A new storm forecast service is being built. These parts of it already work on their own:

- **Storm forecast** (`StormForecaster`). It forecasts Dst for each of the next seven hours, with ranges and the chances of
  storm classes. See [the method](docs/src/storm-forecaster.md).
- **Present storm level** (`DstNow`). It estimates the storm index Dst of this moment from the minute values of a few magnetic
  observatories, one to two hours before a settled value is published. See
  [the method and its tests](docs/src/present-storm-level.md).
- **Storm odds of coronal mass ejections** (`CMEStormOdds`, `LiveInputs`). They give the chance of a geomagnetic storm for
  the next three days from the coronal mass ejections that NASA has catalogued, their simulated arrival and the present state
  near the Earth. `julia --project=. examples/cme_storm_outlook.jl` prints the outlook of this moment. See
  [the method and its tests](docs/src/cme-storm-odds.md).
- **Limits for the ground field** (`GroundRate`). They say how fast the magnetic field will change at fourteen observatories
  during the next thirty minutes, as limits that hold with a stated probability. See
  [the method and its tests](docs/src/ground-rates.md).

## Requirements

- Julia **1.13.5 or newer**. Older versions are not supported.
- Network access to NOAA SWPC for the live path only
- GNU Bash and POSIX utilities for shell launchers and shell validation.
  OMNI extraction uses Julia directly. On Windows, install Git for Windows
  and run the shell commands below from Git Bash; WSL is not required. Use native
  Julia for the Julia API. Test helpers verify actual GNU Bash execution;
  `SOLARSINDY_TEST_BASH` can select an explicit Bash executable.

Git attributes preserve the committed source and fixture bytes independently
of `core.autocrlf`. Keep POSIX launchers in LF form. Checksum-pinned
artifacts must retain their exact original bytes.

## Quick start — the live system

```bash
git clone https://github.com/jake-w-liu/SolarSINDy.jl.git
cd SolarSINDy.jl

bin/solarsindy setup    # one-time: check Julia, instantiate both environments
bin/solarsindy start    # forecast daemon + dashboard; opens http://127.0.0.1:8723
bin/solarsindy status   # process / health / issuance-freshness summary
bin/solarsindy stop     # stop both background processes
```

Other useful commands: `bin/solarsindy once` (single forecast cycle in the
foreground, the right smoke test), `bin/solarsindy open` (reopen the dashboard),
`bin/solarsindy logs monitor -f`, `bin/solarsindy install-service` /
`uninstall-service` (supervised mode: macOS launchd with auto-restart and
watchdog; systemd templates in [`deploy/`](deploy/)).

On Windows, CLI startup records the native PID, creation time, executable, physical
clone and actual Julia entrypoint in an exclusive nonce-bound receipt before the
daemon entrypoint runs. This is CLI startup attestation under user-controlled
instance state, rather than independently recovered operating-system arguments.
`status` returns **3** when identity is unknown; `start` and `stop` preserve the
state and refuse to spawn or signal. Older numeric pidfiles have an ambiguous PID
domain: reconcile them only after independently verifying the original process
and instance ownership; do not simply delete them to make a start succeed.
Windows `stop` validates the same native process handle used for forced termination
and waits for exit; it does not deliver POSIX SIGTERM. Supervised installation uses
macOS launchd or Linux systemd; Windows uses the ad-hoc CLI.

Both CLI starts fail before spawning if state-directory preparation or log rotation
fails. On Unix, a positively live start-lock owner is preserved even when its argv
uses a clone alias or relative path. This also preserves an unrelated/recycled live
PID in a start lock: reconcile ownership before changing that state, or wait for
confirmed exit. Daemon pidfiles retain their separate clone-entrypoint checks.
Unix lock acquisition also uses an atomic admission directory during stale-owner
recovery. Existing admission state is unknown and preserved; a crash there requires
verified reconciliation. This directory is not automatically reclaimed, and older
CLI versions that ignore it must not share the same instance state.

Unix starts reserve a regular PID file and verify its exact write before allowing
the intended main to execute. A bounded startup gate prevents a failed PID
publication from leaving an unrecorded main running. Symlink/nonregular PID state
is unknown and preserved. If activation or cleanup becomes uncertain after a
valid PID is committed, start fails and retains the record for verified inspection;
it does not report readiness. Identity uses native retained-descriptor `fstat`
metadata on Darwin and Bash `/dev/fd` comparison on Linux.

Unix numeric PID records accept only a positive decimal PID with an optional
single trailing newline, within 128 bytes. Malformed regular records retain the
legacy stale cleanup policy; read errors, symlink/nonregular paths and known
unsearchable directory ancestors preserve state as unknown. Missing directories
remain absent. These checks do not claim exhaustive filesystem-error diagnosis.

## The served product

**Experts.** The ten inputs are: the inertial-SINDy operator, the frozen-tail inertial-SINDy form,
an analog driver-continuation expert with refit ridge correction, persistence,
Burton, Burton-full, O'Brien–McPherron, a direct increment-GBM, climatology, and
the static stack regime stack. A 0.60 floor on the four SINDy-lineage experts
applies per cell; because the static stack is itself a six-expert mixture, that
constraint is an expert taxonomy, not a lower bound on sparse-equation
contribution.

**Fallback chain (fail-closed):** super-learner → static stack → inertial-SINDy operator.
Every issued row records which stage served it (`model_version`), the chosen
cell, the bundle digest, and the partner centers used for alerting.

**Alerting is separate from the point forecast.** The published severity is the
*deepest* of the served center, the static-stack center, and the inertial-SINDy center, so
a blended forecast can never downgrade a warning a predecessor would have
raised.

**Bundle.** Served artifacts live in `deploy/dst_superlearner/` (stack weights, boosted
models, analog archive, refit correction, climatology timescale, conformal
half-widths, guard record, SHA-256 manifest) and are rebuilt by
`validation/operational/superlearner_build_deploy.jl`. Every file is digest-verified on
load; a bundle that fails any check does not serve.

**Analog machinery.** The analog-continuation ensemble is not a served product of its
own — its confirmatory scoring returned `NO_GO` as a standalone forecast — but the
same kNN driver-continuation machinery is one of the ten experts the super-learner
combines, so its archive, feature and correction code ship inside the
`deploy/dst_superlearner/` bundle.

**Identity oracles** reproduce the served and static-stack centers offline:

```bash
julia --project=. validation/operational/superlearner_serving_identity.jl
julia --project=. validation/operational/static_stack_served_identity.jl
```

**Readiness audit** (while services run):

```bash
julia --project=. validation/operational/operational_readiness_audit.jl \
  --write-report --require-api --require-fresh
```

These checks read tables that the repository does not contain. The scripts that write
them are also in `validation/operational/`. Most of them read an OMNI extraction, whose
path `SOLARSINDY_OMNI_EXTRACTED` gives. Run them in the order named here. Both identity
checks need `analog_base_table.jl`. Set
`SOLARSINDY_ANALOG_STATIC_STACK=deploy/static_stack.csv` for this script, because it
stops without the static-stack weights. The super-learner check then needs
`superlearner_rolling.jl`, `superlearner_learn.jl` and
`superlearner_build_deploy.jl --folds=2025`, each with `JULIA_NUM_THREADS=8`. The
readiness audit needs the logs of the running monitor and the output of
`operational_replay.jl`, `operational_broad_replay.jl`, `operational_gscale_replay.jl`,
`noaa_kp_forecast_replay.jl`, `temerin_dst_archive_replay.jl` and
`inertial_sindy_issue_identity.jl`.

## Live monitor

The daemon issues immutable forecasts at 1/2/3/6 h (or the shifted step set when
the Dst anchor lags by one hour), scores them after the observation matures,
captures an external SWPC Dst snapshot as an independent comparator, and rewrites
the comparison report. State lives under `var/monitor/` by default.

Observation evidence retains the actual receipt time and raw response. If an
unchanged quicklook value was first received during its hour, the first
post-hour receipt adds mature evidence without rewriting the scored CSV row.
Later identical mature receipts do not add duplicate evidence.

Key environment variables (`bin/solarsindy help` and the template
[`deploy/solarsindy.env.example`](deploy/solarsindy.env.example) name others):

| Variable | Purpose |
|---|---|
| `SWM_HOST`, `SWM_PORT` | dashboard bind host/port |
| `SOLARSINDY_MONITOR_DIR` | monitor state directory |
| `SWM_WEBHOOK_URL` | POST alerts on threat-level changes |
| `SOLARSINDY_LOG` | dashboard log path override |
| `LIVE_MONITOR_INTERVAL_SEC`, `LIVE_MONITOR_MAX_CYCLES`, `LIVE_MONITOR_DEADMAN_CYCLES` | cadence, cycle cap, dead-man threshold |
| `LIVE_MONITOR_PHASE_SAMPLING=1` | alternate issue phase each hour (prospective calibration evidence) |
| `LIVE_MONITOR_MAX_LOG_ROWS` | hot-log cap (default 50,000; older rows cold-archive) |
| `SOLARSINDY_NO_OPEN=1` | never auto-open the browser |

The hot log is capped and rolls mature rows into an append-only cold archive;
daemon logs are ring-rotated. The raw feed receipts in
`var/monitor/source_cache/issue_inputs/` grow by about 4 MB per issue. Move old
issues to other storage when disk space runs short. The monitor trims
`var/monitor/source_cache/external_dst_snapshots/` itself. Never remove files there by
hand, because every new snapshot capture stops when a logged raw file is missing.

## Dashboard

`app/` contains a self-contained HTTP.jl + Plotly UI over the locked-live log:
served forecast with its empirical 90% band, forecast-vs-observed track, verified
track record, calibration/skill, a ground-d*B*/d*t* nowcast, and the warning
chain. Coverage is labeled empirical; best-method highlighting waits for enough
matured rows. See [`app/README.md`](app/README.md) for endpoints.

## Using the library

```julia
using Pkg
Pkg.add(url="https://github.com/jake-w-liu/SolarSINDy.jl")
```

Discovery quick start:

```julia
using SolarSINDy

swd, _ = generate_synthetic_storm(seed=42)
data, dDst = prepare_sindy_data(swd, 1.0; smooth_window=5)
lib = build_minimal_library()

ξ, active_terms, _ = sindy_discover(data, lib, dDst; λ=0.01)
Dst_pred = simulate_sindy(ξ, lib, swd, 1.0)
```

Calibration example:

```julia
cal = fit_conformal(points, observations, horizons, latest_dsts; coverage=0.90)
lo, hi = conformal_interval(cal, point_forecast, horizon, latest_dst)

calop = fit_inertial_sindy_calibration(replay_df)          # β·z fit, causal
out = operational_inertial_sindy_predict(calop, core_point, core_ci05, core_ci95, features)
```

## Data

- Pre-computed SINDy coefficients and validation data ship in `data/` (tracked).
- The large NASA OMNI2 hourly archive is **not** committed; fetch and prepare it
  with `prepare_omni_data()` — downloads, parses, and cleans in one call.
- The historical 21/10 SINDy core is kept under `data/historical/sindy_core/` and
  `deploy/historical/sindy_core/` for provenance comparisons only; the `operational` API alias
  resolves to inertial-SINDy, so loading SINDy core requires an explicit version.

## Development

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                                      # all tests
julia --project=. -e 'using Pkg; Pkg.test(test_args=["test_tables.jl"])'          # one test file
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'   # manual
```

- `Pkg.test()` shares the test files out to several processes and shows the output of every file that failed. It uses up to
  four processes and about three gigabytes of memory for each. The variable `SOLARSINDY_TEST_JOBS` sets another number.
- The tests compare with independent results, such as analytical solutions, conserved quantities and hand-made cases. A few
  comparisons need tables that are generated under `validation/output/` and are not kept here. The run names them when they
  are absent, and fails with `SOLARSINDY_REQUIRE_LOCAL_ARTIFACTS=1`.
- Research programs live under `validation/`. The [examples page](docs/src/examples.md) gives their order. The programs that
  draw figures have an environment of their own, `validation/Project.toml`, so that the package does not load a plotting
  library.
- The dashboard has its own environment, `app/Project.toml`. Its tests run with the others.
- The package names the lowest version of every dependency that it was tested with. `app/` and `docs/` keep their lock files.
  The lock file of the package is made on each computer.
- The ensemble tables of the published paper were drawn with Julia 1.12.6. Later versions draw other random permutations from
  the same seed and therefore give other members of the ensemble.

## Repository map

```text
src/            package source (discovery, calibration, serving, monitor glue)
app/            dashboard + alerting server
bin/solarsindy  service CLI (setup/start/stop/status/logs/install-service)
deploy/         served bundles, launchd + systemd templates, env template
validation/     research and operational-validation scripts
data/           tracked coefficients, catalogs, ensemble draws
examples/       runnable examples (live monitor, verification, review)
research/       programs behind the storm odds and the bootstrap of the paper on coronal mass ejections
docs/           sources of the manual
var/monitor/    live state (gitignored): logs, forecast log, cold archive
```

## Notes

- The realtime path depends on NOAA SWPC availability; missing feeds fail closed.
- EKF-on-SINDy remains research infrastructure — it failed promotion gates and
  is not part of serving.
- Citation: [CITATION.cff](CITATION.cff).
