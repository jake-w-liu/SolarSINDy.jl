# Live Forecast Verification

Live forecast verification must lock the prediction before the target
observation is available. A forecast is not verified merely because the code
produces a number.

## Evidence Standard

The accepted sequence is:

```text
issue forecast at t0
log target time, prediction, interval, drivers, and model state anchor
wait until observed Dst exists for the target time
compare the locked prediction to that observation
record residual and interval coverage
```

The logged row is the source of truth. Do not recompute or edit the prediction
after the target observation arrives.

## Command

From the repository root:

```bash
julia --project=. examples/live_forecast_verify.jl --wait
```

The script:

- fetches live NOAA SWPC plasma and magnetic-field data,
- fetches the latest SWPC Kyoto Dst observation,
- anchors the rolling Dst* state to the latest observed Dst,
- forecasts a strictly future hourly Dst target,
- appends the locked prediction to `var/monitor/live_forecast_log.csv`,
- logs persistence, Burton, BurtonFull, O'Brien--McPherron, and SINDy
  predictions for the same target,
- polls the Dst feed until the target observation appears,
- updates the same log row with the observed Dst, residual, and 90% interval
  coverage flag.

Available modes:

```bash
julia --project=. examples/live_forecast_verify.jl --issue
julia --project=. examples/live_forecast_verify.jl --verify-pending
julia --project=. examples/live_forecast_verify.jl --refresh-observations
julia --project=. examples/live_forecast_verify.jl --backfill-baselines
julia --project=. examples/live_forecast_verify.jl --replay-recent
julia --project=. examples/live_forecast_verify.jl --replay-omni
julia --project=. examples/live_forecast_verify.jl --fit-operational-calibration
julia --project=. examples/live_forecast_verify.jl --campaign
julia --project=. examples/live_forecast_verify.jl --summary
julia --project=. examples/live_forecast_verify.jl --comparison-report
```

The comparison report scores every listed model on identical provider-published rows. It reports both the
pooled cohort and each valid internal model step, including the static stack predecessor when that
field is present. Step cells with few rows are descriptive rather than model-ranking evidence.

The long-running monitor writes one dated review on its first cycle of each UTC
day, including cycles where forecast issuance fails. Read
`var/monitor/reviews/YYYY-MM-DD/review.md`; its JSON receipt retains the claim
audit, comparison, and dashboard responses with hashes and receipt times.
Missing or stale sources remain explicitly unavailable. The ground snapshot also
reports whether a refresh was pending; that state does not establish an upstream
outage. Existing daily reviews
are checked, not overwritten. The machine must remain awake and connected for
collection; missed days are not reconstructed as live evidence.

To capture the current day manually from the package directory, run
`julia --project=. examples/daily_review.jl var/monitor`.
The launchd installer supplies the configured dashboard health URL. For other
supervisors, set `SOLARSINDY_REVIEW_DASH_URL` to the dashboard's `/api/health`
URL when it is not at the default local address.

Use `--poll-seconds=N`, `--timeout-hours=N`, `--horizon-hours=N`, and
`--log=PATH` to adjust the run. Use `--replay-horizons=1,2,3,6` to emit multiple
lead times per anchor when building a replay/calibration table, and
`--operational-coverage-floor=N` to set the deployment coverage floor for operational.

Use `--campaign --campaign-horizons=1,2,3,6 --model=operational` to issue multiple
future operational forecasts, poll the observation feed, verify the locked
rows, and regenerate the comparison report from one command. `--campaign`
defaults to `--model=operational` if no model is specified.

Use `--backfill-baselines` after schema changes to fill baseline forecasts and
residuals for older rows that already contain locked SINDy predictions and live
driver values.

Use `--refresh-observations` before final reporting to reconcile logged
observations with the current Dst feed. The live Dst product can revise recent
hours after first publication. Refreshing updates only observation, residual,
and interval-hit fields; locked predictions, drivers, target times, and model
metadata are not recomputed.

Normal issue preparation, monitor verification, `--verify-pending`,
`--refresh-observations` and `--wait` retain new Dst observation evidence beside
the configured log, in `live_forecast_log.csv.observation_evidence/` by default.
Exact raw response bodies, HTTP status/headers, request and completion clocks,
source-code hashes and Julia runtime metadata are retained before parsing.
Non-200 and malformed responses remain available; a transport failure records
no invented response body.
Responses received during a UTC or monotonic clock regression remain archived
with their actual clocks and an ineligible status. They cannot become issue
inputs or verified observations. Capture sessions use independent OS entropy;
monotonic counters are compared across receipts only within the same session.

The verification journal binds the exact issue, Dst origin tag, target tag,
model step, served name, bundle manifest, point and interval. An intent precedes
the existing atomic table write; a committed record carries its actual
verification completion time and the resulting log hash. Revised observations
append a new record referencing prior evidence. An explicit failed-attempt
record never counts as a verified observation. Unresolved intents and checksum
or identity mismatches are reported by the audit.
An older or incomparable fetched snapshot cannot replace a newer verified
label. Equal UTC clocks require strict same-session monotonic ordering before
conflicting snapshots can replace one another. Decisions and commits are
checked against the journal before a table update and again at commit;
verification completion cannot regress along the journal.
A caught write failure also retains an anomalous actual failure clock with an
invalid-clock indicator. A resolved failed attempt counts as no verification;
`require_complete=true` checks unresolved intents, rather than certifying that
all attempts succeeded.

These records do not reconstruct historical receipt times. A later confirmation
of a previously scored row is labeled as a legacy reconfirmation. Programmatic
injected arrays without a source receipt keep their legacy behavior and have no
measured observation evidence. Existing predictions and CSV columns retain
their meanings.

The live provider may publish a preliminary value before its nominal hour ends.
The evidence records the raw tag, nominal interval end and whether receipt
preceded that end separately. Existing verification means that a provider value
was available; it does not certify a final or completed-hour index. A study
requiring a completed target hour must apply its declared maturity/revision
policy to the recorded clocks.

Every forecast also starts from such a preliminary value, because the service
uses the newest Dst value of the feed. In 420 feed responses saved at issue time
between 10 October and 20 November 2026, that value differed from the later value
for the same hour by 5.6 nT (root mean square) and was already final in 8% of
the cases. The value of the hour before it differed by 2.8 nT and was final in
84%. Part of the live forecast error therefore comes from the starting value.

To inspect a stopped or stable collection from Julia:

```julia
include("examples/live_observation_evidence.jl")
using .LiveObservationEvidence
evidence = verify_observation_evidence(evidence_root("var/monitor/live_forecast_log.csv");
                                      require_complete=true)
```

The result separates committed events, recorded failed attempts and pending
intents. Immutable files and a checked hash chain preserve earlier evidence;
an interrupted head installation can be recovered with
`recover_observation_head!` without inventing a new original verification time.
Unchanged refreshes retain their new fetch receipt without adding repeated
verification events. Each refresh audits the complete retained journal and its
referenced bytes once, before it takes the lock of the forecast log. It reuses
that audit until its own commit, provided that the journal head is unchanged,
and then checks the new record. The next refresh audits all evidence again.
Audit work grows with the retained history, so collection needs both disk and
cycle-time monitoring.

Use `--replay-recent --replay-hours=N` to build a longer predicted-versus-
observed comparison table from the recent live feeds. The replay is causal: each
row anchors on the observed Dst at the issue hour, persists the previous
complete solar-wind hour into the one-hour-ahead target, and compares the
prediction with the already-published target Dst. This provides more rows for
diagnostics, but it is not a substitute for locked forecasts that were issued
before observations arrived.

Use `--replay-omni` for a longer research replay from a local extracted OMNI
CSV without adding that large data file to git:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --replay-omni \
  --omni=/path/to/omni_extracted.csv \
  --omni-year-start=2024 \
  --omni-year-end=2025 \
  --replay-hours=4000 \
  --table=/private/tmp/solar_operational_omni_replay_2024_2025.csv \
  --table-limit=0
```

The OMNI replay uses the same one-hour-ahead predicted-versus-observed table as
`--replay-recent`, but it can cover thousands of chronological rows. It remains
retrospective evidence; locked live forecasts are still required for operational
claims.

Use `--comparison-report` after `--verify-pending` to create the standard
locked-live report:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --comparison-report \
  --log=var/monitor/live_forecast_log.csv \
  --report=var/monitor/live_comparison_report.md
```

The headline comparison uses the same target rows for the served center and its
logged comparators. A normal complete cycle is Operational super-learner: a ten-expert
super learner over two inertial-SINDy predecessor forms, a T1r analog, persistence, three
empirical ring-current forecasts, direct gradient boosting, climatological
relaxation, and static stack. If the super-learner stage cannot act, the row records the
static stack or inertial-SINDy fallback identity instead of presenting that forecast as
super-learner. Frozen-tail, shadow, and selector fields are audit evidence, not
additional served products.

## Operational base calibration retained in super-learner

The default `--model=operational` option selects the inertial-SINDy base operator; it does not name
the final served product. The operational path subsequently constructs super-learner and
records the exact served identity on every issued row. Use `--model=sindy_core`
explicitly to reproduce the uncalibrated discovery-core path. inertial-SINDy applies a
causal ridge residual correction to the current revised 20/11
SINDy forecast and supplies an empirically evaluated 90%-target prediction interval. The correction
uses only issue-time fields: latest Dst, solar-wind
speed, IMF components, density, dynamic pressure, and derived causal coupling
features such as southward IMF, `V Bs`, transverse IMF magnitude, IMF clock-angle
coupling, and square-root dynamic pressure.

The correction was fitted on archive rows whose baseline forecasts hold the wind
of the issue hour for the whole forecast. The live service computes these inputs
in the same way. The logged differences `v1_minus_persistence_nt`,
`baseline_spread_nt`, `obrien_minus_v1_nt` and `burton_minus_v1_nt` are inputs of
the correction and refer to the held wind. All other forecasts, including the
members of the static stack and the logged comparator columns, use the wind
already measured upstream for the hours that it determines. Rows issued before
this change used the upstream wind for the correction as well.

Current inertial-SINDy calibration uses a leakage-free chronological split. The fit command
sorts replay/live-log rows by issue time into train, validation, and holdout
sets. The ridge residual correction and the component selector are fit on the
train rows only; the feature set, ridge penalty, and component are chosen on the
validation rows, which fit neither. The holdout is scored exactly once and is
never used for selection or tuning. This calibration-stage score applies to the
inertial-SINDy frozen-tail center. It must not be reported as performance of the served
stack after its center-changing tail and safeguards.

The dashboard evaluates the served center and every displayed comparator on one
common target cohort. Verified rows accumulate across served pipelines, so the
dashboard also reports them per served label and states how many have matured
under the current one: pooling them would present a record earned by the previous
pipeline as the current product's record. Live RMSE rankings remain provisional
and receive no winner styling until at least 48 matched rows have matured. The
served-center shift and bounded online update do not inherit the frozen-center
distribution-free guarantee.

Deployment is decided by an acceptance gate evaluated on the validation rows: a
operational candidate is deployed only if it beats persistence and O'Brien--McPherron on
both RMSE and MAE and its 90% interval coverage is at least the coverage floor
(`--operational-coverage-floor`, default 0.85). If no candidate passes, a SINDy-core-equivalent
(zero-correction) fallback is deployed instead, so a candidate that cannot be
shown to beat the strong baselines is never shipped. Candidate feature sets
include instantaneous coupling terms, causal Dst and solar-wind memory terms,
and expert-disagreement terms when baseline predictions are available. On small
fit sets the selector is held to the corrected SINDy center to avoid choosing a
baseline component on noise. The issued Operational output is one upgraded
forecast; the internal `inertial_sindy_selected_component` field is audit metadata, not a
separate headline model.

The logged inertial-SINDy frozen-tail center remains available for ablation scores. The
predecessor operator adds the validation-selected operational tail: forecast steps with
sufficient upstream coverage use ballistically propagated L1 forcing; later
hours use regime-aware Bz/By relaxation; causal rapid-deepening projection,
one-hour inertia, state-conditioned inertia, and an extreme-Dst guard constrain
known failure regimes. The fitted static regime stack combines that center with
the frozen inertial-SINDy center, persistence, and the three physical baselines. The
static stack is then one of the ten inputs to super-learner, which is the normal served point
forecast. The published threat level and the conservative 90% alerting edge that raises a
watch are taken on the deepest of super-learner, static stack, and the inertial-SINDy predecessor,
so the super learner cannot lower a predecessor warning. This alerting-only edge is
disclosed separately and can differ from the shaded super-learner band. The forecast chart
connects the latest observation to the issued super-learner target centers as a visual
guide. It does not display or imply sub-hour super-learner forecasts, because super-learner is
defined only at the scored target hours.

The frozen package also includes a separate complete-hour served-stack holdout
under `data/operational_validation/inertial_sindy_served_holdout_*`. It applies the
complete-hour implementation of the served tail and safeguards to the locked
2020--2022 holdout, shifts the pre-holdout static conformal offsets to the
served center, and performs zero residual updates from holdout targets. It does
not reconstruct the fractional subhourly upstream windows available during
live issuance. Regenerate it with
`validation/operational/inertial_sindy_served_holdout.jl`. The pooled coverage floor is a
promotion criterion; lead-specific and activity-specific results are reported
as diagnostic boundaries rather than silently pooled away.

Fit the calibration from a prior replay or locked live log:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --fit-operational-calibration \
  --table=validation/output/operational/live_replay_144h.csv \
  --operational-calibration=validation/output/operational/inertial_sindy_calibration.csv \
  --operational-ridge-grid=0,1,10,100,1000 \
  --operational-validation-fraction=0.15 \
  --operational-selector-margin=0.5
```

The monitor's bundled point calibration and conformal sidecar live together in
`deploy/`. Replace them as a pair only after evaluating a new fit.

For a longer research calibration, pair `--replay-omni` with the same fit
command:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --fit-operational-calibration \
  --table=/private/tmp/solar_operational_omni_replay_2024_2025.csv \
  --operational-calibration=/private/tmp/solar_operational_omni_calibration_2024_2025.csv \
  --operational-ridge-grid=0,0.1,1,10,100,1000 \
  --operational-validation-fraction=0.15 \
  --operational-selector-margin=0.5
```

This also writes `inertial_sindy_calibration_selection.csv` (each tested
candidate with its validation metrics, whether it passed the acceptance gate,
which candidate was deployed, and the once-scored holdout RMSE/MAE/coverage),
`inertial_sindy_calibration_scored.csv` (the fit/validation/holdout rows scored
by the deployed calibration), and `inertial_sindy_calibration_conformal.csv`
(the conformal interval calibration; see below).

Then run a calibrated replay or live issue:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --replay-recent \
  --model=operational \
  --operational-calibration=validation/output/operational/inertial_sindy_calibration.csv \
  --replay-hours=144 \
  --table=validation/output/operational/live_replay_operational_144h.csv
```

The inertial-SINDy base calibration is not evidence of super-learner readiness by itself. It must be
scored chronologically against held-out rows and then accumulated through locked
live forecasts exactly like the SINDy core.

## Conformal Predictive Intervals

`--fit-operational-calibration` also fits a split-conformal interval calibration from the
fixed-driver frozen-center validation residuals (out-of-sample for the ridge
fit) and writes it to a `*_conformal.csv` sidecar next to the Operational calibration.
The conformal half-width is stratified by forecast horizon and by activity
regime (quiet versus disturbed, set from the issue-time Dst), with the standard
finite-sample rank correction and a pooled fallback when a stratum is sparse.
Its marginal finite-sample guarantee requires exchangeability within the
calibration stratum. The fit reports empirical holdout coverage under both the
conformal interval and the legacy interval-scale band.

When the sidecar is present, `--model=operational` issuance sources the logged 90%
interval from the conformal half-width for the row's horizon and activity
regime, instead of the SINDy-core-ensemble-spread interval scale. Each row records the
band actually served in `interval_source` (`superlearner_conformal_depth`, `aci`,
`conformal`, or `interval_scale`) for audit. The point
forecast is unchanged; only the uncertainty band changes. The static half-width
is shifted from the frozen center to the served inertial-SINDy center. This preserves the
width but does not automatically transfer the frozen-center guarantee; the
complete-hour served-stack holdout supplies the corresponding empirical
coverage evidence.

On a super-learner-served row `interval_source` is the study's depth-stratified band, which
overwrites whichever band the batch's fallback policy produced. The frozen-tail columns
(`pred_dst_ci05/95_nt`, `inertial_sindy_pred_dst_ci*`, `improved_pred_dst_ci*`) still carry that
policy's band, and the two policies differ by roughly a factor of four in width, so the
policy behind them is recorded separately in `frozen_tail_interval_source`. Any coverage
audit that pools `observed_in_90ci` or `operational_observed_in_90ci` must stratify on that column,
not on `interval_source`.

The public product horizons remain 1, 2, 3, and 6 hours, but point and interval
calibration are keyed by the integration steps from the latest hourly Dst anchor.
With the admitted zero- or one-step anchor lag, the bundled artifacts support exactly
`1,2,3,4,6,7` model steps. Issuance fails closed if the Dst lag or any computed model
step falls outside that calibrated set.

### Cadence phase, anchor lag, and the batch interval policy

The anchor lag is not a fixed property of the deployment: it follows the minute of the hour
at which the daemon runs, and that phase is anchored when the process starts. A restart at a
different minute therefore changes which model steps the cycle needs:

| Cadence phase | Dst anchor lag | Required model steps |
|---|---|---|
| Issue minute before the hourly Dst publication | 1 h | `2,3,4,7` |
| Issue minute after it | 0 h | `1,2,3,6` |

The prospective A3 gate requires support at every admitted internal step. A
fixed hourly phase would generally accrue only one of these step sets, so the
production monitor can set `LIVE_MONITOR_PHASE_SAMPLING=1`. After its immediate
startup cycle it issues once per UTC hour, at minute 05 in even-numbered hours
and minute 55 in odd-numbered hours. This samples both publication phases
without issuing two cycles in one issue hour. The logged Dst anchor and internal
model step remain authoritative; the scheduled minute is not treated as proof
that a source value was or was not available.

The batch interval policy is chosen once per cycle and applies to all four rows: the adaptive
band is used only when both the baseline-center and served-center residual streams are mature
(at least 35 verified residuals) for *every* required step. The two step sets have separate
streams with separate maturities, so the same log can be mature for `{1,2,3,6}` and immature
for `{2,3,4,7}`. A restart that moves the phase can consequently flip the policy from `aci` to
`static` — and with it the fallback-row and frozen-tail band widths — with no change to the
model, the artifacts, or the data. This was the actual cause of the post-super-learner `aci → static`
flip, which was initially attributed to the super-learner integration.

The daemon records the full reason for a `static` selection: the anchor time and lag, the
required step set, and every immature stream with its verified-residual counts per pool. The
served super-learner band is unaffected either way, since it comes from the study's split-conformal
strata rather than from the batch policy.

The operational tail is part of the served-model identity. A thrown or
non-finite tail result aborts issuance before the forecast row is appended;
the system does not relabel the frozen-tail ablation as a successful served
forecast.

To populate the horizon strata, build the conformal calibration table with
multiple lead times via `--replay-horizons`:

```bash
julia --project=. examples/live_forecast_verify.jl \
  --replay-omni \
  --omni=/path/to/omni_extracted.csv \
  --omni-year-start=2024 --omni-year-end=2025 \
  --replay-hours=4000 --replay-horizons=1,2,3,6 \
  --table=/private/tmp/solar_operational_omni_replay_multi.csv --table-limit=0
```

Then fit the calibration on that multi-horizon table (`--fit-operational-calibration
--table=...`), and validate empirical coverage by horizon and regime from the
`_scored.csv` / comparison report. This is the run that establishes whether the
operational 90% interval actually covers at the nominal rate; it requires live
or archived OMNI data and is the data-dependent step, not a code step.

## Prospective super-learner interval shadow

The A3 shadow evaluates a causal location correction without changing
the served super-learner point or interval. For each supported internal model step it
uses the median of the trailing 24 matured, exact-identity signed residuals and
requires 30 residuals before emitting endpoints. It scales the served lower and
upper half-widths by 1.50 at step 1 and 1.20 at steps 2, 3, 4, 6, and 7. The
configuration is logged under its own identity and SHA-256 digest and is bound
to served-manifest digest
`057aec0df488314cd682e212e9ba64233e2674a7c641d68b72aa729982093ede`.
A row in warm-up records its history count and no endpoints.

This digest belongs to an earlier bundle. The bundle in `deploy/dst_superlearner/`
has another manifest digest, so its rows carry the status
`unavailable:served_manifest_mismatch` and add no evidence to the A3 assessment.
Evidence for the shipped bundle needs a separately registered trial, which is
described at the end of this page.

The dashboard can show collection progress, but the persisted audit is the
source of truth for claim readiness. Regenerate it with:

```bash
julia --project=. validation/operational/superlearner_live_claim_audit.jl
```

The audit writes `var/monitor/superlearner_live_claim_status.json` and
`var/monitor/superlearner_live_claim_status.md` atomically. It accepts only rows with
the exact super-learner served identity and bundle manifest, the exact A3 shadow
identity and digest, an `ok` super-learner stage, unchanged super-learner served values, causal
timestamps, a supported public horizon and internal step, and endpoints that
reproduce the frozen A3 formula. Retries are deduplicated by issue hour and
target, retaining the latest issue attempt. Any identity, bundle, chronology,
fallback, status, served-value, warm-up, or formula violation keeps the
integrity gate closed.

Marginal calibration requires at least 30 consecutive issuance days, 500
complete matured cycles, 2,000 matured rows, and 400 rows at every supported
step. It also requires pooled 90% coverage of 0.88–0.92; a day-block 95%
interval that contains 0.90 and has a lower bound of at least 0.85; per-step
coverage of at least 0.85; no complete seven-day window below 0.80; a mean width
ratio no greater than 1.25; and a nonpositive paired interval-score mean and
upper confidence bound.

Storm skill additionally requires five independent events separated by 72
contiguous observed hours above -30 nT, 200 same-row matched storm forecasts,
and at least 30 rows spanning all five events at every supported step. Every step must have a positive event-block lower confidence
bound for gain over static stack. Loss to the strongest matched comparator may
not exceed 0.5 nT, absolute bias may not exceed 10 nT, and shadow storm coverage
must be at least 0.80. The marginal gate must also pass. Neither report flag
changes the served product; promotion requires a new versioned bundle and a
separate serving decision.

## Online Assimilation (Research)

The package also provides an Extended Kalman Filter (`init_assimilation`,
`assimilation_predict!`, `assimilation_update!`, `run_assimilation`) that adapts
a small physically-motivated subset of the discovered ODE coefficients (for
example the injection scale and decay rate) online from each observed Dst while
keeping the sparse equation structure fixed. It is a verified library primitive
used for research comparison against fixed-coefficient paths. Causal seven-storm
replays found no promotion-grade gain from either decay-only or
injection-adaptive overlays, so assimilation is intentionally absent from the
live issuance path. See [EKF extension decision](ekf-overlay-decision.md).

## Operational Deployment

The long-running monitor, the dashboard/alerting server, and an out-of-process
liveness watchdog are deployed as supervised services. On macOS they are launchd
agents rendered from the tracked templates in `deploy/`; on a
Linux host they run from the systemd unit templates in the same directory, and on
a container host as a supervised pair from
`deploy/docker-compose.yml`.

### macOS launchd services

Render and install all three services from the templates:

```bash
deploy/install_launchd.sh . monitor dashboard watchdog
```

The script resolves the stable juliaup shim (`~/.juliaup/bin/julia`), never a
version-pinned juliaup directory that `juliaup gc`/`update` could delete, creates
the state and log directories, substitutes the template placeholders, lints the
result, and bootstraps each agent into the GUI domain. Because the installed
plists are generated from the templates, the deployed artifacts are reproducible
rather than hand-edited. The monitor and dashboard use `KeepAlive` so a crash is
restarted; the watchdog runs on a fixed `StartInterval`.

Installing a template by hand is supported but is the operator's responsibility:
each template's header comment lists every placeholder it contains, and the
render step refuses to install a plist whose body still holds one. The daemons
apply the same rule at startup — the dashboard names the placeholder it was
handed instead of failing on a parse error, and the watchdog reports the bad
value and keeps probing on the documented default rather than silently skipping
its freshness check.

### Diagnostics and log rotation

launchd does not rotate console files, so the monitor owns bounded diagnostics.
Every status line is mirrored into a size-capped rotating ring
(`var/monitor/logs/monitor.log` plus numbered archives), and the launchd
`StandardOutPath`/`StandardErrorPath` capture files are rotated once per restart,
so an incident leaves a retrievable record instead of being discarded. Total
diagnostic disk use is bounded.

### Outage surfacing

Issuance loss is surfaced in-band. The monitor writes an outage sentinel beside
the forecast log when its issuance dead-man trips, and the watchdog writes the
same sentinel when it observes a dead or unloaded process. The dashboard reads
the sentinel and the forecast-log staleness: `/api/health` reports an `outage`
object and an `outage` status, and `/api/alerts` raises the stale/unknown flag
with an explicit reason. A stalled or unloaded monitor is therefore visible on
the dashboard even when the monitor process is not running — the case that
outage detection exists to cover.

While the storm service supplies the forecast, a failure of the hourly monitor
does not make the alert state unknown. `/api/health` still reports the outage,
and the watchdog still sends its message. The [page on the storm
service](storm-service.md) describes what happens when that service itself
fails.

### External liveness watchdog

`deploy/watchdog.sh` is a dependency-light periodic probe, independent of both
supervised processes. It checks forecast-log freshness (daemon liveness) and the
dashboard health endpoint (server liveness); on a state change it writes the
sentinel and posts the configured webhook. Because it does not run inside either
process, push alerting no longer depends on an interactive session or on the
dashboard being alive.

### Forecast-log durability

The locked-live log is the scientific record, so bounded retention never discards
rows outright. Before the hot log is trimmed to its row cap, the rows about to be
dropped are appended to an append-only cold archive under `var/monitor/archive/`,
guarded by a sidecar manifest that tracks the cumulative row count, the archive
size, and a per-segment hash. A short or corrupted append aborts the trim, so the
rows stay in the hot log rather than being lost.

Because the archive is appended positionally, rows may only enter a file whose
header matches them exactly. Row-schema growth is routine here — the `static_stack_*`,
`analog_*` and `superlearner_*` column families were each added within weeks — so when the hot
log's columns match no existing header, retention rolls forward to a numbered
segment (`live_forecast_log_archive.<n>.csv` with its own manifest) rather than
refusing. Earlier segments are left byte-identical, and the complete record is the
concatenation of the segments in index order. Without the rollover a single column
addition made every subsequent trim fail, so rows were never pruned again and the
hot log grew past its cap without bound.

### External Dst receipt timing

The external collector preserves source-issue-relative forecast rows and raw-response
hashes. Its prospective scores use only rows whose response completed strictly before
target, with source issue and fetch-start both at or before completion. The completion
timestamp is recorded after the forecast body and any source-run metadata request have
returned. Timestamps retain milliseconds.

The older fetch-start timestamp is not a completion receipt. Existing logs gain a
nullable completion column without reconstructing historical values. Targets already
at or before fetch-start are known late; other legacy rows have unknown completion.
Both groups remain archived, including existing observation/error fields, but neither
enters prospective RMSE or MAE. Repeated retrieval keeps the first record's timestamps;
it does not certify an earlier legacy receipt.

Collector and readiness reports show the receipt-future subset separately from late,
unknown-completion, and invalid-chronology records. Reported receipt lead is target
minus completion, not target minus source issue. These external scores do not feed
the served forecast or A3 interval calculation.

### Cycle contract under a feed outage

The monitor preserves issuance inputs under `source_cache/issue_inputs/` beside
the live log. `responses/` contains exact, content-addressed HTTP bodies;
`retrievals/` records their URLs, hashes, sizes, and request/completion times;
`issues/` links completed preparation to its decision timestamp. Normal decision
timestamps follow all input retrievals. Explicit replay timestamps do not establish
historical availability.

Receipts are written before issuance and are retained even if preparation later
fails or an existing pending forecast is reused. They are input evidence, not proof
that a new forecast was issued. Older forecasts without receipts are not backfilled.
The archive is append-only and needs disk-capacity monitoring; raw responses are not
silently discarded with rotating diagnostic logs. A conflicting or unwritable
receipt prevents that preparation from issuing forecasts.

A cycle's issuance step depends on the L1 solar-wind feeds; its remaining steps do
not. Kyoto verification, hot-log retention, the prospective external Dst snapshot
and the comparison report therefore run on every cycle, whether or not forecasts
were issued, and the issuance result feeds only the dead-man accounting. The
external Dst snapshot in particular is an hourly record of what other centres were
publishing at that time; a missed hour cannot be recovered. When issuance inputs
are unavailable, the observation-side steps fetch Kyoto Dst independently.

Small source-clock skew is treated as a diagnostic rather than an outage. Post-issue
samples never enter a forecast — the newest sample at or before the issue time is
selected for every source, and the driver windows are capped at that time — so a feed
whose newest row is a few minutes ahead of the local clock is reported, with the skew
and the number of excluded samples, and issuance continues on the causal remainder.
Beyond a larger sanity bound the timestamps no longer plausibly describe the same
clock and issuance fails closed, as it does when a feed has no causal sample at all.
Both bounds are set by `LIVE_FUTURE_CLOCK_TOLERANCE_MIN` and
`LIVE_MAX_FUTURE_CLOCK_SKEW_MIN`.

### Container deployment

For a non-macOS node, `deploy/docker-compose.yml` runs the forecast daemon and
the read-only dashboard as a supervised pair over a shared volume, each with a
restart policy and a `HEALTHCHECK` (log freshness for the daemon, the health
endpoint for the dashboard), both as a non-root user, with Plotly vendored at
build time so the image never depends on an external CDN at runtime.

### Pinned-release deployment

`deploy/deploy_release.sh` snapshots the package at a committed revision into a
versioned run directory (a clean `git archive` export, never the working tree)
and can repoint the services at it, so a restart cannot silently deploy
uncommitted state. State is kept outside the release so the locked-live log
and the folder of the storm service persist across deploys.

## Interpretation

One verified live row proves that the live ingestion, forecast, and observation
comparison loop worked for that case. General reliability requires many locked
forecast rows scored the same way, without discarding misses or changing the
model after seeing the observation.

## Separately registered calibration trials

The original A3 identity, configuration and served-manifest pin remain fixed.
A changed serving bundle requires a separate prospective trial; numerical
similarity of artifacts does not transfer old calibration evidence.

New trials use a byte-pinned TOML specification with a unique trial ID,
identity, registration/start UTC, served-manifest digest, the fixed
`median24-width1h1.50-widthOther1.20-warm30` algorithm and
`cold-exact-trial-issued-since-start` history policy. There is no active new
configuration bundled with the package. Synthetic test/example timestamps do
not register a deployment.

Before the new start, explicitly seal the complete legacy source and assessment:

```bash
julia --project=. validation/operational/superlearner_live_claim_audit.jl \
  --log=/path/to/live_forecast_log.csv --trial-config=/path/to/trial.toml \
  --trial-sha256=EXPECTED_CONFIG_SHA256 --seal-legacy=true
```

Sealing takes the existing log lock, includes retained cold archives and creates
an exclusive `calibration_shadow_trials/<trial-id>/legacy_seal` directory.
It does not activate a trial or change the original log. It computes a newly
dated legacy assessment from the complete locked snapshot, retaining the old
integrity findings; it does not copy the previously persisted status file.
The source snapshot, assessment and report are hash bound, and an existing or
incomplete seal is refused. Sealing returns the receipt's SHA-256, which must be
frozen independently as the expected seal digest. A coherent replacement of
members and their receipt cannot pass that external pin.

Only after software qualification and an explicit deployment decision, configure
`SOLARSINDY_SHADOW_TRIAL_CONFIG`, `SOLARSINDY_SHADOW_TRIAL_SHA256` and
`SOLARSINDY_SHADOW_TRIAL_SEAL_SHA256` for the monitor and dashboard. A
missing/mismatched seal or a start still in the future fails before monitor
input acquisition. The standalone new-trial audit requires the same external
pin through `--trial-seal-sha256=EXPECTED_SEAL_SHA256`.
New residual history requires matching trial identity, config,
manifest, causal issue/target geometry and issue at or after the registered
start. It starts at zero and does not import older same-manifest forecasts.

The new audit writes separate `status.json` and `status.md` files beneath that
trial directory. The dashboard adds a separate trial panel and displays the
sealed A3 findings alongside it. Existing default A3 audit/API behavior remains
available. A restart, more collection days or a new identity cannot erase old
findings or qualify a calibration or storm-skill claim. Shadow values never
replace served forecasts, intervals or alert inputs.

The historical display authenticates the separately sealed snapshot. Later
outcome maturations or revisions in the ordinary scoring log do not amend that
assessment. Active-trial validation does not authenticate the entire mutable
pre-start log against the snapshot or certify its historical completeness.

The launchd installer renders all three explicit trial settings into both the
monitor and dashboard jobs. Unset settings stay absent, and watchdog/collector
jobs do not receive them. Re-render the selected jobs after changing their
configuration. For systemd, supply the same three values through the reviewed
unit environment or an environment file. For Compose, mount the config
read-only at the same path in both services and pass all three values through
an explicit override. The default templates select the A3 assessment, which is
pinned to an earlier bundle and collects no evidence for the shipped one.
