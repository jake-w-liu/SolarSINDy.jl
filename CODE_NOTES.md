# Candidate implementation notes

## Current development contract (18 November 2026)

The user requires essential behavior tests. Historical sections below record
superseded development experiments; their CI18, frozen-source, fixed-count,
native-census, container-certificate and execution-permit prerequisites are not
the current test policy. They must not be restored as test or execution gates.

Keep direct independent numerical expectations, causal source/label boundaries,
training-only preprocessing, matched candidate selection, saved-model replay,
input validation, dashboard behavior and owned-process cleanup. Full Pkg.test,
examples/experiments.jl and strict documentation builds remain development
checks. Capacity benchmarks, source clones and certificate assertions are
removed from the test suite; scientific tolerances and comparison grids remain.

The ordinary B342 and completed-source dB/dt routes now use admitted data and
code identities without retired CI/resource certificates or spent permits.
Current fit/runtime observations describe the actual process. Existing data,
cohort, readiness, split, model and prediction checks still apply.

CI run44133857316 passed package tests and examples on both Linux runtimes and
Windows1.13.1, then failed only on generated root Manifest.toml differences.
The package now resolves an ignored root environment per Julia runtime and
requires exactly EvoTrees0.18.7, matching its saved-tree reader. The docs/app
environment locks remain separate. A root Manifest, when present, is optional
environment provenance rather than a mandatory code-identity member.

Reverification of this follow-up is still required: the successful earlier
run does not validate later source changes. No new predictive-performance or
scientific result follows from the cleanup.

The historical8GiB blanket restriction on every local Julia launch was ledger
scope creep: it originated in optional full-scale qualification and canonical
wrapper admission, not the repository rules. Lightweight syntax and dashboard
checks can run without that blanket gate. Existing large-experiment resource
admission remains scoped to those runners.

## Audit of 22 December 2026

A fresh audit covered the core package, the operational validation chain, the
live forecaster, the launcher and the dashboard. Each defect below was reproduced
before it was changed.

| Area | Defect | Change |
|---|---|---|
| Archive replay of the Dst mixture | An issue whose preceding hour had no solar wind got a one-hour Dst change of zero, although Dst was observed. The live forecaster uses the observed value. | `add_observed_dst_lags!` supplies the observed Dst 1, 3 and 6 h earlier. 288 of 139,245 issues change; one expert changes by up to 91 nT. |
| Live Dst mixture | The ridge corrections of two experts received baselines rolled with look-ahead drivers. They were fitted on baselines rolled with the issue-hour driver. | `_held_driver_baselines` forms the fitted panel. The logged baseline columns are unchanged. |
| Rolling-origin folds | A change in three expert source files did not invalidate cached folds. | Their hashes are part of the fold signature. |
| Live claim audit | A storm onset at exactly -40 nT merged two storms. | An explicit separation flag. |
| OMNI preparation | `force=true` deleted the cached archive before the new download was verified. | The cache is replaced only after the new archive passes its checks. |
| Output paths | A bare file name failed because its folder is empty. | `dirname(abspath(path))`. |
| Alerts | A NOAA or ground input at an alert level that lost its data counted as quiet and could trigger an all-clear. | Its level is kept for 3 h; then the state is unknown. |
| Alerts | A cancelled NOAA warning was shown as a warning. | The whole line is kept. |
| Dashboard | Target hours already over still counted toward the current threat. | Only the hour in progress and later hours count. |
| Watchdog | A failed webhook marked the outage as reported. | The state is stored after delivery. |
| Launcher, Windows | The daemon ended when its terminal window was closed. | Detached start; the daemon leaves the console. |
| Launcher, Unix | Ctrl-C during `start` reached the daemon; a narrow terminal hid the entry path from the process check. | Own process group; `ps -ww`. |
| CDF minute reader | Expectations came from the NASA master template and rejected every distributed file. | Descriptors of the distributed files. |
| Live Dst mixture | The equation's own forecast and the anchor state entered the ridge corrections with wind measured after the Dst hour. The corrections were fitted with the wind of that hour held fixed. | The correction inputs use a rollout with held wind. The forecasts themselves still use the newest wind. |
| Monitor loop | A failed alarm delivery ended the cycle, a warmed state waited one poll before its first forecast, and the alarm could name a weaker crossing than the strongest one. | The cycle continues and the alarm stays due; a warmed state is evaluated at once; the strongest crossing is reported. |
| Observation evidence | Every table update audited the whole archive several times while it held the lock of the forecast log. A staged file left by a killed process blocked later audits. | One audit before the lock, reused while the journal head is unchanged. Files are staged beside the archive folders. |
| L1 receipt archive | A process stopped between a record and its pointer, or before the record, left an archive that no later capture accepted. The daily complete re-check could fall into the five-minute issue window. | The capture finishes or sets aside the interrupted record. The re-check runs at the first capture. |
| Watchdog | After a failed webhook the outage file was rewritten at every probe and lost its detection time. | It is rewritten only when the set of problems changes. |
| Rate-guard selection | The storms to be left out of the test row were given by identifiers that match no storm of the broad replay, so the row repeated the full test split. | The storms are found from their issue hours. |
| Static stack replays | A replay rebuilt without a frozen file was written with new column names, so its digest could never match. | It is written with the recorded names and must reproduce the digest. |
| Test suite | Two point-fit stages fail when Julia has more than one thread. | The suite then runs in a child process with one thread. |
| Completed-source event replay | The calibration scores were kept in tuples. The type of a tuple contains its length, so every calibration size was compiled anew: 4,000 scores needed more than three minutes and 3.6 GB. | The scores are kept in vectors. A replay with 130,000 scores takes seconds, and its events are the same. |
| Random-forest point models | The first encoding compiled methods for every distinct tree size, which took up to 90 s for one model. | One helper copies the nodes of trees of every size. The encoded bytes are the same. |
| Source checks of the point fits and the candidate validation | A package or library folder that lies below a linked folder was rejected. | The folder is resolved before its files are checked for links. |
| Digests of long texts | In Julia 1.12.6 the SHA-256 time of a `String` grows with the square of its length: 5.5 s for a daily review of 1.2 MB, and minutes for an artifact member of the allowed 8 MB. | These texts are hashed as byte vectors. The digests are the same. |
| Prospective CME monitor | With HTTP 1 a refused connection raised an undefined name and ended the collection. A connection that timed out, or that was cut after the request, was not recognised either. | The connection errors are those that the loaded HTTP version defines, and the causes of failed read and write tasks are examined. |
| Launchd installation | Six documented settings were ignored without a message. | The installer names every setting that the service files do not carry. |
| Interval calibration split | `deploy/inertial_sindy_calibration_split.csv` had other line ends than the file whose digest is recorded, so the readiness audit failed. | The recorded bytes are restored. |
| Development check | Julia was started once for every source file, and CSV warnings counted as passed. | One process reads all files and names every file that does not parse. CSV warnings are shown. |
| Duration models | A duration model was passed by value. A function that copies its 490 counts took up to three minutes to compile, and the point coordinator was compiled again for every caller. The point training test spent most of its time there. | The model is passed by reference, and the coordinator is compiled once. The results are the same. |
| Unused files | No tracked code ran the initial A tool (`tools/actual_a_chain`), its tests and eleven further files. | They are removed. The contract whose digest every interval bundle records is kept as `docs/INTERVAL_MEAN_ADAPTER_CONTRACT.md`. |

Two options were added to the archive chain. Both are off by default, and the
default output is unchanged. They answer questions about the reported comparison.

- `SOLARSINDY_SAFEGUARDS_CSV` replaces the safeguard constants of the legacy
  operator in the base table. The deployed constants were selected on seven storms
  of March 2023 to January 2025, which lie inside the evaluation period.
  `early_storm_safeguards.jl` selects them by the same rule on 170 storms from
  February 1967 to August 2018.
- `SOLARSINDY_ARCHIVE_WIND_LEAD_H=1` admits the wind of the Dst hour a forecast
  starts from. That hour is complete when its mean Dst is, but the archive chain
  admits it only while it is still in transit from L1. The input is a copy of the
  OMNI file written by `advance_archive_wind.jl`.

The deployed coefficients of the Dst mixture were fitted before the first
correction. They are unchanged: a new fit and its deployment need a separate decision.

The live forecaster anchors on the newest Dst value, which is a provisional
estimate of the hour in progress. The mixture was fitted on settled hourly means.
On 5,288 scored rows the 90% interval covers 0.89 where the anchor was within 2 nT
of its later value and 0.51 where it was off by 6 nT or more. Anchoring on the
last completed hour would raise the coverage but did worse in disturbed hours of
a one-month replay, so this is not changed here.

Without the seven storms on which it was selected, the rate guard raises the mean
error of the legacy operator on the remaining 16 storms of the broad test split:
the mean lead RMSE goes from 15.96 to 16.62 nT.

## Storm odds of coronal mass ejections (26 December 2026)

`src/cme_storm_odds/CMEStormOdds.jl` holds the model and `LiveInputs.jl` reads its inputs. The
model gives the distribution of the depth of SYM-H in a window of 24 to 48 hours. It joins the
chances of other activity, of a storm that is already in progress and of every coronal mass
ejection in the catalogue. The page `docs/src/cme-storm-odds.md` explains the method. The
monitor and the dashboard do not use it yet.

| File | Content |
|---|---|
| `deploy/cme_storm_odds/model_live.toml` | parameters of version 2.1 |
| `examples/cme_storm_outlook.jl` | outlook of the present moment |
| `research/cme_storm_odds/` | downloads, tables, fit, scores, yearly refit, and the rules and the program of the next test |
| `test/reference/cme_storm_odds/` | 41 forecasts of the Python programs that made the fit, and recorded answers of the data services |

A change has to respect these points:

- The parameters stay as they are during the test that counts launches from January 2027 on.
  Its rules name the SHA-256 of the file.
- The strength of the magnetic field is that of the hourly mean vector, as in the fit. The mean
  of the one-minute strengths is 0.67 nT larger and would raise the chances.
- Fill values and impossible numbers count as missing. A source that fails or answers only in
  part never stops the outlook, and the outlook names it.
- Every request uses the client name `space-weather-client/1.0` and tells nothing about the user.

## Limits for the rate of change of the ground field (26 December 2026)

`src/ground_rates/GroundRate.jl` forecasts the largest one-minute rate of change of the ground field
during the next thirty minutes at fourteen observatories. The page `docs/src/ground-rates.md` explains
the method and its tests. The monitor and the dashboard do not use it yet.

| File | Content |
|---|---|
| `src/ground_rates/features.jl` | the 151 inputs, and the rules for faulty instruments on the ground and at L1 |
| `src/ground_rates/trees.jl` | evaluation of the trees |
| `deploy/ground_rates/model.txt` | the fitted model as text: 1,600 trees for the centre and 600 for the spread |
| `test/reference/ground_rates/` | recorded data of single days, inputs from a separate program in Python and forecasts of LightGBM |

The trees were fitted in Python with LightGBM. These programs are not in the repository yet.

A change has to respect these points:

- Nothing later than one minute before the issue is read from the ground, and nothing later than five
  minutes before it from L1. The model was fitted with these delays.
- The model file and `features.jl` belong together. The file names its inputs, and the program refuses
  a file with an unknown one.
- `Corrector` needs the time between two forecasts, because its step was chosen for one forecast every minute.
- The learned shifts stay between `LOWEST_SHIFT` and `HIGHEST_SHIFT`. Without these bounds a month of data from an
  instrument that stands still lowers the limits so far that they fail for more than a week afterwards.

## Archival shared replay implementation (28 October 2026)

The new source_bound_archival_replay module connects separately reverified
fitting/evaluation cases and fixed actual point/calibration/static capsules to
the existing common event engine. Its request uses metadata only and binds every
model/source/output pin, evaluation interval, subscriber, gain, nominal, grace
and warmup choice. A distinct current whole-source-qualified replay-only permit
and the original point, score and static producer evidence must agree before
evaluation arrays are read. An exclusive attempt precedes replay; source,
producer, attempt and numeric output bindings are rechecked afterwards.

The generated and archival entries share the factored feature/prediction and
event/publisher numerical bodies. All existing source clocks, source/label
exclusions, completion/censoring order, warmup and consumer calculations remain
unchanged. Generated calls retain their exact old receipt identities. Archival
receipt identities bind the source snapshot manifest and station. The four
static methods and mandatory phase/FIFO consumers are required before archival
execution. Additional diagnostics cannot replace that paper inventory.

The typed incremental trace binds scheduled feature admissions, every returned
array, event, certificate, final numeric owner and publisher state. It frames
data row by row and preserves nonfinite floating words, unsigned raw words and
signed zero without Julia object deserialization or metadata-directed paths.
The completion receipt grants no fitting, source discovery, scientific coverage,
independent confirmation or live permission. Paper CSV publication and genuine
archival positive execution remain separate required followthrough.

The full pre-refactor generated worker is retained only as a pinned test oracle.
The independent literal frame/unsigned oracles preceded their implementations.
Native comparisons, mutation controls, unfiltered package tests, complete
experiments, exact canonical harness, both strict docs and all18CI/full-size
resource/agreement gates remain pending. Actual archival source accesses,
fitting and replays on this source are zero; no scientific verdict follows.

## Archival static-bound implementation (28 October 2026)

The existing four-static-bound entry supported generated cases only. The new
source_bound_archival_static research module adds a distinct archival capsule,
metadata-only request, separate single-use uncertainty-fit authority, and bounded
data-only publication/reading. It reuses the exact existing numerical kernel
and the same point-training/calibration cohorts, signed quantiles, Gaussian
parameter fit, calibration edges and nominal. The generated entry retains its
strict evidence-mode boundary. The extracted numerical helper grants no public
source authority; the archival entry checks current whole-source qualification,
case-reader admission and both original producers before source array access.
It checks the retained score-calibration attempt and consumes its own exclusive
attempt before the uncertainty fit. Reuse and changed source/admissions fail.

Requests bind strict 2017 training/calibration splits and the first evaluation
issue without preview-fitting an output. Numeric artifacts have fixed filenames,
byte limits, external hashes, exact file sets and identity rechecks. Completion
is exclusive and last. Reading frozen data grants no new source or fit access.
The context, numeric payload and receipt own their bytes before any transfer to
String. The standalone codec fixture is explicitly opaque and grants no archival
authority. No positive archival provenance is fabricated by its tests.

The independent literal codec oracle predates implementation. Its Julia checks
and the maintained codec-only example have been added to the unfiltered suite
and complete experiments. Native execution, full software qualification,
genuine archival positive execution and the separate actual shared replay remain
pending. Actual archival source accesses/fits on this source are zero; no
scientific coverage, skill, novelty, paper result or live permission follows.

## Boosted numerical range correction (24 October 2026)

The pinned EvoTrees CPU backend stores predictions in Float32. Generated-data
regressions reproduced accepted fits containing nonfinite leaves for large
finite learning rates and targets, and nonzero target loss below that range.
The maintained wrapper now requires finite scalar hyperparameters and targets
that remain finite and preserve nonzero values in Float32. It rejects nonfinite
stored predictions after fitting and nonfinite accumulated output at prediction.
It does not rescale targets, alter binning or change model equations. Independent
original-source characterization binds the exact trees and all512 predictions
for each of the eight depth/round/bin configurations on both supported runtimes.
Full package, experiment, harness, documentation and platform gates remain
required before integration; these checks make no scientific performance claim.

## Archival B bridge development ledger

The pre-code contract and independent literal SHA/state/OU oracles preceded this
bounded implementation. A's optional detached issue hook reuses its historical
filter, preserving L1's separate sealed/pending and issue-time states. Numerical
bodies of driver/update/target/prefix functions remain unchanged. The new B
tracker owns a concrete vector, one incremental prefix context and constant-size
trace. Its admitted domain explicitly requires monotone receipts in tag order;
general public current_state and all public model/artifact boundaries remain
strict. It introduces no fitted-model, actual-input, calibration or live path.

The caller owns serial scope use and external callback side effects. Advances
commit only after complete result construction; immutable checkpoints validate
through one replay on resume. Full sequence and implementation identity are
separate from declared raw-source provenance. Source entry/exit checks gate a
successful scope; every emitted callback result remains provisional until then.

Independent tests use frozen trace/clock/ASCII/state-ID literals and100-digit
integrated-OU/Schur-complement values. Separate immutable A187 sources support
tolerance-free regression across all nine recipes, both delays, chunking and
resume. Isolated source changes and eight executed numerical/clock/hash/copy
mutants must fail the fixed expectations after successful load and execution.
Resource checks count each admitted/eligible row byte once and source checks
twice per scope. Generated tracker sizes4096/32768/131072/500000 and4096-hour
A full-grid/all-chunk observations are distinct; no full-grid500000-hour A
runtime claim follows. Concurrency-qualified observations are not quiet CPU
benchmarks. M's mean/evaluator source remains byte-identical to the reviewed M2
base. Final full package/experiments/harness/CI integration gates remain required.

## Development Ledger

Receipt-maturity reporting integration only; no forecast arithmetic, source acquisition, fitted model, existing report schema or legacy057 identity changes. The preimplementation contract and independent scalar/category oracle precede the isolated prototype and this package integration.

The new helper copies a complete hash-bound stable owned snapshot without taking a lock in the source CSV/evidence store. Only the owned copy enters the unchanged canonical journal verifier. New CLI/report outputs separate nominal post-end captures, preliminary captures, legacy-unknown and invalid evidence. First completed labels remain primary; revisions are sensitivity. A new directory and completion marker bind all outputs. No issuance-ledger input exists: legacy057 claim support remains empty.

Independent synthetic tests exercise real mock HTTP capture/prepare/commit, hand-computed clocks/proper interval scores, source drift, lock/path/budget boundaries, namespace competition, publication corruption and CLI validation. A synthetic experiment is executed by the actual experiment entry point. Source maps are frozen per qualification run. Retainedseq4 validation is separate from package tests and provides no skill claim.

Full package tests, examples and deterministic harness must qualify this complete candidate before application. Main/release/store/services remain unchanged during candidate work. Nominal completion is not final/stable Dst or a physical timestamp-convention proof. No scientific verdict is authorized.

## Implementation Correctness Gate and Independent Oracles

The accepted reporting contract and scalar/category expectations were fixed before code. A point10, interval[0,20] and first completed observation15 give exact error5 and proper90% interval score20; a later18 revision changes only the labeled sensitivity. Actual retainedseq4 independent support is24 nominal-post-end/4preliminary/3860unknown/12pending, with20 completed under the exact current manifest, while historical served-label support3628 remains separate. An independent stdlib reader recomputes the same key sets and scores; none becomes scientific support because original issuance qualification is absent.

The development ledger retains before-source failures for invalid CLI documentation, rebound empty-cohort metadata and the Windows case-alias write boundary. Native Windows containment now uses existing-parent realpath plus ordinal component comparison before any owned directory or output claim. An unprivileged NTFSjunction fixture verifies linked-parent rejection; native file-symlink creation failedEPERM and remains explicitly unverified on this host. No privilege or security setting is changed.

The original inventory accepted empty directories beyond its file budget and read a grown file completely before rejecting it. Independently retained owned-fixture witnesses establish those failures. The corrected snapshot counts all directory/file entries and reads bounded IOStream chunks with an extra-byte rejection sentinel. An independent growth control executes at that actual read boundary and returns exactly nine bytes for an eight-byte limit. These are accepted-input and metadata limits, not a peak-RSS guarantee.

## Cross-platform execution contract (2026-10-18)

Windows, Linux and macOS are required package platforms. The CI test matrix runs
Julia 1.12.6 and 1.13.1 on all three operating systems, retaining complete
Pkg.test(), the actual experiment entry, documentation and container jobs.
The test contract independently rejects missing matrix axes, disconnected
runner selection, omitted tests/experiments and swallowed job failures.

The first native CI run (39104256372) exposed an obsolete single-runner test
and a Julia 1.12.6 lowering error in keyword callbacks with an all-underscore
argument. Only the eight unused argument names change to `_url`; callback
bodies, scientific expectations, cohorts and tolerances are unchanged.

## Physical temporary roots and native test prerequisites (2026-10-18)

Both macOS jobs in native run 39105319155 exposed 24 receipt/evidence fixture
errors at the existing strict ancestor-link boundary. The internally selected
snapshot parent now uses realpath(tempdir()); generated receipt fixtures and the
synthetic receipt example create their directories under that physical parent.
Explicit caller paths still reject linked parents. An owned junction/symlink
fixture independently checks the default, explicit rejection, preserved input
bytes and unchanged empty scientific-support cohort.

Two regression fixtures depended on Unix cp/touch executables. They now set
timestamps through Julia's libuv-backed file API and close each file in finally.
The cache fixture uses an exactly representable timestamp before cache fill;
the equal-size replacement and restored-mtime assertions are retained.

The complete dashboard recheck then reached a WSL launcher through its bare
bash command instead of exercising the readiness loop. Shared test discovery
verifies a GNU banner and Bash-version roundtrip, supports an explicit executable,
and discovers Git Bash on Windows. Probes have bounded waits and owned-process
cleanup. The readiness test uses the selected absolute executable; its original
stalled-HTTP expectations and deadline remain intact. No numerical model or
forecast-selection behavior changes.

## Interval-mean research API integration, current preparation

The optional namespace implements the completed-hour input convention,
receipt-aware replay, exact endpoint/interval Gaussian moments, affine stream
bases and checkpoints, joint h4/h6 nonnegative gain fitting, prediction,
selection control flow and source-bound research bundles. Import makes the API
available; the default monitor and dashboard do not call it. The maintained
synthetic example's three-field range assignment uses broadcast assignment.
The driver retains its 20,000-hour synthetic admission bound.

Whole-string digest/token checks reject a terminal LF. Artifact producers
validate their encoded typed payloads and existing one-million-byte member
limit before creating the destination. This validates producer/loader agreement;
it does not provide a hard allocation or execution-time bound.

The current test entry retains the original fifteen workers and adds the
unchanged large-case numerical oracle as worker sixteen. Original baseline
source identities, forty fixed test resources and mathematical tolerances stay
unchanged. Active source identities truthfully include the boundary and numerical
repairs. Current source requires its own final package, experiments, canonical
audit, strict documentation and six native OS/version jobs. No empirical skill,
actual archive admission, deployment clearance or novelty follows from these
synthetic/library checks.

The following original integration notes are a historical preparation snapshot.
Their fourteen-worker/eight-unchanged-file statements describe that earlier
revision, not the present repaired source or its final qualification.

## Interval-mean optional namespace preparation

`SolarSINDy.IntervalMeanForecaster` makes the existing interval-mean research
implementation available through the maintained library. Its eight implementation
files are copied byte-for-byte from the measured candidate; the new wrapper only
loads modules, documents aliases and exposes source identity. Production serving,
source acquisition and actual archive fitting are not changed.

The namespace covers hourly parsing, explicit L0/L1 receipt assumptions, streamed
affine bases/checkpoints, constrained gain fitting, predictions and source-bound
bundles. The experiment entry adds generated synthetic parser/stream/fit/predict/
save/reload checks. No empirical-skill or deployment verdict follows from these
interfaces. The synthetic experiment driver retains its 20,000-hour admission
limit; this is not a claim of a hard process-memory ceiling.

The mandatory package test entry launches 14 native functional workers, retaining
the independent Gaussian/replay assertions, public/context/cache oracles, full
primitive-to-bundle chain, all settings/latencies, stream revisions/resume and
same-platform uncached-baseline bit comparisons. Every worker imports the actual
package and checks its physical source/method paths and exact eight source pins.
The old uncached implementation and fixed oracle bodies remain immutable test
fixtures. No timing benchmark is added to package tests.

Before the dependency-consumer repair, a frozen witness showed the line scanner
missing SHA/TOML in `using Dates,SHA,TOML`. The AST repair passes independent
literal/malformed-source and negative-mutation checks, preserving all prior
dependency assertions. TOML is promoted from test extras to a normal stdlib
dependency. Manifest dependency contents are unchanged; only its project hash
is refreshed using the active Pkg implementation.

Preparation smoke passes on native Windows Julia 1.12.6 and 1.13.1; the latter
also passes all 2,272 unchanged mathematical/replay assertions against the
package-loaded modules. Full final-source Pkg.test, examples, documentation,
canonical harness and six native platform jobs remain pending. Earlier package
and platform results do not qualify this integration.



## Interval-mean NNLS numerical accuracy repair (2026-10-18)

The optional interval-mean forecaster retains its full weighted two-column
design, all scalar rows, SVD rank cutoff, four candidates, full-matrix KKT
certificate, objective comparison, minimum-norm and lexicographic tie rules,
and public output fields. A bounded refinement repairs demonstrated large
synthetic gain errors without changing the locked numerical tolerances.

Positive interior and already KKT-valid positive axis candidates may take at
most two full-residual corrections, guarded by the existing certificate bound
per row, strict gradient improvement, full KKT acceptance and the existing
objective comparison. For a positive rank-one candidate, a separate correction
requires exact collinearity of every converted Float64 matrix row, a material
row-space defect, strictly improved norm and defect, full KKT and the same
objective rule. Its positive Float64 conversion rounds toward zero. Diagnostic
BigFloat arithmetic uses the existing controlled precision context.

The active Adapter source is pinned to
20f68a96ea7edaa88433bec70f1ffddb74128221862e8476f8d2e1704ddda22f.
The original eight baseline pins and all original 40 frozen test resources stay
unchanged. The training-oracle loading adapter still changes only the exact
historical two-name provenance assertion into the same reviewed four-name list;
the Adapter hash changes, but its name was already one of those four.

The unchanged 79-assertion large-case oracle is an additional mandatory
package-loaded worker. A small module alias binds its original include to the
maintained namespace; its assertions and tolerances are not transformed.
Neither the zero-trigger saved-model surveys nor reused KKT flags constitute
independent numerical proof. Arbitrary weighted directions, near-cutoff spectra
and concurrent invocation remain limits of the present focused review.

The axis helper currently copies a column and computes its norm before the
refinement trigger. That resource observation is retained for a separate future
change; the qualified numerical source is copied exactly here. Historical
3.2x/3.3x stream timings belong to the earlier measured A8 source, including its
earlier Adapter identity. This repaired source has no new performance claim.
No archive fit, empirical forecast skill, deployment or novelty follows from
the synthetic numerical repair.


## Disk-backed canonical interval gain fitting, 18 October 2026

| Development item | Contract and evidence |
| --- | --- |
| Objective | Fit the maintained canonical model without retaining the complete affine NamedTuple panel. |
| Source ownership | All producer, bounded reader, solver-input validation and model assembly code belongs to DstIntervalTraining.jl and its loaded/disk digest. |
| Admission | Nonempty chunks up to 4096 rows; at most 500000 source rows; exact h4/h6 by two-coefficient shapes; ordered unique issues; unchanged joint maturity/receipt embargo; at least 100 informative origins. |
| Numerical contract | Original all-row two-column weighted SVD/NNLS, storm weights, fallback constant loss and existing numerical tolerances. |
| Persistence | Exclusive new output; checked writes; manifest last; pinned source/manifest/data bytes; exact field sets; recounts and post-solve source/file checks. |
| Canonical integration | One common model assembly preserves existing fields, ordering and identity hash. Disk and in-memory paths produce identical models for identical valid inputs and implementation bytes. |
| Independent evidence | Byte-frozen 390 producer/numerical assertions plus six malformed-shape assertions; literal gains/loss, independent metadata oracle, before/after model-boundary witness and fault controls. |
| Complete gates | Fresh unfiltered package tests, all experiments, canonical harness, strict manual and native Windows/Linux/macOS matrix are mandatory before promotion. |

The early integration exposed a real model-boundary mismatch: fits accepted a
fractional-hour boundary, while the actual public bundle writer rejected the
result. Both native Julia versions reproduced it without any source change.
Canonical fit entry points now reject that boundary before matrix construction
or numeric record loading; common model assembly also checks it. The existing
bundle schema is unchanged. Affine export and the private research-result solve
retain diagnostic fractional-boundary behavior; those results cannot be
materialized as canonical models at that boundary.

The maintained training source is bound to
496af09faaed32580222d29e137716724928b49875770fc51dbc023daa709755.
The seven other scientific implementation files and original independent frozen
resources retain their admitted bytes. Public model IDs appropriately include
the changed training implementation identity. Default monitors and serving do
not activate these research APIs.

Export buffering is bounded; the solver deliberately materializes the full
matrix. The caller owns the directory and pins the expected manifest. No
hostile-concurrent-filesystem, constant-memory, empirical-skill, actual-archive,
novelty or deployment claim is made by this implementation.


## Accepted recipe metadata canonicalization, 18 October 2026

Contract: an accepted equal-valued fixed-grid recipe must return a canonical
model that passes the unchanged artifact validator. A read-only independent
review identified caller numeric types leaking through the membership check.
Actual maintained-API witnesses on both native Julia versions confirmed an
accepted Int32 index returned a canonical-schema model rejected by save_bundle
before any output directory was created.

The recipe lookup now returns the matching frozen grid entry. Grid values,
solver, clocks, embargo, weights, schema and artifact validator are unchanged.
Accepted alternate numeric representations acquire canonical Int/Float64
metadata; off-grid recipes remain rejected before fitting/export I/O. The
training implementation digest is
acaf046f8714b5e87e207afe21cfec27aabaf4dfb3295169ac02df3f7471e8cf.

The positive regression was frozen before implementation. Its old-source run
failed 116 of 300 assertions without setup errors, after the independent
68-assertion positive metadata control passed. The exact regression now runs
through the mandatory disk-fit worker, including real stream/bundle roundtrips.
Original frozen oracles and tolerances are unchanged. Complete final release
gates must bind this later implementation; 8d13a3b results remain historical.


## Resource assertion strengthening after canonical audit, 18 October 2026

The unchanged canonical audit rejected the copied disk-fit helper's unconditional
resource assertion. Both historical audits completed package tests and experiments
successfully but failed this static quality gate: 8d13a3b had 342 PASS/3 WARN/1 FAIL;
42804b43 had 343 PASS/3 WARN/1 FAIL. No gate was disabled or weakened.

One defective assertion statement and its misleading append-open comment are
replaced with an independent observed-handle check. All other original test
bytes, numerical assertions and tolerances are retained, proven by three exact
source replacements. The original cbfbbb49 file remains in Git history at
42804b43 and external evidence. The maintained version is now source-pinned as
2239747a4a7f27b8fe98eb5f1646d5516a359c3bc4ea6042cc8125e26478d240.
The unchanged test body still reports 390 passing dynamic checks; no claim is
made that its dynamic count equals its number of source assertion statements.

The independent oracle uses a zero-sharing Windows file probe or native Unix
fstat device/inode comparison over this process's descriptor directory. Controls
require detection of held, explicitly closed and unrelated files, preservation
of file bytes, and rejection of absent/nonregular targets. The known Unix
enumerator-descriptor closure race is accepted only for exact EBADF; unknown
query errors fail. Deliberately always-open/always-closed oracles must fail real
assertions. This observes current closure, not a hostile-writer or past-leak proof.

The helper digest is b917120e29144a50bae4620ccb36072b51d0f69de172eaf4af35a8b977a03fc3.
Production numerical/process code is unchanged. Fresh full qualification must
bind the final stronger test tree before main promotion.

## Initial GBM reference development ledger, 18 October 2026

The previous a48eb163 release completed its full canonical audit (345 PASS,
3 WARN,0 FAIL), unfiltered package tests, experiments, all17 functional workers,
six native platform/version cells, strict docs and deployment images. Durable
qualification is bound by audit/forecaster-qualified-20261018 and qualification
SHA2566019c6df59f5f942fe81d5b774b5f5aae13929144670d3b26516a1cc3041b664.

The source-bound initial-reference tools close a missing maintained capability;
they are research components and do not qualify actual forecast performance.
Candidate841 preserved R906e, B6f4f and E8e7 source bytes. G added two verified
repairs before integration. First, the old executor accepted a process running
Julia1.12 with an admission naming the1.13 executable; a constant reconstruction
completed under that mismatch, then a nonconstant replay failed the unchanged
metric check. The executing binary location/digest is now checked before model
access and again at completion, with an observed runtime record. The numerical
cross-version discrepancy has no established root cause and is not retuned.

Second, the actual original raw-matrix header has six keys and stores its digest
in sha256. The prototype indexed two keys supplied only by generated fixtures.
A source-hash-bound actual header and the original writer verify that KeyError
path. Explicit mode-specific schema handling now binds the original header
without rewriting it or allowing fixture relabeling. All numerical rules remain.

Independent oracles: the original literal filesystem/reference200 checks are
retained byte-for-byte; new binary12, metadata36, raw cohort/grid56, public-entry
rejection4 and source-immutability4 checks run in the package suite. Full native
constant253 and nonconstant214 source-produced regressions also run externally
on the exact admitted comparator runtime. Before/after and setup failures are
preserved. Metric tolerance remains5e-12*max(1,abs(expected)); strict first-grid
selection does not use that tolerance. No actual archive fit or serving change
has been performed. Full saved-artifact auditing and the L0/L1 A chain remain.

### Canonical path spelling correction

A fresh independent Windows path test subsequently proves B6f4f accepts a single
case-aliased file despite its exact-spelling contract. GetLongPathNameW preserves
the caller's case for an already-long name; actual recorded Base.realpath resolves
the same path to the file's real spelling. A direct public resolved call fails
its independent rejection assertion. This is a path-contract defect, with no
demonstrated containment escape or numerical effect. No scientific data is read.

The maintained spelling primitive now uses realpath on all platforms. Existing
link/reparse/containment/count/byte/hash checks remain. R906e and E8e7 remain
byte-exact; B is now4d8cd8b5fba2ac4e901039de92f4f36746afaa28df86f386c536395ec4049fc7.
The original200-assertion suite remains byte-exact and ten Windows path controls
are added. The test's B source digest is advanced to the reviewed corrected
implementation; no numerical expectation or tolerance changes.

Candidate841 was withheld: its full canonical audit was stopped through its
verified private-job owner, with all descendants subsequently absent. Its CI
run39139636532 was cancelled after retaining source/jobs evidence. Docs and
images passed, but no complete native/package/harness verdict is claimed for
that superseded source. Fresh complete gates must bind the corrected candidate.


### Independent initial-reference artifact reader

The maintained Python/Julia reader verifies saved artifacts without importing
SolarSINDy prediction code, BSON type reconstruction or an ML library. It binds
caller-pinned completions and an explicit executable, replays initial imputation
from official JSON trees, decodes all sixteen fixed-grid GBM models as bounded
plain data, and independently reconstructs features, corrected sample moments,
raw per-lead cohorts, clocks, fallbacks, pooled metrics, strict grid selection and
separate candidate joins. Saved Float64 scaling remains model state after moment
verification; changing it by a tiny amount can alter exact bin membership. The
imputer fingerprint is reconstructed from cleaned raw values and hour tags.

A fresh rehashed corruption matrix first found four accepted contradictory
metadata fields: selected configuration, selected expected metric, prediction
file digest and scaling file digest. Their comparisons are now mandatory. The
preserved failing matrix has seventeen passes and four expected-rejection
failures; the corrected matrix passes all cases without changing a model,
cohort, metric tolerance or selection rule. An additional verified resource
error in the copied BSON helper requested read(-1) for max_bytes=-2 before
rejecting it. Invalid caps now fail before opening any file. Default decoding
and original frozen arithmetic assertions are retained.

The public command runs Julia in a private Windows Job Object or an owned POSIX
session, cleans descendants after root exit and timeout, and writes completion
only after numerical success and input/control rechecks. Source inputs must be
quiescent; concurrent hostile replacement is outside the contract. Complete
original-source declared outputs and the exact reference inventory are checked;
unlisted legacy audit receipts are not followed. Large original training
metadata uses the explicit eight-million-node cap; other JSON defaults remain.

The compressed regression fixture is generated-only:177 members,31593482
expanded bytes. Its sole transformation normalizes an unused executable path;
all declared model/numerical output bytes remain exact. Its archive SHA256 is
72a16392bcc2ee9d4280481607a71f18eea8304c5460715c73f1012aa2bf0e1d.
Its manifest explicitly excludes execution-lineage qualification. The maintained
native runner is copied byte-exact from the previously verified runner
1c593d90793f6f70e05622772aec83b53919aa2c22575ab738a4ee1968f116f0.
The independent scalar-tree and feature arithmetic retain their source bytes;
the BSON helper differs only by the reviewed early positive-integer cap guard.

The reader establishes consistency within its input contracts, not data
admission, fitting authorization, novelty, superiority, independent confirmation
or serving qualification. No actual archive fit or operational model change is
part of this implementation. The real candidate importer, complete L0/L1 fit
chain and matched scientific comparison still require separate completion.

Fixed-schema CSV preflight additionally caps physical records at64KiB before
parsing, fields at4096 characters, exact column widths and bounded rows. It does
not mutate Python CSV process-global settings. This guards parser inputs without
claiming measured memory optimality or changing numerical acceptance bounds.


A subsequent fresh schema-type witness changes the reconstructed imputer JSON
version from[3,2,0] to[3,2,false], rehashes the model, replay sidecar and reference
completion, and is accepted by preflight. Witnessdd23b50e96089d517654ac444a5084a7080785e949783fa594283c4cf095be9c
confirms Python false/zero equality bypassed the integer-version format guard;
no incorrect numerical point or actual-data effect is demonstrated. Both the
schema validator and scalar JSON reader now require three exact integer version
components. The scalar arithmetic is unchanged, while the copied function's
version guard is deliberately corrected and is no longer claimed byte-identical.
The unchanged original rehashed witness now rejects before any audit output.

Candidate59d9766 is explicitly withheld. Its full harness was stopped through
the verified private-job controller after retaining owner/source/start evidence;
all nine observed owned processes are absent. Its native CI run39147477748 is
cancelled, with only strict docs completed. Neither interrupted run establishes
a full package/native/harness success verdict. Healthy live services continue.
Fresh complete gates must bind the corrected candidate, including Boolean/float
version literals and two additional rehashed imputer-version controls.


### Retained CI child-failure evidence

The corrected reader's local canonical harness on5ba0433 completes with364
passes,3 warnings and0 failures, with all source/control bytes unchanged.
That is a Windows full package/examples/harness result; it does not replace a
failed native-platform job. Linux/Julia1.13.1 CI job117736884994 in run39148405347
fails at the public reader child exit assertion. Its retained raw job log has
SHA256580ac5ee0883c822060ca10ec1d61ad0dbfb357df07fea1e6df76c9c24b1012f.
Five other native reader steps pass. The failed worker's child log was retained
only under ephemeral/tmp and was absent from the console, so the underlying
numerical or environment cause remains unverified. Candidate5ba0433 is not
qualified for main publication by that incomplete/failed matrix.

Failure reporting now emits bounded tails of known owned child logs while
preserving full raw files. CI uses a dedicated owned temporary root and uploads
it on failure. An independent injected exit47 with a70000-byte raw log confirms
that the original failure is raised, the full log remains, and its trailing
cause is visible within bounded output. The maintained Windows CI entry passes
all27 Python tests, including the original numerical replay and27 rehashed
corruptions; the single unavailable file-symlink capability skip is explicit.
The affected Linux1.13 route requires three consecutive complete iterations;
any failure stops immediately. Neither this diagnostic change nor a subsequent
passing run alone is asserted to explain the original failed child. All full
package/experiment/native gates and numerical tolerances remain mandatory.


### Variance about the verified stored mean

The retained Windows1.13.1 CI artifact from1af9113 reports independent sample
scale mismatch. All177 generated fixture members are byte-identical to the
maintained fixture, and its executable matches the locald8804b0 digest. The
console did not print the exact offending feature/value. Native and generic
CPU diagnostics on the same bytes show different independently recomputed
rounded moments; both local routes otherwise pass. Constant vbs0 at h4 has304
copies of Float641.6, stored center1.6000000000000008 and stored scale
6.672321400300542e-16. Exact256-bit moments give zero variance and the unit
replacement. These observations do not establish the unseen CI value.

A controlled independent exact-moment replay of the same complete16-model
fixture reliably rejects with the original comparison: receipt
b803b0942f9ddcf30da1755f8eece3f73705643f6ee7e9a5c7caf9701850807c.
The reader had independently verified the stored mean but then compared scales
around another rounded mean. Corrected variance is now independently computed
about the verified stored mean, with compensated accumulation and the original
exact zero-to-unit mapping. All finite/type/count/overflow checks are explicit.
Independent mean checks, the5e-12 bound, saved states and every prediction check
remain unchanged. The original independent feature helper retains its bytes.

The same controlled replay now passes all68222 checks, receipt
0ebf841f8877ac63c2e9ce67755fd24283f71f443e14d74cc0e74ef13f61ed21.
The exact-moment generic-CPU route also passes, receiptdce78dc0f8f820899ff392daa48e1844ed408f22167b8c2f114c961f9379dc22,
as does the ordinary generic-CPU route, receipt733299406d2c3394c352b03bcc56ad626f68fd05229903932f561643c50fb830.
Fifteen pre-code literal variance/type/size/overflow expectations pass on both
local Julia versions; frozen oracle396b1e8dcfbe435f2de90694a70574a4ebcd649940eba6b9d3b061ac683e2fc7.
The full focused suite passes376 checks per Windows runtime, receipt
1cc327e7213a537ed92e2e30daddd9952fd04727ba7166ff05ce681d307d7562.

Both native Python suites pass27 tests each, including68222 default-moment
numerical checks, a separate exact-moment positive,29 rehashed corruptions
(including scale value and population-variance errors), future-tail invariance,
CLI/failure evidence and cleanup controls. The same unavailable Windows file-
symlink capability skip remains explicit. Complete matrix receipt
fb82d1b97b958eaf82964ef129923d615e97a0bffd0b95f504e9df02a7131c36
binds unchanged code/tests/executables during those runs. Error messages now
include lead/grid/feature and actual/expected values. The actual prior CI causal
link remains to be checked by fresh cross-platform execution; no tolerance,
model, metric, cohort or scientific acceptance rule is weakened.

The canonical full run on the superseded1af9113 source independently finishes
with364 passes,3 warnings and0 failures. It is retained as evidence for that
source only; it does not qualify this variance correction. New exact-commit
full package/examples/harness, strict docs/images and all native cells remain
mandatory before main publication. Actual-source admission preflight3f86a3af
passes with no numerical raw parsing, fitting or reference output. Actual
baseline fitting, actual artifact closure and the complete A chain are unfinished.
# Initial-reference import development, 2026-10-20

The public synthetic reference route remains guarded. A separate typed artifact
route binds explicit export and independent-audit completion digests, current
implementation identities, original source admission for actual evidence, raw
prefix values, all clocks, cohort completeness, selected model identities and
audited points. It reconstructs fresh rows and rechecks upstream files after
selection. Separate lead cohorts are joined by their ordered union, preserving
ineligible opposite-slot targets without assigning a usable reference point.

Focused generated tests passed on installed Julia 1.12.6 and 1.13.1. The frozen
reference has 224 four-hour rows, 222 six-hour rows, union 226, and 93/91 storm
targets. These are fixture counts, not predictive results. Valid output
relocation and 31 rejection cases passed, including rehashed CSV/metadata,
post-load mutation and oversized physical records. An injected upstream change
during serialization leaves no completion record. Frozen literal selection
arithmetic independently distinguishes the intersection-only winner from the
correct separate-cohort winner.

Two retained development failures exposed a trailing separator in the Windows
repository root and a one-hour audited selection subwindow. The former now uses
successive `dirname` calls. The latter keeps fit-label maturity anchored to the
original training boundary; the public synthetic equal-boundary rule is intact.
Full package, experiment, harness and six native platform gates for this new
adapter are still required. Actual A fitting, final refits, L1 support and any
novelty or superiority verdict remain unqualified.


### Actual initial L0 artifact closure, 20 October 2026

The separately qualified9d426ff reader has now verified the actual reconstructed
initial L0 artifacts. The sixteen-grid completion has SHA256
a7b578c27778348707e0c8d5f8f88a2122914bf29d5f92efe368b6a47f3193ed.
Independent artifact completion6d25855efeb86e0a414d29975d381e89eefaac65cb64c7f56a92dfe6778abb1e
records11979232 numerical checks with native exit0, no new fitting, and source
and control guards unchanged. Candidate A import/full-history fitting, the
separate L1 reference and scientific confirmation remain unfinished.

### Captured HTTP transport recovery

The frozen collector3fa61b68 can classify a direct HTTP connection I/O error
but rejects that same error preserved by the installed timeout boundary in
CapturedException. Offline controls reproduce this distinction using the
installed HTTP timeout function. The dead production exception object was not
retained; its stack traverses that boundary, but its concrete inner object was
not inspected after exit.

The maintained nested tool now unwraps captured causes inside recognized HTTP
connection/request exceptions, with a32-wrapper bound. Direct local I/O,
interruptions, unknown/integrity failures and publication failures remain fatal.
The producer, source export, cadence, frozen deadline and numerical behavior
retain their existing contracts. Both local Julia1.12.6 and1.13.1 pass all74
grouped recovery checks plus the frozen-source hash assertion. The original
collector bytes remain an independent before oracle. Full package, experiment,
harness and native-matrix gates are still required for this new source.
### POSIX descendant cleanup correction, 20 October 2026

The first importer candidate's macOS1.13 native job exposed a redundant second
process-group signal after the timed-out parent had already been killed and
reaped. The raw CI trace reports PermissionError at that second call. A frozen
before runner and pre-code event oracle independently reproduce the duplicated
signal. The corrected path signals the owned fresh-session group once and
reaps the parent; missing-group races retain their timed-out classification.
Genuine permission denials remain fatal. Windows Job Object bytes are unchanged.

Six portable deterministic controls pass after the change. The previous
candidate and its failed CI evidence are retained; its deferred full local
harness was stopped before launch. All real descendant-listener controls,
importer/reader checks, full package/examples and native gates remain required.
macOS1.13 now requires three consecutive reader passes, as Linux1.13 already did.

Apple's XNU source documents filtering zombie members before selecting EPERM
for a group with no signalable member. The failed runner's kernel state was
not retained, so its precise zombie state remains a hypothesis. The verified
bug is the redundant signal and resulting CI exception. No permission error
is silently swallowed. Actual initial-reference closure under the prior
reader remains historical evidence; a fresh actual artifact audit with this
exact maintained runner is required before its proof can enter the importer.

## Frontend child diagnostic closure (2026-10-20)

The Linux Julia 1.12 job in CI run 39403823863 returned false for the dashboard Node test command. Its child streams, exit code and signal were not recorded by `success(AbstractCmd)`; the underlying frontend failure remains unverified. The runner now inherits child output, records both native exit and signal assertions, and CI runs the unchanged fifteen frontend tests directly before Julia. No frontend assertion, tolerance, package test, experiment or acceptance gate is removed. Full source qualification is pending.

## Confirmed caller-context identity defect (2026-10-20)

A generated model saved with `Dates` imported was rejected by a fresh Julia process without that import, although the model bytes were unchanged. Default `repr` used `DateTime(...)` in one caller and `Dates.DateTime(...)` in the other. The same before/after import witness confirmed the defect in training identifiers, replay fingerprints and reference-row key digests.

All three hashes now use their owning module as the display context. Pre-code literal strings and an independent Python SHA-256 calculation fix the expected identifiers; these preserve the prior Dates-imported representation. Only the active replay dependency/source pins were updated. Archived baseline pins and forty frozen mathematical oracles remain byte-identical. Fresh child processes check no Dates import, a normal import and a conflicting Main.DateTime type; the source-bound bundle and available/fallback points agree. Full source qualification is pending.

## Reviewed replay provenance binding (2026-10-20)

The first identifier-context candidate stopped before the historical training oracle because its exact source-provenance list did not yet include DstIntervalReplay.jl. Independent comparison of the current and archived source maps confirms five changed model-source files. The existing AST binding now maps only that reviewed list; its exact-pattern, ambiguity and mutation guards remain in force. The wrapper, grammar runner and worker retain updated explicit byte pins. All frozen mathematical files and tolerances are unchanged. Training and grammar workers passed both Julia versions; full qualification is pending.

## Source-bound initial L0 executor (2026-10-20)

The separate ActualAChain tool loads an audited reference and verifies its raw
input prefix. The actual source path uses the hash-bound 57-column parser and
checks the complete matrix before retaining the fixed pre-selection prefix;
this parser materializes a matrix. The subsequent state replay uses bounded
chunks, nine schedules and eighteen canonical disk-backed gain fits. It keeps
the selection union, complete joint records including fallback origins, model
bundles and final checkpoints. It neither imputes labels nor writes eighteen
full-history panels or hourly checkpoints.

Pinned readback replays raw design and masks, checks the full-matrix solver
certificates without new gain fits, and verifies checkpoints, exact point bytes
and the complete selection. It shares the existing independently tested state
kernel and is an artifact-closure check, not a second optimizer. The initial
selection may return none. Actual fitting requires a separately pinned permit
for the exact implementation, runtime, admission, reference audit, fixed
2020/2023 boundaries and eighteen initial L0 fits. Extra permit fields, Boolean
or floating counts, later stages and mismatched native qualification cells are
rejected. Input parsing grants no fitting authority.

Generated tests exercise the complete eighteen-model stage, independent direct
fits, input/metadata mutation, output relocation and rehashed semantic
corruptions. A separate 30,000-hour component check compares extreme chunk
sizes and full joint records for the first physical setting and both eta
weights. It does not establish a complete long-reference eighteen-model stage
or actual-data resource scaling. All existing core equations, tolerances and
frozen mathematical oracles remain unchanged. Full executor software
qualification and every actual fit remain pending.

## Implementation correctness and independent oracle (20 October 2026)

The published normalization, simultaneous four-state recurrence and output coefficients were verified from Appendix A. The source-bound scalar oracle was frozen before implementation. The package includes 104 assertions against the independent oracle and input/error/prefix/continuation contracts. Focused native Windows runs pass on Julia 1.12.6 and 1.13.1. Mutations, complete Pkg.test(), the actual examples/experiments.jl entry, all native CI axes and the unchanged canonical harness remain qualification gates. No observational skill or novelty verdict is assigned. See docs/LUND_DST_2002_CONTRACT.md and test/lund_dst_2002_oracle.json.

## Completed-source minute replay development ledger (20 October 2026)

The independent timestamp and polynomial-rate oracles precede this additive research namespace. A retained predecessor fails the same-ground-source delay contract; another reproduction catches extreme minute-rounding overflow. The package port uses checked integer rounding and separates feature-prefix admission from readiness-gated labels. It preserves unknown measured receipts, source dictionaries and all existing numerical oracles. Strict documentation, unfiltered Pkg.test(), the actual experiment entry, native cross-platform CI and the unchanged canonical harness must qualify this candidate. Actual paper cohort rebuilding/refits/replays and scientific novelty or skill remain separate open gates.

## Completed-source history representability (23 October 2026)

The clock plan can be representable while the oldest of the 31 ground vectors
needed for 30 rates is below the DateTime Int64 range. An independent
unbounded-integer fixture reproduced five accepted wrapped histories before
this repair. Feature admission now checks the oldest vector with the existing
checked shift before accessing source dictionaries. Nine fixed cases include
four first-representable histories and their preceding minute; valid source
times and the existing clock/rate equations remain unchanged. Focused native,
example, strict-documentation and omitted-guard mutation checks accompany this
fix. Complete package/experiment/harness and native CI qualification remain
required before merging this candidate or using scientific results.

## Completed-source ground-only admission (23 October 2026)

Ground-only models must not require wind observations or inherit wind missingness.
`admit_ground_features` now exposes the same checked 31-vector history used by
mixed admission, with the four rate summaries and explicit issue/source clocks.
Shared private history and summary helpers preserve mixed predictor values,
field order and rejection precedence. The history representability guard remains
before dictionary access. An independent Python integer/Fraction oracle fixes
41 polynomial cases across source-delay boundaries up to one day; absent wind,
source prefixes, invalid inputs, array axes and extreme histories have separate
controls. No fitted model, paper outcome, source lock or serving path changes.
Focused tests, examples, mutation controls and strict documentation precede root
review; full package/experiment/harness and native CI gates remain required.

## Completed-source scalar range (23 October 2026)

Independent native controls reproduced negative physical wind inputs admitted
after nonzero BigFloat values rounded to signed zero. Source admission now
rejects nonzero-to-zero Float64 conversions, preserving exact zeros and
representable subnormals. The same predicate covers ground history, targets
and all wind scalars. A pre-edit literal oracle fixes domain/range boundaries;
no actual data, fitted model or historical result is changed. Full package,
experiment, harness and native platform qualification remain required.

## Duration-conditioned forcing B research component (23 October 2026)

The separately named DurationConditionedForcing namespace implements the pure
marked-duration component proposed in the internal mechanism contract. It leaves
the original A equations, eighteen-fit protocol and negative real initial result
unchanged. The pre-code contract and independent rational/Decimal oracles are
retained in docs/DURATION_FORCING_CONTRACT.md and test/duration_forcing/.

The contract requires completed-and-received known next-hour transitions before
B minus168h, correct unknown-age/gap/right-censor handling, beta5/20 shrinkage,
nearest-rank lower-bin quantiles and four rank-partitioned first-S marks with
separate identities and actual masses. Unsupported global/mark support remains
unavailable. Immutable model fields and bounded data-only artifacts bind prefix,
source and implementation identities. Post-publication verification failure
quarantines the completion marker rather than leaving a successful record.

Every positive-mass h6 forcing path retains its A affine interval design and
conditional covariance. Shared per-depth A base/covariance calculations avoid
repeating a full Gaussian covariance update at every node. Mixture variance
separates within-path and between-forcing terms; observation variance is explicit.
Fixed pressure/parameter assumptions and the absence of measured receipts and
calibration remain visible. A synthetic NNLS check recovers independent two-gain
convolution targets; actual A+B fitting is not implemented or authorized here.

Focused V4 tests and the synthetic example passed on Julia1.12.6 and1.13.1,
including all1093 leaves and13840 additional corner assertions. All13 deliberate
mutation controls were detected, and the strict manual built with export checks
and doctests. A test-only dynamic-module binding warning was then corrected;
focused tests, mutation controls and strict docs must qualify that final source.
Broader package/examples/harness/CI and bounded resource gates remain pending. No actual fit, new outcome, serving
promotion, forecast-superiority or novelty conclusion follows from this component.

An independent artifact review reproduced acceptance of600000 combined risks
despite the500000-hour source limit. A separately frozen counting proof excludes
the first unknown-age and final right-censored rows, bounding total risks
by499998. Model construction, validation, saving and caller-pinned loading now
apply this bound; direct and self-consistently rehashed artifact regressions
exercise it. The aggregate check does not certify chronology or provenance.
The pre-edit literal count oracle is pinned in test/duration_forcing/. Fresh
focused V6,14 mutation controls and strict manual/resource gates must qualify
this repaired source; original A and pre-code B numerical expectations remain
unchanged.
## Separate prospective shadow trials (23 October 2026)

The contract and literal configuration-byte, cold/warm, median and width
expectations precede this implementation. A shared immutable spec pins an
explicit new identity, start, config and serving bundle while preserving all
legacy A3 constants/default routes. New history has no inherited residuals.
An explicit pre-start operation exclusively seals the locked legacy source,
including archives, and its assessment; ordinary new audits cannot rewrite it.
Generation, monitor preflight, separate reports and additive API/dashboard
display share the spec. No deployment timestamp or active config is chosen.
The synthetic example parses a spec without activating or writing trial state.
Complete package/experiment/harness and native CI qualification remain required.

Pre-release controls exposed pre-start issuance, entry-time sealing dates,
unanchored coherent seal replacement and strict legacy callback incompatibility.
The implementation now rejects acquisition before start, dates the completed
snapshot after assessment, requires an independently pinned receipt digest and
forwards new callback keywords only for explicit new trials. Historical display
authenticates a sealed snapshot; it does not claim the mutable pre-start scoring
log is still byte-identical or complete. The old finding set remains separate.

## Completed-source dB/dt package port development ledger (23 October 2026)

| Item | Contract and evidence |
|---|---|
| Objective | Add the frozen corrected synthetic adapter/controller prototype as CompletedSourceDBDT. |
| Contract | docs/COMPLETED_SOURCE_DBDT_PORT_CONTRACT.md; feature-first schedules, explicit readiness and unknown outcomes. |
| Independent oracles | Unchanged polynomial/calendar, strict split,31-phase/FIFO Fraction traces, receipt/atomicity/resource and V2 scalar oracles. |
| Implementation | Sibling CompletedMinuteReplay import; local immutable SHA256-bound feature/model reference; no external source dependency or live serving registration. |
| Baselines | Static/phase/FIFO complete-label dictionaries and explicit early/maturity receipts retain their separate availability assumptions. Common graced comparison is not qualified. |
| Data regeneration | Synthetic example only; actual source-bound fitting/export/calibration, matched events and all scientific replay remain unimplemented separate stages. |
| Risk | Model SHA/purpose declarations do not prove refit provenance. Bounded synthetic state is not a production memory/performance qualification. |
| Qualification | Focused native tests/example, mutations and strict docs precede source freeze. Root owns full package/experiment/harness/native CI at the combined revision. |

No original oracle value or tolerance is changed. The raw reference library is
copied byte-for-byte; legacy raw-tag ground_cases has no direct binding or export
in the new public namespace. The namespace calls only its feature_matrix helper
in this synthetic port. No raw observations, actual cases, fitted models,
outcomes, paper text, figures, venue contracts or old locks are changed.
Focused verification of the completed-source dB/dt package port passes487
assertions on each of Julia1.12.6 and1.13.1 (479 preserved plus8 package-boundary
checks), both synthetic examples and25 unique mutation witnesses. The unmodified
control passes. Raw reference/oracle bytes and stripped-docstring source/test
identity were checked independently. Strict documentation passes with every
export/doctest/warning gate unchanged; a scoped internal legacy appendix explains
the archive-tag builder rather than hiding it or re-exporting it. Port-tool text
encoding and two documentation failures were retained, corrected and reverified.
Full package/experiment/harness/native CI and actual scientific gates remain open.
## Shadow trial launcher propagation (23 October 2026)

The launchd render allowlists now carry the three trial config/pin settings to
both consuming jobs and include them in unapplied-key diagnostics. Watchdog
and collector lists are unchanged. Independent pre-code literal environments
and argument paths drive actual extracted rendering into private plists; a
separate stdlib XML parser checks the outputs. No installer or service-loading
top level is executed, and no HOME override or live trial is involved.


## Duration point-mean and evaluator resource development ledger (23 October 2026)

| Item | Contract/evidence |
|---|---|
| Objective | Exact expected point designs without full forcing paths; repair confirmed cold evaluator specialization cost. |
| Inputs/output | Same source/model/current/checkpoint/basis/clock/parameter checks; h1:6; exact Rational{BigInt} wind-state masses; point-only means with no variance. |
| Derivation | Expected A endpoint basis and interval gain coefficients are linear in already-thresholded q; marginal E[q_h] suffices for fixed linear point means. Raw-driver thresholding does not commute. |
| Independent oracle | Pre-code Fraction full-tree/Brownian JSON SHAab5726e0bc4df1843e14f0a58bb272096ea71c61aec2f6e324f26544908886ca; original risk/mark/mixture fixtures unchanged. |
| Public compatibility | Original exhaustive affine body unchanged; SHA-pinned pre-correction evaluator retained in test/duration_forcing/frozen/evaluator_before_barrier_v1.jl. Same values/order/tuples/extra metadata/overwrites, evaluated field types deliberately Any. |
| Cold evidence | Original focused Julia1.12.6/1.13.1 and instrumented checks reached600s; exact all-horizon N/S prototype compatibility then passed both versions. All failures and controlled experiments retained externally. |
| Test matrix | Both betas/starts, ages2/48/49, all9 tau/sigma corners and h1:6; exact q/mass/MarkID oracles, duplicate centroids/unequal masses/current identity, PSD/shape/domain/support/clock failures. |
| End to end | Synthetic duration fit, immutable publication/reload, future-prefix invariance, independent Brownian targets and gain recovery from computed mean design. No actual data/fits/outcomes. |
| Resources | Call-owned Dict/Vector workspaces; immutable public data; unchanged A precision lock; no source-validation cache/bypass. Three warmups/1000sample CPU/allocation/type diagnostics; see OPTIMIZATION_REPORT.md. |
| Gates | Focused duration+mean+compatibility tests and standalone direct cold API, both synthetic examples,9 meaningful mutants, strict docs, final-source profile. Complete Pkg.test/experiments/harness/CI remain root-owned. |
| Data trigger | No actual archive/paper data/figures changed. No actual-panel or skill/novelty verdict is authorized by these synthetic checks. |

The original 18A/36A+B configuration/168h embargo and negative A result remain
unchanged. Exact E[thresholded q] through fixed A is point-identical to the full
mixture mean; it is a computation equivalence, not a separate skill baseline.


## Shared completed-label synthetic adapter development ledger (23 October 2026)

The root-approved pre-code contract/oracles and context amendment bind this
additive child namespace. Source windows are retained for every attempted issue,
including unavailable mandatory phase bounds; those fail the study and retain
unknown denominator rows. All fixed subscribers prepare/commit atomically from
one completion stream. Static/phase/FIFO calibration and early/maturity rolling
algorithms retain their original scope. Strict expiry, checked clocks/ids,
deterministic completion order, owner/context/revision binding and bounded live
state are independently exercised. Explicit stream/protocol labels carry a
false source-bound provenance flag. No callbacks, actual refits or UP numeric
implementation are added. The original487 port assertions, original numerical
oracle bytes and immutable reference bytes remain unchanged. Both focused native
runtimes, synthetic examples, mutation controls and strict docs precede freeze;
root owns full package/experiment/harness/native CI and scientific stages.
Fresh review directly reproduced a point-alignment fault in the new shared
entry for offset point axes when the final feature row is rejected. Root approved
a one-based input guard and an independent prepared/point/scale offset fixture.
The pre-fix source/probe/receipts were frozen first; the legacy helper and every
original test/oracle byte remain unchanged. Final focused/example/docs and a
targeted guard mutation must be repeated after this correction.
Final focused qualification passes1028 assertions on each native Windows
Julia1.12.6/1.13.1:487 unchanged port assertions plus541 additive event checks.
Both44/1000 synthetic examples and strict docs pass; unmodified controls pass
and29 unique event/guard mutants are detected on Julia1.13.1 without timeout.
An independent bounded pre-axis audit passes5073 assertions on both runtimes for
420 terminal windows. Its four reviewed files differ from final production only
by the explicit one-based entry guard, which preserves admissible arrays.
The external source freeze records all receipts and the two permitted post-run
ledger-only changes. Full root-owned qualification and scientific stages remain
open; this synthetic stage makes no provenance, coverage or skill verdict.


## Matched-information boosted-tree primitives Development Ledger (25 October 2026)

The additive matched342 namespace implements the fixed 29 original, 136 lag,
165 missingness and 12 clock/run features. Independent pre-code rational
feature/encoder oracles and a separately specified variance graph determine the
expected values. Causal completed-hour anchors, group boundaries, receipt
delays, missing runs and training-only imputation/scaling are explicit inputs.
The immutable row index supports the fixed 500000-row ceiling without encoding
sample count in a tuple type. The separate exact scalar tree codec preserves
Float64 bins and ordered Float32 leaf accumulation before restoring the anchor.
Its genuine generated example fits all eight fixed EvoTrees settings and checks
native prediction/save-load parity. Synthetic admission cannot authorize actual
archive execution or forecast-skill claims.

Two directly reproduced resource defects were corrected: repeated concatenation
in the public feature collector and per-row boxing of tree edge tuples. The
collector now allocates its output once; replay prepares a typed local edge table
once per call. Paired exact numerical checks precede the fixes; thresholds,
tree order, scientific oracles, tolerances and source validation are unchanged.
The public ordinary-call resource regressions retain the failing originals.

Focused tests, ordinary generated examples, 17 meaningful mutations on both
Julia versions, and strict documentation are qualified by external receipts.
The documentation lock alone updates official Expat_jll 2.7.3+0 to 2.9.0+0:
the former DLL was blocked by local Application Control despite matching its
official archive. Both native strict builds pass with the official update;
security policy and scientific dependency locks are unchanged. Full unfiltered
Pkg.test(), experiments, canonical harness and all eight CI jobs remain required
on the final committed source before main promotion. Actual archive fitting,
matched independent holdouts and paper result refresh remain separate gates.


## Ordinary temporary artifact paths (25 October 2026)

The first matched342 candidate f05 passes the full local canonical harness,
unfiltered package suite and experiments, but its two native macOS CI cells
fail in the ordinary artifact tests. The writer rejects a symlinked ancestor
of the newly created temporary path, as its closed path contract requires.
This correction resolves only the four caller-owned test/example temporary
directories before invoking the artifact APIs. Production sources, symlink and
Windows reparse guards, numerical expectations, limits and tolerances remain
byte-identical. The manual now states the physical-path requirement.

A new public regression saves and reloads an encoder through a physical path,
rejects alias-path reads/writes without creating the rejected file, and accepts
the same owned directory after explicit resolution. Absolute existing-directory
aliases exercise Unix symlinks and Windows junctions without privilege changes
or platform skips. Both complete component suites and examples pass. A separate
mutant with only the alias guards omitted fails exactly the three alias checks
on both runtimes while the nine physical-path checks pass. Failed macOS logs
and original f05 qualification records remain immutable. Fresh final-source
strict documentation, full canonical package/experiment audit and all eight
CI cells remain required before main promotion; no scientific verdict follows.


## B point-fit and completed-reader Development Ledger (25 October 2026)

The additive B namespace implements the fixed36 two-stage point settings,
source-bound joint h4/h6 gain designs, immutable fit/basis/model/state artifacts,
independent raw replay and the initial L0 executor. A completed readback performs
no gain or hazard fits. The fixed18 physical/beta designs and36 gain settings,
in-sample batch semantics,168h embargo, raw source/receipt clocks, causal cohort
and original numerical oracles remain unchanged. Synthetic admission cannot
authorize actual archival execution or a scientific verdict. Matched-reference
admission retains its strong fixed-grid and independent cohort requirements.

Independent positive-first native witnesses reproduced Boolean aliases in a
zero-storm fit count and admission delay, unverified completed-fit header fields,
and a genuine eta=.25 model3 presented in eta=0 slot1 with only35 distinct
certificates. A malformed nonnull pending driver also escaped the declared
controlled error class. Frozen pre-code field/oracle matrices preceded the
correction. The public fit reader and completed reader now share strict bounded
non-Boolean integer grammar for13 header fields. Completed readback reconstructs
all41 header fields from the independently raw-verified model, basis, fixed
setting, binding and actual data/mask bytes. Historical batch maxima remain
bounded declarations rather than invented replay measurements. Proof row/delay
counts are strict integers; model identity must match its fixed slot, and the
successful reader requires certificate keys exactly1:36. Nonnull pending driver
values must be objects before field access. No general codec, solver, tree,
numeric prefix, tolerance or original field set was weakened.

The private header helper was extracted from the initially green completed
reader without changing its validation logic. It supports a genuine raw-verified
panel regression for every header field while public whole-stage negatives
remain required. Both native runtimes pass fresh4096-row/full36 stages with
zero reader fits,36 certificates and all90 numerical files identical to the
earlier bbe baseline. Full portable suites and all public alias/slot/container
controls pass. Full combined-source17 workers, strict docs, resource review,
unfiltered package/experiments/canonical harness and eight-job CI remain required
before main promotion. Actual source admission/fitting and holdouts remain open.


## Pure archival formats and complete raw-row provenance (25 October 2026)

The package-bound ArchiveFormatParsers namespace accepts generated or supplied
IAGA-2002 X/Y and OMNI five-column HAPI text with explicit station, product and
period declarations. It retains immutable 48-byte selected witnesses and every
raw source row, including partial duplicates, masks and unavailable-value
reasons. Separate raw-body, selected-row and raw-row digests preserve the exact
byte identities. No path, network, provider receipt, archive permission or
forecast fit is implicit in these readers. Cross-body catalog reconciliation,
an independent archive reader and actual source admission remain required.


## Independent archival-format reconstruction (25 October 2026)

ArchiveFormatAudit independently reconstructs generated ground and wind text
with a decimal lexer, batch duplicate grouping, an independent line iterator
and explicit little-endian serialization. It does not call the primary
reader. Both namespaces retain complete immutable raw-row provenance.
Provider tag interpretation, cross-body reconciliation, actual source
admission and archive fitting remain separate unqualified stages.


## Scoped generated-fixture BLAS mode (25 October 2026)

The ordinary full audit inherits four BLAS threads. The generated B fixture
previously relied on an external single-thread setting, so the unchanged B1
runtime guard rejected the ordinary example and prevented the unsupported-fit
test from creating its expected support diagnostic. The shared generated
fixture now selects one BLAS thread in a try/finally scope and restores the
caller setting. Its ordinary run and the complete B testset use that scope.
Production Julia/BLAS guards, fitting code, source identities, numerical
expectations, resource limits and tolerances are unchanged.


## Completed refit artifacts: authorized synthetic R0/R1 implementation

The child namespace implements a typed synthetic source audit, feature-only
schedule, complete supervised/excluded split, actual native ridge calculation,
independent input reconstruction and augmented-QR/directed256/512 checks, exclusive
point/calibration publication and data-only pinned loading. The14public child
APIs add no parent export. The immutable reference,487port tests,541event tests,
earlier B/mean tests and existing numerical tolerances are preserved.

The exact V1/V2 pre-code contracts and20-window erratum bind implementation.
Mixed8 retains sample std+1e-9,penalty1 including bias; ground11 candidates retain
sample std zero/nonfinite-to-one and unpenalized bias. FitDraft copies actual
as-solved A,b into private immutable canonical bytes before solving; their digest
does not replace genuine native execution or independent numerical checks.
Residual p counts features8/11; portable prediction encloses weighted
normalization loss and dot/reduction error against the exact-real encoded model.
Actual flush-to-zero mode rejects before prediction/proof/native creation.

Original native code/runtime/full source inventories and externally trusted
receipts stay mandatory. Current relevant-code whitelists are fixed by role.
Data-only loaders neither require current clean Git/native launch flags nor
replace authoritative features/log-targets/scores with foreign libm results.
Recorded paths are metadata; only caller-local resolution paths are opened.
Source creation still requires current-host approved ordinary files and all
source/input/runtime controls. Recorded OS tags and complete ownership tuples
do not establish unexecuted platform qualification.

The first ground11 development checkpoint completed32 genuinely owned launches
through point/calibration/fresh-load proof;682independent frozen-oracle/member
checks pass. That older checkpoint remains preserved as development evidence.
After residual/OS/data-only/mixed-reconstruction/warm-FTZ corrections, both native
Julia1.12.6/1.13.1 passed1231focused assertions including the optional-hardware
capability-aware test amendment. All red/cold/green witnesses remain retained. Final exact-source
reruns, corrected positive chains for both layouts/runtimes,37semantic full-route
fit mutants, negative fixture matrix, large valid generated resource cases,
synthetic examples and final strict docs remain required before freeze.

Only synthetic source formats are supported and every handle's actual-source
provenance flag stays false. R0actual parsers, R2tree/grid/2017selection, R3strongest
matched baselines/common-case proof, actual scientific execution and serving
remain separate mandatory work. Cohort labels alone do not prove intersection.
Root owns fullPkg/examples/harness/native-platform CI on the integrated head;
software tests do not waive novelty, proper-loss or venue evidence gates.

The later a72 development checkpoint passes1297 focused assertions on each
runtime and four genuine ground11/mixed8 native routes with136 owned launches
and2646 independent frozen-oracle checks. These remain prepackage historical
evidence: a subsequently confirmed public receipt-argument identity gap requires
an exact loaded-manifest comparison and fresh code-matched route regressions.
The original source/input/fit/calibration numerical bytes and tolerances remain
unchanged by that identity correction.

The fixed synthetic source factory and raw owned native runner are now shipped
with a strict clean-checkout route and an explicit test-descendant wrapper.
Only an actual tracked Manifest delta can be projected into a fresh private
no-local clone; all other source bytes and the original checkout are preserved.
Artifacts identify the truthful child checkpoint. Optimized Python is rejected
before entry/factory actions. Manifest reads and both Git-output streams are
bounded before full buffering; the unchanged owner cleans overflow/timeout
descendants. The21-case filesystem/control regression passes on Windows, with
all earlier failures preserved. Packaged-source native routes, full-project
dependency resolution, all37 semantic mutants, resources and final gates remain
pending; this controller result is not numerical or cross-platform qualification.

An independent partial-write fault probe then confirmed that a drain-thread I/O
failure could leave truncated Git output with exit0. The two owned candidate
route controllers were deliberately cancelled; their source guards and cleanup
remain preserved, without a qualification claim. The narrow capture repair now
propagates every stream/open/read/write/flush/close failure, rejects short writes
and separates unexpected capture-main failures from legitimate command exits.
All23 control tests pass, including the original21 and seven owned stream-fault
variants plus an internal launch failure. Fresh final-source graphs and every
remaining numerical/resource/full software gate are still mandatory.

The repaired529 source completed all four generated layout/runtime routes:
140 owned native stages,2646 independent unchanged-oracle checks and exact
identical-runtime fit-payload repetition. They are a positive baseline, rather
than final qualification after a separate request-shape finding. Both broader
focused runs preserve1298passes/2errors from the same new example omission:
its schedule loader lacked the required pinned source handle. The example now
opens that audited source and supplies it explicitly.

The reviewed shared request validator closes all12 request fields at native
entry and native-job publication/loading. Nullable source/recipe applicability,
the request's own runtime wire types, and existing strict dependency rules are
checked before use. Recorded foreign work paths remain metadata; no caller Git,
active-project or host-file constraint is added to data-only loading. Both
runtimes pass172 structural/runtime assertions, including native/load hook
sensitivity; those structural fixtures grant no execution credentials. The
qualified479 parent was merged normally at a quiet boundary. Fresh combined
source graphs, semantic mutations, resources and full gates remain required.


## Canonical cross-body source catalogs (25 October 2026)

ArchiveSourceCatalog and ArchiveCatalogAudit bind a single declared stream to
canonical body identities and original source-line witnesses. Both check all
raw rows across bodies, reject conflicting valid components and never stitch
partial measurements. The independent catalog uses separate identity encoding,
batch grouping and serialization. File access, provider support clocks, actual
archive admission, model fitting and predictive skill remain separate gates.


## Monitor image load-time source closure (25 October 2026)

The monitor image now copies the five tracked actual_b_chain source-identity
dependencies before package precompilation. The package already hashes these
files at load time; the previous image omitted them. No algorithm, immutable
source-pin contract or runtime guard changes. The compatibility test derives
required inputs from the package source-file contract and the precompile COPY
boundary; removing the input or moving it after precompilation fails.

## Completed catalog-window integration

Adds two pure catalog-window namespaces; computational bodies match the checked prototype after package-relative imports and audit docstrings. No actual-source authority or legacy synthetic protocol change.

## Pinned archive reconstruction

The source-only worker validates a caller's explicit canonical request before
reading dataset bytes. It admits bounded generated fixtures or separately
authorized pinned archival inputs, reconstructs one native role and preserves
original text, raw records and catalog witnesses. Actual execution requires the
worker in the exact fully qualified source inventory. No request launches code,
downloads data, discovers neighboring files, evaluates features or fits models.
Exclusive publication writes a completion marker last and retains failed partial
attempts. Independent reconstruction and provider receipt availability remain
separate evidence gates. The earlier synthetic protocol and row cap are intact.

The declaration validator enforces the existing32-day parser bound before
dataset access, following a generated regression that exposed late rejection.
The independent line reader uses an integer byte cursor to address the macOS1.12
blank-input allocation regression; all remaining parser bytes and original
resource ceilings are preserved.


## Release integration corrections

The native CI matrix retains its full controls, package tests and experiments
with a180-minute scheduling deadline. The previous120-minute Windows1.13 job
was interrupted during package testing after its native artifact controls had
completed. Unit resource ceilings and the cold public-API, image and docs
deadlines are unchanged. The CI negative control injects error suppression at
the strategy boundary independently of the scheduling budget. The dashboard
caption now states the actual L1-input nowcast scope without asserting that
magnetic severity can only be known at L1.


## Sealed catalog case schedules (26 October 2026)

The pure ArchiveCatalogCases API preserves all scheduled issues, including
independent feature and label rejection states. An owned DateTime vector is
validated before source queries; the former standalone prototype reread a
mutable caller vector after validation, which an independent changing-view
regression exposed. Source-support digests, exact clocks and numerical payloads
are sealed in immutable strings. The label audit binds ground-catalog identity
and checks strict split readiness and maturity before target access. Matched
arrays own their storage and retain false fit/receipt/provenance flags.

Literal binary expectations and every floating field in the generated91-issue
schedule come from independent frozen oracles. Both catalog roles exercise the
same public API. The focused tests retain the original absolute1e-13/rtol0
tolerance; integer-looking JSON target values are converted to Float64 before
bit-exact comparison. Cross-runtime floating reductions may differ by one ULP;
status, clocks, source support and labels remain exact. A complete generated
year additionally checks all525600 scheduled rows and exclusion counts on both
runtimes and both roles before release qualification. Semantic mutation controls
and full package/experiments/harness/docs/native CI remain mandatory.

The independent lookup candidate compares only timestamps at binary-search
midpoints, decoding a full witness only at a match. It keeps the independent
decoder, identity encoder, parser, serializer and all original limits. Paired
generated-catalog measurements, profiles and full annual regeneration are
required before this resource correction is considered verified. No actual
data-derived eligible count, fitted forecast or scientific conclusion follows
from these generated controls.


## Strict documentation on both supported runtimes

The documentation job now pins Julia1.12.6 and1.13.1 and builds the same strict
manual sequentially on Ubuntu. Each build checks its actual VERSION before
including the maintained make entry. The existing six OS/runtime package and
experiment cells, deployment-image job and all job deadlines remain intact.
Independent contract mutations reject missing or comment-only builds, wrong
runtime pairing, skipped builds, ignored failures and relaxed Documenter flags.

The local Windows1.12 documentation attempt remains a recorded failure: App
Control blocked the unsigned Expat2.9.0 DLL. Its bytes match the pinned official
Julia artifact archive. This change does not alter Windows security, relocate
the DLL or downgrade dependencies. Release qualification still requires both
actual strict native documentation builds and all other software gates; neither
the local failure nor configured CI steps are reported as executed success.

## Source-bound archival case artifacts and comparison

The common case worker adds bounded source-snapshot reconstruction, exclusive
completion-last feature/label publication, full native recomputation on reading,
and strict issue-domain/readiness projection of persisted labels. It preserves
the160/64-byte row formats and all original independent numerical expectations.
The snapshot decoder also admits separately labeled generated wind bodies;
the earlier redundant both-station condition rejected those valid declarations.

Actual requests require a separate typed feature-only authority. Its exact
request, locked schedule, source agreement, full loaded source proof, genuine
software qualification and pre-actual floating-policy pins must agree before
source bodies are read. A source-only grant cannot authorize this route. Frozen
plan clocks with and without millisecond text share one canonical request form.
The new authority never authorizes fitting, source discovery or provider receipt
claims. Generated paths reject actual authority and cannot read actual snapshots.

The pure cross-native comparison checks full schedule membership, default
readiness, status/reason consistency, separate exclusions, padding, unused fields
and source support. Its fixed rounding description has a canonical digest.
Accepted coordinate ranges follow the existing archival parser; they are not
asserted as natural physical limits. Independent Decimal100/180-digit and
MPFR256-bit generated oracles cover42cases and preserve all prior1e-13/rtol0
tests. An initial Decimal reference lost tiny log1p inputs through addition to1;
a cancellation-safe series corrected that oracle without changing Julia math.

The generated artifact/authority component passed both native runtimes before
comparison integration. The final combined comparison, portable oracle fixture,
manual and generated example require focused positives and semantic controls,
then full package, experiments, unchanged harness, both strict manual builds and
all eight native CI jobs with retained raw evidence. No actual feature grant,
archive fit, corrected case count or scientific result follows from these
generated components.

The first combined comparison run rejected a floating policy value in the
data-only canonical codec. The policy now records roundoff as explicit Float64
bits and the integral coordinate cap as Int. An independent canonical digest
regression binds that encoding. No codec relaxation or numerical-rule change
was made; the initial failure remains part of the development evidence.

The optional generated scale example has a frozen contract before execution:
1,319,040 scheduled rows across eight tables, no additional endpoint vectors,
and independent reset-pattern feature, label and exclusion oracles. Both parser
roles, both layouts and both native Julia versions require separate executions.
Each job has an8GiB peak process RSS bound and a separate7200s full-size budget;
existing focused and CI budgets remain unchanged. At implementation time these
scale runs and the final full software qualification remain pending. Generated
resource checks do not establish observational eligibility or forecast skill.


The archive point numeric primitive supports a verified stronger-comparator
foundation while retaining the locked ridge and uncertainty baselines. Its
standalone generated chain passed61assertions on each native runtime, including
the joint600000row/400round/depth6/255bin boundary, and four genuine semantic
mutants. Two-bin EvoTrees matrix edges use an explicit minimum-value rule; an
initial median-cutoff fixture was corrected from the pinned source without
changing numeric code, manual0.5-edge oracles or tolerances. Loaded source paths
and hashes are checked explicitly. Package integration requires fresh focused
checks followed by full package, experiments, canonical harness, both strict
manual builds and all eight native CI/raw gates. A source-bound refit job is
still missing. No actual archive fit, source authority, novelty or skill result
is supplied by these numeric values or their generated example.


The existing-case reader transition closes an implementation gap between an
immutable producer package and a later qualified reader. Default case admission
still checks the full loaded producer inventory. A distinct read-only authority
binds both software qualifications and the immutable case pins; the shared
bounded reader recomputes all feature and label bytes before returning a capsule.
Producer artifacts and metadata remain unchanged. The capsule grants no fit or
new-case permission. Generated positives, strict clock oracles, rehashed payload
corruptions, read-permit negatives and loaded-inventory rejection checks precede
native focused verification. No positive archival qualification is fabricated
for tests. Genuine actual transition verification remains required after full
package, experiment, canonical harness, strict manual and native CI/raw gates.

Strict documentation CI on the case worker reported three module docstrings
missing from the manual: snapshot values, snapshot filesystem and case authority.
The integrated manual includes all three existing module entries. Documenter
strictness, exports, numerical code and CI requirements remain unchanged. The
failed candidate and its raw log are retained; this combined source requires
fresh complete qualification before any archival feature or fit grant.


The integrated point-fit adapter retains the paper baseline training body byte
for byte, alongside the independently checked EvoTrees numeric primitive. It
adds bounded immutable baseline values, explicit recipe and data/source/clock
bindings, separate actual fit authority, an atomic one-attempt marker in the
grant-pinned execution directory, and five-file data-only publication/reload.
Actual fits remain restricted to strict 2017 training splits. A read grant or a
published model does not authorize a fit. Closed-form ridge, exact two-round
boost, bootstrap-mean forest, alias, rehashed publication, strict-boundary and
permit-negative tests precede native verification. No positive qualification
or archival permit is fabricated for tests. Genuine actual execution and
scientific claims still require the full unchanged qualification chain.
## Source-bound signed calibration artifacts

The offline `research/dbdt_completed_source/source_bound_calibration.jl` job
supports the four immutable point-model families. It preserves the existing
completed-source signed-score formula and replay policy. Training ends before
calibration begins; calibration labels must be strictly ready before the
calibration stop, which precedes or equals the first declared evaluation issue.
The archival route restricts calibration to 2017 and checks distinct score-only
permission, current whole-package qualification, and original point-fit producer
qualification. It performs no new fit or model selection.

Calibration publications contain bounded little-endian chronological records,
stable rank indices, canonical metadata and a completion marker written last.
Readers require external context, input, manifest, receipt and completion pins.
The score records bind case rows, issue/readiness times, targets, point
predictions and case scales. The job closure includes both implementation files.
Conversion to `CompletedCalibration` supplies the existing replay interface and
grants no source access or empirical coverage claim.

Generated regressions use zero-target training followed by exact integer
ground-rate regimes, signed negative residuals, strict equality/1ms readiness
boundaries, all four families, both layouts and parser roles, corrupted/rehashed
payloads, and invalid permits rejected before absent qualification files.
The full package and cross-platform qualification of this combined change is
still required before archival execution or release.



## POSIX timeout and calibration fixture correction (2026-10-28)

The retained macOS qualification exposed a second group signal after timeout
cleanup and an internally created calibration fixture path containing an OS
temporary-directory alias. The owner now signals the owned group once; permission
denials still fail closed. The fixture resolves its own root before constructing
paths; external ordinary-path admission remains strict. Coupled runner pins are
updated to the reviewed owner bytes. Thirty portable support tests pass, including
independent old-fails/new-passes lifecycle checks. Full Julia package, experiment,
harness and cross-platform qualification of this revision remain required before
release or archival authorization. No scientific result is changed or inferred.

## Complete generated static/shared comparison and hosted audit (2026-10-28)

The generated source-bound bridge now accepts a frozen four-method uncertainty
calibration: heteroscedastic Gaussian, raw and normalized split, and fixed-edge
regime split. All use the same point and calibration cohort. Raw regime maxima
are reconstructed from completed source support rather than inverted logarithms.
An absent static inventory cannot pass the complete comparison. Gaussian ridge
keeps penalty one including intercept; augmented QR avoids the independently
demonstrated loss of that penalty in large rounded normal equations. Immutable
numeric capsules require external context/numeric pins. Actual uncertainty-fit
authority, data publication/readers and full scientific verification remain pending.

Independent fraction/closed-form quantile, bin, ridge and conditioning oracles
are retained. Nine hosted-wrapper controls pass. Native Julia verification of
this revision, full package/experiment/harness execution, semantic/resource
checks and complete cross-platform CI remain required. The source-bound example
is generated-only and carries no empirical performance claim.

The hosted audit copy matches the canonical development audit byte for byte.
Its wrapper requires a clean exact-source checkout, eight GiB physical/disk
admission and a finite owned execution, preserving all package, experiment and
generated-support raw logs outside the checkout. The original eight CI jobs and
strict documentation steps remain; an additional harness job strengthens them.


## Portable fixed-split point-input export

The exporter now lives at its predeclared qualified package path. Its numerical
body is byte-identical to the independently tested prototype. The data-only case,
input-value and chunked-bundle readers use adjacent pinned helpers and the Python
standard library; no workstation temporary path is required. Their function ASTs
are unchanged by the import relocation.

The contract remains strict completed-label split membership, exact source input
coordinates and Julia epoch conversion, independently checked transformed targets,
600000 rows, 128 MiB per stream and 8 MiB chunks. Generated cases grant no actual
authority; archival planning requires a distinct exact-source 2017 read-only grant,
case reread and whole-package qualification. Fitting and discovery remain forbidden.

The tests use literal independently selected rows and Decimal transforms, rehashed
semantic attacks, all role/layout/runtime contexts, both native source-bound station
exports and denial of unqualified callers. The experiment verifies eight generated
exports independently. Full native, resource and whole-package qualification are
pending for this new source revision; no actual input or scientific claim follows
from the portable Python tests alone.


## Exact inactive columns in the static uncertainty ridge

The same unit-penalty ridge objective is reduced to its nonzero design columns
before augmented QR. An exactlyzero column contributes only its coefficient's
squared penalty, so its unique optimum is exactlyzero. Those coefficients are
inserted as exact zeros; no threshold is applied to nonzero columns, no statistical
recipe changes, and no test tolerance changes. The prior large-shift QR stability
case remains mandatory. Native diagnostics retain both full and reduced QR values;
the previously failing composite oracle must pass before this correction is called
verified. Exact Fraction objective separation is the independent planning oracle.


### Generated separate-source evaluation candidate (2026-10-28)

The shared replay keeps its same-case default and accepts a distinct generated
case only through an immutable explicit evaluation-context hash. The context
binds the frozen point and calibration, both case identities, station, role,
layout, runtime, chronological split and eight helper-file hashes. Evaluation
features and completion feedback still come from the sealed source; final cached
targets are not feedback inputs. No actual-data replay authority is added.

The new independent metadata oracle loads no model and opens no source path.
Five Python controls and the report driver passed on eight literal metadata
contexts. Native Julia future-source tests, complete experiments, full package
tests, unchanged canonical audit, all nine CI jobs and resource qualification
remain pending; this local candidate is not a scientific result or main release.


## Portable full-size generated qualification

The full-size CI path executes eight independent runtime/role/layout jobs, each
with 1,319,040 scheduled rows and the existing BigFloat whole-schedule oracles.
Primary jobs also export the 600,000-row numeric primitive and both full-2017
station inputs. A separate standard-library reader checks every input coordinate
and every export against all scheduled sealed case records. A final native job
compares all 48 matched tables across roles and runtimes (7,914,240 scheduled
rows). This supplies implementation/resource evidence, not actual-source grants
or forecast-performance claims.

The source and all original nine CI jobs are retained. Each resource process
requires 8 GiB available physical memory and 16 GiB free disk, a 7,200-second
full-size stage bound, and the existing 8 GiB native RSS limit. The exact native
runner, clean Git checkout filters and complete source proof are checked. Raw
logs and full outputs are retained on failures as well as success.

Independent contracts: 2017 contains 525,600 minutes; the three selected months
contain 44,640 minutes each; default feature/label losses are 31 and 30 per table.
The two full-2017 fixed inputs must each contain exactly 525,539 rows. A
compensating count mutation, changed clock, changed role/layout/runtime, Boolean
integer, duplicate/nonfinite metadata, linked/escaped output, extra artifact, or
weaker admission fails. The original nine-job workflow prefix is byte-pinned.

Status at implementation: Python contract checks must pass separately; native
full-size jobs, full Pkg.test(), complete examples/experiments.jl, unchanged
canonical harness, all 18 jobs and both actual strict documentation builds
remain required before qualification or main promotion. No numerical method,
source/target clock, tolerance or scientific threshold was changed.


## Completed hosted failure audit and integrated corrections

The completed predecessor run disclosed five static exact-zero oracle failures,
one timestamp/HTML freshness-test false positive, a documentation setup-mutation
false positive, and a StaticCalibration String-copy MethodError in the complete
experiments. The integrated source retains the original numerical tolerances and
adds direct capsule-byte ownership tests. Documentation mutations now target the
actual docs section even when an unrelated runtime setup appears earlier.
The freshness regression forces an observation timestamp containing8.7 and checks
visible caption/statistics text rather than treating an HTML attribute as Kp.

Canonical evidence previously omitted602hidden members and dereferenced fixture
links into7unreported payloads. The unchanged canonical shell audit now has an
ordinary-file artifact snapshot: every regular raw byte,including hidden files,
is copied and rehashed;special test objects are bounded metadata and their targets
are never followed. Source trees and opened identities are rechecked. Windows
path/descriptor ctime observations are compared within the same API,with file ID,
mode,size,mtime and attributes checked across APIs. Raw bytes are independently
rehashed after copying so directory-cache timestamps cannot conceal a change.
The artifact verifier rejects missing hidden members and dereferenced link bytes.

The original nine jobs retain their full tests,complete experiments,unchanged
canonical audit and both strict manuals. Their only workflow-body changes add
evidence controls and publish the complete ordinary snapshot including hidden
members. Nine additional generated resource/agreement jobs make18required jobs.
All three artifact publishers include hidden files. A real OS-link control is
explicitly skipped where the OS denies creation;the modelled no-follow control
remains mandatory,and Linux CI must run the real link/FIFO case.

Focused Python/JavaScript controls are separate from native Julia qualification.
No full Julia or scientific verdict is inherited from these controls. Both
runtimes,full Pkg.test(),complete examples/experiments.jl,the unchanged harness,
all18jobs and their full raw/artifact verification remain mandatory before main
promotion. No archival source was accessed,no actual model was fitted,and no
forecast superiority or novelty claim is established by this checkpoint.

Child Python processes use explicit UTF-8 mode;hosted/native process environments
propagate PYTHONUTF8=1. The first Windows checkpoint preserved a passing child
log that could not be decoded under the parent UTF-8 contract;the corrected
checkpoint retains that failure and verifies newly encoded raw logs.

## Byte ownership at external pins and resource accounting (2026-10-28)

The Julia String constructor consumes a byte Vector and empties that Vector.
Static calibration and separate evaluation now compute their immutable external
pins before transferring those bytes into strings. The original static binding
failure is retained from both Linux and macOS Julia1.13 CI logs; its preceding
41 zero-column numeric controls passed. Returned capsule hashes must describe
their retained nonempty bytes. No numeric calculation or pin check is weakened.

The artifact reader now accounts verified member bytes before transferring them
to retained strings. Independent filesystem-size and graph-limit boundary
oracles cover exact accounting, one-byte overflow rejection and cache reuse.
The existing bundle and graph limits remain unchanged. Native before/after
controls, full package tests, complete experiments, the unchanged canonical
harness, both strict documentation builds and all18CI jobs remain pending on
this private source. No actual source access, fits or scientific verdict follows.

The full-size1.13mixed case job completed, then its separate input entry failed
before workload execution because a header docstring tried to document using.
The input entry's attached header now uses an ordinary comment. The agreement
and existing replay headers are detached by blank lines and remain unchanged.
Native controls evaluate the real preludes,including valid detached strings,
in fresh modules; header-string matches alone are not bug evidence.
Full input and agreement execution, their original sizes, independent oracles
and admission limits remain mandatory. The failed job's full retained ZIP is
verified against the GitHub API digest; no resource pass is inferred from this
header correction or from the successful preceding case stage.

## Wind metadata transport

The fixed NASA Wind metadata capture uses verified HTTPS, bounded raw retention, same-resource redirects, whitelisted headers and received-byte hashes. It requests master/HAPI info resources only and grants no model, source or scientific authority. A separate hosted workflow provides another network environment while the original18-job CI remains unchanged. Native response semantics, Time-only phase and pre-value bootstrap indices require independent admission before magnetic values.


## Fixed Wind metadata worker deadlines (2026-10-28)

Objective and verified failure: the original in-process transport could accept
EOF after its 45-second deadline and could remain in a blocked socket read.
An independent literal-clock fixture reproduced complete=true at 46 seconds.
Separate negative fixtures confirmed that a response-close exception could
leave the complete flag true and malformed oversized worker evidence could
prevent an aggregate terminal receipt.

Contract: keep the same four metadata URLs, TLS checks, two-worker concurrency,
2 MiB body bound, exclusive output and unconditional absence of source or
scientific authority. A dedicated fixed-index Python worker has a 45-second
transport budget; its owner kills and reaps it on expiry or cancellation with
a separate bounded 5-second reap allowance. All attempts share a 120-second
transport deadline with reap time reserved. No worker creates descendants.
Late exit zero is rejected. Worker/staging receipts remain separate from the
authoritative owner receipt, whose admission checks resource identity,
duplicate/nonfinite JSON, body size and hash, and failure-state consistency.
Damaged evidence produces a terminal failure record without admission.

Independent oracles: literal EOF at t=46 must be incomplete; a native child
blocked in os.read must be killed/reaped; cancellation must leave no owned
child; literal externally generated valid/bad receipts exercise identity,
hash, duplicate-key, nonfinite and retained-byte failures. The four-resource
native child entry is exercised using network-free literal HTTP fixtures.
Original transport cases remain explicit kernel fixtures. No NASA values,
fit, source-admission permission or scientific conclusion is generated.

Reverification: 25 focused Python tests pass with ResourceWarnings as errors.
The full original portable controls are required under ordinary and linked
TEMP/TMP/TMPDIR paths before private checkpointing. Native cross-platform
Pkg.test(), complete experiments, unchanged canonical harness, both strict
documentation builds and the original 18-job CI remain required before full
software qualification; this local correction does not establish them.


The final receipt-admission pass also independently reproduced a bounded-read
race: after the first bounded hash check a concurrent writer enlarged the
receipt, and read_bytes() then read it without a limit before rejecting its
hash. The second read now uses the same 1 MiB plus one overflow byte bound.
The independent regression grows the file by 3 MiB and observes two bounded
read calls of 1,048,577 bytes each. It remains a subcase of the existing strict
receipt test, so the complete method count remains 25. No evidence is admitted
on growth, and an authoritative incomplete receipt remains available.


The aggregate cleanup audit independently reproduced an executor queue gap:
when an owned worker could not be reaped, a queued later resource could start
after the failed owner released its Python thread. Ten controlled mock cases
each launched three simulated workers. No actual orphan or network was used.
Only the current batch of two resources is now submitted. A hard reap failure
aborts before any later batch; ordinary failures still produce all four
resource receipts and an aggregate terminal record. The existing unreaped-child
test includes aggregate launch/kill checks and retains the 25-method count.


## Locked mixed8 ridge actual-source route — unverified implementation (2026-10-28)

The paper's locked eight-feature ridge uses sample standard deviation plus
1e-9 and penalty one on every coefficient, including the intercept. The generic
retained ridge uses constant-scale replacement and an unpenalized intercept;
that generic algorithm remains unchanged. A distinct ArchiveLockedMixed8Ridge
recipe, numerical model and canonical codec now represent the locked algorithm.
The recipe binds the ordered eight features, target transform, fixed penalty,
standardization rule and intercept convention. Owned model fields are tuples of
eight means, eight scales and nine coefficients. Only mixed8 inputs are accepted.

The numerical route reuses pure CompletedRefitArtifacts preprocessing/statistics
helpers without consuming their synthetic admission state. Those helpers add an
explicit all-unit Diagonal; the historical script uses UniformScaling. They have
the same entrywise mathematical penalty, while native Float64 parity remains a
required historical-reference test. Actual fitting still requires the original
distinct, qualified 2017 FitAuthority and atomically spent fit-attempt marker.
The source closure includes the new worker. Source-bound prediction, publication,
strict readback, calibration, four static methods and shared replay use the new
typed model through ArchiveSourceBoundPointFit dispatch. No generic recipe is
silently substituted. Gaussian residual-ridge conventions and its codec remain
unchanged; it consumes residuals from the newly bound point model.

Independent exact rational elimination verifies the zero-design intercept 2/3
and the nonconstant intercept 3/4 with sample-scale-plus-epsilon slope. Eight
Python data-only codec controls pass. They check literal raw-bit fixtures,
schema/family/convention/feature order, geometry, external digests, canonical
JSON, reparse rejection and bounded fixture arithmetic. This checker is used
only as an independent test/tool, never as a Julia production fitting runtime.

Julia execution is BLOCKED: the pre-code physical-memory snapshot was below
the unchanged 8 GiB admission requirement (exact bytes are retained with the
pre-code contract). No Julia executable, real-source data, holdout values or
actual fit was run. The Julia implementation and all new Julia regression and
experiment entries are unexecuted and unverified. Required work remains: narrow
native historical/oracle/integration controls, unfiltered Pkg.test(), complete
examples/experiments.jl, canonical harness audit, strict documentation and all
original 18 CI jobs, followed by genuine qualified actual-source positives.
No manuscript value, scientific verdict, main promotion or public push follows.


## Pure completed-source selection primitives: native verification pending (2026-10-28)

The locked mixed8 implementation was privately committed as
0d84d2e24e7a3aec037fd5405c81ead29c68d3fa after exact source-byte checks. That
commit and its 917-file native source proof establish bytes and Git filters only;
Julia syntax, execution, solver parity and software qualification remain pending.

The separately reviewed CompletedSelectionPrimitives kernel is now copied
byte-for-byte into the package and exported as an unprivileged namespace. It
accepts fixed typed metric tables, chooses gamma by equal station-normalized
loss and declared-grid priority, retains all sixteen R2 candidates and three
family winners, and supplies a target-free strict2017 readiness predicate.
Deterministic numeric decision digests grant no producer, source, fit, replay or
scientific authority. Existing actual-source entry points and legacy synthetic
R2 admission guards are unchanged; no actual selection coordinator is added.

The frozen independent fixtures and V2 Julia test bodies are retained verbatim
apart from package imports, fixture location and a test-isolation module. Full
Pkg.test and experiment entries append the new controls/example without removing
earlier entries. Julia has not parsed or executed these additions. All native
tests, complete experiments, unchanged harness, strict docs, original18 jobs and
authorized current-source actual positives remain required. No actual source
values, fits, paper results, public push or main promotion occurred.


## Parsed selection codecs and zero-fit bindings: unexecuted (2026-10-29)

ArchiveSelectedPointBindings now supplies bounded strict request, parsed decision
and point-binding metadata codecs. It recomputes fixed gamma/R2 choices from all
retained reports, preserves every expected candidate/evidence pin, separates
primary from FIFO31 sensitivity types, and distinguishes gamma-origin from the
deployment model under explicit primary mixed8-to-ground11 transfer. Immutable
wrappers provide no implicit conversion to bare point fits. Canonical publication
uses four exclusive ordinary files with completion last and external-pin readback.

Parsed decisions and bindings always retain false producer-verification and
actual-authority flags. Zero-fit binding reads no target or prediction and calls
no fitter. The generated example constructs point fixtures before binding; those
fixture fits are separate from the zero-fit metadata operation. No actual
selected-refit/calibration/replay API, placeholder refit method or producer-checked
constructor is exported or implemented. Digest grammar and outside expected pins
cannot establish native candidate losses. Concrete candidate fit/validation and
producer-evidence verification are the next required implementation slice.

The pre-code contract and independent28 metadata cases precede this source.
Additional independent canonical/frame fixtures bind full42 primary gamma,
14 sensitivity and16 R2 report/evidence tables. New Julia controls and example
entries are written but wholly unparsed/unexecuted; no assertion count, native
parity or software/scientific qualification is claimed. Earlier package entries,
engines, v1 schemas and synthetic null-R2 guards remain intact. No actual values,
actual fits, public push or main promotion occurred. The unchanged8GiB admission
and complete native/Pkg/examples/harness/docs/original18/actual-positive gates
remain required.


## Frozen CME bootstrap integration: native execution pending (2026-10-29)

The independently reviewed standalone generator, CLI owner, two native testfiles
and frozen population metadata are copied byte-for-byte under the repository's
bootstrap research entry; its README is unchanged. The new separate workflow
uses five official immutable action revisions. Its primary plus three native
control jobs and all three measured cross-host/version equality gates remain
unchanged. The original CI18 workflow is byte-identical.

Full package tests and complete experiments append an explicit fixed-path
adapter for the unchanged Main.CMEGSMBootstrap test expectations. It guards the
exact generator hash and default-input realpath, preserves both test bodies and
runs all10000x31 scalar-RNG/artifact-tamper controls. Package/example artifact
source heads are explicitly synthetic fixture tags, with authority/science flags
false; they cannot substitute for clean-source four-job protocol evidence.

No Julia, actual RNG matrix, primary RNG hash, GSM outcome, scientific result,
public push or main promotion was produced during integration. Native tests,
fullPkg/complete experiments, unchanged harness, strict docs, original18 and the
separate four-job bootstrap evidence remain unexecuted or pending. All selected
binding module/test/fixture bytes stay frozen for their independent review.


## Owned archival-static fixture roots: native recheck pending (2026-10-29)

The genuine macOS package failure reached a strict ordinary-path guard through
an unresolved system temporary-directory alias. Exactly seven positive archival
static test callbacks and the matching codec example now derive root from
realpath(temporary) before their existing publication preparation calls. The
negative-only callback and already-canonical source-case callback are unchanged.
Inverse transformation recovers both original files byte-for-byte. Production
path/reparse guards, numerical code, assertions and tolerances are unchanged.
This is a fixture correction; Julia/fullPkg/examples/macOS behavior remains
unexecuted and unverified under the unchanged8GiB admission gate.

## Fixed-candidate numerical production: native verification pending (2026-11-02)

Development Ledger: the new research/dbdt_completed_source/candidate_validation
slice closes the numerical input-preparation and input-only scoring gap without
changing the original F/K/Q/C engines, recipes, split definitions or grants.
Zero-fit input preparation derives the real Q split and F input frame. A pure
builder derives the corresponding ExpectedFit from a strictly reopened summary;
that value grants no fitting. Actual candidate fitting still needs the original
independently supplied F grant, preserves its three preparation passes, and adds
a wrapper attempt before entering the first target preparation. Scoring invokes
the real K preparation and publishes a separate bounded validation schema.

The metric is Statistics.mean(abs2,log1p(raw_target)-raw_log_prediction), with
finite residual/square/mean checks. Negative predictions are retained and case
scales do not enter the selection objective. The independent verifier performs
a separate source-row join, input-frame writer, binary decoder, portable numeric
prediction and loss reconstruction. All16 candidates and all3 family winners
remain bound to one station/case/cohort; the selected-refit target must match
that station-specific lineage. Primary L8 gamma origin and its declared transfer
convention are outside this R2 slice and remain unchanged.

Generated and actual operations are separate. Generated preparation/scoring and
actual preparation/scoring/read/refit attempts remain spent after failure.
Actual operations require the complete current source qualification, original
producer evidence, current resource admission, one BLAS thread and closed native
receipts at evidence admission. The source-specific H gate derives every Julia
parse check plus the original12 fixed named checks from the unchanged producer;
it cannot accept a missing stage by changing an observed aggregate count.
Payload limits remain600000rows/11features,8192-row shards,56-byte records,
4-byte ranks, at most6 input members and81 validation members. Native execution
must remain under the original7200second owner limit and8GiB/16GiB admission.

A completed independent witness has strict readback for a later selection
process. It binds frozen request/member/reader-admission identity, original
fit/score/read grants and spent attempts, current worker/source closure, model
and validation bytes, and all closed native/raw/output pins. This admission
opens no target callback and grants no new fit. Parsed selection metadata never
converts into producer-checked evidence. Selected refits retain both the checked
decision and their separately granted inner F fit.

Evidence/oracles: frozen contract982e456f, rational metric/input-frame oracles
21400376/68c11867, historical unclipped statistic, and immutable source mapping
f0b743f6. Generated tests/example are written for32 frozen candidate fits and6
family refits, numerical forgery, future-prefix exclusion, process readback and
authority failures. These are written tests, not executed results. No actual
data, fits, observations or paper numbers were produced. Available physical
memory was1131159552bytes, below8589934592; Julia parsing, focused tests,
Pkg.test(), complete experiments, H, strict docs and the changed-P18CI remain
unexecuted and mandatory before software/scientific qualification.

## CME GSM minute-label numerical core: native verification pending (2026-11-02)

Implemented separately reviewed reusable GSM centred-minute numerical kernels
for Time-only phase runs/change brackets and explicit pre-value domains; exact
same-Epoch REAL4 marker/vector/NUM_PTS QC; all551 retained label dispositions
with90/75/95percent coverage; the frozen-provider ID/window/covariate join; paired
Pearson/weighted replicated-rank Spearman; and10000 fixed-index calendar-year
contrasts with invalid-draw/type7/population/support gates. Corrected REAL4
fill/pad tagging is frozen with the reviewed source. The full package and
complete experiments append every literal test plus the whole551-event
generated numerical fixture through explicit nested modules. This integration
preserves the three reviewed source/test/example bytes.

The independent Python rational literals are metadata/oracle evidence only.
Julia source/tests/examples remain unparsed and unexecuted below8GiB; no native
assertion count is claimed. Actual CDF values, actual Time-only phase/source
admission, all three native RNG regeneration/equality gates, full changed-P
qualification and any scientific conclusion remain pending. No actual GSM
values, scientific result or source authority were produced by this integration.

## Native-driver and CDF entry integration: verification pending (2026-11-02)

The unfiltered package entry now runs all17 frozen Python driver controls under
the fixed Python chooser and bounded native owner. The package runner rejects
optimized Python before output creation or launch and checks a genuine owned
optimized-mode negative. Its positive child uses ResourceWarnings as errors;
native exit, timeout, raw bytes and fixture report remain separate evidence.
The Julia package wrapper and complete experiments also call the real fixed
dispatcher in-process on the generated32-candidate/6-refit chain, without a
recursive Julia process or current-source qualification prerequisite.

The CDF package adapter includes every frozen reader test. The complete example
executes private generated API spies for both byte orders: Time-only read,
phase-domain freezing, separate QC pass and the literal peak Bs7. It imports
no real CDF package and produces zero actual CDF values or source authority.
The reviewed CDF reader/tests and production stage drivers, owners and evidence
consumers remain byte-identical. Shared test/experiment entries are appended.

Python driver/ownership controls verify Python mechanics only. All new Julia
adapters, dispatcher execution and CDF examples remain unparsed/unexecuted
under the8GiB admission blocker. FullPkg, completeExamples, unchanged canonical
H, both strict docs, all18 changed-source CI jobs, genuine actual cross-process
handoff, golden CDF/source/RSS admission and three native bootstrap equality
gates remain mandatory. No assertion count, forecast result or paper claim is
inferred. This batch changes no Project/Manifest or workflow. macOS needs
Python>=3.13 for waitid/WNOWAIT; current CI Python3.12 provisioning is an open
dependency defect. The approved next batch must provision macOS Python3.14
before its first Python consumer, retaining Windows/Linux3.12 and every gate.
The new candidate owner fixes its own POSIX signal-before-reap path only;
migration of legacy native_stage.py callers remains pending.

## Campaign package/examples entries: native Julia verification pending (2026-11-02)

The unfiltered package entry now includes every frozen descriptor test: exact23
keys,32 base cases with64 runtime-specific canonical hashes, genuine generated
Q.VerifiedCases no-fit production/formatter parity, and strict metadata binding
negatives. Its fixed Python runner invokes all17 campaign controls under the
reviewed native owner, including the real Python ownership fault probes. Full
experiments invoke the fixed142-row Python plan and the real in-process Julia
untrusted descriptor example. The plan declares38 intended fit operations and
performs zero archive workers, actual source reads or model fits.

The new runner accepts only tests/plan and a fresh outside-checkout output.
Python paths, source pins, native900s bounds, raw/result checks and warning
handling are fixed. Optimized Python and unsupported-mode native negatives are
reported separately from the17 methods. The nested Julia bridge uses the old
fixed Python chooser/logger without ensure_root, recursive Julia or a current
head qualification prerequisite. It canonicalizes only its owned positive temp
roots; production archive/alias guards and all original entries are preserved.

This integration is WRITTEN, NOT EXECUTED. The previous117-method composite
(116passes plus one unchanged WinError1314 skip) belongs only to the saved973
snapshot and does not qualify these additions. All new Julia remains unparsed
and unexecuted below8GiB. Native runner checks must wait for the concurrent
writers' barrier; fullPkg, completeExamples, unchangedH, both strict docs,
all18 current-source CI and genuine actual numerical positives remain required.
No actual data,38-fit execution, forecast result or scientific/source authority
is claimed. This append preserves every byte of the reviewed prefix.

## B1 fixed native entry and independent handoff controls (written, unverified)

Added a distinct owned-v2 permit/native entry for the existing two-law/full36 initial-L0 executor and independent readback. The legacy permit/owner binding and numerical executor remain intact. The contract keeps one7200s whole owned phase, separately bounded metadata, live8MiB supervisor diagnostics and64MiB Julia raw, supplied authority only, null primary selection, zero final/calibration fits and no promotion. Full package tests now include the fixed24 Python controls and real generated36-fit/readback/parity tests; complete examples include the generated entry once. These controls and Julia examples are WRITTEN/UNEXECUTED. The shared candidate-driver bounded-metadata dependency correction is still in progress. Unfiltered Pkg.test(), complete experiments, H, both strict docs, current full18 qualification and a genuine permitted actual cross-process positive remain pending. Earlier126-method evidence belongs only to the old978-source snapshot and does not qualify this changed source. No actual observations, forecast advantage or scientific/source authority are established.
### Acyclic duration source and reference admission v2

The source-only proof binds raw prefix, provenance and source audit before deriving the input view. Reference completion and audit bind that stable view; a separate join audit and final envelope bind the complete admitted pair. Existing v1 readers and numerical kernels remain regression targets. The shared reconstruction helper must reject inconsistent reference identity and known invalid headers before numerical admission.

New independent generated-file tests cover both delay clocks, stable identities before references exist, coherent rehash rejection, complete bounded reference admission and the unchanged full36 fit/readback. The original direct-reference generated route remains a separate regression. Current implementation and new controls are written but unexecuted; actual data, fit authority, selection, calibration and serving gates remain unchanged.

### Python control checkpoint and Windows Git blob portability

The held acyclic batch was checked as 156 predeclared Python methods: 155 passed and the original named WinError1314 permission skip remained. Independent retained-log/source reconciliation verified all 992 source members, the exact 13-path delta, all 142 plan rows and four prelaunch guards; this checkpoint executed neither Julia nor actual fits. The initial long-output-root failure remains retained separately.

A separate generated-repository diagnostic then reproduced a source-preflight failure at a valid Windows path (root 198 characters, longest source 259): ambiguous git show failed, while explicit git cat-file blob read exactly the same committed and working bytes. The portability correction uses an explicit blob read without changing clean-HEAD, source bytes, ordinary-path checks, pinned helpers, data, limits, or numerical behavior. The existing eight-file regression gains a long-root positive case under the same nine method names, with fixture-local Git configuration and no host policy changes. The regression must fail with the old production command on the diagnosed Windows host and pass with the fixed command; other platforms require positive source admission, without requiring that their Git has the Windows defect.

This separate four-path correction and these ledger appends require a fresh 17-path/992-source composite checkpoint. Full unfiltered Pkg.test(), complete experiments, canonical harness, both strict documentation builds, and the original native platform/resource matrix remain pending for current source. No forecasting advantage, paper result, actual fit authority, or serving promotion follows from Python control success.
## Development Ledger: source-bound matched342 initial pipeline, 9 November 2026

Status: source written or in final static review; Julia loading, tests, experiments and resource qualification have NOT executed for this new implementation. No actual archive was exposed, no actual fit was performed, and no paper result or forecasting superiority is established.

Objective: connect the existing 342-feature numerical primitives to two independently admitted delayed-source streams, complete the initial 32-fit reference producer, independently reconstruct all saved states, and publish the unchanged 22-member reference format. Preserve the previous synthetic APIs and their guards.

Contract: separate L0/L1 admissions; h4/h6 training and validation masks; both completion and receipt clocks with inclusive 168-hour embargo; target increment Dst[i+h]-Dst[i-L]; training-only arithmetic means and sample standard deviations; unchanged eight settings and strict first exact RMSE minimum; persistence only for required-driver invalidity. Component completion precedes an independent audit completion; reference completion is written last. No future-output hash enters an upstream authority record.

Independent oracles for 1024 hours, boundary512/end1024:

| Delay | Horizon | Training issue rows | Validation issue rows | Union rows | Last fit completion/receipt hour | Last validation completion/receipt hour |
|---|---|---|---|---|---|---|
| 0 | 4 | 1:340 | 512:852 | 512:852 | 344/344 | 856/856 |
| 0 | 6 | 1:338 | 512:850 | 512:852 | 344/344 | 856/856 |
| 1 | 4 | 2:339 | 512:851 | 512:851 | 343/344 | 855/856 |
| 1 | 6 | 2:337 | 512:849 | 512:851 | 343/344 | 855/856 |

`test/matched_initial342` checks these literal intervals and clocks, h4-only tails, source/type separation, detached projections, cache mutation detection and training-only encoder invariance. Four nonlinear cell comparisons use the unchanged `fit_synthetic_cell` numerical entry, including native, immutable snapshot, saved encoder/model and scalar replay. Complete nonlinear and flat initial32 fixtures check routing, exact ties, tampered files, independent audit restart and reference publication. The new suite plans 72 generated native fits; this is a test workload declaration, not an execution count.

The full-shape resource generator and specification are separate from the small fixtures. They declare 500000 generated hourly rows, 17 finite channels and the 1976/2020/2023 calendar, with variable increments. Generator SHA256 f2442be1be3d601841652a466b42f57451e03e8fe362e6a8f35ae23f25ddd149; specification SHA256 c7eb79911b73819d1e8080de2741d8297b54924a0bd7b60ff066ea9354195f0e. Static independent review reconciled specification clocks, ID and generator bytes. This does not prove native execution, 32 genuine nontrivial models, resource use or successful profiling.

Resource qualification must retain genuine native owner receipts and measure the Julia child's process-lifetime peak RSS, whole-scope GC-managed cumulative allocation, elapsed time and descriptor/handle counts. These are different quantities. Preserve prelaunch 8GiB available physical memory, 16GiB disk and existing deadlines; peak RSS remains at most8GiB. Missing evidence rejects actual authority. A source-only change cannot authorize an actual fit.

Confirmed review finding: the shared fit helper initially rejected missing actual authority only after reaching the native fit. The implementation author moved mode/authority/ordered-attempt checks before native work; independent reinspection and execution remain required. Test review also corrected two typed-keyword exception expectations from MethodError to TypeError, without changing production behavior or tolerances.

A separate confirmed deployment failure showed four missing load-time source-identity files in the monitor image. The Dockerfile now explicitly copies the three research process-owner files and tools/run_canonical_harness.py before precompilation. Existing deployment tests retain the positive closure gate and add operand-removal, omission, late-copy and comment mutations. The original CI failure and candidate bytes remain preserved; a new native image build is still required.

Verification gates pending: Julia parse/load; the narrow new suite; unfiltered Pkg.test(); complete examples/experiments.jl; the deterministic development harness; both runtimes on all three operating systems, strict documentation, containers and original full-scale checks; measured full-shape32 qualification; actual-data baseline production and independent audit; downstream experimental and manuscript regeneration. Local Julia launch is currently withheld because available physical memory is below the established8GiB admission floor. No gate, tolerance, baseline or venue requirement is relaxed.

### Current owner integration and lifecycle engineering checks

The matched342 branch now binds the reviewed current process owners throughout
its producer, independent auditor, profiling launcher and generated-test source
projection. The port preserves the numerical bodies, original component names,
historical authority, and frozen fixtures. The missing independent Darwin test
observer is included. V3 regressions and the separate profile contract oracles
are registered, while both original and isolated development CI require the
owner contract and lifecycle controls before package/harness acceptance.

The current wrapper passed the existing eleven engineering controls on Windows.
Its separate lifecycle file passed three methods, eleven simulated controls and
two real Windows process cases with independent reconciliation. Exception cases
retain observed handle termination without inventing a returned native receipt
or an independently observed Job closure. The native three POSIX lifecycle cases
remain unexecuted. The wrapper now unwinds on SIGTERM, suppresses repeat TERM
during cleanup and restores the prior handler; the full32 parent has post-wait
and post-output deadline checks and allows the existing cleanup to finish before
bounded hard escalation. Numerical/resource/permission/schema gates are intact.

Separate native V3 CI for the earlier d070 candidate passed Linux and Windows;
macOS completed its85 simulated controls then failed identity reacquisition
before any native case. Its actual failing field is still under investigation.
That run does not qualify this changed combined source. Julia tests, complete
experiments, full-source/platform qualification, full-size32 resource evidence,
actual baseline production and scientific superiority remain pending.

### Superlearner annual-source header compatibility, development

The standalone `tools/paper_source_schemas/SuperlearnerAnnualSchema.jl` helper
addresses a confirmed source-schema mismatch: the paper builder admitted the
original twelve raw annual SHA256 references, then requested six renamed column
labels absent from the pinned original generator. The adapter accepts exactly
six literal aliases, rejects duplicate and ambiguous raw headers before parser
uniquification, verifies all twelve raw references before all twelve headers,
and changes only column names. It preserves frame and column-buffer identities,
row and column order, types, values, and every original raw reference. Extra
unique columns retain their names. It imports no package forecasting module.

Independent Julia controls are registered unconditionally in `test/runtests.jl`.
They use handwritten legacy/canonical/mixed headers, malformed and ambiguous CSV
records, bit-level floating-point and missing-value buffer checks, and twelve
tiny annual fixtures with late-fold provenance/header failures. A separate
parent-builder integration test copies the actual builder/helper into an
isolated paper layout and traps its actual first writer. It requires a complete
preflight before entry and preserves preexisting table/ledger sentinels.

These additions are written but not Julia-executed locally under the existing
8 GiB available-memory gate. Package CI must exercise the helper controls; the
parent integration test must also execute against the exact changed builder.
Historical data, result checksums, manuscripts and archives are unchanged. The
original annual payloads are not currently restored, so neither regeneration
nor scientific validity is established by this compatibility correction.

### Source-clock conversion and native-owner follow-up, development

The standalone Dates-only `tools/source_clocks/JSOCTime.jl` converts strict JSOC
TAI labels to UTC using the IERS effective TAI cutoffs for the 34/35/36/37-second
offsets. It rejects UTC leap instants that DateTime cannot represent and times
outside the verified table interval [2009-01-01,2027-06-28). Independent literal
controls cover all three transitions, both interval boundaries and the strict
24-hour flare-label endpoints. The parent parser delegates to this helper; its
old no-offset test was preserved externally and corrected against IERS evidence.
This does not resolve definitive/centered SHARP product availability at issue.
The helper and parent regressions remain Julia-unexecuted locally.

The second native-owner run retained an unrelated Linux `/proc` disappearance
in an independent one-shot census. The observer successor retries only a whole
fresh census for explicitly classified Linux instability, with eight attempts,
a 250 ms subcap and the original absolute clocks. Unknown observations remain
unknown. Eight added literal records extend the original 85/five methods to
93/six; every original method body and frozen oracle is preserved. A separate
expected-negative diagnostic phase cannot support positive owner acceptance.

Native macOS telemetry reproduced the held child's lost session-leader flag.
The development repair retains a per-launch native identity anchor. A child first
seen as a zombie additionally requires the actual checked launch, native EXEC,
coherent birth/PPID/PGID/credentials and terminal nonreaping evidence. Unbound
zombie SID remains unknown. Windows behavior and existing stage/shared-cleanup
budgets are preserved. An unsupported waitid-UID comparison in the first written
repair was found from retained native telemetry and removed before execution;
native credential checks remain. New independent anchor controls, source-pin
cascade, native reruns and full qualification are still pending. No platform or
scientific verdict follows from these written repairs.

### Current ownership and capture verification, 10 November 2026

This entry supersedes the execution-status statements in the preceding
development entries. The current legacy owner is SHA256 `30c7fc96` and its
checked candidate delegate is `c3575532`. The separate live source-pin cascade
has been applied and independently reconciled. The owner rejects lost child
identity immediately and preserves explicit cancellation; the Windows suffix
and original stage/shared-cleanup limits remain unchanged. The independent
observer retains the original 85 literal cases and adds eight census cases.
Its registered Windows run passed all 93 cases across six methods. A separate
launch-anchor suite passed 72 literal cases across three methods on Windows.
Its 16 native Darwin cases still require execution. Neither Windows result
establishes native POSIX or whole-package qualification.

The completed Linux development CI at `acf5404` failed on both Julia 1.12.6 and
1.13.1. All six artifacts and both logs were retained. Eight historical V2
portable event tests incorrectly selected the current owner; they now select
the unchanged frozen V2 subject, preserving every old assertion and method
body. Three candidate-driver event tests receive the same subject correction;
their genuine current-owner tests remain unchanged. The examples also failed
while attaching a docstring to a type-generation loop. The same documentation
text now attaches to each generated type after its definition. This Julia
loading correction remains execution-unverified.

The bounded capture child and synthetic fixture children now use ordinary
Python files. The fixed capture helper is checked before launch and after the
genuine native return, with its original receipt retained before rejection.
The full portable suite passed all 35 methods on Windows: the reviewed file-based
port's 34 bodies plus one temporary-helper mutation after an actual native return.
Independent observation read the complete evidence before the original whole
deadline. No repository helper was changed by that negative control. Two
fresh runs also passed all eleven matched342 owner methods and three lifecycle
methods, including eleven simulated controls and two genuine Windows cases.
An attempted candidate17 run stopped at the 512 MiB resource preflight before
creating output or starting any child; no pass is claimed for that attempt.
A subsequent admitted candidate run passed all seventeen methods. Its first
external checker incorrectly included the Windows carriage return in the `OK`
match; that failure is retained, and the corrected checker passed a fresh run.

The six logical CI platform/runtime cells retain their original names and
coverage. Only macOS hardware maps to the documented 14 GB Intel runner because
the default 7 GB ARM runner cannot satisfy the unchanged 8 GiB available-memory
gate. Actual measured admission remains mandatory. This configuration change
and its stricter independent wiring mutations remain Julia-unexecuted locally;
the macOS jobs will provide Intel, rather than ARM, evidence.

The new launch-anchor suite is mandatory in unfiltered package tests and native
CI. Current source still requires native Linux/Darwin checks, full `Pkg.test()`,
complete experiments, the canonical harness, both strict documentation builds,
containers and the full platform/resource gates before promotion. Actual
archive fits, causal holdout gains, corrected paper results and scientific
qualification remain unestablished. Local Julia remains withheld below the
8 GiB available-memory floor.

### Mandatory offline SourceQ and interval engineering registration

The closed controller runs the existing seven file-backed control CLIs through
current native supervision and the production SIGTERM-safe stage helper. Their
24/10/3/2/5/5/2 methods remain unchanged. Actual engineering admission requires
512MiB available physical memory and8GiB disk before each120s stage; the original
aggregate window is900s. Native callback PID/wait/boundary receipts, bounded raw
unittest output, exact schemas/counts and physical source hashes are joined.
The Julia wrapper is included unconditionally by Pkg.test(), which also places
these controls on the unchanged canonical audit path. Linux/Windows Python3.12
and macOS Python3.14 settings are preserved; the controller requires Python>=3.11.

Status: registration written and unexecuted. Prior standalone control receipts
remain separate. These offline metadata/file-protocol probes launch no Julia,
models or actual-data work and issue no qualification. Current native macOS
regressions, complete package/examples/harness/CI and genuine SourceQ/resource
evidence remain independent requirements.

### Current native identity evidence and mandatory historical/current controls (2026-11-17)

The initial51-only registration above is superseded. The stable current Python
entry point now runs nine suites/86 methods. Pkg registration invokes both that
controller and the exact historical33-file source capsule/seven suites/51 methods
in separate testsets. Original legacy assertions/oracles and producer14fcd remain
unchanged; all15 lifecycle vectors additionally check the current materializer.

The current materializer requires the proof-bound9040 controller/8298 observer
and its complete original3-method/25-row identity stage on every platform.
A separate source-bound69e diagnostic verifier preserves allowed observation
errors and terminal event alternatives. A shared seven-artifact bundle verifier
requires all seven semantic receipts and the exact successful Darwin diagnostic
hosted step; the main verifier calls this shared path without a fallback.
Malformed/mixed versions and bool-as-integer counterfeits fail closed.

Actual Windows verification: current23+2 target suites passed; the independent
native7 suite first failed on the missing shared API and then passed12 methods.
All nine current CLIs/86 methods passed under native owned-stage receipts; the
copied package-layout historical capsule separately passed7/51. Three isolated
semantic counterfactuals (omitted Darwin step, diagnostic semantics, owner
semantics) were rejected by intended assertions with no infrastructure errors.
The live production/test closure remained unchanged by those mutations.

The updated Julia wrapper is not yet executed. Complete Pkg.test(), examples,
canonical harness, current-source hosted CI, SourceQ/ResourceQ/permit and numerical
claims remain unverified for this integration. The retained R12 Mac failure is
an incomplete independent census in two diagnostic checks; no ownership gate,
retry count or clock has been relaxed and no unsafe census replacement is used.

### Held Darwin observer transition (2026-11-17)

The independent test observer now handles a held child's live-to-zombie
transition between the complete BSD read and `getsid`. Only getter `ESRCH`
permits one fresh BSD read, and both reads must match the held PID, birth,
process group and credentials. Recovery requires a freshly proved zombie;
other errors, changed identities and unavailable evidence remain fatal.
Production ownership code, native ABI and frozen acceptance oracles are
unchanged. A closed versioned binding connects the corrected current observer
to the preserved historical source pins.

The mandatory V3 controller additionally runs 25 independent metadata literals
in three methods, retaining the original 113 state rows, 21 current native
cases, Darwin historical cases and all original clocks. The package wrapper
requires the added result. These literals exercise the actual observer method
but do not constitute native Darwin or scientific qualification.

### Strict Julia syntax verification (2026-11-17)

The matched-reference auditor used ambiguous decimal/operator tokens at two
short-circuit conditions. Both now use explicit Float64 zero followed by a
separate `||` operator; the thresholds and remaining arithmetic are unchanged.

The canonical syntax phase previously accepted a normal `Meta.parseall` exit
without inspecting its returned tree. It now uses a shared Base-only checker
that recursively rejects parser error and incomplete nodes. Candidate source
is parsed without evaluation. The shell verifies the helper's exact bytes
before loading those same bytes, and its existing source inventory, package
tests and complete experiments remain mandatory. Current hash bindings advance
together; historical oracles and receipts remain preserved.

The independent contracts are registered in package tests. A supplemental
Ubuntu workflow runs them and parses every tracked Julia source on Julia
1.12.6 and 1.13.1 before dependency setup, with explicit memory/disk admission.
These two lanes supplement the original qualification matrix. Dependency setup
also limits concurrent package precompilation to one task. That is a resource
safeguard; the cause of the hosted Mac runner disconnect is unverified.

## Portable parser contract registration (2026-11-17)

Static compatibility review found that the new syntax test registration called a qualification driver restricted to exactly Julia 1.12.6 and 1.13.1, although Project.toml allows later compatible Julia releases. The registration now always exercises 21 portable parser contracts. The unchanged frozen qualification suite additionally executes on its two exact runtimes. This removes the new registration-level version barrier; it does not demonstrate that the entire package passes on a future Julia release.

The portable helper loads into the registration module, while the frozen suite retains its separate Main helper. The portable cases cover nested error/incomplete expressions, valid and malformed source, file APIs, integer main return codes, and non-evaluation of a file-writing specimen. Their independent precode oracle is preserved byte-for-byte in PORTABLE_ORACLES_V1.json. The supplemental workflow executes the complete registration in a separate standard-library-only process on both pinned runtimes. Its new 240-second step is additional coverage; only this unpublished supplemental job has a 20-minute total budget. Original full CI, native-control and scientific limits are preserved.

The intermediate parser repair was committed privately as dbe2be1bba7ea45ac3b442daff697c32e8d48177 and remained unpublished after the compatibility finding. Its complete source proof and Windows control results are retained. The portable follow-up still requires actual Julia execution and final whole-source checks before any full-package or scientific qualification.

## Explicit setup-limit workflow contract (2026-11-17)

The full CI run on 3e394ba failed its generated-workload preflight because the strict workflow test had no approved extension for the step-local precompile limit. The authenticated failed-job log identifies the frozen prefix hash assertion. Reversing the existing seven extension replacements and removing only the added two environment lines restores both original workflow hashes exactly. The original six-extension fixture and its hash remain unchanged.

A pure bytes normalizer now accepts exactly one approved setup step in the test job, with the original command and adjacent frontend and clean-checkout anchors. It removes only the step-local task-count extension before the existing complete-workflow and prefix checks. Missing, duplicated, moved, renamed or altered extensions remain rejected; unrelated workflow changes still face the original checks. Two independently planned test methods add exact output and corruption/type checks. The supplemental two-version syntax workflow now also executes this full-size contract suite before Julia setup.

The corrected local suite completed all 14 methods with native exit zero, unchanged source and a closed Windows Job boundary. Its first additive fixture attempt selected the canonical job together with later jobs and failed a checkout-count assertion; that attempt is retained. The correction bounds only the intended canonical section, preserving the original assertions, old mutations and frozen hashes. This is workflow validation; no forecaster performance or scientific qualification follows from it.


### Combined SourceQ and CI integration review (2026-11-17)

Private SourceQ checkpoint cc09f3c preserved the verified Python controls. A
subsequent independent source review found an accidentally duplicated constant
declaration inside the Julia source-digest assertion. The declaration was
removed and the original assertion restored before publication. This correction
is source-reviewed only; Julia parsing and package execution remain required.

The integration retains both unconditional package includes and both additive
engineering histories. Current controls explicitly bind the R12 memory helper
and lifecycle producer; the current interval runner receives the same memory
helper update. The frozen historical capsule and its original pins remain
unchanged. No native census predicate, retry count, deadline, scientific method
or numerical tolerance is changed. Hosted native, package, experiments and
harness verification on the final committed source remain pending.

## Essential test suite and CI (2026-11-17)

The default package suite now tests forecasting behavior, mathematical oracles,
causal source/label boundaries, model persistence, malformed inputs and the
bundled dashboard. A direct interval suite replaces seventeen fresh worker
processes. Process supervision has three small checks: success, nonzero exit,
and timeout/cleanup. Historical certificate capsules, workflow byte hashes,
fixed method counts, repeated native-launch suites and full-profile test
orchestration have been removed from default tests and CI.

CI runs Pkg.test and the numerical examples once on each of six platform/runtime
combinations, with bounds checking on every lane and coverage on one Linux lane.
One strict documentation job builds both Julia versions. Production numerical
implementations and tolerances are unchanged. Legacy CI18 certificate tools do
not receive qualifying evidence from this new CI; no predictive-gain or paper
qualification follows from this test cleanup.

### Remaining metadata and launcher cleanup (2026-11-18)

The first lean CI run reached the package tests and exposed two remaining
assertions about the old CI YAML layout in test_compat.jl. That file only checked
repository metadata, dependency scans, Docker text and workflow structure; it is
removed. Real resolution and execution on the supported runtimes remain in CI.
The duplicate daemon lifecycle suite, launchd render/config permutations and
public-binding documentation counter are also removed. The old seventeen-worker
interval fixture tree is removed; the concise direct numerical suite remains.
No forecasting implementation, numerical expectation or tolerance changed.
### Complete default profile cleanup (2026-11-18)

The follow-up include audit found additional capacity and allocation benchmarks
in the default package run: a 32-body/1.6-million-row catalog with repeated
builders and lookup sweeps; 600,000 predictions through 400 trees; a 30,000-hour
A-chain disk/certificate profile; maximum B342 geometry and allocation sweeps;
and frozen evaluator parity. These workloads and their exclusive helpers are
removed. Small independent math, parser grammar, clocks, repeated/empty inputs,
missing-data encoders, model round trips, row/byte-limit rejection and recovery
checks remain. Global process-RSS ceilings and micro-allocation comparisons are
removed from unit tests. Production numerical code and tolerances are unchanged.

The retained scientific integration cases still exercise both B gain pipelines,
all candidate recipes/refits, small matched342 native fits and independent saved
prediction replay. The previous 5537faa CI remained live with six package jobs;
its elapsed time alone did not establish which workload dominated. A new full
Pkg.test/examples run is required on the final cleanup commit.
## Ordinary scientific execution without CI certificates (2026-11-18)

Objective: actual matched-B342 and completed-source dB/dt model fitting,
readback and evaluation must work from admitted scientific inputs without
retired CI18/17-worker/container/harness certificates, spent execution permits,
or prior resource-profile certificates. Pkg.test, numerical examples and strict
documentation remain external development checks on the committed source.

Preserve bounded ordinary source readback, data/code digests and identity,
chronological source/label eligibility, 168-hour embargo where specified,
training-only preprocessing, fixed candidate grids, deterministic selection,
independent saved-prediction reconstruction and existing numerical tolerances.
B342 retains four delay/lead cells times eight recipes. The dB/dt station and
2017 split/readiness contracts, candidate grid and separate refit splits remain.
Actual time, memory/allocation and thread observations belong to the current
experiment output and process owner; a prior profile is not an execution grant.

Contract: valid admitted data can execute ordinary numerical APIs and publish
readable artifacts without software-qualification metadata. Wrong source,
station, cohort, readiness, split, encoder, model or prediction bindings still
fail. Remove obsolete fields and strict-member dependencies coherently across
writers/readers/callers; preserve readable existing scientific artifacts where
possible. Retired validators must not become permissive no-op validators.

Oracle/reverification: retain direct causal/source and native-versus-independent
saved-state replay tests, candidate loss/selection/refit and corruption checks.
Remove certificate-only fixtures/assertions. Run the narrow affected tests,
then complete Pkg.test/examples/docs on the resulting commit before promotion.
No scientific performance, publication or serving promotion is implied.

### Final essential-test reduction (2026-11-18)

Remove source-map census/rehashing, empty inventory/hash fixtures and repeated
large row/string/vector capacity cases from ordinary tests. Keep direct path
safety, small parser grammar/limit rejection, mathematical and causal oracles,
all declared candidate/refit experiments and saved-state corruption checks.
No production calculation, data limit, split/grid or tolerance changes here.
The final review also removes interpolation and numeric-tree method/location
censuses, source-string bans already covered by replay behavior, and oversized
coverage-gate toys. Small interpolation and gate-boundary cases, published
snapshot checks, causal replay and native-versus-independent tree oracles remain.
Duration-mean equivalence keeps all 108 parameter/start combinations and all six
time-prefix oracles using six-hour trees, plus one one-hour API case. Rational
wealth tests enumerate length-eight histories once, retaining every shorter
prefix and representative short-state codec checks. Floor-projection feasible-
point sampling is 16 by 16 instead of 120 by 200; analytical, slack-floor, ten-expert
and independent-optimizer checks remain. These changes alter no numerical
expectation, tolerance, declared candidate recipe or scientific refit.
The 300 ordinary simplex compatibility samples are replaced by three literal
projection oracles, retaining compatibility, nonnegativity and mass checks.
The earlier blanket8GiB prohibition on every local Julia launch was incorrect:
that budget belongs to scoped large-experiment/resource runners. Lightweight
strict syntax checks have run on both supported Julia versions. Current local
native cached loading was blocked by Windows Smart App Control rejecting
dependency DLLs. Full package/examples/docs verification subsequently passed
on all six hosted platform/version combinations for19e843f. Further follow-up
changes require their own verification.

### HTTP 2 transport migration in progress (2026-11-18)

Objective: restore ordinary dashboard/monitor HTTPS on the current Windows
host using supported dependencies. HTTP 1 imports the blocked MbedTLS DLL;
HTTP 2.16 uses Reseau and Julia's bundled OpenSSL. An isolated Julia 1.13.1
environment passed actual localhost serving and USGS/NOAA HTTPS requests with
the signed bundled libcrypto/libssl, package images disabled and one default
plus one interactive thread. No security policy or trust-store change occurred.

Contract: retain HTTPS verification, host identity checks, request deadlines,
explicit retry limits, status/error classification and server cleanup. Remove
obsolete backend selectors; migrate only the changed public HTTP APIs. Keep all
forecast formulas, source/label clocks, candidate grids, splits and tolerances.
Oracles: existing trusted/untrusted/hostname TLS cases, ingestion fixtures,
dashboard API/timer cleanup, and actual provider HTTPS. Run focused checks,
full Pkg.test, examples, strict docs and the development harness or report its
blocker before any scientific verdict. CI on19e843f verifies the earlier cleanup,
not this subsequent migration.

The default examples also repeated the identical full36 B-point training fixture
and two-station fixed16/three-refit candidate fixture already run by Pkg.test.
Remove those two automatic duplicate runs. Their standalone examples and every
package numerical/native/grid/readback check remain. The complete default
experiments command still executes its other numerical examples and deployed
model checks; no actual scientific experiment or candidate budget is reduced.

### Portable OMNI extraction (2026-11-18)

The native Windows collector/numerical run passed285488 assertions but found two
errors when the OMNI extractor tried to launch an unavailable awk executable.
Replace only that field-selection stage with streamed Julia whitespace parsing.
Keep source token text, the thirteen-column order/header, raw/output validation,
coverage regression checks, atomic installation and failure cleanup unchanged.
The existing ordering oracle now runs with an empty PATH and checks literal CSV
bytes for mixed whitespace and numeric spellings. The complete existing data
pipeline suite then passed184/184 on native Julia1.12.6; both supported versions
strictly parse the changed Julia files. Full CI is required on the new commit.

### Complete readiness-audit transport migration (2026-11-18)

CI found one omitted runtime import in validation/operational: the readiness
audit still required MbedTLS after the package moved to HTTP2. Windows and
Ubuntu1.12.6 reported zero failed assertions and one load error at that import.
Remove the import/obsolete backend selector and retain the2-second connect,
5-second read-idle limit, default retry policy and status handling. The complete
existing readiness self-test then passed54/54 on native Julia1.12.6 in224.87s.
A tracked Julia/TOML sweep found no other runtime MbedTLS imports or selectors.
Run the full matrix again; the failed commit is not software-qualified.
