# Receipt-report integration test plan

## Audit of 22 December 2026

Tests added, each of which fails on the code before its fix: observed Dst lags
across a solar-wind gap; storm separation at exactly the onset level; a failed
forced download that must keep the cache; a cancelled NOAA message; a raised
alert input that loses its data; target hours already over; a watchdog notice
that failed; the CDF descriptors of the distributed files; wind that arrives
after the Dst hour, which must change the rollout and leave the correction alone;
an alarm whose delivery fails; a file staged by a killed process; an L1 archive
with an unfinished record; an outage file that must keep its detection time;
storms shared with the stress cohort; a rebuilt replay that differs from its
pinned digest; a package or library folder below a linked folder; a CME request
whose read and write tasks both failed.

The suite needs one Julia thread. `test/runtests.jl` starts a child process with
one thread when it is run with more.

`test/b_point_training/runtests.jl` was the slowest file of the suite. Its CPU time
fell from 49 to 11 minutes with Julia 1.12.6, and it still makes the same 1,896 checks.
Most of the time was compilation, whose cause is given in `CODE_NOTES.md`. The test
also verified the 1,024-hour stage from its raw input three times. One such replay now
serves the checks of the fit entry and of the artifact codec. The checks that need an
unused replay run first.

The recomputation of the served Dst mixture in `test_live_forecast_verify.jl`
used the logged look-ahead baselines for the frozen-tail expert. The ridge layer
was fitted on baselines with the issue-hour driver held fixed
(`build_inertial_sindy_calibration_table`), so the expectation was wrong. It now
rolls these baselines independently of the forecaster.

The two archive options have small checks: replaced safeguard constants must
reach the operator, the advanced file must move the wind by one row and leave Dst
in place, and one more wind hour must be admitted.

The rolling-origin chain of the Dst mixture was run again on Linux with Julia
1.12.6 at commit 87916f0, before these changes. All archived aggregate tables
are reproduced; the largest numerical difference is 2e-6 nT.

## Storm odds of coronal mass ejections (26 December 2026)

`test_cme_storm_odds.jl`, `test_cme_live_inputs.jl` and `test_cme_repairs.jl` need no network. Their
expected values come from four sources:

- calculations by hand with 24 digits, made without this program;
- 41 real forecasts that the Python programs of the fit had computed;
- recorded answers of the NOAA Space Weather Prediction Center and of the World Data Center for Geomagnetism in
  Kyoto, with values that were read from them by hand;
- statements that hold for any parameters, such as the order and the limits of the chances, and the
  rule that later information never changes a forecast.

`research/cme_storm_odds/test_chain.py` tests the programs for the fit. It needs numpy, scipy and
pandas, so `Pkg.test()` does not run it. A second program, written for this check, repeated the fit
from the same tables. Its parameters agree with the served ones within 0.0011 of their standard errors.

## Limits for the rate of change of the ground field (26 December 2026)

`test_ground_rates.jl` needs no network. It compares all 151 inputs with those of a separate program in
Python and the forecasts with LightGBM on recorded data. The other expected values come from calculations by
hand, or from statements that must hold: limits and chances belong together, nothing later than the stated
delays is read, and a missing value never stops a forecast.

An independent check had planted 45 mistakes in the module and in a live program around it. Five of those in the module
passed the tests. There is now a test for each of them, and all five are found.
The same check had found that the online correction had no bounds. The tests now follow it through thirty days of an instrument that
stands still and of one that is noisy.

## Current essential-suite verification (18 November 2026)

Historical certificate, frozen-source and fixed-count requirements below are
superseded by the user's essential-tests-only instruction. Retained coverage
checks numerical oracles, source/label causality, candidate/refit behavior,
saved predictions, input errors, dashboard behavior and process cleanup.
Numerical tolerances and scientific split/grid definitions are unchanged.

For cleanup commit5b4bfe6, authenticated CI run44133857316 passed full Pkg.test
and examples on Linux1.12.6, Linux1.13.1 and Windows1.13.1. Those jobs then failed
the strict source-change check on root Manifest.toml alone. Strict docs passed
both versions. One macOS1.12.6 hosted runner lost communication during setup;
its unavailable log establishes no Julia root cause. Remaining jobs were still
running when this record was written. These results do not verify this later
ordinary-execution/Manifest follow-up.

After the current changes, local Python bundle/input/evaluation/ridge-reader
tests passed24/24, native process tests passed3/3, and dashboard frontend tests
passed17/17. Python CLI
help checks and CRLF-aware whitespace checks passed. Independent source review
found the preserved B feature/encoder/prediction/metric calculations unchanged.
Static checks are not Julia parsing or numerical execution. Julia Pkg.test,
examples, strict docs and the canonical development harness remain unverified
on this follow-up. Local available RAM is about1GiB, below the established
8GiB local launch requirement; no local Julia was started.

The final test-graph review also removes the archived replay implementation
clone, maximum-size codec packing/serialization fixture, capacity-only member
file test and optional native checkpoint test/example wrappers. Small bounds,
ownership, roundtrip/corruption, independent trace and causal timing checks
remain. Static traversal found no missing target among458 literal includes.
Unused synthetic clone/checkpoint code is removed; the retained research
driver's bounded Git utilities and numerical/artifact checks are unchanged.

The last orphan-file cleanup removes seven unused initial-reference helpers,
the CME/inertial implementation clones and their source-parity assertions,
historical POSIX spies/owner clones, Darwin diagnostics and fixed-count/repeated
CI wrappers. Direct transport, hand-derived rollout/admission arithmetic and
saved scalar/tree/cohort oracles remain. Static traversal after these deletions
found457 literal include files and no missing targets. These last changes are
test/documentation-only and still require the final hosted package run.

Follow-up: strict Julia parsing now passes for all97 changed Julia files on
both1.12.6 and1.13.1 using the repository's parser-error-aware helper, without
evaluating candidate source. The earlier blanket8GiB local launch restriction
was traced to ledger scope creep from full-scale/resource-wrapper budgets;
the supplied repository rules and syntax/dashboard tools do not impose it.
This syntax result does not establish numerical execution or a harness pass.

CIb6dc82b reported missing public docstrings for case readback and admission
bytes; restore those API descriptions while retaining strict Documenter checks.
Its cache post-step also attempted unauthorized old-cache deletion (HTTP403).
Disable that optional cleanup through the cache action's supported setting;
restoration/saving and GitHub's normal eviction remain available.

The88fea23 Windows1.13.1 run passed288175 main-suite assertions (plus5 named
optional-artifact broken checks) and16574 B-point behavior assertions, with
zero B-point errors. Its two failures only counted mutation-list entries after
certificate fields were removed. Remove those censuses rather than updating
their expected counts. Every malformed-data save/readback rejection remains.
The final scan also removes redundant header/oracle/model field-count censuses;
strict field mutation, missing/unknown field, roundtrip and scalar prediction
checks remain. This follow-up changes tests only and needs fresh complete CI.

The4bb5e4b Ubuntu1.13.1 job then reached actual archival-format fitting and
exposed a production receipt-serialization error: runtime timing observations
used raw Float64 seconds in the integer/declared-bit-field JSON format. Store
monotonic integer elapsed_ns in fit receipts and candidate-stage results;
retain the strict codec and existing numerical tests. The four changed files
strictly parse under both supported Julia versions. Full execution is pending.

Existing integration includes now share one ordinary outer Julia testset, so a
failed child testset does not hide all later independent integration checks.
The same includes run once, in the same order. Bootstrap's module declaration
remains at global scope and its unchanged numerical file is included inside
the group. An isolated stdlib-Test check on both Julia versions confirmed that
both module testsets execute and a child failure still rejects the whole group.
The one-use verification file was removed; no new persistent test runner or
skip policy was added.

Final capacity-fixture cleanup removes repeated source-map hashing, the empty
423-file/116-directory inventory fixture, duplicate 50,000-row parser runs,
8 MiB padding cases and large arrays created only to trip size limits. Direct
path traversal/output isolation, small parser limits, malformed input and all
independent numerical, causal and saved-state checks remain. Production limits,
candidate grids, split definitions and tolerances are unchanged. Both strict
documentation builds passed on9685e8f; its six package jobs were still running
when this final test-only reduction was prepared. Complete CI on the final
source is still required before main is advanced.

## Archival shared replay verification contract (28 October 2026)

The complete prior generated worker is frozen by SHA256
a3a13cd6f2f3cc50e907c6d9931c7b7edd3e0342193af3a9e5d5c413c3e762f8.
Native controls must match its full source/subscriber events, issue records,
certificates, four static bounds, point/scales, publisher issued/updated records
and final numeric trace on both roles/layouts and both warmup settings. Existing
independent completion counts and final-label-cache isolation tests remain
mandatory. An all-feature-rejected case must retain every scheduled exclusion.

Independent pre-code canonical frames include UTC timestamps, symbols, Inf,
negative zero and missing values; the literal digest is
0117e921a7e64b3a4a9c0f2fbf54ea6b2262773ff91a20a79b53560a173953f5.
Separate literal unsigned-word frames cover zero, the sign-bit word and UInt64
maximum. Native tests must reproduce the exact frames and reject changed order,
request, values, unsupported types and oversized nested arrays. Numeric trace
mutations cover returned point arrays, static bounds, publisher bounds and final
owner state. A generated named-source control must change only receipt identity
metadata while retaining the original numerical events and outputs.

Generated cases, invalid read wrappers and missing replay-only authority reject
before evaluation source access. No positive archival grant or qualification is
fabricated by these tests. The new Julia controls and maintained numeric-only
example have not executed yet. Full unfiltered Pkg.test(), complete experiments,
unchanged canonical harness, both strict docs, all18CI jobs and original full-size
resource/agreement checks remain required on this final source. Genuine archival
positive execution and independently checked paper tables remain incomplete.

## Archival static-bound verification contract (28 October 2026)

An independent pre-code fixture specifies all186 numeric frame bytes and the
SHA2561449b3e36a0d75a728654e0b5229a351ba2c88ae280b3c5a49bbaa10ed0e65aa.
It uses literal dyadic weights, edges, quantiles and independent bound outputs.
Tests cover decode/encode, immutable ownership, fresh-path publication,
completion absence before commit, exact roundtrip, preserved existing outputs,
all external pins, changed/truncated payloads, extra files, bounds, and malformed
metadata with correctly recomputed outer pins. Generated cases/models, opaque
codec fixtures, missing inputs and missing authority must fail closed. None of
these controls fabricates an authorized archival fit or passes such a verdict.

Existing generated numeric, case/point/calibration and common replay tests
remain unchanged and mandatory after extracting the shared numeric helper.
The new tests and codec-only maintained experiment have not yet run in Julia.
Unfiltered Pkg.test(), complete examples/experiments.jl, the unchanged canonical
harness, both strict docs and all18CI jobs, full-size resource and agreement
gates remain required on the final source. Genuine archival positive execution
and the separate archival common replay must follow full qualification.
Actual source accesses/fits remain zero and no holdout result is asserted.

## Boosted numerical range regression (24 October 2026)

On Julia1.12.6 and1.13.1 the complete maintained analog GBM suite passes165
assertions, including invalid parameter/target ranges, ordinary zero targets,
nonfinite copied leaves and overflow from finite copied leaves. A separate
original-source characterization passes4120 assertions per runtime: all eight
model-tree digests and all4096 prediction Float64 words are unchanged. Both
owned native runs exit0 without timeout, changed controls or unsafe runtime
warnings. No actual archive, forecast skill, serving or paper result is qualified
by these generated-data tests. Full release gates remain mandatory.

## Archival B bridge verification contract

The isolated bridge suite pins five independent pre-code oracle files and five
A187 source fixtures by SHA256. Exact clocks, statuses, SHA/state IDs, counters,
old-A Float64 outputs and checkpoint values use equality/bit equality. The
independent analytic A reference uses the predeclared covariance atol5e-11,
basis atol5e-12 and rtol5e-14 for staged Float64 rounding; these tolerances never
replace exact old-A regression. No existing oracle, tolerance or public guard is
weakened.

Coverage includes both delays/pending resume/current-invalid reset, mutation of
detached copies, missing anchors, warmup, no-op/default callbacks, source changes
before entry and during scope, expired/cross-task closures, atomic invalid clock
calls, equal and delayed receipts, stale latest tags, South q0, signed zeros,
missing/gaps,49+ age boundaries, axes/duplicate/size admission and checkpoint
identity/rehashed-semantic corruption. Numeric mutants must load and execute;
parse/import/controller failures never count as successful mutation controls.

Native receipts retain every failed attempt and pin runners/runtime/source
controls. Early wrapper V1 externally guarded tracked source only; the new
untracked tracker still had its own internal loaded-source checks. Subsequent
wrapper V2 also guards untracked new code/helpers and samples only its owned
child's memory/handles. The V2 focused test-controller do-block error was fixed
at the invocation site without changing expectations or production arithmetic.
Final source-bound receipts, full unfiltered Pkg.test(), complete experiments,
canonical harness, strict docs and native CI determine integration qualification.

The sealed prototype's independent hand-computed nominal clock and metric cases are ported into the package test entry point. The independent input/metric reader and report mutation controls remain separately source-bound. Tests never use a live endpoint or reconstruct historical receipt times.

New checks exercise source read-only copying and stable inventories, missing legacy evidence versus corrupt existing journals, CSV/head drift before and after copy, lock/budget/static-link rejection, exclusive output creation, completion hashes, fixed empty057 claim support and CLI option errors. The experiment creates only a new synthetic mock journal/report. Test values and strict as-of inequalities are frozen before candidate execution.

Qualification status is held in external source-bound run receipts. A successful earlier prototype or unrelated main-package harness is not qualification of this candidate. Full actual Pkg.test(), examples/experiments.jl and development harness remain required; declared artifact skips and any warnings must be reported without loosening tolerances.

## Coverage and independent oracles

Coverage includes end-minus1ms, exact end and strict verification-as-of equality, wall-time nonpromotion, same-value reconfirmation without CSV rewrite, primary/revision separation, missing journals, corrupt committed heads/bodies, CSV/head drift, foreign identities, explicit source-unqualified status, trusted empty057 input and actual native CLI publication. Windows case aliases and an owned NTFSjunction exercise native path boundaries. Leaf file-symlink coverage remains unavailable after the retainedEPERM fixture failure; it is not reported as passed.

## Tolerance justifications

Integer-millisecond clock boundaries, counts, identities and hand-constructed exactly representable scalar metrics use exact equality. The separate retained-data reader uses fixed1e-13 absolute/relative tolerance only for cross-language floating-point metric serialization/summation, established before its comparisons. This tolerance never decides model selection or maturity. Existing package tolerances remain unchanged and retain their previous ledger obligations.

## Anti-False-Test checks

Negative fixtures mutate counts, pre-end categories, manifest identity, primary event/value/clock, provenance, issuance flags, revised scores, comparator scores and duplicate rows. Output-hash rebinding alone cannot legitimize a nonempty supposedly empty057 cohort or changed snapshot binding. The file-claim competitor writes actual first-writer bytes at the native mkdir boundary; those bytes must survive rejection. Source-copy hooks actually mutate owned inputs before the expected drift failure. Tests do not substitute implementation outputs for the independent hand-computed expectations.

Resource-boundary controls retain an original twelve-directory/four-entry failure and an original stale-stat growth failure. After correction, the directory control rejects before copying and the independent growth control proves its hook executed at the actual IOStream boundary: requested/returned nine bytes for an eight-byte limit, with no unbounded String read. Accepted metadata includes directories and the CSV; parsing and runtime overhead are not represented as a hard memory bound.

## Cross-platform regression qualification (2026-10-18)

The complete declared-environment contract passes 117 assertions on each native
Windows Julia 1.12.6 and 1.13.1. Seven independent workflow mutations reject
missing macOS/runtime coverage, disconnected matrix selection, fail-fast,
omitted full package tests, omitted experiments and continue-on-error.

The daily-review file passes all unchanged 64 assertions on both releases.
A separate lowering/semantic oracle passes 13 assertions per release and
reproduces the old keyword-callback error on Julia 1.12.6. A byte-inverse
comparison confirms that only eight unused argument names changed.
Actionlint passes. Full native OS-matrix execution must pass before claiming
Windows/Linux/macOS support; these focused Windows checks are not that result.

## Physical-temp and shell-prerequisite qualification (2026-10-18)

The original default-parent alias witness failed after all 156 original receipt
assertions passed. The correction adds ten default/explicit-link assertions.
The explicit path guard is unchanged. Independent native timestamp cases pass
10/10 on both Windows Julia releases, including exact future/restored mtimes,
unchanged bytes and closed handles.

The first complete dashboard recheck retained 1613 passed, one failed and one
broken: a bare bash command reached a WSL launcher and never ran the readiness
loop. After selecting a verified GNU Bash, the complete suite passes on both
Windows releases. A separate six-case prerequisite oracle checks positive
execution, explicit valid/invalid choices and Git discovery with a WindowsApps
bash entry at the front of PATH. Initial assumptions about which inaccessible entry
Sys.which would select were rejected before that oracle was frozen.

The final unfiltered native qualification runs all six stages on each of
Windows Julia 1.12.6 and 1.13.1: complete app tests, receipt maturity,
observation evidence, evidence integration, live forecast verification and the
complete experiment script. All 12 stages exit zero with 396 tracked source
controls unchanged. The terminal SHA256 is
f7f6f1be957c246da23928bf699a0196ce30fe2f6a583a77a8125a9cd35bba5c.
No original scientific expectation or numerical tolerance was loosened.

These checks are narrower than Pkg.test(). The unchanged canonical harness and
the six native OS/runtime CI jobs are still running; neither is claimed passed
by this focused qualification. Earlier failures remain retained evidence.

## Interval-mean integration evidence history

The historical preparation snapshots below preserve failures and their fixes.
References to fourteen workers, eight unchanged files or then-pending gates
describe the indicated earlier source. The current numerical candidate retains
sixteen mandatory workers. Its actual final-source gates remain open.

## Interval-mean forecaster preparation checks

The new mandatory package test entry retains all existing tests and invokes 14
native functional workers. It has no optional skip switch and runs no benchmark.
Actual library paths, method definition paths, all eight implementation hashes,
the uncached baseline and all 40 frozen resources are checked before and after
each worker. The frozen-resource table has an exact count and fixed digest, so
an empty table cannot satisfy the guard. Completion requires successful native
exits and valid receipts from every required worker, including the last one.

The prepared narrow chain passed on Windows Julia 1.13.1: 12 namespace smoke
assertions, 19 frozen scanner cases and 2,272 unchanged independent mathematical/
Gaussian/replay assertions, with source/path/hash guards. Explicit Julia 1.12.6
also passed the same 12 smoke and 19 parser cases. Independent peer checks
retain the original scanner false-negative failure and detect six parser
mutations, malformed quoted syntax, a vacuous pin-table regression and invalid
terminal-completion conditions. Preparation failures and raw logs are preserved.

Cross-platform before/after comparisons use the strictly pinned original
uncached implementation to generate expectations on that same platform/runtime.
They do not regenerate expectations from the optimized candidate. Existing fixed
numerical oracle values and tolerances remain unchanged; bit equality within a
platform is separate from universal bit identity across architectures or BLAS.

The complete 14-worker entry, unshortened Pkg.test, full examples/experiments.jl,
strict export/doctest build, canonical development harness and new six-job
Windows/Linux/macOS matrix are still pending. These narrow preparation passes
are not a scientific verdict, actual archive fit, serving promotion or a
substitute for those final-source gates.


## Interval-mean forecaster test-environment repair (2026-10-18)

The first frozen, unshortened Julia 1.13.1 package test attempt terminated
with native exit 1. Its mandatory interval worker entry exposed an undeclared
test-only InteractiveUtils import in the frozen 10,000-hour baseline driver;
the driver stopped before the corresponding candidate run. Two existing pipeline
tests also errored because bare awk was absent from the direct Julia PATH. The
full summary was 289173 passed, 3 failed, 2 errored and 7 declared broken. The failed worker,
complete native package transcript, source controls and exit receipt are
retained in the external final-source-20261018T075547Z run archive.

Identical closed-sandbox tests on Julia 1.12.6 and 1.13.1 fail without the
declaration and pass all three assertions after adding the installed stdlib UUID
to Project.toml extras and the test target. The tests retain code_warntype use.
An independent inventory finds no other missing stdlib imports in the frozen
workers. The eight implementation files, numerical oracles and tolerances are
unchanged. The public target-interval wording now states the existing completed
target convention explicitly. Full final-source package tests, experiments,
canonical development audit and strict documentation remain required for this
repaired freeze; the isolated dependency proof does not replace those gates.

An operational cache appeared under the original checkout's default runtime
output root while its 453 frozen input files remained unchanged. The original
checkout, generated cache and failed run remain intact. The retry uses a fresh
source-only export and records an explicit per-stage operational output root
outside the checkout. Git awk and GNU Bash capabilities are verified and bound
in the direct Julia environment. No test assertions or scientific inputs are
changed by those environment corrections.


## Interval-mean strict-token and publication boundary repair preparation (2026-10-18)

The repaired test environment completed the actual unshortened Julia 1.13.1
package tests on Windows: 289188 passed, 7 declared broken, no failures or
errors, native exit 0. All 453 frozen source inputs and 940 controls remained
unchanged. This completed run is historical; its source has independently
confirmed strict-token and artifact producer/loader boundary defects. Its
examples, canonical development audit and strict docs were therefore held.

Independent preimplementation controls demonstrate terminal-LF acceptance in
64-character source digests and typed tokens, and producer publication of
payloads rejected by the existing loader's token, width, depth or member-size
contract. The proposed correction requires whole-string token matches and
replays the typed codec and existing one-million-byte member limit before
creating the destination. Replay is self-consistency validation, not an
independent numerical oracle or a hard time/memory ceiling.

This source-only preparation retains all original 40 frozen resources and
all 14 existing mandatory jobs, adding a package-loaded boundary regression
job with previously frozen byte/API and producer cases. Literal baseline pins
remain the original eight identities; active pins state the three changed
files truthfully. A narrowly matched AST loading adapter changes only the
historical training oracle's source-provenance name list from its original
two names to the reviewed four; no numerical assertion, formula, tolerance,
setting or valid numeric serialization is changed. Historical A8 timings do
not qualify this new source identity. The new candidate has not yet run:
source/test review, narrow verification, full final-source package tests,
experiments, canonical audit, strict docs and native six-cell CI remain
required before integration or any further capability claim.


The first prepared boundary worker's Julia 1.12.6 native run retained
223 passes and one fixture error: range indexed assignment rejected the
three-string tuple before typed/producer cases ran. All 458 source files and
1403 controls remained exact. The independent digest 215 and AST-binding 8
checks passed. The same statement occurs in the maintained synthetic example.
An independent, identical three-field fixture on both Julia 1.12.6 and 1.13.1
retains the before native error and passes all three checks after changing
only slice assignment to broadcast assignment. That one-character correction
is now prepared in the example and the new worker's generated writer; valid
field strings, numerical recipe and all numerical/oracle expectations remain
unchanged. The failed candidate/run is retained. Actual corrected package
workers and the maintained example still require native execution.


## Interval-mean large-case NNLS repair preparation (2026-10-18)

The preserved original large-case suite passes 73 assertions and fails six
unchanged absolute gain checks at 430248 and 500000 generated origins. The
partial SVD-only correction passes 75 and retains four failures. The complete
isolated numerical source passes all 79 assertions on native Windows Julia
1.12.6 and 1.13.1, retaining the 1e-12 tolerances. The suite includes interior,
rank-one minimum-norm, constrained-axis, zero-design, fallback-loss and extreme
scale controls. The native success receipt is
3b61fa74b5100282d9f19c284dfdd2f7dd9f0e0096a50078cafa50dcabe4195f.

Three separately preserved branch-removal mutations fail the intended gain
assertions: interior without SVD correction, rank-one without exact projection,
and axis without scalar correction. They terminate with native exit 1 after
producing all twelve case outputs, rather than setup or source errors. Their
aggregate receipt is
2903bce31109ea13258c07efe51391fa47961badc97b11a6b0dd741d5e6c2304.

An independent read-only review closes 615 assertions on each native Julia
version over sixteen precision/rounding contexts, private correction triggers,
exact and one-ULP noncollinear directions, input immutability and extreme scales.
Its source/control review receipt is
9882b8a37d8849cc780b401c62241e121868ed49bb81a8395c25925dec058283.
This does not establish a universal absolute-accuracy guarantee. The saved
1000-hour synthetic model panel triggers neither interior nor axis refinement;
those stored-field comparisons are regression coverage, not branch proof.

The preceding boundary-repaired source separately passed both 15-worker direct
package-loaded entries, the grammar/training checks and the actual maintained
synthetic example on Julia 1.12.6 and 1.13.1. Those receipts bind the earlier
Adapter bytes and do not qualify this new combined source automatically.

This preparation retains every old worker and frozen oracle, adding the exact
large-case oracle as a sixteenth mandatory worker with a package-loaded alias.
No package tests or experiments have run on this newly prepared integration
candidate. Root combined-source review and the actual complete package tests,
full experiments, unchanged canonical audit, strict documentation and native
six-cell Windows/Linux/macOS CI remain required. The historical timing results
remain bound to earlier A8 bytes. No actual archive fit, scoring interpretation,
serving change or new performance claim is authorized by these synthetic checks.

## Subsequent focused numerical and disk-fit reverification

The boundary source with the earlier Adapter completed all fifteen direct
package-loaded workers on native Windows Julia 1.12.6 and 1.13.1, including the
four 10,000-hour same-platform L0/L1 before/after payload comparisons. The closure
review digest is 6e0f508a0236f2dcb9af8a30f41d0f4ba68c7857ac43c33cd7d3341cf1a2e201.
This historical closure does not qualify the later numerical Adapter.

The exact repaired Adapter was then used with unchanged generated disk-fit
oracles. All 396 checks passed on each native Julia version; aggregate receipt
93bf4458a69d84fee98a6ebf2b9da40174accb9500722ee5a54f1d16d5c4b1c5.
The unchanged maximum-size oracle passes thirteen checks each at 10000, 430248
and 500000 generated origins on Julia 1.13.1; receipt
7dcdc47a4659d15959aac7f4dbfef12130af2c10cc495164a62f6c72defcbebf.
At 500000 origins, gains are exactly (2,3), weighted SSE is 3.636363636363636
against the literal 3.6363636363636362. The process counters record peak working
set 553926656 bytes and peak private commit 699019264 bytes, including runtime
and warmup; sampled maximum handles are 185. Cumulative allocations are not
peak memory. These external component tests read only generated inputs; the
disk-fit component itself is not part of this package integration or a qualified
full-history importer, archive fit, model-selection pipeline or forecasting result.

The final combined-source package, full experiments, canonical audit, strict
documentation and native six-cell CI have not yet completed. Their eventual
receipts must bind the actual combined source before a main promotion.

## Focused package-loaded numerical qualification, Windows 2026-10-18

The source-only numerical integration candidate, with Adapter source digest
20f68a96ea7edaa88433bec70f1ffddb74128221862e8476f8d2e1704ddda22f,
completed the mandatory sixteen-worker direct package-loaded entry on native
Windows Julia 1.12.6 and 1.13.1. Each outer entry passed 65 assertions, and all
32 actual child processes exited zero without timeout. The existing fifteen
workers remain, followed by the unchanged 79-assertion large numerical oracle.
Both versions completed its twelve independently checked literal case reports.
The 10,000-hour L0 and L1 same-platform baseline/candidate payload comparisons
passed on both versions, with the original baseline bytes retained.

The completed aggregate terminal digest is
fb951848c90d5c050114dbf0dea03b96b31388bffc6a284a3eda450bf083c5c4.
Independent receipt review c997413d97d72f813d6e255a2dbe6b8d1b0ffa3c7818b5b878c28572568159d4
checks the actual exits, job order, package/method source bindings, raw oracle
identities and all 460 source/2333 control hashes. Every worker used one Julia
thread; the independent mathematical worker used one BLAS thread and the
other workers used four. The forty original test resources and eight original
baseline source files remain byte-exact. A separate fresh hash review preserves
the original 52 profiling controls and the earlier measured eight-source A8
implementation; these external historical controls are not part of the 2333
current qualification controls.

These are focused direct entries on the numerical candidate, before the CLI
merge. They are not a completed final combined-source Pkg.test(), full
experiments, canonical development audit, strict documentation build or native
six-cell operating-system matrix. Those gates must bind the final committed
combined source. No actual archive fit, empirical forecasting skill, serving
promotion, cross-architecture bit identity or new performance claim follows
from these synthetic checks. Historical A8 timings apply only to their older
source identities.


## Final v8 focused qualification, 18 October 2026

The frozen CLI candidate subsequently passed 700/700 focused assertions on
Windows Julia 1.12.6 and 1.13.1, each with native exit 0. All 400 admitted source
files and tool controls were unchanged. The independent generation-aware sweep
found all four admitted process generations absent and confirmed 238 exact
recorded direct child waits, with no signals or cleanup warnings. The combined
focused receipt SHA-256 is
82322131683ed76b7d5180cce3e7f88db7e0c47b8d2c688b766a1778c67d1b7c.

Native Linux and macOS CI run 39121627806 also passed the exact v8 FIFO oracle,
33 public PID record/type/directory-search cases with 35 owned children, and
all nine gated-spawn controls. The source was bound to
3c27cdb3cd2b649c9815df7d0ec7c16a943018998288905e68385499fc76316b.
The retained Ubuntu and macOS job logs have SHA-256
ad39a8d66cbe836fa6021c2872dcfbaa72098fa71e5d284635797e0e6333d196 and
77c6289a7c0b6bd2b82d8cbe137677a7d16e1582cd8514c92b8f6706f0191f72.
These results supersede the earlier prepared-only v8 status for the bounded
focused checks. Full tests, experiments, canonical harness, strict documentation
and the six-cell native package matrix remain pending for the combined source.
No archive forecast-skill, novelty or deployment verdict follows from this run.


## Disk-backed canonical fitting qualification, 18 October 2026

The boundary-repaired training source is
496af09faaed32580222d29e137716724928b49875770fc51dbc023daa709755.
Both Windows Julia 1.12.6 and 1.13.1 focused workers exited 0 with all 472 source
files and runner controls unchanged. Their displayed testsets total 732 passing
assertions, in addition to mandatory binding/source guards: 390 unchanged
producer/solver assertions, six unchanged malformed-shape assertions, 180 exact
canonical-model/prediction checks, ten real stream/bundle checks, four file/source
guards, 68 independently frozen metadata/loss checks and 74 canonical boundary
regressions. The test bodies and tolerances of the original 396 remain unchanged.
Focused receipt SHA-256: bde12f468ac6a6786364f5973a8acfb189630e60683ab310feaec88a941fc068.

The before witness on source fe1d301a confirmed the public fit/bundle boundary
mismatch on both Julia versions, with 68 positive metadata controls and nine
mismatch checks per run. Current regressions cover both latencies and -1 ms,
+1 ms and +30 minutes; exact-hour models pass the actual bundle validator.
Owned record-to-directory replacement proves the canonical boundary check runs
before numeric file access. Diagnostic input bytes remain preserved.
Before-witness receipt SHA-256: 3d2be1785ecb806dc8bb794dbc1f0c616973b3d34692c2b14ffeab681726cb00.

The unchanged 68-assertion metadata/loss oracle first passed on both native
versions, then caught swapped gains, swapped data/mask hashes, completion time
substituted for receipt time, and a dropped storm count on both versions. These
eight negative controls were run on the earlier fe1d301a implementation; current
496af09f focused workers rerun the exact frozen positive oracle. No negative
control result is relabeled as an execution on the later source.
Mutation receipt SHA-256: 61890887516cd70cdbf0ad92d691eeee8ebb371d8968716269bc7b610a034e63.

The earlier fe1d301a candidate passed all 17 mandatory independent workers on
both native runtimes, with 69/69 parent entry checks and unchanged source/control
maps. Those results remain historical; they do not replace complete verification
of the boundary-repaired source. Prior all17 receipt SHA-256: 9372064d6bb45382ce74ccc1e3e89476c0b1d34d9d5824f471583160bb87b48e.

The actual maintained canonical model API, with source 496af09f, passed the
unchanged 13-assertion generated resource fixture at each of 10000, 430248 and
500000 rows on Windows Julia 1.13.1. The largest recovered gains were exactly
(2,3); weighted SSE was 3.636363636363636 against the literal
3.6363636363636362. Owned OS observations recorded peak working set 781139968
bytes, peak private commit 921698304 bytes and maximum sampled handle count 202.
Cumulative allocation counts are retained separately and are not peak memory.
Timings include their recorded runtime/warmup context and support no new
performance claim. The original insufficient-free-memory admission attempt was
preserved; the successful retry retained the same eight-GiB admission threshold.
Maximum-size receipt SHA-256: 2c24d320bf1833ce96e15aca7fa9b665de333fd84c2ef10dc7af55d54fd0eaaf.

All inputs above were generated. No actual archive fit, empirical comparison,
reference admission, model serving or novelty verdict is authorized by these
component checks. Full package/experiment/harness, strict documentation and the
native six-cell platform qualifications of the final combined source are pending.


## Strict interval manual repair, 18 October 2026

The initial combined CI exposed 25 existing implementation docstrings absent
from the manual. The references were added without changing computational
source, tests, environments or strict Documenter settings. The actual repaired
Windows Julia 1.12.6 build exited 0; no Documenter errors/warnings were reported.
Full dependency warnings and raw output are retained. DOCS_REPORT.md records
the exact bounded coverage and receipt hashes; full computational gates remain
pending until their own actual closures.


## CLI smoke phase repair and historical full gates, 18 October 2026

The previous combined candidate b390755 completed the unchanged canonical
development harness on Windows Julia 1.13.1 with native exit 0: 336 PASS,
3 WARN, 0 FAIL. Its unfiltered package tests passed 289896 assertions with
7 existing broken tests, and full experiments exited 0. The raw harness log
SHA-256 is 90aecb8fcc29f846a237d90d941188df667b1c32b3c0ff31b6c3daf89d1018be.
These results qualify that earlier source only.

The same candidate's full native CI failed strict documentation and Unix CLI
smoke checks. The strict manual repair subsequently passed on Windows and in
Ubuntu CI run 39123287851. Three Unix package cells failed the dead-owner lock
cleanup assertion; Ubuntu Julia 1.13.1 instead failed two earlier contender/lock
assertions after startup exited. Their exact startup/kill phase was not recorded,
so a single historical root cause is not claimed.

Independent controlled Linux and macOS witnesses in run 39125174829 reproduce
the documented UNKNOWN admission after an early kill and successful dead-owner
cleanup after admission release. The fixture now proves actual shim main entry,
a matching committed PID, absent admission and a live launcher before both the
contender and SIGKILL. The original 15-second bound and original dead-owner
assertions remain. Production process-control source is unchanged.

The exact repaired complete smoke file passed on native Ubuntu and macOS with
Julia 1.12.6 and 1.13.1 in CI run 39125478730. Seven relevant caller files match
the package checkout. The repaired file SHA-256 is
78b20a79d74a1b84b0ad33506cec582bef6e34ca4a9f9d4fbe2808c8031eadcb.
The retained native review receipt SHA-256 is
517391f18dca9bee219b3a93f55dcfeff56b898cd010f12ec64a59a03c48e13e.
These focused passes do not replace the final merged source's full six-cell
package/experiment matrix, strict documentation and canonical harness.


## Canonical recipe repair qualification, 18 October 2026

Both native Windows Julia 1.12.6 and 1.13.1 witnesses confirmed successful
fitting with an accepted equal-valued Int32-index recipe followed by actual
save_bundle rejection of its model metadata. Each also passed the original
68 metadata/loss positive controls and 16 mismatch-witness assertions.
Before-witness receipt SHA-256:
0eafb3b639d29938b8ebf4d014ba015bce10857125cfbbba282fe7d38835fba8.

The independently frozen positive regression failed on the old implementation
with 184 PASS and 116 FAIL, no Error During Test, native exit 1 as expected.
Its raw log SHA-256 is
7104093c1e25fd3c0555bd55fe7e08c74c4f43bbcd20a65b4ee558483a6163d4.
The regression file remains byte-exact, SHA-256
f3ab8e8416c5b107a68579d51c905f7e5c2d460b0422c62d8169fcbb9cbd26f9.

On repaired training source acaf046f, both actual focused disk-fit workers
exited 0, with all 474 source files and controls unchanged. Displayed testsets
total 1042 passing assertions each, plus source/binding checks. The original
732 remain, followed by 300 recipe/canonical metadata checks and ten actual
stream bundle roundtrip checks. Variants cover Int32 indices, Float32 dynamics,
combined representations, both delays and two recipes. Off-grid rejection is
verified before callback/output creation. An initial adapter alias omission
was retained as a failed setup run, then corrected without changing any frozen
assertion or production source. Final focused receipt SHA-256:
f9a4b979e0d858b5f56518005d65f0fb1a21dc6042b8d6f56e5e80936efd2d14.

The unchanged 13-assertion generated resource oracle passed at 10000, 430248
and 500000 origins using the actual maintained API on acaf046f. At 500000,
observed peak working set was 752414720 bytes, peak private commit 891686912
bytes and maximum sampled handle count 200. These are process observations,
not a constant-memory or new performance claim. Maximum-size receipt SHA-256:
cc486b04cc2b02f7d4934903c9304e39d94cce9e382b48dd632ee49e09579dbf.

All these inputs were generated. Full unfiltered package tests, all independent
workers, experiments, canonical harness, strict docs and six-cell native CI
remain required on the final committed source. No actual archive fit, skill,
novelty, unopened-cohort or serving verdict follows from these checks.


## Strengthened resource oracle qualification, 18 October 2026

The native Windows Julia 1.12.6 and 1.13.1 independent handle controls each pass
8/8. Two deliberately false helper variants fail assertions with native exit 1,
as required; no setup error is accepted as a fault-control success. Windows
receipt SHA-256: aeffb322683a8e8972ecb4cd2b744de9c268250df7084dd012274759d3c6b5ce.
Actual Linux/macOS by both Julia versions pass the same positive and negative
controls in CI run39129935817. Earlier path-setup and EBADF test-oracle failures
are retained. The corrected oracle propagates all unknown query failures.

Both full focused disk-fit workers subsequently exit 0 with all 475 source
files and tool controls unchanged. Displayed testsets total 1050 passing checks
each: the previous 1042 plus eight independent handle-control checks. The original
390-check body now uses the meaningful closure assertion after failed producers;
all other original source is byte-preserved. Source Training acaf046f is unchanged.
Focused receipt SHA-256:
63993aaed4cba90e8773ee0c15718bf32c801105fd1fe4218bfae21280287940.

The prior 42804b43 unfiltered Pkg.test and full experiments pass, and all17
workers complete, but canonical audit fails the now-replaced tautological
statement (343 PASS/3 WARN/1 FAIL). Its raw log SHA-256 is
c773707670234a6bc7ab2373addcbff0da81ab565ef5eb4e8a13a7de110a3cc0.
That is a historical failed audit, not final release qualification.
The final committed test tree still requires fresh full Pkg/experiments/H,
native six-cell CI, strict documentation and deployment-image qualification.
No real-data skill, novelty, unopened-cohort or serving verdict follows.

## Source-bound initial-reference tools, 18 October 2026

The preceding a48eb163 test tree subsequently completed all listed gates; its
release receipt is bound by tag audit/forecaster-qualified-20261018. The current
addition preserves that full suite and adds mandatory independent reference
tests rather than substituting a narrow run for package or experiment coverage.

The maintained focused suite passes312 displayed assertions on each native
Windows Julia1.12.6 and1.13.1 process, all component/test/control bytes unchanged:
original loader/reference200, binary identity12, metadata schemas36, independent
clock/cohort/grid56, public-entry mismatch4 and source immutability4. Receipt:
893d89262d3bab87b4814af0c9c60eb8aad4cdba4cf77c5e012ea3382f1f5293.

Separate coherent G-b16e native verification has eight successful processes:
the actual1.12-versus-admitted1.13 entrypoint rejection, both binary-control
suites, both36-check metadata suites, seven actual-header-only data-flow checks,
and the unchanged253-check constant/214-check nonconstant all-grid regressions
on the admitted1.13 comparator runtime. Its receipt is
da48bf6072c2c7200ecc163c05c198d2ff9cfeb3ae03591bf59f18afedf2bbdf.
The metadata-only test opens no raw matrix, model, prediction or outcome file.

Anti-false-test evidence retains the original successful constant reconstruction
under the wrong binary, the subsequent nonconstant parity failure, and an
independent before/after entrypoint witness. A first poison-config fixture failed
before function entry; its correction supplies literal boundary defaults while
preserving every assertion. That first fixture is not counted as a valid runtime
witness. The original header independently lacks both keys indexed by the old
executor; the new schema normalizer binds it without adding fields to source.

All previous numerical expectations, masks, grid order, fallback rows and
tolerances remain unchanged. These checks establish software behavior only.
Publication still requires the complete package/examples/canonical-harness,
native matrix, strict docs and image gates on the exact committed candidate.
Actual reconstruction, full independent artifact closure, L1/A fitting and
independent forecast-skill/novelty evidence are separate uncompleted work.

### Case-spelling regression and candidate supersession

The new independent Windows witness confirms both a Python reader prototype and
the B6f4f public resolved API accept ACTUAL.json for actual.json. Both before
processes fail assertions without source changes; original file bytes remain.
Before receipt25d203155b889acbeff983a8d2e427919ae7a5c9809dfd2ab4fb9518ea5d41c1.
The recorded Base.realpath and native long-name results establish the distinction.

After replacing the spelling primitive with realpath, the maintained focused
suite passes322 displayed checks on each Windows Julia version: the prior312
plus10 new canonical/file/root case controls. All source/test/control bytes
remain unchanged during the two runs. Receipt
d0c94e6ac0c2ba9b159394704191834e5f867c86472ded3ea594e8a2e9120f47.
The original200 loader/reference tests are unedited; the B source-identity pin
changes with the reviewed implementation. Case-sensitive platforms exercise
six applicable path controls; four additional existing-alias checks are Windows.

Candidate841's in-progress full harness and native CI are explicitly superseded,
not passed. No final harness terminal exists for the interrupted owned run;
source/start/log/supersession records remain. Its CI conclusion is cancelled.
The healthy independent live services are not stopped or changed. Publication
requires fresh full gates on the coherent corrected tree, including the original
source-generated grid and independent saved-state regressions.

The coherent R906e/E8e7/B4d8c/Gb16e native eight-process rerun passes with all
controls unchanged, including the original253/214 all-grid regressions.
Receiptb0c9a35d6540874b0d92973e7db9924f6ac72c9bca58164cec35248b3f95fd5c.
CI now executes the mandatory focused reference suite before its still-unfiltered
package action and full experiments in all six native cells; no existing step,
platform, tolerance or scientific check is removed.


### Independent artifact-reader pre-commit checkpoint (2026-10-18 UTC)

The Julia package-focused source suite passes361 displayed checks on each local
Windows runtime, Julia1.12.6 and1.13.1. The original322 checks are retained and
39 scalar-tree, invalid-state, ownership and saved-scaling boundary checks are
added. Both native exits are0 with all admitted Julia source bytes unchanged;
receiptc084512555477deebd60983a78d97c18156335b605195b4019073e6947bac62f.

The initial full numerical reader passes68220 checks per runtime. A subsequent
fresh rehashed corruption matrix deliberately fails four rejection assertions
(selected configuration/metric and prediction/scaling digest metadata). Its
failure receipt56481ff8f485bb0313c8d38daad4b4d67987ff592fe7b728b4e06420eb9f124d
and exact before-source are retained. After adding the missing comparisons,
all original rehashed controls reject as required; receipte1a2d3dc79efecd55d2961f34830e78d86b4935dfaa18b33a2f9a3d58ee16964.

The completed maintained Python suite passes25 tests on each local runtime.
Each executes the public CLI,68222 numerical checks across all sixteen models,
25 rehashed corruptions, an actual changed raw future-tail invariance control,
frozen literal BSON/type/bin/Float32 tests, path/count/byte/JSON/CSV guards and
owned descendant listener controls on normal root exit and timeout. The complete
matrix receipt is9852cf3ccda712d6c5bac468217c4b024aa798fff58f09358fc9439a7de4128d;
all pinned source/executable/test bytes remain unchanged. Each local Windows run
explicitly skips one file-symlink creation test because that capability is
unavailable. No file-symlink rejection pass is inferred from that skip. The
other path/case controls and native process lifetime controls execute.

The copied BSON helper's negative-cap witness invokes read(-1) for max_bytes=-2
before rejection. The corrected helper rejects all eight invalid cap values
before file opening, preserving default decoding and the original manual
expectations. CSV preflight additionally bounds physical records before parser
materialization, exact widths, field sizes, unique headers and row counts.
This is parser resource coverage, not a claim of measured peak-memory optimality.

The fixture is entirely generated and its normalized execution path is recorded
in its hash-bound manifest; all numerical/model bytes remain unchanged. No real
archive fit, actual saved-artifact numerical closure, source-admission verdict,
forecast superiority, novelty, fresh confirmation or serving change is claimed.
At this pre-commit checkpoint, complete package/examples/canonical-harness,
strict docs/images and the six native cells for the new reader remain pending.
Those gates must pass on the exact committed tree before main publication;
the immutable release qualification and annotated tag record the later outcome.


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


The corrected full reader suite subsequently passes26 tests per local Windows
runtime, Julia1.12.6 and1.13.1, including all original literals,68222 numerical
checks,27 rehashed corruptions, the public CLI, changed future-tail invariance
and cleanup/resource controls. Each run reports the same explicit unavailable
file-symlink capability skip. The complete two-runtime receipt is
de860653e09705b483d025e52e28f65bb3b2b1ce8de5508ba237f8a8af1d7239;
all pinned source/test/executable bytes remain unchanged. The original361 Julia
focused assertions retain identical source bytes and their c0845125 receipt.
All eight completed/superseded CI39147477748 raw job logs are retained, with
cancellations preserved. Five native reader steps completed before cancellation;
this is partial evidence only and does not qualify candidate59d9766. Fresh full
canonical and native gates are required on the corrected committed source.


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
# Source-bound selection importer: focused generated checks

On 2026-10-20, Julia 1.12.6 and 1.13.1 each passed the literal importer unit
checks and generated public export-to-typed-selector test. Two positive imports
(original output and relocated output) each check 18 independent fixture and
selection invariants. All 31 malformed or post-load-mutated exports are
rejected. Perfect candidate predictions are test-only wiring oracles.

The Python export test additionally changes an upstream plan after CSV writing
and verifies that completion is not published. Input fixture inventories and
guarded implementation bytes are unchanged after both native runs. Prior
development failures are retained externally and were corrected without
changing the frozen fixture, numerical tolerances or public synthetic guard.

These focused results are not full release qualification. Unfiltered Pkg.test,
examples/experiments.jl, canonical harness and all native OS/Julia combinations
must pass on the committed combination before main promotion or actual A use.


### Actual initial L0 closure and collector recovery controls

The actual initial-reference reconstruction completed all16 grid models using
the separately admitted original source/runtime. Its completion SHA256 is
a7b578c27778348707e0c8d5f8f88a2122914bf29d5f92efe368b6a47f3193ed.
The independently qualified9d426ff data-only reader subsequently completed
11979232 checks, native exit0, no changed sources/controls and no new fitting;
independent completion SHA256
6d25855efeb86e0a414d29975d381e89eefaac65cb64c7f56a92dfe6778abb1e.
This establishes artifact consistency for that L0 stage. It supplies no Candidate
A fit, L1 closure, scientific superiority or serving-promotion verdict.

The new collector controls preserve exact before source3fa61b68, reproduce the
installed HTTP timeout wrapper without network access, and verify that a captured
transport cause changes from nonretryable to retryable. Unknown causes, local
file errors, interruptions, source verification failures and issue-publication
failures retain fatal behavior. Tests also cover the32-wrapper boundary, fixed
cadence, recorded acquisition failure followed by recovery and exclusive-claim
cleanup. Both local Julia versions pass74 grouped checks plus the source hash
assertion; focused matrix receipt
0b02506c634db0d70d57b0e5e3586b29930e3ac5425063ed4120dfc5090899ec
binds unchanged execution sources, tests and controls. Full release gates for
this collector change remain pending.
### POSIX process ownership regression

macOS1.13 job118555079345, run39400905407 failed in the second timeout-cleanup
killpg call, after the generated importer passed. The raw log SHA256 is
6f8e6a57b1c09da27bc5cc4db7ebe6c0e3c35224713b013aac661835b09efb52.
Its exact 535-file candidate is retained. No local full harness was started
for that known failing candidate and no main promotion was performed.

A pre-implementation event oracle and byte-frozen runner reproduce redundant
signals on timeout, missing-group and permission-denial paths. All six portable
semantic controls pass after consolidating cleanup into the single finally
path. They send no real signals. Native listener closure and the complete
software qualification remain separate required gates. No execution deadline,
test assertion, numerical tolerance or Windows native ownership logic changed.

## Caller-context hash regression (qualification pending)

The unchanged implementation failed all three pre-code identifier assertions before importing Dates into Main. The corrected implementation preserves the literal expected hashes before and after that import. Fresh-process bundle tests passed on Julia 1.13.1 and 1.12.6: 19 parent assertions per runtime, with golden-hash, generated producer and three consumer child controls. The surrounding reference admission/schema/arithmetic unit suite passed both runtimes. No numerical equation, training mask, weight, tolerance or frozen mathematical oracle was altered. Full Pkg.test(), experiments, canonical harness and six native CI cells plus documentation/images are still required before main publication.

## Replay provenance follow-up (qualification pending)

The retained first full run stopped at training362 with a source-map declaration mismatch after ten successful worker stages. Updating the exact provenance literal and its byte pins allowed the complete training and grammar workers to pass on Julia 1.13.1 and 1.12.6. This changes source-identity metadata only. The replacement candidate must still pass the unfiltered package suite, all seventeen workers, full experiments and all native/docs/image CI gates before publication.

## Initial L0 executor development checks (full qualification pending)

The generated input/stage/console driver passed all three Python methods on
Julia1.13.1 and1.12.6. Each native stage passed347 Julia assertions covering
early refusals, eighteen saved models, independent direct fits, readback,
relocation and rehashed semantic corruptions. The fixed fixture retains326
joint fit origins,159 available origins and167 fallback origins; selection is
none. This is generated software evidence, not forecast skill.

The package component checks passed both runtimes. A Python scalar raw/clock
oracle fixes30,000 source hours,27,817 joint origins,27,314 available origins,
503 fallback origins and35,504 storm targets. Chunk sizes1 and4096 preserve
exact models, masks and data for the first physical setting's two eta values;
all saved full-matrix certificates pass. The long-stream group has37 assertions
and the pure permit grammar group has51, with additional source and cleanup
checks. This scope does not replace a full long-reference stage.

The first package-wrapper test exposed Julia's new-binding world-age rule. Its
follow-up exposed a module-level try/finally flag-scope mistake. Both failed
controls and generated directories were retained; the corrected wrapper uses
the latest included bindings and a shared Ref flag, and now asserts successful
directory removal. No production solver or numerical expectation was changed.

A generated-only post-write fault control passed fourteen assertions on each
runtime. A narrower test method delegates the writes to the unchanged artifact
writer and raises only after the stage completion bytes were written. The
executor quarantines that record, records eighteen completed initial fits and
nine schedules as failed, preserves the input bytes and refuses readback. The
portable form and its pre-code oracle are included in the native CI driver.

Full unfiltered Pkg.test, examples, the unchanged canonical harness, all
seventeen workers and six native cells plus strict documentation/images are
still required on the committed executor. No actual candidate fit, final
refit, L1 run, test score or serving qualification has been performed.

## Lund 2002 reference verification plan (20 October 2026)

The published normalization, simultaneous four-state recurrence and output coefficients were verified from Appendix A. The source-bound scalar oracle was frozen before implementation. The package includes 104 assertions against the independent oracle and input/error/prefix/continuation contracts. Focused native Windows runs pass on Julia 1.12.6 and 1.13.1. Mutations, complete Pkg.test(), the actual examples/experiments.jl entry, all native CI axes and the unchanged canonical harness remain qualification gates. No observational skill or novelty verdict is assigned. See docs/LUND_DST_2002_CONTRACT.md and test/lund_dst_2002_oracle.json.

## Completed-source minute replay verification plan (20 October 2026)

Coverage combines independently fixed millisecond/source/feedback/calendar cases with hand-derived polynomial ground rates, prefix-only dictionaries, target mutations, missing/invalid inputs and explicit labels not yet ready. Integer clocks and exact values use equality; sqrt(310) sample standard deviation uses fixed absolute tolerance 1e-13. Anti-false-test controls retain an old delay-contract failure and an extreme-rounding failure, plus source-clock mutations. The synthetic experiment verifies admission and year boundaries, without an observational skill claim. Full package tests, actual experiments, strict docs, native CI and canonical harness remain mandatory. No original frozen paper target, tolerance, live serving policy or scientific selection decision is altered.

## Completed-source history overflow regression (23 October 2026)

The unbounded-integer history fixture precedes the source repair. The original
source fails five expected OverflowErrors while accepting the four valid
first-representable histories. The regression constructs adversarial wrapped
source keys, so an incomplete guard cannot pass merely by returning missing
data. Ground delays cover zero, an exact-minute support boundary, one
millisecond beyond that boundary and the maximum allowed day. Removing only
the checked history-span guard must reproduce these failures. No numerical
tolerance or existing frozen fixture was changed. Focused checks do not replace
unfiltered Pkg.test(), the actual experiment entry, canonical harness or CI.

## Ground-only completed-source verification (23 October 2026)

Independent literals fix41 ground-delay cases using X=k^2,Y=0 and exact sample
variance310. Ground summaries use equality except the unchanged absolute1e-13
sample-standard-deviation tolerance. Guarded prefix dictionaries forbid future
reads or scans. Tests cover unrelated wind/label policies, missing and malformed
ground vectors, finite-arithmetic failure, all-zero rates, zero-based vectors,
all nine checked-history fixtures and preserved mixed validation precedence.
Mutation controls must reject current-center/history changes, a removed history
guard, missing-data fabrication, population instead of sample standard deviation,
wind-dependent ground admission and changed mixed validation order. Focused
native checks pass892 assertions on each of Julia1.12.6 and1.13.1, including
196 inherited assertions and696 ground-only assertions. Both synthetic examples
and strict documentation pass. The unmodified mutation control passes and all
eight mutations are detected. These checks do not qualify observational skill;
full Pkg.test(), actual experiments, canonical harness and native CI remain open.

## Completed-source scalar range verification (23 October 2026)

The new independent scalar oracle adds38 assertions for signed zeros,
representable subnormals, half-minimum underflow, nonfinite conversions,
physical wind domains, ground histories and future targets. The complete
focused minute-replay suite passes930 assertions on Julia1.12.6 and1.13.1;
both synthetic examples and strict documentation pass. Reverting only the
scalar predicate produces the exact parent module bytes and is detected by
the new assertions on both runtimes. Existing tolerances and fixtures remain
unchanged. These checks precede full package/experiment/harness and native CI
qualification, and make no forecast-skill or paper-readiness claim.

## Duration forcing independent verification (23 October 2026)

Pre-code oracle SHA256:5d0f7c930b59e7e19d2597bdc4187e34434478ecb3f2d8684e96d0f0a22de344.
Contract SHA256:c9767df720c48c298ff29493e351cdd7edb32d5acf201a612508d0afd5f187c6.

Initial focused native tests and synthetic fit/save/reload/example pass on both
Julia1.12.6 and1.13.1. They check literal risk/flip counts, beta hazards, censored
runs, unknown ages49, mature-receipt equality/+1ms, stable repeated quantile edges,
duplicate first-S marks, unavailable support, exact rational path mass, Brownian
mixture moments and explicit target observation noise. A separate100-digit
Decimal convolution oracle supplies h4/h6 coefficients and synthetic NNLS targets.

The current expanded test source additionally compares all1093 positive leaves
with direct full-A per-branch moments and the independent hold-q delta formula,
retaining1639 expanded nodes and four duplicate-centroid mark identities. It also
checks unequal mark masses, future/current mutation invariance, caller-pinned
artifact loading, rehashed semantic corruption, failed completion quarantine and
post-load source mutation. V4 passed all46745 assertions per runtime
(including the pinned pre-code oracle digest) on Julia1.12.6 and1.13.1; the
synthetic example passed on both. Independent witnesses detected all13 deliberate
mutations, and the strict manual passed. The remaining test-only dynamic-module
binding warning was corrected using invokelatest, requiring the final V5 focused
run and repeated guarded controls. No numerical contract or tolerance changed.

The new B affine recurrence uses predeclared atol5e-11,rtol5e-14 against full-A
means/covariances on the declared synthetic range. Original A numerical oracles,
solver tolerances and actual stage artifacts are unchanged. No actual dataset,
new held-out outcome, actual fit or calibrated/skill/novelty verdict is involved.
Full Pkg.test, actual examples/experiments.jl, unchanged canonical harness, strict
manual and all native CI/image gates remain required before release. Resource
profiles will use declared synthetic workloads after correctness and scheduling
clearance; no actual hotspot or optimization claim is made.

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
## Versioned shadow trial verification plan (23 October 2026)

The pre-code fixture fixes exact config SHA256 and hand-derived medians18.5/23.5
and endpoints. Tests isolate old, pre-start, wrong-identity/config/manifest and
future residuals; retain duplicate/revision handling; verify exclusive sealing,
original findings and unchanged source; and reject corrupted seals/reports,
stale or contradictory assessments. Monitor callbacks prove trial propagation
and rejection before acquisition. Direct frontend tests cover a cold zero-row
trial and retained historical findings. No existing tolerance or fixture is
weakened. Focused results do not replace Pkg.test(), experiments, canonical
harness, strict documentation and native cross-platform CI.

Retained before-repair controls verify that an assessment could be15ms newer
than its seal and that coherent replacement accepted a zero-finding assessment
under the same config pin. New regressions require a separate external receipt
pin and completion-time chronology. A strict callback taking only the original
keywords detects unintentional legacy API changes. Revision/removal controls
document the snapshot-display scope rather than claiming whole-log immutability.

## Completed-source dB/dt package port verification plan (23 October 2026)

The port retains479 frozen independent assertions, with only namespace/import
and oracle-location adaptation. All source-clock/status/count/target expectations
are exact; feature absolute tolerance1e-13, short alpha-trace tolerance1e-14,
accounting1e-12 and the1000-issue accounting1e-10 are unchanged. Package-boundary
tests separately bind the sibling namespace, exact exports and local reference
SHA256. The required focused checks run on native Julia1.12.6/1.13.1; the
standalone polynomial example is registered in examples/experiments.jl.

Mutation controls must retain the unmodified pass, all seven V2 scalar/atomic
witnesses, and the inherited clock/calendar/eligibility/controller/retention
witnesses. Strict Documenter uses doctest=true and warnonly=false. Actual-data
fit/export provenance and the common completion-event adapter remain outside
this port. Full unfiltered Pkg.test(), the full experiment entry, canonical
harness and all native platform CI cells remain required at the combined head.
Focused results and the external source freeze will be recorded after execution.
Completed-source dB/dt focused results:487/487 assertions on Julia1.12.6 and
1.13.1; both standalone examples exit0; the unmodified mutation control passes
and all25 unique mutants fail as required. These cover all19 inherited and all7
V2 witnesses, with the identical premature receipt-clock mutation counted once.
Native stages finish within their bounds with unchanged source controls.

Strict docs pass after retaining and correcting a missing private-reference
appendix and two unqualified links. checkdocs=:exports, doctest=true and
warnonly=false are unchanged; no module was ignored. The byte-pinned legacy
reference remains private and ground_cases has no direct binding/export in the
new namespace. The manual explains its archive-tag behavior explicitly.

A pre-execution equality guard also caught a Windows default-encoding error in
the port tooling; exact source operators were restored and all text reads made
explicitly UTF-8 before native tests. Three confirmed tooling/documentation
issues were corrected and directly reverified, with no algorithm, oracle or
tolerance change. The final fresh API/import/registration/CI route found no
additional confirmed issue within this port. Full unfiltered Pkg.test(), the
actual full experiment entry, canonical harness and all8 CI cells are outstanding
root-owned combined-head gates, as are actual source/model/event/evidence stages.
## Shadow trial launcher regression plan (23 October 2026)

The retained before-fix render has123 independent checks and13 actual failures:
consumer values are missing and unapplied trial keys are not diagnosed. The
new focused suite renders all four services with absent, complete, each partial
and explicitly empty settings, verifies exact XML-decoded environments and
special-character arguments, and checks selected-service diagnostic scope.
Legacy fixture isolation clears the three new keys. Full package, experiments,
harness and native CI qualification remain required on the final combined head.


## Duration mean/cold-evaluator coverage and anti-false-test record

The pre-code mean oracle SHAab5726e0bc4df1843e14f0a58bb272096ea71c61aec2f6e324f26544908886ca
and original duration oracle values/tolerances are immutable. Exact rational
state masses, q expectations, MarkIDs and Brownian target arrays are independent
Fraction full-tree expectations. Floating comparisons retain the original
atol5e-11/rtol5e-14 contract; exact masses and source hashes use equality.

test_duration_mean.jl exercises all9 tau/sigma corners, both beta/start/age/horizon
families, duplicate mark centroids with unequal masses, observed-q identity,
positive-support failures and numeric/clock boundaries. Only its independent
weighted reference iterates a Vector copy; ordinary public exhaustive calls remain.
test_duration_mean_compatibility.jl checks exact frozen numeric/component/path/
metadata values, extra fields, gain overwrite/re-evaluation and field identities.
test/duration_forcing/cold_public_api.jl is a fresh-process ordinary public h1:6,N/S
regression against independent literal Brownian targets, run under a native bound.
The synthetic example fits gains from the actual computed design using separately
specified targets and checks artifact reload plus later-driver invariance.

Mutation controls target equal mark masses, collapsed duplicate IDs, lost current
identity, cap48, endpoint-vs-interval target, sign flip, omitted endpoint forcing,
omitted historical basis and omitted pressure correction. Correct baseline must
pass; every mutant must violate literal scientific/contract expectations, rather
than merely fail import/parse. Source/oracle/control hashes and all failed native
attempts are retained in external receipts. Final focused/docs/profile receipts
are separate from root-owned full package/experiment/harness/all-platform gates.
No scientific result or validation tolerance is changed to obtain a pass.


The shared-event child namespace adds independent literal clock/grace, reverse
completion order, same-time issue, partial early miss, finite-score rollback,
duplicate/zero, strict warmup, checked extremes, denominator and1000-issue state
tests. The context amendment adds required-label and plan-isolation oracles.
Initial native v1 retained a new test setup using rolling capacity2 against the
frozen n9 upper0 fixture; that changes the quantile rank to infinity. The setup
was corrected to capacity9 before v2, with no numerical oracle/tolerance change.
Initial v2 passed966 assertions; context checks also pass in v3. Original487 test
bytes remain unchanged. Final both-runtime/example/mutation/strict-doc receipts
are required before this stage is declared focused-qualified. Full unfiltered
Pkg.test(), full examples/experiments.jl, canonical harness and all8 native CI
cells remain root-owned combined-head gates; no scientific result is asserted.
The first final focused pass contains1020 assertions per Julia1.12.6/1.13.1 and
both synthetic examples pass. Strict docs pass with every existing gate intact;
the unmodified mutation control passes and all28 targeted event mutants are
detected without timeout. A subsequent independent offset-axis probe exposed a
confirmed new shared-entry point-alignment defect. A pre-edit freeze binds the
probe and correction contract before adding the one-based input guard and8
independent assertions. Final both-runtime/example/docs and targeted mutation
reruns remain required on these corrected bytes.
The corrected final source passes1028/1028 assertions on Julia1.12.6 and1.13.1
and both standalone44/1000 synthetic examples. Strict documentation passes with
checkdocs=:exports, doctest=true and warnonly=false unchanged. The final guard
control passes and omission of its guard is detected, adding to all28 original
event mutants for29 unique witnesses, all on Julia1.13.1 without timeout. All
native stages retain private process ownership, cleanup and unchanged controls.
Independent read-only pre-axis characterization passes5073 assertions per runtime
for420 terminal windows (46 completed,374 censored), with source/oracle guards
clean. Final production differs only by the admissible-array-preserving one-line
guard. No other confirmed defect remained in these bounded synthetic reviews.
Only these two development/result ledgers changed after final focused/docs/
mutation receipts; the external disposition binds exact before/after hashes.
Full Pkg.test(), full experiment entry, canonical harness and all8 native CI
cells remain mandatory root-owned combined-head gates. Actual data/refits,
export provenance, static UQ/GP/GPD/threshold/UP numerical adapters and matched
scientific replay remain separate stages; no scientific readiness is claimed.


## Matched342 independent coverage, tolerance and anti-false-test record

The final computational bytes pass 24727 assertions on each of Windows Julia
1.12.6 and 1.13.1, including 16494 genuine generated fixed-grid fit/save-load
checks and 147 direct public resource assertions. Both ordinary synthetic
examples pass. Exact rational feature/row/encoder expectations, explicit missing
and receipt-boundary cases, and a separately evaluated variance graph supply
independent expectations. Floating oracles accept the predeclared coherent
FMA or unfused evaluation graph; no tolerance was widened to obtain a pass.
The immutable pre-code fixture and original numerical checks remain unchanged.

Both native versions detect all 17 feature, clock, missingness, encoding,
tree-order and resource mutations after the correct baseline passes. The public
1024-row feature collector allocates 22559107 bytes on Julia1.12.6 and 22557379
on Julia1.13.1 against the frozen 128MiB ceiling. The public maximum-geometry
128-row tree replay allocates 729102/729134 bytes against 8MiB. These are
allocation limits, not latency assertions. Original resource failures and the
rejected slower alternative remain retained in external evidence.

These focused passes do not replace the required final-source unfiltered
Pkg.test(), complete examples/experiments.jl, canonical harness and eight-job
cross-platform CI. No actual archive fitting or scientific verdict is reported.


## Temporary-root portability correction and independent alias control

The repaired matched342 component passes24739 assertions on each Windows
Julia1.12.6 and1.13.1, comprising all24727 unchanged numerical/resource checks
plus12 public filesystem-contract checks. Both ordinary generated examples
pass. The original numerical oracles,500000-row bound, allocation ceilings and
tolerances are unchanged. The existing17 semantic/resource mutation records
retain their scope: production bytes are unchanged, and those old records are
not relabeled as new runs. The additional alias-guard mutant is run freshly
on both versions and produces exactly9 passes/3 failures/0 errors after removing
both alias checks in a private copy. Thus the new control exercises the path
contract rather than an obsolete source pin, import failure or syntax error.

The f05 full local package log contains24727 matched342 assertions outside the
original290795-pass/7-conditional-skip root testset, for315522 passes overall.
Its full canonical audit reports453 passes,3 warnings and0 failures. Native
macOS CI subsequently rejects the temporary fixture paths, so f05 remains
ineligible for release. The corrected final source requires a fresh full local
audit, strict docs and eight-cell CI before publication to main.


## B fixed-header independent coverage and anti-false-test record

The final689-file computational candidate passes the complete portable B suite:
1967 assertions on Windows Julia1.12.6 and16629 on1.13.1. Both native exits are0
without timeout or source/control/runtime drift. Each version also completes a
fresh4096-row/full36 generated positive, independent raw readback with0 reader
fits and36 certificates, and bit-for-bit comparison of all90 generated numerical
files against the earlier bbe baseline. Those numerical expectations and all
original tolerances are unchanged.

The new tests cover all41 completed-fit fields with matching rehashed fit pins
and model identities, so an obsolete pin cannot reject a malformed field. All13
integer fields receive Boolean, floating, string, below-bound and above-bound
requests at the actual public fit entry after a fresh independent replay. Its
certificate ledger starts empty and remains empty after all65 rejected requests.
Independent proof and pending-container checks retain genuine decoder positives.
Separate public full-stage native controls reproduce the correct full36 positive
before coherently rehashed a-index Bool, storm Bool and wrong-role negatives.
A genuine model3 copied into slot1 is rejected on both versions. The zero-storm
probe first returns a genuine integer-zero model, then rejects false after a new
raw replay; it never clears the certificate ledger or counts a stale source pin
as a semantic rejection. Every expected rejection is controlled ArgumentError.

All pre-fix native failures remain retained. The newly passing focused/portable
records do not replace final-source mandatory17 workers, docs, resources,
unfiltered Pkg.test(), full experiments, canonical harness and all eight CI jobs.
No actual archive fit, novelty, superiority or paper-readiness verdict follows.


## Package-bound archival-format and raw-ledger verification

Both native Julia versions pass the independent generated format, line,
binary-row and SHA controls through SolarSINDy.ArchiveFormatParsers and the
ordinary generated example. The 271 raw-ledger assertions include all 50000
raw duplicate rows, exact masks/reasons/line positions, signed zero, no partial
stitching and immutable APIs. The original 522 format assertions and 2012 line
checks retain their expectations. A prior-witness replacement mutant passes
the original format suite and fails the new raw-ledger byte controls on both
runtimes; source-pin, syntax and import failures do not count as detection.
Full unfiltered package, experiments, canonical harness, platform CI and final
combined-source checks remain required. No actual archive fit is qualified.


## Independent archive-reader package checks

Both package-bound runtimes pass 1253 frozen independent format and binary
assertions, 2012 line controls, 32 intermediate resource assertions, 19 maximum
resource assertions and 80 frozen SHA assertions, together with the unchanged
primary reader checks and ordinary example. Separate process evidence compares
60 generated cases across both readers and both runtimes. Three semantic
mutants are detected on both runtimes. The initial blank-line allocation
failure is retained; the repaired iterator passes the original ceiling.
These are component checks, not full package, platform or archive-fit verdicts.


## Ordinary caller thread-state regression

Both native versions start with an explicit four-thread BLAS caller, execute
the complete portable B suite and its ordinary example with all 36 genuine
gain fits and independent readback, and restore the caller to four threads.
Separate nested controls verify success and thrown-error restoration. All
original assertions remain, and the all-36 unsupported-support diagnostic is
still required. The earlier full unfiltered package/experiment failures and
their blocked CI publication remain retained. A fresh final-source full audit,
strict docs and eight native CI jobs are required before main publication.


## Completed refit artifacts synthetic R0/R1 verification

Verification is staged against frozen pre-code V1/V2 literals and independent
exact-rational/high-precision derivations. Existing487port+541event assertions,
reference bytes and floating tolerances remain unchanged; tiny numeric oracles
use atol1e-13,rtol0. No actual data, model selection or scientific verdict is
part of this verification.

The preserved first ground11 development route genuinely parsed/audited1240
synthetic vectors, sealed20windows, reconstructed8fit/9cal rows, performed ridge,
independent QR/directed audits, point/cal publication and fresh complete-score
load.32owned launches exited0 with exact source/input/runtime controls;682
independent oracle/member checks pass(max discrepancy9.44e-16). It is not final
qualification for subsequently corrected source.

After fixes, both native1.12.6/1.13.1 focused runs pass1231assertions after the
capability-aware test-only amendment:1028unchanged legacy assertions,201additive
R1checks and2runtime metadata checks. All680source members and executable/BLAS
pins remain stable. Earlier failures are retained: codec bounds, protocol input
configuration, cached-kind bypass, foreign-marker cleanup, CLI macro parsing,
residual feature-count discrimination, mixed wind/summary reason-order mismatch,
and the warmed FTZ mode switch. The cold-only FTZ3pass did not prove warm-state
enforcement; the full1215pass/1fail witness is preserved. Explicit dynamic mode
checks now reject prediction, ridge proof and native creation. Optional hardware
support is tested through supported rejection and unsupported gradual-positive
branches with verified reset, without skipped tests or tolerance changes.

Strict Documenter exports/doctests/warnonly=false passes with all14new exports
documented; five upstream GeometryBasics compiler declaration warnings are
preserved separately from zero Documenter warning/error lines.

Final pending checks: bothlayout/runtime genuine positive chains and deterministic fit repetition;
full37semantic fitter mutants with actual native producer/check paths and frozen
quantitative cal signatures; request/chunk/null/boundary/forbidden-future cases;
data-only ordinary-session/no-Git/foreign-OS loading; publication interruption and
tamper matrix; valid scaled DAG/row resource qualification; examples and final
strict docs. FullPkg,experiments,harness,canonicalH and all8CI are root-owned
integration gates. Every synthetic provenance flag remains false for actual use.

The a72 prepackage checkpoint subsequently passed1297 focused assertions per
runtime, including66 independent dyadic-precision checks, and all four native
layout/runtime routes. Their136 owned launches exited0 without timeout or
changed controls;2646 independent original-oracle checks passed at the unchanged
atol1e-13,rtol0. The ambient-precision dyadic codec failure and original same-
payload red/green witnesses are retained. Those graphs are historical positives,
not final packaged-source qualification.

A genuine positive-first public publication probe then exposed an unbound
requested receipt manifest. The narrow fix compares the loaded receipt to the
actual argument pin; fresh String/Bundle and fit/calibration regressions are
required on the packaged graph. Synthetic packaging preserves the raw pinned
owned runner and numerical flags, adds the fixed generated-only source factory,
and records an explicit source/lock test descendant without original writes.
The21-case Python support regression passes with exact source controls stable:
ordinary source/Manifest projections, forbidden modifications, concurrent source
change, link-flag rejection, optimized-Python rejection, pre-read size caps,
bounded dual-stream Git capture, overflow and actual timeout descendant cleanup.
This is bounded Windows controller evidence. All24 predeclared portable cases,
actual POSIX numerical execution, full-project resolve compatibility, final four
native routes,37 quantitative fitter mutants, resources and full software gates
remain open.

The following bounded controller audit confirmed partial-output acceptance after
a thread writer exception or short write. Its ordinary emitter succeeds first;
the unchanged old capture then returns one byte with exit0 under either fault.
The initial text-emitter LF/CRLF mismatch is retained as a probe configuration
failure. Only the two verified self-owned route wrappers were cancelled; native
interruption, private Job cleanup and unchanged source maps are retained, with
no final-route success claim. The repaired capture passes23 control tests with
all guarded source bytes stable. Open/read/write/flush/file-close/pipe-close
faults, short writes and unexpected child-launch failure produce an explicit
capture failure; ordinary exits, exact caps, overflow and timeout cleanup remain
green. All scientific/numerical oracles and tolerances remain unchanged. Fresh
source-matched native routes and remaining package/resource/CI gates are pending.

Completed529 positive baseline: all140 owned Julia stages across both layouts
and runtimes exit0, without timeout or changed maps;2646 original independent
oracle checks pass (maximum error1.33e-15). Both exact actual-fit repetitions
match payload bytes. The full focused consumer tests then expose the same
example wiring error on both versions (1298pass/2errors): the private schedule
loader requires the actual source handle. The routine example repair loads and
passes its pinned audited source; original tests/oracles are unchanged.

A genuine positive-first load-check probe accepted dictionary-valued nullable
request pins and published a native job. Root-approved shared12-field validation
now checks request runtime types before equality, operation-specific null pins,
and existing strict dependencies in native and data-only load paths. The two
172-assertion structural/runtime suites pass with unchanged guarded bytes and
actual owned cleanup; they are not native execution evidence. Parent479 is
composed normally. Fresh code-matched graphs and public negative probes,
all37 fitter mutations, resources, package/examples/H/docs/all8CI remain open.


## Package-bound catalog and complete raw-witness checks

Both native runtimes pass all 1592 added catalog assertions through the package
namespaces, including the complete 32-body, 1600000-raw-row maximum geometry.
All 1428481 selected records and metadata agree between both implementations;
four fresh processes independently agree on 15 generated cases, including five
required rejections. Twelve deliberate raw-iteration, mask and original-line
faults fail the frozen semantic controls after four valid positive controls.
Original primary and independent reader checks and the ordinary example remain.
The prior combined full-harness failure is retained: its qualification clone
had a local upstream that the native fixture correctly refused. No source guard
or canonical audit is relaxed. Final combined package, experiments, harness,
documentation and all native platform checks remain required.


## Monitor source-closure red/green verification

The actual deployment-image CI log retains the missing ActualBChain source
failure. Two independent native projections of the declared precompile-stage
files reproduce it on Julia1.12.6 and1.13.1. Both corrected projections load the
staged package, verify source identities and pass the full compatibility suite,
including removed/late-copy regression controls. Local checks do not claim a
Docker-engine build; final real image builds and runtime-user checks remain
mandatory in CI. Full combined package, experiments, canonical audit and strict
documentation checks will run on the final committed source.

## Completed catalog-window integration

Prototype: four fresh native positive roles,42matched cases,16semantic negatives and both runtime resource probes passed. Package integration retains every numerical/rejection assertion and adds maximum-size window checks to the existing real generated catalog. Release qualification requires full package, harness and cross-platform checks on the final committed source.

## Pinned archive reconstruction and line resources

Generated source-job contracts compare original bodies,48-byte raw ledgers,
80-byte selected witnesses and canonical body identities against independent
binary hash oracles frozen before implementation. Fresh primary/independent
jobs on both runtimes compare every payload hash for ground-only and mixed
layouts. Rejection cases cover canonical JSON, path/type/count/clock guards,
changed source pins, conflicting overlaps, existing destinations and missing
actual-source authority. A33-day declaration regression checks rejection before
output creation. These fixtures never authorize or fit actual archive data.

The independent reader retains its original512MiB allocation ceiling for an
8MiB blank body and for50000raw rows. The integer byte cursor is checked against
literal CR/LF/Unicode cases and2000seeded Base.eachline comparisons. Separate
old/new native probes retain identical complete AuditBody fields and exact raw
and selected digests on both local Julia versions. A macOS1.12 resource failure
must be reverified through the full unchanged platform job before release.


## CI execution and dashboard scope

The Windows1.13 job cancellation is retained as incomplete verification, with
experiments unexecuted. The whole-job budget is180minutes; the same unfiltered
package and ordinary experiment entries remain mandatory on all six native
axes. The existing continue-on-error mutation remains a real failure control
and no longer depends on a particular deadline literal. Frontend tests and HTML
structure/render checks cover the narrow caption correction.


## Portable point-input coverage

`test/point_input_export/test_input_values.py` checks both input widths, 22 literal
selected rows, a separately derived Rata Die epoch, 100-digit Decimal transforms,
strict boundary membership, corrupt coordinates, duplicates, permutation, malformed
geometry, Boolean indices and nonfinite transforms. The fixed transform comparison
remains absolute 2e-15 plus relative 2e-15; native bits remain unchanged in the hash.

`test/point_input_export/test_bundle_reader.py` covers all eight generated contexts,
complete record scans, rehashed semantic and permission attacks, external pins,
filesets and link/reparse rejection. A read trace permits only fixture members and
the verifier's own hash; the declared source catalogue is never opened. Synthetic
metadata is not evidence of original-source reconstruction or actual permission.

`test/point_input_export/runtests.jl` and the complete experiment invoke both roles,
both layouts and both stations with independent data-only verification of all 400
exported rows. Qualified-path membership and copied/unqualified caller rejection
are separate from actual authority. Native execution, realistic full-size bounds,
complete package/experiment/harness and the full CI matrix remain required for
this revision before any actual-data planning or research verdict.


## Static zero-column correction candidate

The existing native oracle failed on the expanded candidate at the joint intercept
25/11 and exact-zero coefficient check. Its tolerance remains unchanged. The next
native run prints the original full augmented QR and reduced solution, retains all
existing 38 checks, and adds exact prediction invariance under an evaluation-only
shift in an inactive feature. Exact Fraction algebra establishes objective
separation and the zero inactive coefficients independently. Native execution,
complete package/experiments/harness and the full CI matrix are still pending.


### Separate-source generated evaluation controls (2026-10-28; partial)

Five independent Python tests passed for both runtime declarations, roles and
layouts. They reject incompatible station/role/layout/timing even with updated
hashes, changed opaque-model pins, malformed indices, semantic context changes,
extra files and noncanonical bytes. A read trace permits only the nine metadata/
opaque-model members and eight helper files. The bounded report driver also
passed on four literal contexts per runtime declaration. This is Python metadata
evidence; no native Julia execution or source-number qualification is claimed.

The added native tests fit/calibrate generated 2020 sources before creating
separately sealed 2021 sources, require 16 attempts/one completed target/15
censored targets, exercise all four static bounds and delayed consumers, preserve
point-model bytes and remove cached target values from replay input. These tests
and the complete future-source experiment are wired into the mandatory suites
but have not yet executed. Local native admission still requires 8 GiB free
physical memory. Original assertions, tolerances, full suites, canonical audit,
both strict documentation builds and nine hosted CI jobs remain required.


## Full-size generated CI and independent input resources

New entry points preserve the existing 1,319,040-row case workload and portable
input exporter. The full-size primitive verifies 600,000 rows at both feature
widths; the two station exports verify every coordinate against 525,600 scheduled
case rows and require exactly 525,539 retained rows per station. Native agreement
uses the existing fixed comparison policy on all 48 tables.

The short standard-library control suite tests independent calendar counts,
compensating per-table mutations, physical/disk boundaries, Boolean and metadata
rejection, fresh external paths, artifact membership and preservation of all
original nine CI jobs. These controls execute in the unfiltered package suite.
They do not substitute for either native workload, actual data qualification or
scientific comparison. Full native and all-18-job qualification are pending until
their retained terminal evidence passes; local low-memory standby is not a pass.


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

## Byte ownership regressions awaiting native qualification (2026-10-28)

Both retained Julia1.13 Linux/macOS jobs pass all41zero-column static assertions
and then fail the source-bound calibration bridge at its external-pin check.
Installed primary Julia source for1.12.6 and1.13.1 confirms that String(Vector)
empties its input. Static and separate-evaluation expected hashes are now bound
before that ownership transfer. Explicit retained-byte hashes and the original
separate-evaluation oracle test the resulting public metadata.

The same review found artifact member sizes counted after the consumed buffer
was empty. The reader now counts before transfer. Its regression uses ordinary
fixture file sizes as an independent oracle and tests the unchanged graph limit
at exact equality and one byte over, without large fixtures or modified limits.
These new Julia assertions have not run locally. Full before/after native,
unfiltered Pkg.test(), complete examples/experiments.jl, unchanged canonical
audit, actual strict docs and all18CI/resource gates must verify this source.
The running predecessor is unchanged and is not qualified by these edits.

The full-size input entry failed before its numeric workload because a leading
docstring attached to using. Its native exit1 was not a timeout; the preceding
whole-case stage exited0. The175860214-byte ZIP and raw stage hashes match the
GitHub API digest. The failing input header is now a comment. Blank lines detach
the valid agreement/replay headers;they remain unchanged. Native controls
execute actual preludes including those positive controls; these and both
full-size input/agreement workloads still require native verification. No
resource limit, calendar count, numeric oracle or fullCI gate was relaxed.

## Wind metadata capture controls

Independent stdlib transport fixtures cover raw hashes and terminal receipts, HTTP errors/timeouts, bounded/truncated/rewritten bodies, allowed/forbidden redirects, default TLS checks, header redaction, exclusive output and false source/scientific authority. The maintained Julia test entry executes these network-free controls. Full Julia tests, complete experiments, unchanged canonical harness, both strict docs, all18 CI jobs and the real hosted metadata capture remain pending for this source revision. No magnetic observations or scientific results are supplied by fixtures.


## Wind metadata deadline regression controls (2026-10-28)

The metadata suite now contains 25 network-free tests. It preserves the 11
original transport cases and adds literal late EOF/late close, failure-state
consistency, actual blocked-child and cancellation reaping, late zero-exit
rejection, malformed/oversized evidence, launch/reap failure, concurrency and
the four-resource native worker entry. Test-only shortened deadlines do not
change production 45-second transport, 5-second reap or 120-second capture
limits. The native blocking fixture uses os.read and never opens a network.
The receipt fixture constructs literal independent body/resource hashes and
creates no descendants. An unreaped worker is a hard failure.

Expected portable checkpoint per ordinary and linked temporary-root mode:
79 Python tests run, 78 pass and one explicit Windows symlink fixture is
skipped; 17 Node tests pass. The package's existing Julia entry invokes the
entire metadata suite. Windows focused native controls have passed; full
Linux/macOS/Windows Julia CI, Pkg.test(), complete examples/experiments.jl,
canonical harness and actual-source scientific verification remain pending.


The strict-receipt control additionally simulates concurrent file growth after
the first evidence hash. Both receipt reads must request at most 1 MiB plus
one overflow byte. An independent owned oracle first observed read arguments
[1048577, -1] in the prior implementation; the corrected regression requires
[1048577, 1048577], incomplete admission, reaped ownership and retained failure
evidence. This adds a subcase without reducing or changing the 25 test methods.


The unreaped-worker test additionally covers aggregate queue ownership. In
three independent mock-process subcases, a hard reap failure must launch at
most two workers, must never request resource index two or three, and must
call kill on every launched fixture. The prior independent ten-case oracle
observed three launches each time. These fixtures create no actual child
orphans and make no network request. Full four-resource success and ordinary
launch-failure aggregate cases remain separate positive controls.


## Locked mixed8 ridge — pending Julia verification (2026-10-28)

Executed evidence: exact Fraction-based nine-variable Gaussian elimination on
two independent literal designs; eight stdlib Python model-codec tests, native
exit zero under ResourceWarnings-as-errors. These results do not verify the
Julia solver or native serialization parity.

Written but UNEXECUTED Julia controls cover the two literal coefficient oracles,
an independently written historical mean/std/UniformScaling solve, unchanged
generic-ridge behavior, immutable ownership, wrong eleven-feature layouts,
nonfinite/overflow/empty prediction cases, canonical recipe/model tampering,
source/recipe bindings, strict readiness, non-2017 archival rejection, generated
fit/publication/readback and independent Python read of the Julia artifact,
calibration/four-static/shared replay integration, and future-source prefix
invariance. Temporary roots are canonicalized before ordinary-path guards.
The full package and experiment entry prefixes are preserved and append the new
controls. Existing opaque metadata checks and all old recipe/model codecs remain
intact. No tolerance or required verification gate was weakened.

Native Julia remains blocked by the unchanged 8 GiB physical-memory gate. This
private implementation is not qualified, committed, merged, pushed or usable as
scientific evidence. All new Julia tests and the required full verification
chain must run before that status can change.


## Pure selection integration: written but unexecuted (2026-10-28)

Q's frozen kernel and V2 tests were independently reviewed before integration.
The existing Python literal-oracle checkpoint records six methods covering
thirty fixture cases; integration does not rerun or convert them into Julia
evidence. Native Julia parsing, assertion counts and execution remain unknown.

The appended package controls retain all frozen test-body bytes, including
complete R2 parameter records, legal nonwinner digest mutations, gamma station
weighting/grid priority, all-family ties, malformed metadata, and strict source
readiness. A generated metadata-only experiment exercises the package namespace.
It does not fit any model or implement actual-source selection/selected-refit
lineage. The unchanged8GiB physical-memory gate still governs any Julia launch.
This integration remains privately unverified; source-byte proofs are not tests
or software/scientific qualification, and all required native gates remain open.


## Selection codec/binding slice: native checks pending (2026-10-29)

Executed pre-code evidence is five independent Python methods covering18 literal
metadata binding routes and10 abstract admission truth-table cases. The truth
table is not native actual-admission evidence. Independent full canonical/frame
fixtures are also written from the frozen literal gamma/R2 cases and declared
raw-bit recipes, without importing the production fitter or executing Julia.

Written Julia controls cover exact request/decision hashes and primitive frames,
ownership, typed primary/sensitivity rejection, complete schema/evidence/grid/
split/status validation, outside pins, semantic tampering after outer rehash,
all18 metadata binding cases, generated L8 identity and all3 ground11 family
transfers, wrong origin/policy rejection, and canonical publication/readback.
They explicitly check that actual selected APIs and a producer-checked admission
type do not exist. A generated example is appended to complete experiments.
All new Julia code/tests/examples remain unexecuted and unverified behind8GiB
admission. Actual producer/evaluation checks and generated selected calibration/
static/replay full-chain positives remain required next; no metadata layer is
presented as actual selected-operation support or scientific evidence.


## CME bootstrap package/workflow integration: unexecuted (2026-10-29)

The D review established metadata/static properties only. This integration
preserves its six source/input/test files and adds package/example entry adapters
without skipping, changing or weakening native test bodies. The adapter resolves
the fixed Main module explicitly and uses canonical temporary roots. All native
runtime and RNG equality gates remain required; no primary RNG matrix hash is
invented or inferred from a seed. Workflow parsing and official action-pin checks
are separate metadata verification, not Julia execution or scientific evidence.
The host8GiB admission requirement remains unchanged; Julia has not been run.


## Archival-static positive fixture-root correction (2026-10-29)

Pre-code source hashes, exact eight-callback patch bytes and an inverse oracle
were frozen before editing. Static checks confirm canonical-root derivation
precedes each positive prepare/path call and preserve the negative-only block,
already-canonical block and every production guard. No tautological test or
tolerance change was added. The observed macOS failure and broader temporary
path audit are retained; native Julia/fullPkg/examples/macOS reverification
remains pending because8GiB admission is unmet.

## Candidate numerical pipeline: written, Julia unexecuted (2026-11-02)

The complete Pkg and examples entry points append the candidate pipeline without
removing any earlier suite. The synthetic source has changing training and
validation regimes and enough rows for the unchanged64/32 minleaf settings.
The written chain runs all16 recipes for CMO and FRD, strict model readback,
real K preparation, separate source/record/model/metric reconstruction, completed
witness readback, and ridge/boost/forest selected refits for each station.

Independent expectations include raw log-MSE5/2 for targets[0,0] and predictions
[-2,1], scale independence, the80-term rational log2 sign oracle, and the literal
nonconstant11-column input digest413fd2f8. A forged prediction with consistently
updated scores/ranks/metric/enclosing hashes must still fail source/model
reconstruction. Later source changes remain outside the earlier split.
Source-spy negatives cover wrong station/case/table/role, preexisting output,
missing or wrong actual-operation permits, and generated evidence presented as
actual. A two-target numerical failure retains its generated attempt and a retry
cannot reopen targets. Generated completion fixtures explicitly declare no
actual authority or native execution evidence; their shape tests are not native
receipt qualification. No tolerance was loosened and no original F/K/Q/C byte
was changed for this slice.

Status: no Julia command was launched because current physical admission is
below8GiB. Julia syntax/dispatch, assertions, counts, numerical bit parity, actual
authority positives, fullPkg, completeExamples, unchangedH, both strict docs,
all18CI and authorized actual positive execution are therefore UNVERIFIED. The
Python rational-oracle metadata checks do not execute or qualify these Julia
implementations. No empirical forecast superiority or paper result follows from
these written controls.

## CME GSM minute-label integration: written, Julia unexecuted (2026-11-02)

The nested package adapter includes every frozen minute-label literal test and
calls the full551-event generated population fixture. Complete experiments call
the matching reviewed example, which executes the synthetic Time/QC/label/
join/statistic/fixed-index numerical route. Primary75percent and named90/95
coverage sensitivities, full frozen membership and year-weighted10000draw
contrasts remain explicit; no native regeneration/equality gate was replaced
by this fixed-index synthetic fixture. The reviewed REAL4 marker correction
preserves exact same-Epoch field semantics. These Julia tests have not run or
been parsed under the8GiB admission blocker. Independent rational-oracle checks
do not qualify Julia, actual CDF data, source admission, results or the paper.

## Driver/CDF entry integration: written controls (2026-11-02)

The package entry invokes the unchanged17 Python methods with ResourceWarnings
as errors through a fixed bounded owner. Native exit0 and untimed status,
exact17-method raw/report counts and unchanged control hashes are required.
An additional owned metadata-only invocation uses -O and must fail before
creating its output directory; assertion removal cannot admit a positive
terminal. The existing17-method V3 author and independent native passes are
historical Python-only evidence; this new wrapper is separately rechecked.

New Julia test/example entries call the actual generated dispatcher directly
in-process, requiring32 generated candidate fits and6 selected family refits,
zero actual fits and zero recursive Julia processes. Literal inspect-runtime
and unsupported-operation/input guards are also included. The CDF wrapper
includes all frozen sibling testsets. Its example really runs both-endian
private API Time->phase->QC->label routes, checking read order, two closes,
[-2,0,-7] Bz, three valid/expected minutes and the literal peak Bs7/support.
Private fake API status remains explicit; no real CDF package is imported.

All newly added Julia assertions and examples are UNPARSED/UNEXECUTED below
the8GiB native admission threshold; no native assertion count is claimed.
FullPkg, completeExamples, source-specific unchanged-H named checks, both
strict docs, all18 changed-source CI jobs and actual numerical/source/resource
positives remain unverified. macOS Python3.12 lacks required waitid support;
the approved following dependency batch must provision3.14 before the first
Python consumer, without skip/fallback or gate changes. Production driver,
owner, consumers and frozen CDF bytes are unchanged in this integration;
legacy owner-callsite migration and the142-stage campaign are not completed.

## Campaign entry integration: written, unexecuted (2026-11-02)

The new package wrapper includes all frozen Julia descriptor literals and
generated no-fit parity assertions, then requires17 Python methods with no
skips under the fixed native owner. Tests retain real Python wait/raw evidence
for emit, inherited-pipe/publication failure and launch-callback failure; these
are ownership controls, never substitute Julia or actual archive evidence.
The fixed runner also requires optimized and unsupported-mode invocations to
fail before output creation, with each actual negative native wait retained.
Output alias/freshness/source-pin guards have explicit zero-launch oracles.

The complete example runs the existing fixed Python plan and untrusted Julia
descriptor route. Every142 plan row/order/field is checked against the original
16 recipe IDs and independent queue literals, including38 intended fits and
zero actual fits/workers/source access/authority. No arbitrary script or cap
override is exposed. Raw summaries, fixed method names, results, source pins
and genuine native0/untimed closure are mandatory; failures remain failures.

No new runner, Julia test or example was executed during these source writes.
The old973 composite117 evidence remains historical and explicitly split; the
new integration needs post-barrier native Python controls and full native Julia
Pkg/experiments/H/docs/all18 verification. Julia parsing and numerical execution
remain blocked below8GiB. Scientific qualification and actual data access are
false, and all original checks/tolerances/skips remain unchanged.

## B1 native package/example integration: execution pending

Registered the fixed24 independently authored Python methods and real generated full36-fit/save/readback/parity controls in unfiltered Pkg.test(); registered the auto-executing generated example once in the complete experiments entry. Independent expectations retain the old exact36 setting order,423/424 member geometry,36 readback certificates, zero readback fits and null selection; negative controls cover supplied-permit/source/clock/runtime grammar, exact source closure, deadlines, separate genuine waits and bounded diagnostic failure evidence. All new controls are WRITTEN/UNEXECUTED; no assertion count or passing result is claimed. Shared candidate-driver metadata correction remains in progress. Full Pkg/examples/H/strict-docs/full18 and actual cross-process qualification remain pending. The prior126-method evidence applies only to the old978-source snapshot, not this source. No Julia, actual B values/fits or new scientific results were produced during integration.
### Acyclic duration admission verification batch

The preceding clean989-source checkpoint passed149 Python controls with the original named Windows symlink-permission skip. That evidence applies to private commit4e05ea78 only. The new acyclic admission batch adds six metadata controls to the existing24, so the combined predeclared Python suite will contain156 methods. These new controls and the generated Julia file-composition tests are not yet executed.

The new Julia suite independently checks source/view identity and delay cohorts, ordinary-file source/reference/join composition, mutation rejection and full36 fit/readback through the same checked reconstruction helper as the native entry. Full Pkg.test(), complete examples/experiments.jl, canonical harness, both strict documentation builds and the full platform/resource matrix remain required before current-source qualification. No scientific gains, actual fits or serving promotion are established by this batch.

### Separate Windows source-admission portability regression

The immediately preceding 992-source acyclic checkpoint completed with 155 Python passes and the original named WinError1314 permission skip; independent review reconciled exact method names, native waits, raw logs, source bytes, 142 plan rows, and four guards. It did not execute Julia or actual fits. Its evidence applies to the held 13-path delta before the separate portability change.

The subsequent Windows Git diagnostic preserved both the ambiguous-show failure and byte-identical explicit blob reads at root length 198 / longest member 259. The new positive fixture retains the existing short eight-file case, all nine method names, all prior rejection controls, and fixed limits. Fixture-local core.longpaths=false must not alter machine policy. An old-source negative and fixed-source positive are required before the fresh full 156-method composite. At this append, those separate runs and the combined 17-path checkpoint have not yet been reconciled here.

The current combined source still requires all native Julia package, complete-example, harness, strict-documentation and platform/resource gates. Current expected harness names are planning metadata, not executed evidence. Actual corrected forecast comparisons and publication results remain unqualified.
## Source-bound matched342 integration tests: 9 November 2026, unexecuted

The new `test/matched_initial342/runtests.jl` is registered in the unfiltered package suite. Its independent geometry literals cover all four per-lead cells, inclusive completion/receipt embargo equality and the two h4-only tail rows. Additional checks cover source substitution, wrong delay/loss/source closure, detached metadata, mutated cached designs, post-training data changes, four nonlinear comparisons with the previous numerical fitter, data-only save/load replay, immutable export after native mutation, coherent rehash with wrong model context, complete32-fit nonlinear and exact-tie producer/auditor/publication paths, required versus optional missing drivers, changed saved models/reports, restart auditing, exact73-component and22-reference inventories, and completion-last publication.

Peer static review confirmed the four row/count/clock oracles and routing stress at issue hours600/650/700/730. Optional channel missingness at620 remains a model route. Two incorrect typed-keyword exception expectations were corrected to TypeError using the installed Julia keyword-argument tests as primary evidence. The ordinary positional wrong-method expectation remains MethodError. All saved native/scalar comparisons remain bitwise; metric validation tolerances and strict selection are unchanged.

The generated resource fixture's source/spec hashes and signed Julia millisecond calendar constants were independently reconciled. Small generator byte-order/wrap/overwrite checks are written. No Julia parser, test worker or 500000-row generated resource run has executed for these additions. Static review and a matching hash do not establish correctness or resource qualification. CI controls the package worker to one Julia thread; the tests explicitly observe one BLAS/OMP thread and restore scoped settings. Failure fixtures are preserved under the runner's temporary directory and included in failure uploads.

The monitor Docker source-closure fix adds independent negative mutations to the existing compatibility test without weakening its positive assertion. The previous CI build failure is retained as negative evidence. Full new Docker build/runtime verification remains pending.

Required next verification: commit a complete private source snapshot, build the genuine clean whole-source Git proof, execute narrow and full native tests/experiments/harness under admitted resources or CI, fix confirmed failures, rerun, then independently reconcile every raw result before any actual archive permission, main promotion or paper claim.

### Current owner and launcher controls: Windows evidence only

The current matched342 wrapper completed eleven unchanged owner-control methods
under a preserved outer Windows Job owner. Independent reconciliation bound all
raw outputs, waits, launch PIDs, resource admissions and current source pins.
The new lifecycle file separately completed three methods, eleven simulated
controls and two genuine Windows cases. Its callback-exception case observed
direct-child termination through a retained handle and returned no primitive
native result; no exception-path Job-closure or descendant-reaping observation
was manufactured. Native POSIX lifecycle cases, Julia and actual data were not
executed by these checks.

Current source includes the owner-port/load-closure correction, the independently
reviewed repeated-TERM protection and parent deadline correction, and explicit
mandatory engineering gates in both CI workflows. Full unfiltered package tests,
complete experiments, canonical harness, strict docs, containers, all platforms
and meaningful full-size32 resource qualification remain required. The new
Linux development workflow is exploratory and grants no source/scientific or
actual-data authority. All scientific performance and paper verdicts remain open.

### Superlearner annual schema: independent controls written, not executed

`test/paper_source_schemas_tests.jl` is a mandatory full-suite include. Literal
expectations cover all six historical aliases, canonical and mixed schemas,
physical column order, preserved unique extras, missing bounds/comparators,
raw duplicates, canonical/legacy collisions with equal and unequal payloads,
LF/CRLF input, malformed quoting, frame/buffer/type/bit identity, all twelve
2014:2025 raw references, late raw/header failures, and post-plan raw mutation.
No real annual observations or fitted outputs are used. No tolerance or existing
test is weakened. The separate actual-parent preflight regression is outside
package CI until explicitly executed and recorded; package success cannot be
used to claim that parent integration passed.

Local Julia execution remains withheld below the 8 GiB available-RAM floor.
Required verification includes the new narrow controls, the actual-parent test,
unfiltered `Pkg.test()`, complete experiments and the development harness, then
restoration of the original pinned annual payloads and honest regeneration.
Static review alone does not qualify any new result, figure, paper or archive.

`test/jsoc_time_tests.jl` is also a mandatory include. Its UTC expectations are
literal IERS-derived dates, including before/after all supported leap transitions,
explicit leap rejection, strict label framing, table coverage and lower/upper
flare-label boundaries. These tests are written and source-reviewed, not executed.
Neither helper test suite establishes historical SHARP feature availability.

The observer successor plans 93 literal rows across six methods, preserving the
original 85 rows/five method bodies. Its Linux retry and expected-negative clock
controls have received static review only. The macOS per-launch identity repair
is also unexecuted. Its separately planned anchor controls, genuine native runs,
current-source pin cascade and full package/platform qualification are pending.
The running development CI is bound to the earlier published `acf5404` source;
it cannot qualify subsequent working-tree edits documented here.

### Current Windows regression results and retained CI failures, 10 November 2026

The previous development CI is now terminal: both Julia 1.12.6 and 1.13.1 failed
the canonical audit. Retained package logs independently identify the same
eight historical owner-subject failures; retained experiment logs identify the
type-generation-loop documentation error. The historical-subject repairs keep
the original mathematical/event oracles and all existing assertions intact.
The generated-type documentation repair still needs native Julia verification.

The current registered V3 controller passed 93 literal rows/six methods on
Windows, and the separate anchor controller passed 72 rows/three methods.
Independent readback reconciled raw summaries, source pins, actual launch and
wait PIDs, untimed native exit zero and closed Windows Job boundaries. Neither
run launched native POSIX cases, Julia or actual-data fitting. The anchor suite
requires 16 native Darwin cases, including historical and cleanup negatives;
these have not yet passed on the current source.

The file-based portable capture suite passed all 35 methods with no failures
or errors (`Ran 35 tests in 49.396s`, raw SHA256 `46f219c0`). The reviewed file-based
port's 34 method bodies remain unchanged by the added guard regression, which calls the real pinned owner,
changes only a temporary helper after native return and requires rejection
while preserving the identical native receipt and repository helper bytes.
The outer actual PID was 16112, native exit zero, untimed, with a reaped leader
and closed Job boundary. A separate post-exit observation read the complete
terminal and raw evidence within the original 960-second envelope. The
temporary outer actor lacks general prelaunch remaining-budget and post-output
clock guards; the timely observation bounds this actual run, and does not
qualify that actor for arbitrary delayed preflight.

Fresh current-source matched342 owner and lifecycle checks passed eleven and
three methods respectively; independent reconciliation also verifies eleven
simulated lifecycle controls and two genuine Windows cases. The candidate17
attempt failed its 512 MiB physical-memory admission before output creation or
native launch. Available-memory admission is unchanged. After recovery, its
seventeen methods passed; an external-checker CRLF matching defect was retained
as a failed wrapper attempt and corrected before a fresh successful run.

The original six logical platform/runtime names are preserved while the two
macOS jobs explicitly use the 14 GB Intel runner. The default 7 GB ARM runner
cannot satisfy the existing 8 GiB available-memory floor. The compatibility
oracle now requires the exact runner mapping and rejects both a single-Ubuntu
mapping and a return to the undersized default runner. These new Julia wiring
assertions and hosted hardware admission have not yet executed.
Full package, experiments, canonical harness, strict docs, containers,
native platform/resource checks, scientific comparisons and paper regeneration
remain required on the final combined committed source.

### SourceQ/interval fixed51 control registration (written, unexecuted)

Added one mandatory package wrapper for the unchanged seven independent CLIs:
materializer24, interval-worker10, canonical-boundary3, real copy-boundary2,
completion-publication5, evidence-gap5 and lifecycle-event2. Their frozen
expectations and all51 method bodies are preserved. The controller requires
native0, untimed direct-child waits and observed ownership boundaries, exact
unittest counts/unique names and zero failures/errors/skips, source equality,
false qualification flags and per-case raw/RESULT hashes. Failures retain logs
under matched342-sourceq-interval-* outside the checkout. Per-stage120s and
aggregate900s deadlines retain existing owner cleanup; the Julia watchdog is930s.

The newly registered path has not run. No new assertion total, platform success,
SourceQ, native macOS qualification, Julia execution or scientific result is
claimed. Full unfiltered Pkg.test(), complete examples, canonical audit, docs and
required current-source CI remain pending for this integration.

### Superseding current86 and immutable historical51 verification (2026-11-17)

The earlier written-only registration is replaced by mandatory separate package
invocations of historical7/51 and current9/86 controllers. Both Python controllers
passed on Windows, including the historical capsule at its final package layout.
Current native7 routing/hosted-step probes passed12 methods and exact original
R11 data/source joins. All current86 methods and all historical51 methods passed
with zero failures/errors/skips and genuine native0/reaping/closed-boundary stage
receipts. Counts belong to these separate scopes and are not a scientific score.

Before implementation, current identity23 reproduced the missing-stage/diagnostic
coverage. Its first implementation rerun found one mixed-version error-priority
mismatch; resolving the proof tuple before source joins fixed it without changing
frozen tests. The subsequent23+2 target suites passed. Native7 then reproduced
its absent shared API before implementation and passed12 after integration.
Three isolated code mutations were killed by intended native7 assertions; the
unmutated isolated closure passed first, with no errors/skips in mutant runs.

Current controller900s/stage120s/cleanup20s/postcheck5s and package watchdog930s
are unchanged per invocation. Original owner, state, literal, native, protocol and
performance gates remain mandatory. The new Julia package wrapper, full package,
experiments, harness, hosted platform suite and genuine SourceQ/resource/permit
are pending; no new scientific or whole-software qualification is claimed.

### Held Darwin observer transition (2026-11-17)

Native macOS run 43987141823 failed two launch-anchor cases before the test
Popen factory returned: signal-9 exit and transient-stop completion both
encountered getter `ESRCH` after a held live identity. The missing BSD status
at the failing getter was not recorded; the signal-9 cleanup independently
observed the matching zombie. The failure artifacts remain preserved.

An independently frozen 25-row, three-method regression reproduced both
getter failures against the original observer. That original suite exited 1
with 19 failed subtests, including stricter rejection call-trace expectations.
The corrected observer passed all 25 rows with native Windows exit 0 and an
observed closed Job. These are simulated metadata controls, with no Darwin
process observations or scientific qualification. The registered Windows V3
controller passed its original eight methods and 113 rows plus the three new
methods and 25 rows. The registered anchor controller passed all three methods
and 72 rows. The initial integrated attempt retained one failure because the
patch changed an existing zombie error string; the original string was restored
without changing its assertion, and both controllers then passed. Package
wrapper execution, real macOS verification and final full CI remain pending.

Subsequently, committed source `4977843` passed native workflow 43997952642 on
macOS, Windows and Linux. All seven archives and 1,033 members were retained
and independently reconciled. Mac V3 passed 21 current cases and three
historical negatives; the anchor suite passed 12 current, three historical
and one cleanup-negative outcome. Both formerly failing role-0 cases have
positive Popen, callback, wait and closure evidence. The observer's internal
recovery reads were not traced, so execution of that particular branch is
not asserted. Full package and scientific qualification remain separate.

### Julia parser failure and strict syntax gate (2026-11-17)

On source `880cc1a`, Ubuntu Julia 1.13.1 passed all 250 acyclic B-source
assertions, confirming that the fixture-directory correction reached the full
handoff. Parsing then failed at auditor line 260 on `>0.||return`; line 269
contained the same ambiguous form before `break`. Both conditions are repaired
with explicit `0.0 ||`. The original harness had incorrectly reported the
auditor as parseable because it did not inspect returned parser error nodes.

The new independent syntax tests preserve 23 frozen facts: 23 assertions on
1.13.1, and 21 assertions plus two explicitly unasserted old-form
classifications on 1.12.6. They cover deep error nodes, incomplete syntax,
valid Unicode and comments, non-evaluation, real CLI exits and the original
false-positive command. A dispatch-only test-driver correction preserves all
expectations while calling helper methods in their latest definition world.

Source reviews, exact inverses, Bash syntax and canonical/mirror architecture
checks have passed. Julia execution is pending on both supplemental runtimes;
local Julia was not launched below the memory admission floor. Full unfiltered
package tests, experiments, canonical audit, documentation, deployment images
and platform/resource gates remain required for the new combined source.

## Portable syntax registration verification status (2026-11-17)

The intermediate private parser repair has an actual successful 1,063-file source proof covering 3,215 Git command records, with no source drift and a native exit of zero. Both registered Windows engineering controllers also completed successfully against those exact source bytes. These observations do not constitute Julia execution or whole-package qualification.

A subsequent static review confirmed a new exact-version barrier in ordinary package registration. The follow-up adds 21 always-on portable contracts and keeps the original independent frozen test and oracle unchanged, additionally running that suite on the two pinned runtimes. A separate supplemental workflow process exercises both paths under each pinned runtime. The portable C05 case permits either a thrown parser error or an error-bearing returned tree; it still requires the strict checker to reject malformed text. Candidate source is never evaluated.

The portable registration, additional workflow step and new oracle have not yet been executed in Julia. Available local physical memory remains below the 8 GiB launch requirement. Remote two-version syntax and registration execution, the final complete CI matrix, unfiltered Pkg.test(), experiments, and the canonical development harness remain required. No source, software or scientific qualification is granted here, and main has not been promoted.

## Workflow-contract correction evidence (2026-11-17)

The authenticated log for full CI run 44022564009, job 133835192472, reports one failure among the original 12 methods: the workflow prefix hash differs from its frozen oracle. The exact source-byte reversal confirms that the newly added step-local precompile setting is the missing approved extension. No generated full-size workload evidence was produced by that failed preflight, and that run is ineligible for qualification.

The correction preserves workflow_extensions_v1.json, both original workflow hash constants and the original mutation dictionary. The new independently frozen oracle records the one allowed setup extension, 21 span-corruption cases and six non-bytes input cases. The first additive test fixture failed before these checks because it included later jobs in the canonical scope; the corrected fixture isolates the canonical job. The successful rerun completed 14 methods in a genuine native process (PID 4740, exit zero), with source pre/post equality and the Windows Job boundary closed. Raw output SHA256: 0df975b0a9e4c49036820282838ab947d48d2f5ce4dda028ef6ff6ef74ad6920.

Remote execution of the updated fast workflow, final-source full CI, unfiltered package tests, experiments and the canonical harness remain required. The earlier R11 fast syntax/native jobs passed, but they do not replace those checks or qualify this follow-up. No source, software or scientific qualification is granted here.


### Combined SourceQ and CI verification status (2026-11-17)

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

## Essential suite verification (2026-11-17)

Removed duplicate certification/orchestration execution while retaining direct
numerical, causal, fitting, serialization and dashboard regressions. The interval
suite uses Brownian/OU closed forms, an independently manufactured two-gain fit,
label embargo boundaries and streamed/chunked replay comparisons. Independent
source review confirmed its API calls and 120 eligible training origins.

The three process checks passed locally on Windows; dashboard frontend tests
passed 17/17. Literal include references and shell syntax were checked. Julia
Pkg.test, examples and strict docs execution on this trimmed source remain
pending hosted CI because local available physical memory is below 8 GiB.
Earlier CI results on 70ee527 do not validate this later test cleanup.

### Follow-up removal verification (2026-11-18)

Authenticated CI run 44114671729 reported two failures in test_compat.jl on Linux
and Windows Julia 1.13.1: a CI command-count assertion and a YAML-layout predicate.
Both checked retired workflow structure. Its package summary contained no errors.
Strict documentation builds passed on both Julia versions. These results do not
validate the later direct suites after that failed include. Removed the complete
metadata suite and redundant launcher/worker machinery under the user's explicit
essential-tests-only instruction. A fresh complete package/examples CI run is
required before main is updated.
The follow-up also removes frozen A187 implementation copies, source-byte guard
mutation workers and duplicated frontend execution inside Pkg.test. The bridge
still checks independent OU values, causal timestamps, ownership, resumed replay
and value-copy isolation. Dashboard tests retain real API, alert, stale-data,
concurrency, XSS and rendering behavior; source-layout and README/Docker scans
are removed. The CLI suite is 88 lines of isolated help/error/config/status and
stale-PID behavior, with no monitor/dashboard launches. Local Bash syntax,
help, malformed/CRLF config and unknown-command checks passed. Windows status
needs the Julia identity helper and is assigned to hosted CI; local Julia
execution remains blocked by the 8 GiB available-memory requirement.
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

### Verified essential cleanup and remaining transport work (2026-11-18)

Commit 19e843f0b7c9c4424cc845a0def4b17d1dbad2ad passed all seven jobs in
[CI run 44176624998](https://github.com/jake-w-liu/SolarSINDy.jl/actions/runs/44176624998):
full Pkg.test and examples on Windows, Ubuntu and macOS with Julia 1.12.6 and
1.13.1, strict documentation on both versions, and the frontend checks. The
verified commit was fast-forwarded to main; all redundant remote branches were
removed and the independent user checkout is clean and current.

The earlier blanket 8 GiB restriction on all local Julia commands was incorrect.
That admission requirement belongs to the designated large experiment runners.
Lightweight parsing ran on both Julia versions, and native network/app checks
now execute with package images and module caches disabled. Windows security
policy remains unchanged.

The follow-up removes four remaining method/source censuses and
oversized duplicate coverage toys. Small boundary/value tests and independent
scientific oracles remain. The HTTP 2 migration requires separate verification;
19e843f CI does not validate it. An isolated HTTP 2 HTTPS smoke passed, while
focused migration checks exposed TLS client configuration, String fixture body
handling and a renamed bind-error type. Those compatibility changes require
rerun focused checks and full CI before promotion. The corrected native app
suite passed all 1535 assertions in 197.78 seconds. The TLS, realtime monitor,
live verification and receipt checks passed all 1409 assertions in 377.63
seconds. Both used Julia 1.12.6, disabled module/package-image caches and closed
their owned process boundaries. All 30 changed Julia files passed strict
syntax parsing on both supported versions; Bash syntax and whitespace passed.
The collector and final numerical cleanup run completed with285488 passes,
zero failures, two errors and one named optional-artifact check marked broken.
Both errors exposed the same native Windows dependency on an absent awk tool.
Streamed Julia extraction replaces that shell step. Its complete existing data
pipeline suite then passed184/184 in147.56 seconds, including exact CSV bytes
with an empty PATH and cache-preserving failure paths. Both changed Julia files
strictly parse on both supported versions. Full package/examples/docs
qualification on the follow-up remains pending.
No new scientific results,
dashboard health or predictive superiority are claimed by this verification.

The subsequent full run44203670227 failed while loading the readiness audit:
it retained a MbedTLS import outside the originally migrated source/example
directories. Windows1.12.6 reported263164 passes and Ubuntu1.12.6 reported263203
passes, each with zero failed assertions, one import error and five named
optional-artifact checks marked broken. The import and obsolete TLS selector
are removed, retaining connection/read deadlines, default retries and status
handling. Its complete existing native self-test passed54/54 in224.87seconds.
All tracked Julia/TOML files were searched for the retired dependency/API;
full matrix qualification is required again on the corrected commit.
