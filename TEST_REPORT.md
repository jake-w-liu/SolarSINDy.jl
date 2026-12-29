# Tests of the package

This record says what the tests compare with and what was run. Records about parts that no longer exist are in the history of the
repository, up to commit `9b35acb`.

## How the tests run

`Pkg.test()` runs every file named in `test/runtests.jl` in a module of its own. It shares the files out to several processes with
one thread each, prints one line for every file, and shows the complete output of every file that failed. Single files are named
with `Pkg.test(test_args=["test_tables.jl"])`. The tests of the dashboard belong to the list, and its page needs `node`. No test
needs Python or the network.

A few comparisons need tables that are generated locally and not kept in the repository. The end of a run names every absent
table, and `SOLARSINDY_REQUIRE_LOCAL_ARTIFACTS=1` makes the run fail when one is absent.

## Julia 1.13.5 and present dependencies (27 December 2026)

All 86 test files pass with Julia 1.13.5 on Linux and on Windows.

| Run | Result | Time |
|---|---|---|
| Linux, five processes | 86 of 86 files | 7 min 51 s |
| Linux with bounds checks, four processes | 86 of 86 files | 10 min 22 s |
| Windows, three processes | 86 of 86 files | 9 min 33 s |
| Page of the dashboard with node | 17 of 17 tests | |
| Manual with Documenter 1.20 | no warning | 33 s |

These runs shared the computer with other jobs. On an idle computer a run with five processes took 5 min 9 s. The first run on Windows had found that a table
could not be rewritten directly after it was read. The table reader is repaired, and a new test covers it.

The old and the new code were also compared with each other. The old code ran with Julia 1.12.6 and the former libraries.

| Compared | Result |
|---|---|
| Live record with 5,696 rows and 457 evidence records, read, checked, cut, extended and written | the same bytes |
| 468 live forecasts of October and November 2026, four from each of 117 issues, computed again from their stored inputs | equal within 4 × 10⁻¹⁴ nT |
| Forecasts of the six served tree models for 49,200 rows | the same bits |
| 670 tables of this project, read with the old and the new library | the same content, except in two tables with rows of different length, and except that a month such as `2017-01` is now text and no longer a date |
| 14 kinds of damaged tables | the three kinds that the new library would accept are refused |
| Comparison for the paper on coronal mass ejections, from 980 original files | the same bytes |
| The figures of the published paper, drawn again from its tables with the new plotting library | drawn without an error, two of them inspected |

## Storm odds of coronal mass ejections (26 December 2026)

`test_cme_storm_odds.jl`, `test_cme_live_inputs.jl` and `test_cme_repairs.jl` need no network. Their
expected values come from four sources:

- calculations by hand with 24 digits, made without this program;
- 41 real forecasts that the Python programs of the fit had computed;
- recorded answers of the NOAA Space Weather Prediction Center and of the World Data Center for Geomagnetism in
  Kyoto, with values that were read from them by hand;
- statements that hold for any parameters, such as the order and the limits of the chances, and the
  rule that later information never changes a forecast.

The Julia checks in `research/cme_storm_odds/test_odds.jl` cover time boundaries, damaged input,
the censored likelihood and its gradient, paired comparisons, constant regression inputs and
service replay. The tests in `test_compare.jl` verify the labels and cutoff of archived controls.

The original `research/cme_storm_odds/test_chain.py` tests the earlier fit. It needs numpy, scipy and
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

## Present storm level from magnetic observatories (27 December 2026)

`test_dst_now.jl` needs no network. An artificial ring current that is known at every minute gives most of the expected values, and the others come
from calculations by hand. One recorded storm issue is compared with a separate program in Python.
The faults of a station begin 1 to 28 minutes before the end of the data, or during a gap, or before the quick-look feed fell silent. Shocks that move
all stations, but not equally far, must not make a station suspicious. Three or four of seven stations with the same fault must not outvote a
quick-look value that the others confirm, and a station is used again as soon as a later value confirms it.

Forty-seven mistakes were planted in the rules against faults, one at a time. The tests notice each of them.

## Storm forecaster (27 December 2026)

| Tests | What they check | Where the expected values come from |
|---|---|---|
| `test/test_storm_forecaster.jl` | storm equation, inputs, zero level, ranges, chances, trees, sensor checks, choice between spacecraft, damaged model files | closed solutions, calculations by hand, a wind that follows an exact law, and the same forecast with the spacecraft in another order |
| `research/storm_forecaster/test/test_research.jl`, `test_research.py`, `test_baseline.py` | the training programs: calendar groups, hours that a run must not use, damaged files | calculations by hand |
| `research/storm_forecaster/test/test_ingest.jl` and `test_native.jl` | wind dates, flags, time windows, fits, scoring and damaged data | known records and calculations by hand |
| `research/storm_forecaster/test/synthetic/pipeline.jl` and its shell launcher | complete Julia training on invented data, resuming, packaging and replay | compare the trained and served forecasts and reject tampered checkpoints |

The storm equation agrees with its closed solution for constant driving, and within 0.6% with a Runge-Kutta solution in fine steps. Artificial storms down to
-1,600 nT, impossible numbers and gaps give finite forecasts. A stronger southward field never gives a storm that is weaker by more than 1 nT.

**Tolerances.** The trees use inputs with 32 bits, so stored values agree to 1e-4. The comparison with the training program allows 0.001 nT. A rounded input can
lie on the other side of a threshold of a tree. The program proves for each larger difference that this is its reason.

Eighty-four mistakes were planted in the module, one at a time. The tests notice each of them.

`test/test_stored_storm.jl` checks the model manifest and repeats nine forecasts from 13 to 16 April 2015 against the training program.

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
