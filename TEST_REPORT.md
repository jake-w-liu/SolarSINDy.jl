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

`test_reference.jl` repeats the 37 checks of the original fit in Julia. A second program, written for
this check, repeated the fit from the same tables. Its parameters agree with the served ones within
0.0011 of their standard errors.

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
| `research/storm_forecaster/test/test_research.jl` | the training tables: no later values, hours that a run must not use, damaged files | calculations by hand |
| `research/storm_forecaster/test/test_ingest.jl` and `test_native.jl` | wind dates, flags, time windows, fits, scoring and damaged data | known records and calculations by hand |
| `research/storm_forecaster/test/synthetic/pipeline.jl` | complete training on invented data, resuming, packaging and replay | compare the trained and served forecasts and reject tampered checkpoints |

The storm equation agrees with its closed solution for constant driving, and within 0.6% with a Runge-Kutta solution in fine steps. Artificial storms down to
-1,600 nT, impossible numbers and gaps give finite forecasts. A stronger southward field never gives a storm that is weaker by more than 1 nT.

**Tolerances.** The trees use inputs with 32 bits, so stored values agree to 1e-4. The comparison with the training program allows 0.001 nT. A rounded input can
lie on the other side of a threshold of a tree. The program proves for each larger difference that this is its reason.

Eighty-four mistakes were planted in the module, one at a time. The tests notice each of them.

`test/test_stored_storm.jl` checks the model manifest and repeats nine forecasts from 13 to 16 April 2015 against the training program.

## Storm forecast service (27 December 2026)

| Test file | What it checks | Where the expected values come from |
|---|---|---|
| `app/test/storm_service/` | the whole five-minute cycle without a network, in six files that run side by side | an invented solar wind and ground field with a known Dst, and every kind of failing source |
| `app/test/test_storm.jl` | page data, alert level and messages | products with a known content and age |

The service sets cover these situations: one source after another fails; all data stop; the ground stations fall silent during a storm;
a spacecraft comes back after weeks; a spacecraft shows a turned field; a station jumps; all stations of one provider jump; the quick-look values move to
another level; the feed of a station or of a spacecraft hangs and repeats its last value; a daily file holds fill values in records that are marked as good; one list of
the CME catalogue cannot be read when a month begins; the computer's clock runs ahead, falls behind or is set back; the service restarts after a pause; a file is damaged; a second service
is started in the same folder.

The command `bin/solarsindy` starts, stops, restarts, follows and reports the storm service with the same functions as the monitor and the dashboard.
`test/test_cli_smoke.jl` covers this third target: the identity of its start file, the refusal to start twice, the status codes with one, two and three
running processes, and a foreign process under its number. macOS was not available for these checks.

**Planted mistakes.** To see whether the tests notice real errors, single mistakes were written into copies of the sources, and the tests ran on each copy.
The unmodified controls passed 227 of 227 checks. Each of the 44 changes below caused its assigned test to fail.
The test for a missing outlook record failed when it tried to read that record. The other 43 changes produced failed assertions.

| File | Trial | Fault introduced | Outcome |
|---|---|---|---|
| `LiveInputs.jl` | t37 | the reader of the feed takes the mean of the strengths | Detected |
| `noaa_feed.jl` | n34 | good records in the daily files of ACE left out | Detected |
| `cycle.jl` | t01 | a start value kept for a hundred days | Detected |
| `cycle.jl` | t02 | the storm level does not count for the six-hour rule | Detected |
| `cycle.jl` | t03 | the field at L1 does not count for the six-hour rule | Detected |
| `cycle.jl` | t05 | the index of an old start value counts as known until now | Detected |
| `cycle.jl` | t06 | an old start value replaces a later final quick-look value of its hour | Detected |
| `cycle.jl` | t07 | the error of the start value does not widen the ranges | Detected |
| `cycle.jl` | t08 | a start value from the future is used after the clock was set back | Detected |
| `cycle.jl` | t09 | the scales of the sensors are ignored | Detected |
| `cycle.jl` | t10 | after an installation the other spacecraft count as newcomers | Detected |
| `cycle.jl` | t11 | contradicting fields of two spacecraft are not reported | Detected |
| `cycle.jl` | t15 | values of the past judged with the hour after them | Detected |
| `cycle.jl` | t16 | the field of ACE turned the wrong way | Detected |
| `cycle.jl` | t21 | days filled from daily files count as collected | Detected |
| `feeds.jl` | t17 | no latitude before the first known position | Detected |
| `feeds.jl` | t18 | the longitude taken for the latitude | Detected |
| `feeds.jl` | t20 | a daily file takes the mark of collected minutes | Detected |
| `feeds.jl` | t22 | latitude missing after the last known position | Detected |
| `feeds.jl` | t23 | fill values taken for measurements | Detected |
| `ground.jl` | t12 | speed scale missing for the ground limits | Detected |
| `ground.jl` | t13 | a silent spacecraft keeps its place for the ground limits | Detected |
| `ground.jl` | t24 | the limits for data that stand still exchanged between the regions | Detected |
| `ground.jl` | t25 | raw data not asked for while the adjusted ones hang | Detected |
| `ground.jl` | t26 | hanging data stay in use | Detected |
| `ground.jl` | t27 | the forecast begins at the newest hanging minute | Detected |
| `ground.jl` | t28 | minutes that stand still count as measured | Detected |
| `ground.jl` | t29 | hanging spacecraft data used for the ground limits | Detected |
| `ground.jl` | t30 | the temperature scale is ignored for the ground limits | Detected |
| `ground.jl` | t31 | no remark on gaps in the wind | Detected |
| `ground.jl` | t32 | no remark on a missing speed | Detected |
| `ground.jl` | t33 | no remark on data that stand still | Detected |
| `outlook.jl` | t34 | the outlook takes the mean of the strengths of single minutes | Detected |
| `outlook.jl` | t35 | a list that was unreadable at the first outlook of a month is never written in full | Detected |
| `outlook.jl` | t36 | the state behind an outlook is not kept | Detected |
| `products.jl` | s09 | no remark on old plasma data | Detected |
| `products.jl` | t04 | an old start value is shown as a present one | Detected |
| `products.jl` | t14 | no remark on an old magnetic field | Detected |
| `service.jl` | s18 | the learned widths of the ranges are never used | Detected |
| `service.jl` | s20 | start values of a pause never filled in | Detected |
| `service.jl` | s24 | alert held one hour longer and stamped one hour late | Detected |
| `service.jl` | t19 | positions forgotten at a restart | Detected |
| `stores.jl` | s15 | files written in place, a reader can see a half | Detected |
| `verification.jl` | s04 | preliminary quick-look values used like final ones | Detected |

The invented feeds carry a small ripple, because repeated values count as a hanging sensor. Expected levels therefore have a tolerance of 1 to 5 nT, and the planted mistakes change them by more.

**Scope.** The tests use invented answers. Live downloads and forecasts of the reserved years are checked separately.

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
