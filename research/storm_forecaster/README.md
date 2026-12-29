# Training and tests of the storm forecaster

These programs train and test the model of the storm forecaster. A forecast does not need them. They use the same module as a live
forecast (`src/storm_forecaster`), so a forecast in a test and a forecast in operation come from the same code. After a change to the
tables or to the choice of the training rows, the fits and scores that depend on them have to be made again.

## Development and evaluation

Development ends on 31 December 2019 UTC. The default training and scoring paths stop there, including the last clock
hour needed by the seven-hour target. The between-hour target can use one additional clock hour for interpolation.
Later rows keep their identifiers but have no computed targets in development tables. Keep
`STORM_ALLOW_POST2019` unset while the later assessment remains sealed. The value `1` is reserved for an explicitly
released assessment. The plan for a test and all code changes must be recorded before release.
`HOLD_SCORES=1` independently suppresses training error reports on test rows and blocks the score programs.
It does not release any year.

Use fresh table and run folders after changes to data, code, release scope, row metadata, or splits. Restarting a run
can reuse completed files. The files `wind_last_hour.txt` and `targets_last_hour.txt` identify the data scope,
and `wind_bin.i64` locates the last measured field bin of each wind continuation. Old tables lack these records.
Generate the hourly estimates and the row estimates together. The row estimates have two companions: `start_rows.i64` holds the time of issue
and the delay of each row, and `start_late.f32` holds the estimates of the hours for which the quick-look values had not arrived yet. All three files belong together. The optional `STORM_ANY_START_ROWS=1` is limited to the preliminary
`wind` and `targets` stages, which do not depend on station estimates. The main tables and references always check
the exact correspondence of the estimates.

## What is needed

- Julia with the environment of this package. Use a POSIX system supporting Python process forks for training.
- Python 3.14 with the packages in `requirements.txt`. From this directory run `python3 -m pip install -r requirements.txt` in a virtual environment.
- 16 GB of memory, about 10 GB of disk space for the data and 1.2 GB for every run. One complete run takes between one and two hours
  on a laptop with eight processors.

The programs work in one folder, which `STORM_HOME` names (default: the present folder).

| Setting | Default | Content |
|---|---|---|
| `STORM_HOME` | present folder | everything below |
| `STORM_ARCHIVE` | `$STORM_HOME/omni` | OMNI files `omni_5minYYYY.asc` from 1995 on and `omni2_all_years.dat` |
| `STORM_ARCHIVE_STORE` | `$STORM_HOME/archive` | the same data on the time axis of their measurement (made at the first use) |
| `STORM_REALTIME_STORE` | `$STORM_HOME/realtime` | real-time wind and start values, as they were received |
| `STORM_SHOWN_STORE` | `$STORM_HOME/shown` | hourly Dst in the versions that were shown in real time |
| `STORM_TABLE` | `$STORM_HOME/table/` | inputs and targets of all rows |
| `STORM_OLD` | `$STORM_HOME/present.pkl` | stored forecasts of the hourly mixture, for `score.py` |
| `PYTHON`, `JULIA`, `JL_THREADS`, `WORKERS` | `python3`, `julia`, 4, 4 | programs and number of processors |

## Data

| Data | Source |
|---|---|
| Solar wind and SYM-H every five minutes, hourly solar wind and Dst | OMNI, <https://spdf.gsfc.nasa.gov/pub/data/omni/> |
| Wind of ACE as it was received in real time, one-minute values from August 2001 | <https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily/> |
| Predicted positions of ACE, one file for each month, `YYYYMM_ace_loc_1h.txt` | <https://sohoftp.nascom.nasa.gov/sdb/goes/ace/monthly/> |
| Wind of DSCOVR (August 2016 to June 2026) and SOLAR-1 (from June 2026) as it was received, one-minute values | <https://archive.data.noaa.gov/satellite-spaceweather/>, products `m1m`, `f1m`, `mag-l3`, `swips-l3` and `swips-l2` |
| Minutes of seven magnetic stations and the index Dst4 | USGS Geomagnetism Program, INTERMAGNET, World Data Center for Geomagnetism in Kyoto |
| Dst that was computed later, one line `2004-01-01T00:29:30Z,-31,10` for each hour | World Data Center for Geomagnetism in Kyoto |
| Zero level of the Dst that was shown in real time: `ql_offset.csv`, `ql_jump.csv` | this folder, February 2011 to November 2026 |

The page on the storm forecaster in the manual states the conditions of use of these data.

## Order of the steps

1. `ace_minutes.py DAILY_FOLDER MINUTES/ACE` and `l1_minutes.py DSCOVR|SOLAR1 FILES MINUTES/NAME` read the files of the spacecraft, and
   `ace_latitude.py LOCATIONS MINUTES/ACE` reads the positions of ACE. `realtime.jl MINUTES OUT` then makes one record of them, with the sensor checks and the merging rules of the live service. It corrects the
   direction of ACE's field; its head explains why.
2. `shown_dst.py KYOTO_FILE LEVEL_FOLDER OUT` writes the hourly Dst as users saw it in real time. The program explains how the zero level of these
   values differs from that of the later ones.
3. `start_values.py STATE_DATA OUT` collects the station minutes. `start_values.jl hours|rows DSTNOW_FOLDER MINUTES OUT` then computes
   the start value that a user would have had at each time of issue since February 2012. For rows in which the quick-look values are late, it also
   computes the estimates that the service would have made at the end of each hour in between, because the service keeps and uses them.
4. `build_table.jl wind OUT` writes the inputs and targets of the wind models, `build_table.jl targets OUT` the times of issue and the outcomes. All
   runs share these tables.
5. Every run has a folder `runs/NAME` with a file `split.json` that names its hours, counted from 1 January 1995:

   ```json
   {"train": [720, 166368], "test": [166560, 219143]}
   ```

   Training bounds describe issue anchors. There must be at least 168 complete hours between the last training
   target and the first test anchor. The test end bounds the last contributing clock hour. For a storm holdout, use the
   same bounds in both fields and add exactly one criterion, such as `"leave_out": -200` for Dst or
   `"leave_out_wind": 10` for V·B in mV/m. Test rows include the three days on each side of a selected hour.
   An empty holdout fails. Training also excludes any forecast that would use an outcome hour of a held-out row.
6. `chain.sh NAME FIRST LAST` makes the complete training on the hours from FIRST to LAST. Run it from a dedicated data directory, or set `STORM_HOME`. Use one new run folder with
   only `split.json`. Set `PYTHON` and `JULIA` to interpreter paths if needed. The launcher records SHA-256 hashes
   of the split, data tables, station and delay files, sources and outputs in `.completed.json`. It records each step
   only after the program exits successfully and writes all required files. A second invocation checks these records
   before resuming. Changed or unrecorded files require a fresh run folder. A crash can leave `.chain.lock`.
   Verify that the previous job has stopped before recovering. Keep old outputs separate from the new folder.

   | Step | Program | Result in the run folder |
   |---|---|---|
   | hours and outcomes left out | `train.py split` | `left_out.u8`, `left_out_targets.u8` |
   | coefficients of the storm equation | `fit_equation.jl` | `equation` |
   | wind that follows the newest measurement | `train.py wind` | `wind.trees`, `driver.f32` |
   | pressure in the same hours | `train.py pressure` | `pressure.trees`, `pressure.f32` |
   | spread of the wind around this prediction | `train.py spread` | `wind_spread.txt` |
   | equation runs and inputs of the corrections | `build_table.jl main` | `inputs.f32`, `base.f32`, `spread.f32`, `second.f32`, `level.f32` |
   | corrections of the equation | `train.py mean` | `mean.f32`, `corrections.trees` |
   | share of the second equation in deep storms | `train.py share` | `second_opinion.txt`, `final.f32` |
   | ranges and odds | `train.py range` | `range.npz`, `range.trees` |
   | published equations on the same rows | `references.jl` | `references.f32` |

   Calendar groups use UTC years. A training label must fit inside its group, including any extra clock hour.
   The wind, pressure, correction and range trees omit the group they predict for training diagnostics.
   The storm equation, wind spread and range calibration use the training period as a whole. Training scores
   therefore describe individual fitting stages and cannot establish independent performance of the full model.
7. `train.py package runs/NAME MODEL_FOLDER IDENTITY` writes the files that the service loads. IDENTITY is the name of the model that
   appears in every product.

## Checks

| Program | Question |
|---|---|
| `check_package.jl RUN MODEL_FOLDER` | Does Julia give the same forecasts as the training program? In 4,000 rows none may differ by more than 0.001 nT, unless an input lies within one rounding step of a threshold of a tree; the program then repeats the forecast with the rounded numbers of the training program and demands agreement. |
| `score.py FIRST_YEAR LAST_YEAR RUN…` | How good are the forecasts against the older method, persistence and published equations? |
| `score_training.py RUN` | What do the training diagnostics show for the component models? |
| `score_unseen.py RUN` | How good are they in storms that the run has never seen? |
| `score_lost.py FIRST_YEAR LAST_YEAR RUN…` | How good are they between the full hours and with lost data? |
| `old_storms.jl MODEL_FOLDER HOURLY_FILE` | How good are they in the storms before 1995? |
| `check_months.py RUN` | Do the 90% ranges hold in every month? |
| `watch_rates.py FIRST_YEAR LAST_YEAR RUN` | How often do alert levels and watches occur, and how often does the storm follow? |
| `extremes.jl MODEL_FOLDER` | What happens with wind stronger than ever measured and with impossible values? |
| `wrong_level.jl RUN MODEL_FOLDER FIRST_YEAR LAST_YEAR` | What happens when the zero level of the shown Dst is wrong for weeks? |
| `size_of_errors.py RUN…` | Does the expected size of the error agree with the errors? |
| `fallback_errors.py RUN` | How large are the errors of the equation without trees? |
| `later_wind.py` | How does the wind go on after strong driving? Its table gives the two time constants with which old wind returns to ordinary values. |

These checks use synthetic data and take about a minute from the package root.

```bash
julia --project=. --check-bounds=yes research/storm_forecaster/test/test_research.jl
python3 -m unittest discover -s research/storm_forecaster/test -p 'test*.py'
```

`test/synthetic/pipeline.sh research/storm_forecaster NEW_FOLDER` runs the complete training on a small invented data set and compares
the forecasts of Julia and Python at the end. It takes about ten minutes.

`collect_present.py RUNS OUT` reads hourly mixture forecasts under
`RUNS/A/operational/superlearner_rolling/` and the corresponding `C` folder. It writes `OUT` and `OUT.last_hour`.
Set `STORM_OLD` to that output file and keep its time record alongside it. The default comparison covers 2014–2019.
A released run reads through 2025 unless `STORM_BASELINE_LAST_YEAR` specifies another year. The same input layout
and both baseline variants are required in every year. A separate 2026 forecast file needs a verified conversion
before it can be used.

`score.py` reports full-hour coverage with the slow correction using only outcomes available at that issue.
The odds and ranked probability scores use fixed model distributions. If a probability tie prevents a strict threshold
from matching the reference false-alarm count, the warning comparison cannot pass. `VIEW=1` before
`score.py`, `score_training.py`, `score_lost.py` and `watch_rates.py` selects the wind as it was received in real time.

## Development trial

`storm_trial.py` and `storm_trial.jl` are offline experiments. They leave the stored fits, service and dashboard unchanged.
We compared alternatives on 2014–2019, so these years cannot establish performance on future storms.
Leave `STORM_ALLOW_POST2019` unset. Use the same stores and `STORM_OLD` as above, with the development fits
`norm`, `ext200`, `ext100` and `extw10`. From the package root run

```bash
F=research/storm_forecaster
VIEW=0 python3 "$F/storm_trial.py"
VIEW=1 python3 "$F/storm_trial.py"
python3 "$F/trial_sensitivity.py"
python3 "$F/test/check_trial.py"
julia --project=. --check-bounds=yes "$F/test/check_outages.jl" "$MODEL_NORM"
```

Set `MODEL_NORM` to the directory of the packaged ordinary fit. The last two checks expect the original development
rows. Allow several minutes for the full replay. No post-2019 observations are required.

- For quiet station estimates, use the past 90 days of errors at the same UTC hour. Each lead uses only outcomes
  available by the last received page. Shrink the correction as the predicted minimum approaches storm conditions.
- With wind more than seven hours old and a recent station estimate, average the first forecast with the latest
  level. With fresh wind and an uncertain start, the O’Brien–McPherron share can rise to one half by hour seven.
  During predicted recovery with a missing minute index, cap this share at one quarter.
- During a gap in storm measurements, widen the upper side of the first interval for quiet forecasts.
  For the seven-hour warning, mix the fitted distribution with one centered on the Burton minimum within
  the band from −200 to −50 nT. Keep the probabilities at the edges and the lower bound from each hour.

`score_lost.py` lists overlapping groups with 1–29 targets separately. They still count. The trial loses some of
these comparisons. Zero execution errors do not establish that an operational forecast meets the accuracy criteria.
`trial_sensitivity.py` repeats the comparison after dropping one storm or week at a time and varies the warning
weight. Its exclusion fits and the five outage scenarios in `check_outages.jl` use isolated issues without a history
of clock errors. In the latter test, each outage uses the same storm hours and all five references receive the same
degraded inputs. A reference-level change inside any scenario removes that issue from every scenario.

### Test pressure and delayed Dst

The optional adaptive trial keeps the original run available as a control. All measurements come from
the issue-time table. Use the same development stores as above. Both outage checks still return a
failure status on the development data.

```bash
VIEW=1 python3 "$F/storm_trial.py" --adaptive --check-full-hours --check-outages
VIEW=0 python3 "$F/storm_trial.py" --adaptive --check-full-hours --check-outages
python3 "$F/trial_sensitivity.py" --adaptive
python3 "$F/test/check_trial.py"
julia --project=. --check-bounds=yes "$F/test/check_outages.jl" "$MODEL_NORM" --adaptive
```

- When the minute index is at most ten minutes old, its assigned error is zero and the hourly
  Dst is late, let `a` be the number of missed hours, capped at six. Move the offset toward its
  six-hour mean by `(a-1)/10` of their difference. Taper that correction to half by hour seven.
  Shift the first-hour median by the same first-hour correction and add `a` nT² to the variance
  on each side. For a start above −50 nT, the share of the O’Brien–McPherron forecast with predicted
  wind rises linearly from zero at a forecast of −50 nT to half at −100 nT and below.
- When Dst starts at or below −50 nT, driving is at least 2 mV/m and both wind streams are at most
  ten minutes old, adjust only the points at hours five through seven. Square the duration-weighted
  mean of the three root-pressure windows over the last hour to estimate `P` in nPa. Missing windows
  disable the correction. With median `m` and lower scale `s = (m - q05)/1.64485362695`, subtract
  `(h-4)/3 × (P²-9)/(P²+9) × s × φ((-100-m)/s)` nT at hour `h`, where `φ` is the standard normal
  density. The sign changes at the equation's 3 nPa reference. The effect is bounded by 0.4 times
  the scale and leaves the storm probabilities unchanged.

These rules are experimental. The sensitivity script reports the chronological split, recovery
hours, severe hours, individual storm deletions, interval width and interval score. For each received
outage loss with 1 to 29 observations it also drops each represented week and selects the best
reference again. It counts losses confined to one week separately. The cross-language
check compares each version on every development issue. The live service keeps its existing selection.

### Test a rapid fall with delayed plasma

In Julia, `StormForecaster.forecast(model, history, issue; known, plasma_recovery=true)` enables
only the experimental correction for delayed plasma. The model identity ends in
`+plasma-recovery` for a fitted model. The default is off. Equation-only forecasts are unchanged.
The offline trial below adds the same correction to the adaptive trial. The final command
compares it to the adaptive control and replays the Julia API on the severe starts.

```bash
VIEW=1 python3 "$F/storm_trial.py" --plasma-recovery --check-full-hours --check-outages
VIEW=0 python3 "$F/storm_trial.py" --plasma-recovery --check-full-hours --check-outages
python3 "$F/trial_sensitivity.py" --plasma-recovery
julia --project=. --check-bounds=yes "$F/test/check_outages.jl" "$MODEL_NORM" --plasma-recovery --plasma-sweep
```

Require a start at or below −150 nT, a trailing one-hour fall of at least 40 nT,
an estimated start with positive standard error, and field and minute index ages of at
most ten minutes each. The two hourly values use the same data cutoffs as the fitted inputs.
Compare the start and the change at the single precision used by the training tables.
The forecast values retain their original precision.
For plasma delay in excess of three hours, move each point toward the fitted storm
equation only when the equation predicts a less negative value. The fraction increases
linearly from zero at three hours to `s²/(s²+16)` after one day, where `s` is the
starting standard error in nT capped at four. Keep the estimated minimum, intervals
and probabilities unchanged.

This rule was selected on development data. In the received outage comparison only
two distinct issues changed. With additional plasma delays of 0, 1, 3, 8, 16, 24, 48,
72 and 96 hours imposed on a common set of storm starts, only three issues changed.
Some individual first-hour errors increased. Multiple delays or leads from one storm
are dependent observations. Both strict outage checks still fail.

### Check full hours

Pass `--check-full-hours` to `score.py` or `storm_trial.py` to exit nonzero on any of the following
failures at 1, 2, 3, 4, 6 or 7 hours. The trial can run this check and `--check-outages` together.
The two checks cover the selected data view and period. They do not authorize deployment.

- C2 requires paired hours in each requested year, at least 50 pairs per lead overall and no
  higher RMSE than the best deciding reference in any deciding group with at least 50 pairs.
  With 1,000 or more pairs the 95% interval for each difference must be finite and below zero.
- C3 requires the before-onset warning comparisons to pass at both −50 and −100 nT. A threshold
  with no qualifying storms fails.
- C4 requires better mean CRPS and Brier scores than both stored mixtures and the O’Brien–McPherron
  reference with historical errors. Require 20 or more events at each of −50 and −100 nT for
  the Brier comparisons. Also check −200 nT when it has at least 20 events.
- C5 requires 88–92% coverage overall and at least 85% in each group known at issue with 200
  or more pairs. Check for complete, ordered intervals and a lower mean interval score than
  both stored mixtures on the paired hours.

### Check outage performance

Pass `--check-outages` to `score_lost.py` or `storm_trial.py` to make a failed comparison exit nonzero after
printing the report. The check requires paired observations for each of the seven outage types and each
quarter of the hour at every scored lead. It counts an outage loss even with one paired observation. For
outage groups with at least 200 targets it also requires at least 85% coverage. Within each quarter the
point forecast must beat the best reference and coverage must be between 85% and 95%, inclusive.
An invalid forecast or unordered quantiles stop both scorers even in ordinary reporting mode.
Strict checks also require finite reference forecasts, start levels and a single data view.
The outage check rejects unrecognized loss codes, invalid ages and arrivals after issue.
Missing observations may still prevent pairing.
The current development trial fails the outage check. This option checks only outages and quarter hours.

### Learn weights from earlier storms

To reproduce the separate received-input experiment, set `PRIVATE` to a **new** directory outside the
repository. The first command creates it. Keep the CSV private because it contains observations.

```bash
julia --project=. --check-bounds=yes "$F/test/storm_rows.jl" "$MODEL_NORM" "$PRIVATE"
VIEW=1 python3 "$F/storm_blocks.py" "$PRIVATE/pairs.csv"
```

All six versions of an issue stay in one storm. A gap longer than seven days starts another storm.
For each sensor condition and lead, minimize the sum of storm mean squared errors plus
`1000 * sum(w^2)` in squared nT. The nonnegative weights on the original forecast, persistence and
the two equations with predicted wind sum to at most one. The trial gets the remainder. The fit uses
only starts at or below −50 nT as estimated under that condition. It first becomes available seven days
plus 485 minutes after a storm's last issue. A delayed page delays access to the fit as well.

The paired experiment and the ordinary outage report use different samples. A lower error on the paired
sample cannot override a loss in the ordinary report. These weights remain experimental.
