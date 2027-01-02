# Training and tests of the storm forecaster

These programs fit the model of the storm forecaster and measure its errors. A forecast with an existing model does not
need them. They load the module of the live forecast (`src/storm_forecaster`), so a forecast in a test and a forecast in
operation come from the same code.

## The years that stay closed

Development ends on 31 December 2019 UTC. The later years are kept for one final test, because a model that was chosen
with their help could no longer be judged by them. All programs that train or score therefore stop at this date, and this
includes the last hour of each seven-hour target. Later rows keep their numbers in the tables but have no targets. Only the
conversion of the raw files in the first steps below also reads later years.

Two settings control what a program may show. Keep `STORM_ALLOW_POST2019` unset. Its value `1` releases the later years,
and the plan and the code of the test must be recorded before this is done. Start values, tables and runs have to be made
again in new folders after that. `HOLD_SCORES=1` hides all errors on test rows and blocks the programs that calculate
scores. It releases no year.

## Setup

The programs need Julia 1.13.5 or later in the 1.x series. Training and evaluation use the environment `native`. The
conversion of the raw files needs packages for compressed NetCDF files, which have an environment of their own. Neither
of them adds anything to the package. Run all commands from the root of the repository.

```sh
F=research/storm_forecaster
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no "$F/setup_training.jl"
julia --project="$F/ingestion" -e 'using Pkg; Pkg.instantiate()'
```

The following tests use invented data only, so they run without any download. The last one trains a complete model on
49,380 invented hours. It interrupts and resumes the training, compares 4,000 forecasts of the packaged model with those of
the training program, and checks that damaged files are refused. It needs a new folder.

```sh
julia --project="$F/native" --check-bounds=yes "$F/test/test_native.jl"
julia --project="$F/ingestion" --check-bounds=yes "$F/test/test_ingest.jl"
julia --project="$F/native" --threads=3 --check-bounds=yes "$F/test/synthetic/pipeline.jl" NEW_FOLDER
```

The real data lie in folders that the following variables name. The commands below use two of them, so set these first:

```sh
export STORM_HOME=/absolute/path/of/a/new/folder
export STORM_ARCHIVE="$STORM_HOME/omni"
```

| Variable | Default | Content |
|---|---|---|
| `STORM_HOME` | present folder | everything below |
| `STORM_ARCHIVE` | `$STORM_HOME/omni` | OMNI files `omni_5minYYYY.asc` of all years from 1995 to 2026 and `omni2_all_years.dat` |
| `STORM_ARCHIVE_STORE` | `$STORM_HOME/archive` | five-minute archive and hourly Dst; the first program that needs it builds it from the OMNI files |
| `STORM_ARCHIVE_AXIS` | `virtual_l1` | time axis of this archive, `virtual_l1` or `measured` |
| `STORM_REALTIME_STORE` | `$STORM_HOME/realtime` | real-time wind and start values as they were received |
| `STORM_SHOWN_STORE` | `$STORM_HOME/shown` | hourly Dst in the versions that were shown in real time |
| `STORM_TABLE` | `$STORM_HOME/table` | inputs and targets of all rows |
| `STORM_ANY_START_ROWS` | unset | `1` builds the tables of wind and targets before the start values exist |

## Data

The tables hold the forecasts in two views, because a service never has the corrected data of an archive. The *archive
view* takes the wind and the indices from the final data. The *received view* takes what a user had at the time of issue.

| Data | Source |
|---|---|
| Solar wind and SYM-H every five minutes, hourly solar wind and Dst | OMNI, <https://spdf.gsfc.nasa.gov/pub/data/omni/> |
| Wind of the spacecraft ACE as it was received in real time, one-minute values from August 2001 | <https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily/> |
| Predicted positions of ACE, one file for each month, `YYYYMM_ace_loc_1h.txt` | <https://sohoftp.nascom.nasa.gov/sdb/goes/ace/monthly/> |
| Wind of the spacecraft DSCOVR (August 2016 to June 2026) and SOLAR-1 (from June 2026) as it was received, one-minute values | <https://archive.data.noaa.gov/satellite-spaceweather/>, products `m1m`, `f1m`, `mag-l3`, `swips-l3` and `swips-l2` |
| Minutes of seven magnetic stations and the index Dst4 | USGS Geomagnetism Program, INTERMAGNET, World Data Center for Geomagnetism in Kyoto |
| Dst that was computed later, one line `2004-01-01T00:29:30Z,-31,10` for each hour | World Data Center for Geomagnetism in Kyoto |
| Zero level of the Dst that was shown in real time: `ql_offset.csv`, `ql_jump.csv` | this folder, February 2011 to November 2026 |

The page on the storm forecaster in the manual states the conditions of use of these data.

### Which minute a received value belongs to

The daily files come close to the stream that a forecaster had. They do not tell when each measurement reached the
service, so the following rules decide which values count.

- **ACE.** The date of the file, the clock time, the Julian day and the second of the day must agree. A record of another
  date is ignored, and two different copies of one minute stop the program.
- **DSCOVR and SOLAR-1.** For each product and day the file that was produced first counts. Two files with the same
  production time stop the program. Values that were filled in later are left out, and so are packets of DSCOVR that were
  [marked as future](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncei.swx%3Adscovr_m1m%3Bview%3Diso)
  when they were processed.
- **Magnetic field.** The label of a minute is its beginning, as in
  [NOAA's convention](https://www.nesdis.noaa.gov/s3/2025-01/SWFO-L1-Temporal-Spectral-Binning-ATBD.pdf#page=9).
- **Plasma of SOLAR-1.** One [measurement](https://archive.data.noaa.gov/satellite-spaceweather/SWFO/docs/SWIPS/SOLAR-1_SWIPS_Provisional_Data_ReadMe_v2.1.pdf)
  takes about a minute. It enters the first minute that ends after both the measurement and its last data packet. Level 3
  takes precedence over level 2 unless it was late. A file whose two end times cannot be read is skipped with a warning.
  NOAA reports that the density was too high by a factor of two before 29 October 2026 at 16:23 UT. The value is kept as
  it was sent.

### Hourly Dst that arrives late

The tables contain rows in which the page with the hourly Dst is late. In the archive view the delay is 1 to 6 hours. In
the received view the last page came 1, 3, 8, 24, 72 or 240 hours before the issue. From February 2011 on, the received
view uses the versions of Dst that were shown at that time. The estimate of the present level from the magnetic stations
can be newer than this page, but it may use only Dst hours that began at least 125 minutes before the page came. Where
the delay began before the first station estimate, the hours between remain unknown.

## Time axis of the archive

The OMNI set gives the time at which the wind arrived at the Earth, whereas a forecast needs the time at which it was
measured upstream. The reader has to undo this shift, and there are two ways to do it.

- `virtual_l1`, the default, treats a spacecraft near the Earth as if it stood at L1 and subtracts the travel time that
  follows from the speed. Until 2006 some values are thereby placed before the time at which they could be measured. All
  other values move by the shift that the OMNI file reports.
- `measured` uses the reported shift for every value. Bin `i` moves to `i - floor(shift/300)` with the shift in seconds,
  which rounds the end of the measurement up to the next complete bin.

Both ways average values that fall into the same bin and carry a mean forward by at most two bins. Neither of them
recovers the time of receipt. A model belongs to the axis of its training, so the tables and every run have to be made again
in new folders after a change of the axis.

```sh
export STORM_ARCHIVE_AXIS=measured
export STORM_ARCHIVE_STORE="$STORM_HOME/measured"
julia --project="$F/native" "$F/build_measured_archive.jl" "$STORM_ARCHIVE" "$STORM_ARCHIVE_STORE" 2019
```

An archive records its axis and its checksums in `archive_axis.toml`. For a measured archive, and for the archive of the
comparison below, the table of the wind inputs records the checksums as well, in `wind_axis.toml`. Keep these files with the
data, because training and evaluation then refuse an archive that does not belong to the table. An archive without a record
is read as `virtual_l1`, and nobody checks whether the table was made from it. The measured archive also keeps the timing
words of the OMNI file in `omni_timing.i32`. They serve for checks and never enter a forecast.

The two axes can be compared fairly only if both archives end with the same arrivals. The following command builds the
`virtual_l1` archive from the same rows. It first repeats the measured archive and compares every checksum.

```sh
export STORM_ARCHIVE_AXIS=virtual_l1
export STORM_ARCHIVE_STORE="$STORM_HOME/virtual-control"
export STORM_TABLE="$STORM_HOME/virtual-table"
julia --project="$F/native" "$F/build_virtual_archive.jl" "$STORM_ARCHIVE" "$STORM_HOME/measured" "$STORM_ARCHIVE_STORE"
```

## Order of the steps

Work in a new folder on a file system with hard links. The programs write the columns of one table together, so a table is
either complete or refused. If a program was stopped and left the marker `.inputs-pending`, keep the folder for inspection
and start in a fresh one.

1. Convert the downloaded files. Each source folder holds the daily or monthly files of one spacecraft. Put the plasma files
   of levels 2 and 3 of SOLAR-1 into the same folder. `MINUTES` is a new folder for the converted minutes.

   ```sh
   julia --project="$F/ingestion" --threads=4 "$F/ingest.jl" ace DAILY_FOLDER MINUTES/ACE
   julia --project="$F/ingestion" "$F/ingest.jl" latitude-asof LOCATIONS MINUTES/ACE
   julia --project="$F/ingestion" "$F/ingest.jl" spacecraft DSCOVR DSCOVR_FILES MINUTES/DSCOVR
   julia --project="$F/ingestion" "$F/ingest.jl" spacecraft SOLAR1 SOLAR1_FILES MINUTES/SOLAR1
   julia --project="$F/native" "$F/realtime.jl" MINUTES "$STORM_HOME/realtime"
   ```

   For the development years leave SOLAR1 out and append `--through=2019-12-31 ACE DSCOVR` to the last command. The
   position of ACE corrects the direction of its field. `latitude-asof` uses only positions that had been published by the
   hour in question. The newest one holds for 48 hours and is then continued with the regular motion of the spacecraft
   around L1, as far as its earlier positions show one. The variant `latitude-archive` with the option `--archive-orbit` of
   the last command also uses later positions. It exists only for a comparison with older results.

2. Write the two versions of the hourly Dst and the minutes of the magnetic stations. `STATE_DATA` holds the minutes of
   each station and year as NumPy archives, which no program of this folder writes: `kmin/STATION_YYYY.npz` up to 2020,
   `gin/STATION_*_YYYY.npz` from 2021 on, and `usgs/USGS_Dst4_var_YYYY.npz` from 2022 on for the index Dst4. `stations-dev`
   reads the years 2012 to 2019 only. `stations-archive` moves the earlier years to the level of 2021, so its output must not
   feed a model.

   ```sh
   julia --project="$F/ingestion" "$F/ingest.jl" shown KYOTO_FILE "$F" "$STORM_HOME/shown"
   julia --project="$F/ingestion" "$F/ingest.jl" stations STATE_DATA "$STORM_HOME/stations"
   ```

3. Estimate the storm level at the end of every hour and at the time of every row between the hours. Both commands belong
   together, because the tables check that all estimates were made for the same rows. The parameters come from
   `deploy/dst_now/dstnow_parameters.txt`.

   ```sh
   julia --project="$F/native" "$F/start_values.jl" hours src/dst_now "$STORM_HOME/stations" "$STORM_HOME/realtime"
   julia --project="$F/native" "$F/start_values.jl" rows src/dst_now "$STORM_HOME/stations" "$STORM_HOME/realtime"
   ```

4. Build the tables that all runs share. The folder must be the one that `STORM_TABLE` names, because the training reads it
   there.

   ```sh
   julia --project="$F/native" --threads=4 "$F/storm.jl" wind "$STORM_HOME/table"
   julia --project="$F/native" --threads=4 "$F/storm.jl" targets "$STORM_HOME/table"
   ```

5. Create a folder `$STORM_HOME/runs/NAME` for the run with a file `split.json`. It names the first and the last hour of
   the training and of the test, counted from 1 January 1995.

   ```json
   {"train": [720, 166368], "test": [166560, 219143]}
   ```

   At least 168 complete hours must lie between the last target of the training and the first test hour. A run can also
   leave out storms instead of years. It then has the same hours in both entries and one more entry, for example
   `"leave_out": -200` for Dst in nT or `"leave_out_wind": 10` for the speed times the field strength in mV/m. The test then
   consists of the hours beyond this limit and three days on each side of them.

6. Train the model, write it into a new folder, and compare the packaged model with the files of the run. The two numbers of
   `train` are those of the training in `split.json`.

   ```sh
   julia --project="$F/native" --threads=4 "$F/storm.jl" train norm 720 166368
   julia --project="$F/native" "$F/storm.jl" package norm MODEL_FOLDER "development run norm"
   julia --project="$F/native" "$F/storm.jl" verify norm MODEL_FOLDER
   ```

   The training has ten stages: split, equation, wind after the last measurement, pressure, distribution of the wind,
   inputs, corrections, share of the second equation, ranges, and the reference forecasts. After each stage it records
   the checksums of all inputs and outputs in `.julia-completed.json`. A training that was stopped therefore continues
   after the last complete stage. `STOP_AFTER=spread` and `STOP_AFTER=mean` pause it on purpose. The record also holds the
   paths, the settings, the code and the Julia version. Resume and package a run without changing any of them, because both
   commands compare them with the record. A changed input, a stale lock or an unexpected file ends the run. Keep such a
   folder and begin a new one. `bash "$F/chain.sh" NAME FIRST LAST` starts the same training from a shell.

   `verify` compares 4,000 forecasts of the packaged model with the files of the run. The points and all seven quantiles
   must agree to 0.001 nT. A tree can switch its branch when an input is rounded, so a forecast that differs is repeated
   with the rounded inputs of the training, and then it has to agree. No command installs a model in the live service.

## How the trees are fitted

`native/julia_boost.jl` fits boosted regression trees. Each tree is fitted to the errors that the trees before it leave.
The bins of a predictor come from the training rows alone. They keep every distinct value if there is room, and missing
values have a bin of their own. A split tries both sides for the missing values. If the leaf has none, later missing values
go to the larger side.

The trees for the wind, the pressure and the correction minimize the squared error with a penalty on each leaf. If a leaf
has the weighted sum of residuals `G`, the total weight `H` and the penalty `λ`, its step before shrinkage is
`G / (H + λ)`. A split gains the sum of `G² / (H + λ)` over its two sides minus the same number for the undivided leaf.

The trees for the ranges minimize the quantile loss. At quantile `a` the step `b` of a leaf satisfies

```text
sum(w for r < b) + λb  ≤  a sum(w)  ≤  sum(w for r ≤ b) + λb
```

with the residuals `r` and their weights `w`. The two sides are the one-sided derivatives of the loss, with the common
term moved to the middle. The solution can lie between two residuals.

| Trees for | Rounds | Leaves | Rows per leaf | Step | Penalty | Share of rows | Share of inputs |
|---|---:|---:|---:|---:|---:|---:|---:|
| wind | 200 | 31 | 300 to 6,000 | 0.05 | 10 | 0.7 | 0.35 |
| pressure | 200 | 31 | 300 | 0.05 | 10 times the mean weight | 0.7 | 0.35 |
| correction | 300 | 48 | 1,500 | 0.07 | 5 | 0.7 | 0.35 |
| each quantile | 150 | 16 | 250 | 0.07 | 5 | 0.6 | 0.3 |

Every ensemble consists of several fits, so that the training can also see errors on years that a fit has not learned.
The first three rows of the table use five fits, and each of them leaves out every fifth year. The quantiles use three fits
that leave out pairs of years. A training row gets its prediction from the fit that has not seen its year. Test rows and the
service use the mean of all fits.

Two conventions belong to a fit, because the trees have learned from inputs that follow them. The first is the curve of the
wind between the predicted hourly means. The means stand at the middle of their hours and are joined by straight lines, and
`model.txt` states this with `hourly_curve=midpoints`. A model without this line keeps the older rule of its own training.
The second is the precision of the scale that turns a predicted ratio into a wind. The service takes it from the
measurement, so new wind tables keep it in `wind_scales.f64`, with checksums in `wind_scales.toml`. Both files stay in the
table and are needed together.

## Reproducibility

The same inputs, code and Julia version give files with the same bytes. Each tree uses one thread and a fixed seed, and
the parallel threads fit different forecast hours. The penalty of the pressure trees is summed exactly, because its last digit
can decide the side of a missing value. Archives have sorted names and a fixed time stamp.

Another version of Julia or another processor can change the last digits. Train in a new folder after an upgrade, and
compare the forecasts in addition to the checksums. To repeat a run later, keep its folder together with the Julia
version, the environment files, the code, the settings and all inputs. Use the same verified model folder on every
server.

## Evaluation

The evaluation reads the stored forecasts of a run. It first compares the split, the table and the outputs of every stage
with the training record, so the folder must be complete. This works on another computer as well. Older runs have the
record `.completed.json`, which is accepted in the same way.

```sh
julia --project="$F/native" "$F/storm.jl" full norm 2014 2019 VIEW default BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" outages norm 2014 2019 VIEW default
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 VIEW default
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 VIEW default BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" watches norm 2014 2019 VIEW default
julia --project="$F/native" "$F/storm.jl" fallback norm
julia --project="$F/native" "$F/storm.jl" exclusion NAME default
```

When every test year has a model of its own, name the runs with commas, for example `y2020,y2021`. Their forecasts are then judged as
one series in the order of time, and the slow correction of the ranges goes on from one run to the next.

`VIEW` is `0` for the archive and `1` for the data as received. `default` means the forecasts as they were stored, and it
is the only choice.

| Command | Question |
|---|---|
| `full` | How good are the forecasts at full hours with all data? (checks C2 to C5) |
| `outages` | How good are they when data are missing, and between the full hours? (checks C8 and C10) |
| `outages-all` | The same with hour 5, which the study does not score |
| `assess` | `full` and `outages` together |
| `watches` | How often would an alert or a watch be right, and how early would it come? |
| `fallback` | Which ranges belong to the equations without trees? |
| `exclusion` | How large are the errors in storms that the run has left out? `NAME` must be a run with `leave_out` or `leave_out_wind`. |

`full`, `outages`, `outages-all` and `assess` print their report and end with an error status if a check fails. `full` stops
without a report if a year has no pairs or a lead has fewer than 50.

### Full hours

`full` compares the model with two earlier mixtures of this package, whose forecasts for 2014 to 2019 were stored year by
year. They are not part of the repository. The command reads them from
`BASELINE_ROOT/A/operational/superlearner_rolling/learn_year_YYYY.csv` and from the same path below `C`. If `A` or `C` has a
file `SHA256SUMS` with the paths below `operational`, each yearly file is compared with it. Two lines for the same hour and
lead must agree. The mixtures contain fixed parts that were fitted with data until October 2017. Repeat the command with
`2018 2019` for years that they had not seen.

The references in the checks are the last known level, two published equations with two assumptions about the coming wind,
and the parts of the mixtures. The mixtures were calculated from the final data, so the checks C2 and C3 leave them out in
the received view.

- **C2, point forecasts.** Each year must have paired hours, and each lead at least 50 of them. In every group of hours
  with at least 50 pairs the root mean square error must not exceed that of the best reference. Groups with 1,000 or more
  pairs must also have a 95% interval of the difference that lies below zero. The intervals come from random draws of
  whole weeks.
- **C3, warnings.** The warnings before the onset of a storm are compared with those of the references at −50 and
  −100 nT, for the same number of false alarms.
- **C4, probabilities.** Two scores are compared, the CRPS of the distributions and the Brier score of the storm
  probabilities. Both must be better than those of the two mixtures and of the equation of O'Brien and McPherron with the
  errors of past years. A threshold with fewer than 20 events is not judged, and the report says so.
- **C5, ranges.** The 90% range must hold 88 to 92% of all outcomes and at least 85% in every group of 200 or more hours
  that is known at issue. Its mean interval score must be lower than that of both mixtures.

The mixtures were made from archive data. In the received view their scores are therefore printed for comparison, and C4 and C5
do not depend on them.

### Missing data and times between the hours

`outages` covers seven kinds of missing data and the four quarters of an hour. The references are the last known level and
the two equations, in both views.

- **C8.** The model must be at least as good as the best reference in every group with 50 or more outcomes. In a smaller group
  chance decides which reference is the best one. The smaller groups of a lead are therefore joined. Each forecast in them counts once,
  and the model must be at least as good as the best reference in all of them together. Groups with 200 or more outcomes
  also need a coverage of 85%. The last line of the report counts the losses in small groups and tells how many of them persist without any one of their
  weeks, how many reverse, and how many have one week only.
- **C10.** In each quarter of the hour the model must be better than the best reference, with a coverage of 85 to 95%.

### Alerts and watches

An alert is given when the level or the forecast minimum reaches a threshold. A watch is given when the probability of
reaching it within seven hours is at least 5, 10, 20 or 30%. `watches` counts both at −30, −50, −100 and −200 nT. The line
of a watch contains only the hours without an alert, whereas its lead time counts alerts and watches together. An episode is
a hit if the threshold is reached in one of its seven-hour windows, and a false alarm only if all these hours were observed.
For the lead time a storm must follow 24 observed hours above the threshold and seven forecasts. The lead is the number of
hours without a break before the onset, up to 48.

### Ranges without trees

Without the model files the equations alone give the forecast, so their ranges need numbers of their own. `fallback`
estimates them on the training hours. Five of them are quantiles of the error, and four widen the range when the last level
is old or the wind is missing. The command also prints the coverage at hours 1, 2, 4 and 7 and for the minimum.

### Time of the first forecast

A service has to answer soon after its start. The following command loads the package and a model in a fresh process and
times the first forecast and 100 more. It fails if one of them takes a second or longer. Without a folder it uses the
model of the package.

```sh
julia --startup-file=no --project=. "$F/test/latency.jl" MODEL_FOLDER
```

### Further tables

These programs describe the same stored forecasts in more detail and write no model. `RUN1 RUN2` stands for runs whose test
rows do not overlap, and `ext200` for a run that has left out storms. `collection.jl full` and `collection.jl outages` end
with an error status if a check fails.

```sh
julia --project="$F/native" "$F/diagnostics/collection.jl" full 2014 2019 0 BASELINE_ROOT norm
julia --project="$F/native" "$F/diagnostics/collection.jl" outages 2014 2019 1 norm
julia --project="$F/native" "$F/diagnostics/collection.jl" watches 2014 2019 1 RUN1 RUN2
julia --project="$F/native" "$F/diagnostics/regimes.jl" training norm 0
julia --project="$F/native" "$F/diagnostics/regimes.jl" excluded ext200
julia --project="$F/native" "$F/diagnostics/fit_components.jl" norm
julia --project="$F/native" "$F/diagnostics/check_months.jl" norm 1
julia --project="$F/native" "$F/diagnostics/size_of_errors.jl" norm
julia --project="$F/native" "$F/diagnostics/later_wind.jl"
julia --project="$F/native" "$F/diagnostics/annual_counts.jl" BASELINE_ROOT
julia --project="$F/native" "$F/test/anchor_reference.jl" "$STORM_HOME/archive" BASELINE_ROOT
```

| Program | Content |
|---|---|
| `collection.jl` | the tables of `full`, `outages` and `watches` with 95% intervals, for one run or for several together |
| `regimes.jl` | errors by starting level and wind in the training hours, or in the storms that a run left out |
| `fit_components.jl` | errors of the predicted wind and pressure, the equation, the corrections and the ranges, one after another |
| `check_months.jl` | spread of the monthly coverage of the ranges, for six sizes of their slow correction |
| `size_of_errors.jl` | the factors of the expected error that scale the ranges |
| `later_wind.jl` | how the wind went on after strong driving |
| `annual_counts.jl`, `anchor_reference.jl` | rows and time labels of the files of the earlier mixtures |

Four programs beside `storm.jl` try the forecaster itself under unusual conditions. Each of them states its arguments in its
first lines.

| Program | Content |
|---|---|
| `extremes.jl` | invented storms beyond all measured ones, and impossible single values |
| `old_storms.jl` | great storms before 1995, for which only hourly data exist |
| `wrong_level.jl` | forecasts when all shown Dst values are wrong by the same amount for weeks |
| `stored_storm.jl` | writes the storm with which the package tests its model |

`diagnostics/input_quality.jl` belongs to the environment `ingestion`. It prints the coverage and the gaps of one input
before 2020.

```sh
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" ace MINUTES/ACE
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" spacecraft MINUTES/DSCOVR
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" stations "$STORM_HOME/stations"
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" shown KYOTO_FILE "$F"
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" latitude LOCATIONS
```
