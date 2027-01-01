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
It does not release any year. Outage reports check the current setting and the last target hour of every issue again, even for a replay already held in memory.

Use fresh table and run folders after changes to data, code, release scope, row metadata, or splits. Restarting a run
can reuse completed files. The files `wind_last_hour.txt` and `targets_last_hour.txt` identify the data scope,
and `wind_bin.i64` locates the last measured field bin of each wind continuation. Old tables lack these records.
Generate the hourly estimates and the row estimates together. The row estimates have two companions: `start_rows.i64` holds the time of issue
and the delay of each row, and `start_late.f32` holds the estimates of the hours for which the quick-look values had not arrived yet. All three files belong together. The optional `STORM_ANY_START_ROWS=1` is limited to the preliminary
`wind` and `targets` stages, which do not depend on station estimates. The main tables and references always check
the exact correspondence of the estimates.

### Simulated Dst delays

For a delayed Dst page, the received view uses the last page receipt
(1, 3, 8, 24, 72 or 240 hours before issue). Before station estimates
begin, the minute index comes from the archive. The simulation treats
hourly Dst as available at the end of each hour and uses no hourly Dst
ending after receipt. This is an approximation of early reporting times.
From February 2011, it uses the recorded versions of the hourly values
where available. The archive view retains its own 1–6 hour delay draws.

Station estimates can be newer than the last page. The estimator uses
only Dst hours whose start was at least 125 minutes before receipt.
A station backfill during an interruption uses the same limit. If the
interruption began before station coverage, Dst hours that ended after
receipt and before coverage stay unavailable.

Earlier received-view tables applied the draw number (1–6 hours) to the
input cutoff before station coverage, even for a longer page delay.
Training and replay reject this mismatch. Rebuild the common tables,
fit in a new run directory and repeat all dependent checks. Historical
results require their original code, tables and fitted models.

### Optional station-only sensitivity through 2019

The standard received view uses DstNow and reconstructed display levels.
To test dependence on those calibrations, use a separate pair of input stores.

~~~sh
julia --project=research/storm_forecaster/native --threads=1 research/storm_forecaster/station_only.jl STATIONS_DEV ARCHIVE OLD_SHOWN NEW_PAIR
julia --project=research/storm_forecaster/native --check-bounds=yes research/storm_forecaster/test/test_station_harmonic.jl
~~~

Use the seven-station minutes from `stations-dev`, the archive to be used for
training, and the existing display folder. `NEW_PAIR` must be a new directory.
Place the eight received wind columns in `NEW_PAIR/realtime`. Set
`STORM_REALTIME_STORE` to that directory, `STORM_SHOWN_STORE` to `NEW_PAIR/shown`
and `STORM_STATION_MODE=harmonic`. Leave the later assessment sealed. Use a fresh
table and run for both training and replay. Rebuild the targets. The receipt in
`realtime` binds the starts to the display files. The target receipt checks
both that pair and the archive columns used for scoring.

The sensitivity estimates the departure from an upper quartile of the previous
25 days at the same UTC hour. It uses fixed station delays of 2 or 12 minutes.
A ridge fit to daily harmonics and station differences uses earlier archived
Dst labels from 2012–2013 with a seven-day embargo. Coefficients freeze before
the first 2014 prediction. These delays are assumptions. Archived observations
can include revisions, and the residual standard deviation is an in-sample estimate.

Before station estimates begin, the usual fallback applies. Thereafter, even
older settled observations come from station estimates, including during page
delays. The target then uses the archive scale. This changes the scoring question.
Keep these scores separate from displayed-Dst results. No service mode or live
calibration is changed.

### Account for slow changes at the observatories

For an independent sensitivity run, build another pair with the optional
`--secular` flag. Put the received wind columns in its `realtime` directory
as above. Select that pair and set `STORM_STATION_MODE=secular` before
building new targets or running the fit, verification or replay.

~~~sh
julia --project=research/storm_forecaster/native --threads=1 research/storm_forecaster/station_only.jl --secular STATIONS_DEV ARCHIVE OLD_SHOWN NEW_SECULAR_PAIR
~~~

The second method estimates a slow background shift at the start of each
UTC day. It excludes yesterday so the last minutes have time to arrive.
For each consecutive 27-day block it takes the least active quarter of
days. Activity is the mean absolute hourly change of the network, after
latitude adjustment and a median across stations. The level at each site
uses only complete days. Each block must have at least 15 eligible days.

A site needs three to twelve such blocks. The slope is the median of the
slopes between block estimates, limited to ±0.25 nT per day. Project each
block to the forecast day and take the median. Compare that estimate with
the daily mean of yesterday's upper-quartile curve. Drop differences of
40 nT or more after latitude adjustment. With at least four sites, add
half the median difference (curve minus projection) to the estimated level,
limited to ±6 nT. Otherwise the daily adjustment is zero. The same adjustment
enters the hourly fit and each five-minute estimate for that day.

The two methods use separate directories. Both retain the original
`_harmonic` filenames. The version and method in `station_harmonic.toml`,
the target receipt and the training record distinguish them. The new
option is for the station-only archive experiment through 2019. Operational
forecasts still use their configured start method.

In either station-only experiment an hourly Dst can supply the starting
level when the minute index is missing. The replay uses the standard
error of the actual hour used, including any delay or gap. For each
target it adds the variance above the 4 nT standard error already
represented in training. The median, point forecast and the missing
minute feature are unchanged. A start based on wind alone adds no
station error. The saved training quantiles retain their original
meaning. The package check verifies those quantiles first and then
checks the adjusted hourly starts against the forecast service.

## Julia workflow

Use Julia 1.13.5 or later in the 1.x series. Forecasting with an existing model uses the package
environment alone. The default trainer implements tree fitting, prediction and export in Julia.
It uses Julia's NPZ package to read and write array archives, including those from earlier runs.
Raw input conversion has a separate Julia environment for compressed NetCDF files. These
commands require no Python installation or separately installed tree library.

Run these commands from the repository root. Each uses a separate project so that the forecast
service has no dependency on the research tools.

```sh
F=research/storm_forecaster
julia --startup-file=no "$F/setup_training.jl"
julia --project="$F/ingestion" -e 'using Pkg; Pkg.instantiate()'
julia --project="$F/native" --check-bounds=yes "$F/test/test_native.jl"
julia --project="$F/ingestion" --check-bounds=yes "$F/test/test_ingest.jl"
julia --project="$F/native" --threads=3 --check-bounds=yes "$F/test/synthetic/pipeline.jl" NEW_FOLDER
```

### Tree fitting

New runs use `STORM_TREE_ENGINE=julia` by default. This changes how new trees are fitted.
Existing model files retain their original predictions. The numbers reported for the earlier
forecaster were obtained with the reference engine. A new fit needs its own comparison on the
same withheld periods before it can replace a deployed model.

Both trainers use the same forecast tasks, year folds and observation weights. They differ
in sampling, bin edges, treatment of missing values and leaf estimates. The Julia trainer
constructs a grid for each predictor using the observations in the fitting fold alone. It
keeps every distinct value when there is room and reserves a separate bin for missing
values. A split tries sending missing observations to each child. With none in the fitting
leaf, it sends future missing observations to the larger child, choosing the left on a tie.

The regression tree fits residuals with a quadratic penalty on each leaf. If a leaf has
weighted residual sum `G`, total weight `H` and penalty `λ`, its step before shrinkage is
`G / (H + λ)`. The gain ranks splits by the sum of `G² / (H + λ)` over the two children
minus the parent's value. A quantile tree ranks splits using the negative gradient of
quantile loss and then optimizes that loss in each fitted leaf. At quantile `a`, its
step `b` satisfies

```text
sum(w for r < b) + λb  ≤  a sum(w)  ≤  sum(w for r ≤ b) + λb
```

Here `r` denotes a residual and `w` its weight. The two bounds are the one-sided
derivatives with the common term moved to the middle. A solution may lie between two
residuals. The tests compare the result with a search over both the breakpoints and the
stationary points between them. The first tree includes the fold's intercept, so the
ordinary forecast reader can evaluate every fitted fold.

### Precision of the wind and pressure inputs

The service evaluates the trees on 32-bit predictors. The multiplier
that converts a predicted ratio to physical units comes from a 64-bit
measurement, before the feature conversion. New wind tables retain
both multipliers in `wind_scales.f64`. Each row holds the measured
speed times field magnitude in mV/m followed by pressure in nPa.
`wind_scales.toml` records checksums for this pair of columns and
the seven wind files from the same build.

The Julia trainer uses these measurements when predicting withheld
rows. The training folds retain their original predictors, targets
and weights. A zero pressure cannot define a ratio for training. The
model can still issue a pressure forecast for a held row with zero
pressure. The two additional files must travel together. Legacy tables
without either file retain their rounded scales. A run records the
choice and refuses a different table on resume or verification.

### Interpolation used during fitting

The wind and pressure trees predict hourly means. Let `x[i]` and `x[i+1]`
be successive means, placed at the midpoints of the hours following the last measurement.
For a time `d` minutes past the first midpoint, linear interpolation gives
`x[i] + (d / 60) * (x[i+1] - x[i])`. At the final midpoint this gives
the seventh mean exactly. Hold it through minute 420 and then relax it.
The correction trees see the integrated trajectory, so changing the
interpolation at prediction time alone can shift the fitted inputs.

Both trainers record `hourly_curve=midpoints` in the policy and write that
value with `wind_inputs_v2` in `model.txt`. Older readers require
`wind_inputs` and reject the new format. Models with only the older key
retain the rule used for that fit. Verification checks the choice against
the training record. To change it, fit in a new run directory.

### Reproducing the reference trainer

To fit with the reference engine, set `STORM_TREE_ENGINE=lightgbm` for setup, training
and resumption. This uses Julia with the LightGBM 4.7.0 shared library. Keep the same
environment setting for the reference tests.

```sh
export STORM_TREE_ENGINE=lightgbm
julia --startup-file=no "$F/setup_training.jl"
julia --project="$F/native" --check-bounds=yes "$F/test/test_native.jl"
```

The setup script checks the SHA-256 of the upstream [LightGBM release](https://github.com/microsoft/LightGBM/releases/tag/v4.7.0)
before installing the library under the Julia depot on x86-64 Linux, Windows or macOS. For other machines
or an existing build, set `STORM_LIGHTGBM_LIBRARY` to the absolute path of the trusted shared library.
The setup script checks the required symbols. The library path alone does not select this engine.
Unset `STORM_TREE_ENGINE` to return to the Julia trainer.

### Reproducibility

Each tree fit uses one CPU thread and a fixed seed. The reference trainer also fixes the
[column-wise histogram layout](https://lightgbm.readthedocs.io/en/latest/Parameters.html#deterministic).
Julia can fit different forecast hours in parallel. The pressure penalty
is ten times the mean of the eligible binary weights. The trainer sums
them exactly and rounds the final penalty once. Even a change of one
floating-point step can change the branch used when a sensor is missing.
Range archives use sorted keys and fixed ZIP timestamps so that fit time
and local time zone do not change their checksums.

Use a new run directory after an upgrade. The training record includes the selected engine.
The trainer rejects a change of engine during resumption. Preserve the Julia version,
environment files, code, settings, input files and any reference library with
any run that must be reproduced. Check the fitted forecasts separately
from file identity. Different compilers and library builds can still
change the arithmetic.

The optional shell launcher `bash "$F/test/synthetic/pipeline.sh" "$F" NEW_FOLDER` runs the same Julia code.
The synthetic run creates its own 49,380 hours of measurements, interrupts and resumes training,
checks 4,000 forecasts, replays the range controller and exercises the refusal of damaged checkpoints.
It requires a new directory. The research programs do not install a new model into the live service.
Set the number of Julia threads to suit memory. Each fitting thread can hold a separate design matrix.

The programs work in one folder, which `STORM_HOME` names (default: the present folder).

| Setting | Default | Content |
|---|---|---|
| `STORM_HOME` | present folder | everything below |
| `STORM_ARCHIVE` | `$STORM_HOME/omni` | OMNI files `omni_5minYYYY.asc` from 1995 on and `omni2_all_years.dat` |
| `STORM_ARCHIVE_STORE` | `$STORM_HOME/archive` | five-minute archive on the selected time axis and hourly Dst |
| `STORM_TREE_ENGINE` | `julia` | tree fitting, with `lightgbm` for reference runs |
| `STORM_ARCHIVE_AXIS` | `virtual_l1` | archive timing convention, with `measured` available for a development comparison |
| `STORM_REALTIME_STORE` | `$STORM_HOME/realtime` | real-time wind and start values, as they were received |
| `STORM_SHOWN_STORE` | `$STORM_HOME/shown` | hourly Dst in the versions that were shown in real time |
| `STORM_TABLE` | `$STORM_HOME/table/` | inputs and targets of all rows |
| `STORM_LIGHTGBM_LIBRARY` | installed by the setup script | optional absolute path for an existing build |
| `JULIA`, `JL_THREADS` | `julia`, 4 | executable and threads if using the shell launcher |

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

## Reconstructing UTC minutes

These daily files approximate the stream available to a forecaster. Their creation times
do not record when each measurement reached the forecast service.

* ACE uses the file date, HHMM, modified Julian day and second of day. A record from
  another date is ignored. Conflicting copies of a minute stop the build.
* For each DSCOVR or SOLAR-1 product and UTC day, use the earliest production time
  in the file names. A tie stops the build. Exclude backfills and DSCOVR packets flagged
  as future at processing. [DSCOVR's operational metadata](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncei.swx%3Adscovr_m1m%3Bview%3Diso)
  distinguishes old packets from backfills. For the reprocessed magnetic field,
  [NOAA's guide](https://archive.data.noaa.gov/satellite-spaceweather/DSCOVR/docs/MAG/DSCOVR_MAG_Science_Data_ReadMe_V1.0.pdf#page=3)
  flags a whole minute if any packet was over 35 seconds old at processing. The flag
  gives no exact receipt time. We retain these records under the usual quality checks.
* [NOAA's MAG averaging convention](https://www.nesdis.noaa.gov/s3/2025-01/SWFO-L1-Temporal-Spectral-Binning-ATBD.pdf#page=9)
  labels the beginning of the minute. MAG's quality flags describe seconds. They cannot
  be read as minute flags. The converter requires exact minute labels for gridded data.
* [SWiPS sweeps](https://archive.data.noaa.gov/satellite-spaceweather/SWFO/docs/SWIPS/SOLAR-1_SWIPS_Provisional_Data_ReadMe_v2.1.pdf)
  take about 60 seconds. The level 2 product enters the first minute ending at or after
  **both** the sweep end and the final packet time. Of several sweeps in a minute,
  prefer the latest complete, timely one. If the two UTC endpoints cannot be verified,
  the file is skipped with a warning. The conversion fails if the supplied plasma files
  in range give no timely, complete sample with acceptable quality.
  Level 3 uses the UTC grid and takes precedence unless late. When available, the final
  UTC packet must also fall by the end of its minute. A late flag records an unavailable
  candidate even if another level supplies the minute. The [operational level 2](https://archive.data.noaa.gov/satellite-spaceweather/SWFO/SOLAR-1/SWIPS/swips-l2/2026/06/oe_swips-l2_solar1_s20260610T000000Z_e20260610T235959Z_p20260612T022421Z_pub.nc.gz)
  and [level 3](https://archive.data.noaa.gov/satellite-spaceweather/SWFO/SOLAR-1/SWIPS/swips-l3/2026/06/oe_swips-l3_solar1_s20260610T000000Z_e20260610T235959Z_p20260612T022449Z_pub.nc.gz)
  headers specify UTC microseconds since 1958 with leap seconds already corrected.
  NOAA reports a factor-of-two high operational density before 29 October 2026 at
  16:23 UT. The reconstruction retains the reported density.

## Archive time axis

The default `virtual_l1` simulation treats a monitor with known GSE X at
most 180 Earth radii as if it were upstream at L1. It subtracts a
ballistic travel time based on speed. Some near-Earth observations are
therefore assigned to times before the spacecraft could have made them.
In the development files this rule applies through 2006.

To test the timing assumption separately, build a fresh archive using
the reported shift of every monitor. Use a separate working directory
for its tables and refit every model with that archive. Training requires
the complete period from 1995 through 2019. A shorter store is for input
diagnostics only. Keep `STORM_ALLOW_POST2019` unset.

```sh
export STORM_ARCHIVE_AXIS=measured
export STORM_ARCHIVE_STORE="$STORM_HOME/measured"
julia --project="$F/native" "$F/build_measured_archive.jl" "$STORM_ARCHIVE" "$STORM_ARCHIVE_STORE" 2019
julia --project="$F/native" "$F/test/test_archive_axis.jl"
```

[OMNI's five-minute format](https://omniweb.gsfc.nasa.gov/html/omni_min_data.html)
gives arrival times. Word 10 gives the signed shift in seconds. For
one-based arrival bin `i`, assign the reading to `i - floor(shift/300)`.
This rounds the estimated measurement end up to a completed five-minute
bin. A negative shift delays the measurement. Missing shifts and readings
outside the selected period contribute nothing. Both modes average
collisions, carry observed bin means forward at most two bins and keep
the ground clock and published arrival-frame GSM components unchanged.

The inferred time uses an average over a bin. Word 11 gives a spread,
which cannot establish the latest contributing observation. Neither
mode recovers receipt times, original upstream samples or telemetry
delays. The measured mode tests the timing of the inputs only. The
forecast still applies its usual upstream propagation model even to
data recorded near Earth.

Each new store records its axis and checksums in `archive_axis.toml`.
Older unmarked stores can be read only as `virtual_l1`. The measured
store also retains `omni_timing.i32` for independent checks. Each record
contains OMNI words 5 through 13 in order as nine native-endian Int32
values, in original arrival order with fill codes retained. Word 12
uses hundredths. This table never enters the forecast.

The measured wind table includes `wind_axis.toml`. It records checksums
of the archive marker and the seven wind files. Keep it with the table
for training and replay. A missing marker or a change of archive requires
a fresh table in a new folder.

For training, an older virtual archive may be longer. Its five-minute
records and hourly Dst must cover all active targets and the split. The
cutoff for raw arrivals matters even near the very end of the record.
A longer file can place later arrivals in bins before the cutoff.

For a comparison that holds the last arrival fixed, use the same raw
files and measured store as above. After building the measured table,
start a new virtual table and fit in separate output folders.

```sh
export STORM_ARCHIVE_AXIS=virtual_l1
export STORM_ARCHIVE_STORE="$STORM_HOME/virtual-control"
export STORM_TABLE="$STORM_HOME/virtual-table"
julia --project="$F/native" "$F/build_virtual_archive.jl" "$STORM_ARCHIVE" "$STORM_HOME/measured" "$STORM_ARCHIVE_STORE"
julia --project="$F/native" "$F/test/test_archive_pair.jl"
```

The control builder reads through 2019 by default. For a shorter input
check, append the same last year to both archive commands. The builder
computes both clocks from one set of rows. It checks that the measured
columns and timing table reproduce every checksum in the measured
manifest, then stores a copy of it as `measured_reference.toml`.
These checks cover the saved products. They do not identify unused
raw fields. Keep the original raw files with the experiment.

The virtual control and its wind table require the same checksummed
markers as the measured run. Keep `STORM_ALLOW_POST2019` unset for
both. Each mode reads received wind and displayed Dst through its own
cutoff, accepting only complete groups of matching length or the full
1995–2026 files. Older unmarked virtual archives and their tables
remain usable without conversion.


## Order of the steps

Use a new working folder on a filesystem that supports hard links. The
converters stage each group of input columns together. A differing or
incomplete group stops the build. If a process dies with an
`.inputs-pending` marker, retain the folder and rebuild in a fresh one.
Keep the source files, settings, fit and input columns for a run together.

1. Set `STORM_HOME` to an absolute working folder. Convert the downloaded archives using the
   following commands. Each source directory holds the corresponding daily or monthly files.
   Include level 2 and 3 plasma files in the same SOLAR1 input directory. The level 3 product
   takes precedence where it contains timely records. Unreadable NetCDF products stop the conversion.
   ACE minute records must match the UTC date in the file name. Rebuild the minute and received
   stores, tables and fits made with the older reader. Some daily files repeated midnight of the
   following day, which could overwrite the first minute of the requested day.
   Rebuild the received wind store after changing the sensor checks. Confirmation of
   a speed or density jump now starts over after a gap in the five-minute means.
   Keep the original store with its fit for comparisons.

   ```sh
   julia --project="$F/ingestion" --threads=4 "$F/ingest.jl" ace DAILY_FOLDER MINUTES/ACE
   julia --project="$F/ingestion" "$F/ingest.jl" latitude-asof LOCATIONS MINUTES/ACE
   julia --project="$F/ingestion" "$F/ingest.jl" spacecraft DSCOVR DSCOVR_FILES MINUTES/DSCOVR
   julia --project="$F/ingestion" "$F/ingest.jl" spacecraft SOLAR1 SOLAR1_FILES MINUTES/SOLAR1
   julia --project="$F/native" "$F/realtime.jl" MINUTES "$STORM_HOME/realtime"
   ```

   `latitude` and `latitude-asof` write the same three columns. Each hour uses
   positions valid and published by the hour start. The source and availability
   columns count hours from 1 August 2001 UTC, starting at one. Zero marks a
   missing position. The monthly publication stamp is a proxy for receipt.
   The reconstructor holds the newest latitude for 48 hours, then extrapolates
   only a periodic component supported by earlier measurements. It falls back
   to the mean turn when support is inadequate. It also excludes the [day of
   early ACE time tags](https://soho.nascom.nasa.gov/sdb/ace/daily/README)
   starting at 13:00 UTC on 12 May 2006.

   For the development period, omit SOLAR1 and append
   `--through=2019-12-31 ACE DSCOVR` to the `realtime.jl` command. Later
   bins remain missing. Use `latitude-archive` and `--archive-orbit` together
   only to reproduce historical two-sided interpolation in a separate folder.

2. Reconstruct the two versions of the hourly index and the station series.

   ```sh
   julia --project="$F/ingestion" "$F/ingest.jl" shown KYOTO_FILE "$F" "$STORM_HOME/shown"
   julia --project="$F/ingestion" "$F/ingest.jl" stations STATE_DATA "$STORM_HOME/stations"
   ```

   `stations` preserves the raw station levels. Use `stations-dev` to read
   only 2012–2019. The historical `stations-archive` alignment uses 2021
   measurements to shift earlier levels. Use it only for retrospective comparisons.

3. Make the starting estimates at each cutoff, including estimates between late Dst pages.
   The packaged source in `src/dst_now` uses `deploy/dst_now/dstnow_parameters.txt`.
   A separate source snapshot must carry its own `dstnow_parameters.txt` beside `DstNow.jl`.
   A file alongside the module takes precedence.

   ```sh
   julia --project="$F/native" "$F/start_values.jl" hours src/dst_now "$STORM_HOME/stations" "$STORM_HOME/realtime"
   julia --project="$F/native" "$F/start_values.jl" rows src/dst_now "$STORM_HOME/stations" "$STORM_HOME/realtime"
   ```

4. Build the common tables with the same station estimates and issue times.

   ```sh
   julia --project="$F/native" --threads=4 "$F/storm.jl" wind "$STORM_HOME/table"
   julia --project="$F/native" --threads=4 "$F/storm.jl" targets "$STORM_HOME/table"
   ```

5. Every run has a folder `runs/NAME` with a file `split.json` that names its hours, counted from 1 January 1995:

   ```json
   {"train": [720, 166368], "test": [166560, 219143]}
   ```

   Training bounds describe issue anchors. There must be at least 168 complete hours between the last training
   target and the first test anchor. The test end bounds the last contributing clock hour. For a storm holdout, use the
   same bounds in both fields and add exactly one criterion, such as `"leave_out": -200` for Dst or
   `"leave_out_wind": 10` for V·B in mV/m. Test rows include the three days on each side of a selected hour.
   An empty holdout fails. Training also excludes any forecast that would use an outcome hour of a held-out row.
6. Create a dedicated folder `$STORM_HOME/runs/norm` with the split above. Keep the same input
   paths and date policy throughout training and packaging.

   ```sh
   julia --project="$F/native" --threads=4 "$F/storm.jl" train norm 720 166368
   julia --project="$F/native" "$F/storm.jl" package norm MODEL_FOLDER "development run norm"
   julia --project="$F/native" "$F/storm.jl" verify norm MODEL_FOLDER
   ```

   `chain.sh NAME FIRST LAST` also launches the Julia trainer. Each stage writes a record in
   `.julia-completed.json` after checking that its inputs and earlier outputs remain unchanged.
   A failed stage leaves only previously verified stages in that record. A rerun verifies checksums of the input
   data, source, library and completed outputs before resuming. Use `STOP_AFTER=spread` or
   `STOP_AFTER=mean` to pause at a verified stage. A stale lock, changed inputs or unexpected
   outputs block reuse. Preserve the failed run and use a fresh folder. Package only into a new directory.

   The sequence is split, equation fit, wind continuation, pressure, wind distribution, equation
   and feature tables, learned corrections, second equation weights, uncertainty and published
   references. Training diagnostics use calendar groups. Each training label stays within its
   group, including the extra hour needed for interpolation. The equation, spread and range
   calibration still use the full training period.

## Evaluation

Keep the training record with the run. Julia checks the split, row metadata,
targets and saved stage outputs against their SHA-256 digests before replay
or model verification. A station fit checks through the main feature table,
and fallback calibration checks through the second equation weights. Keep
exactly one record, `.julia-completed.json` or the historical `.completed.json`.
The checks use local files and also work after moving a run across operating
systems. They do not require the original trainer. The package check also verifies
the source histories, packaged coefficients, trees and calibration. Its 4,000
distinct test rows must match the recorded point forecasts and all seven
quantiles for each target before comparison with the service. If a check fails, preserve
the run and restore the matching files or rebuild in a new folder. The record
must come from a trusted source and the inputs must remain fixed during use.

The full-hour comparison checks the archive time origin and hourly Dst
against the training record. The received view also checks both editions
of the displayed Dst. These readings determine warning eligibility and
the zero-level shift of the historical forecasts.

The comparison reads the annual CSV files under
`BASELINE_ROOT/A/operational/superlearner_rolling/learn_year_YYYY.csv` and the corresponding
`C` directory. It does not require a pickle file or any preliminary conversion. Use a single run
covering the requested years. The given split covers the 2014–2019 development comparison.

If a run includes its original checksum file (for example,
`BASELINE_ROOT/A/SHA256SUMS`), Julia verifies each requested annual CSV
against it before scoring. The list uses `sha256sum` format with paths
relative to the run's `operational` directory. Keep it with the trusted
export. Older exports that contain only the CSVs still work.

Each scored lead must have an issue time in the year named by its file.
For a requested UTC hour and lead, duplicate rows within a run must agree
on all ten reference values, including which values are missing. Julia rejects
infinite values and conflicting rows before pairing forecasts. Each run
uses its own persistence forecast as the starting Dst. To shift a run's
forecasts onto the scored level, Julia requires the scored starting Dst
and at least one persistence value for that run and hour. All available
persistence values for that run and hour must agree.

Interpret the annual comparison as a development check. The two historical
mixtures include fixed components. The point calibration in
[`deploy/inertial_sindy_calibration_split.csv`](../../deploy/inertial_sindy_calibration_split.csv)
used targets through 20 October 2017. Rolling the mixture weights by year
does not remove that overlap. For a separate check after the fixed point fit,
repeat `full` with years `2018 2019`. Retain the complete 2014–2019 results.
The outage comparisons use persistence and two physical models with two wind
continuations each. They do not use either annual mixture.

```sh
julia --project="$F/native" "$F/storm.jl" full norm 2014 2019 1 default BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" outages norm 2014 2019 1 default
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 default
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 trial BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 trial BASELINE_ROOT
```

View `0` uses the archive. View `1` uses wind as received. The `full` command checks C2 through
C5. The `outages` command checks C8 and C10. The `assess` command runs both, prints the failed
comparisons and exits unsuccessfully if either fails. The output includes a weekly deletion check
for sparse losses. Intervals use only observations that had arrived. A probability tie that prevents
an exact match of false-alarm counts fails the warning comparison.

When scoring a saved replay, supply distinct ordinary hours in chronological order.
The date check includes the last forecast target. Setting `HOLD_SCORES=1` also
blocks direct calls to the score functions. Warning comparisons require at least
one distinct control. A missing reference (`NaN`) removes its pair, while an
infinite reference or a probability outside [0, 1] invalidates the comparison.

An ordinary row and an outage at the same time in the same view must have
identical targets, including gaps. The interruption changes only the inputs.
Each outage type may occur once per issue. For stored integer and
single-precision forecasts, the scorer computes differences in double
precision. When rounding could affect a point comparison it compares
the exact sums of squared errors of the stored numbers. A printed RMSE
tie can therefore be a loss.

The study scores outages at hours 1, 2, 3, 4, 6 and 7. For a service check, run
`outages-all` in each view. It takes the same options as `outages` and includes hour 5
in every outage and between-hour comparison. It returns a failing exit status for a
loss, a failed coverage check or a missing required comparison at any of the seven hours.
Keep its totals separate from the study totals printed by `outages` and `assess`.

### Count point warnings during outages

```sh
julia --project="$F/native" "$F/storm.jl" outage-warnings norm 2014 2019 0 recovery
julia --project="$F/native" "$F/storm.jl" outage-warnings norm 2014 2019 1 recovery
```

This command accepts the replay options of `outages-all` and has the
same strict exit status. First it prints that check, where `hits`
counts observations inside the prediction interval. The separate
point-warning table compares each hourly estimate with the observed
value at the same lead. It counts an event at or below the threshold.
It includes quiet hours so that false alarms remain visible.

Each table row lists hits, misses, false alarms, correct quiet forecasts
and unavailable targets. The detection rate divides hits by observed
events. The false alarm ratio divides false alarms by issued warnings.
The threat score divides hits by the number of pairs where a warning
occurred or an event followed. True skill subtracts the fraction of
quiet hours with a false alarm from the detection rate. An undefined
rate appears as `missing`. Lead zero pools all seven leads. Each
issue and lead enters the pooled outage count once. Overlapping
forecasts can cover the same hour.

For each failed RMSE comparison, the command checks how close a point
could come to the target while keeping every threshold decision fixed.
It clips each observed target to the closure of the original warning
interval. The resulting RMSE is a lower bound. At an open boundary the
point may only approach this bound. This diagnostic uses observations
only after forecasts have been made.

The summary counts `blocked` losses whose bound already exceeds the
best reference when decisions at −30, −50, −100, −150, −200, −250 and
−300 nT must stay fixed. The subset `storm_blocked` requires only the
four operational levels of −50, −100, −200 and −300 nT. The command
counts comparisons, including overlapping age groups. It reports both
the six study leads and all seven service leads. No loss is excused.

### Did a watch catch a crossing in the next seven hours?

```sh
julia --project="$F/native" "$F/storm.jl" outage-watches norm 2014 2019 0 recovery
julia --project="$F/native" "$F/storm.jl" outage-watches norm 2014 2019 1 recovery
```

Use default or recovery mode with the same replay options as the forecast.
The report keeps the full seven-lead outage check and its exit status.
It compares one decision per forecast with what happened during the next
seven hours. A value equal to the threshold counts as a crossing.

Each group includes all simulated outages or only those with enough
current inputs for the service to issue a forecast. The first population
includes the forecasts the service would withhold. Each population has
a second breakdown restricted to starts above the threshold, so a storm
already in progress at issue cannot receive credit there. Several issues may
describe the same storm.

The `hourly` rule checks the seven hourly points. The `lowest` rule also
uses the separate forecast of the minimum. The `point` rule includes the
starting level. The `watch` rule uses the probability that the minimum
reaches the threshold, with the same consistency correction as the
forecast. The four cutoffs are 5%, 10%, 20% and 30%. The `combined` rule
warns if either the point or the watch rule does. Subtract point counts
from combined counts to find the additional hits and false alarms.

One observed crossing establishes an event. A quiet outcome requires
all seven observations. Incomplete windows without a confirmed crossing
remain unknown, including any `unknown_alerts`. On complete windows only,
`expected` sums the forecast probabilities, `complete_events` counts
crossings and `brier` averages the squared differences between the
probability and a zero or one outcome. Without complete windows the
score is `missing`.

### Distinguish a simulated cutoff from a gap in a wind feed

```sh
julia --project="$F/native" "$F/storm.jl" outage-clocks norm 2014 2019 1 default
julia --project="$F/native" "$F/storm.jl" outage-clocks-all norm 2014 2019 1 default
```

These commands use the standard row schedule and accept the same options as
`outages` and `outages-all`. The historical groups are printed first. In those
groups, “all data silent” means that the newest magnetic and plasma readings
are both more than five minutes old. The duration in the label is an upper
bound on the age of the newer ground measurement. A natural wind gap can put
a ground-only interruption in this group.

The two additional comparisons reconstruct the simulated cutoff for each
scheduled row. The first groups by the actual age of the newer ground
measurement. The second groups by the imposed delay. For example, cutting
all feeds six hours before issue can leave a magnetic reading that is six
hours and five minutes old. The service can then withhold the forecast.
All comparisons keep that row in the assessment. The command fails if any
of the three checks fails, or if the saved rows disagree with the schedule.
Keep these totals separate because they use different groups.

The final table gives issue counts for the six-hour service cutoff. Each
issue counts once, even if it belongs to several comparison groups. A recent
magnetic reading, a recent hourly Dst or a recent minute index on the Dst
scale can keep a forecast current. Plasma alone cannot. These counts show
when the service would withhold a forecast. They do not remove cases or
change the result of any comparison.

### Rank possible storm onsets

`StormForecaster.forecast_with_onset_priority(model, history, issue)` is experimental.
A usable issue must fall on or after 1 January 2014 UTC. The function takes
the same keywords as `forecast_if_current` and also withholds stale forecasts.
Otherwise `result.forecast` is the ordinary
forecast. The separate `result.priority` matrix has two rows (−50 and −100 nT)
and seven hourly columns. Compare scores within one row and lead. No cutoff
or alert is applied. Use `result.forecast.odds` for probabilities.

A C3 onset follows twelve consecutive hourly readings above its threshold.
For any onset one to seven hours ahead, those twelve hours include the last
six completed hours. A recent low estimate therefore reduces the priority
of a repeat. The calculation uses the forecast's own input vector, including
the estimated current hour and the six-hour minimum. A low estimate counts
fully at two reported standard errors below the threshold and proportionally
in between. At zero reported error, equality counts as low. If both index
sources are over ten minutes old or the error is unknown, retain the original
hourly values.

Let `s` be the weighted evidence of a repeat, seven eighths from the current
hour and one eighth from the six-hour minimum. For hourly probability `p` the score is
`p / (1 + s * (1 - p))`. Raise the −50 score to the −100 score if needed
to preserve severity order. The weights were chosen on held-fold forecasts
from 1995–2013 (received wind from 2001), comparing lead time and low-hour
hits on 1995–2008, 2009–2011 and 2012–2013. The folds share training years and a pooled interval calibration.
The [DstNow parameter file](../../deploy/dst_now/dstnow_parameters.txt)
records a 2012–2019 fit for the upstream station estimates. The received
replay therefore overlaps this fit even when the input cutoffs are causal.
Treat 2014–2019 as development data.

```sh
for view in 0 1; do
    julia --project="$F/native" "$F/storm.jl" onset-priority norm 2014 2019 "$view" default BASELINE_ROOT
    julia --project="$F/native" "$F/test/check_onset_priority.jl" norm "$view"
done
```

The first command prints the original C3 check, the experimental comparison
and counts for every reference. `eligible` scores hours when the observed
starting index exceeded the threshold. `all` includes hours already at or below
it. `repeats` counts hits from those already low starts. `lead_hours` sums the
earliest warnings over all qualifying onsets, with zero for each miss.
The matched cutoffs use evaluation outcomes and serve as retrospective benchmarks.
Neither this command nor the ranking changes `full` or `assess`.

The second command prints one JSON record per forward comparison. It fixes
cutoffs using only the earlier folds. For each lead it matches the historical
false-alarm count for one of the five physical and persistence controls or the count
at a fixed probability of 5, 10, 20, 30 or 50 percent. It also tests 90 and
80 percent of each earlier budget. With `guard=true` both rankings require
a fresh estimate above the threshold, using only issue-time data.
`all_false` and `all_hits` retain all issue hours even for `eligible` comparisons.
Outages have no continuous hourly history for measuring lead time, so their
records report counts only. Earlier warnings can cost repeat detections or
increase false alarms after transfer. All operating points are experimental.

For example, compare `priority` with `original` on `2014-2019` for `all`,
`guard=false`, `budget=100` and the five reference controls. The total lead
time increased in all 20 comparisons across the two views and thresholds.
The false-alarm count also increased in 14. The matched benchmark alone
cannot establish performance at fixed cutoffs.

### Test quiet-period feedback

Use a chronological development split in `default` or `recovery` mode.
Run each comparison with and without `--quiet-bias`, keeping all other
arguments fixed. For example, the received view uses the following pair.

```sh
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery --quiet-bias
```

Only ordinary full-hour forecasts supply feedback. Wait nine hours
before reading each group of seven outcomes. In the received view,
exclude a target from feedback if the monthly Dst reference would
change before that hour settled. Keep it in the forecast score. An
older simulated page also limits which complete days can contribute,
even when a station estimate supplies the current level.

The [receipt replay](../../docs/src/storm-receipts.md) describes the
window, shrinkage and alert thresholds. The live analogue learns from
the first mature observation in each replay. The historical comparison
uses simulated publication times. A storm exclusion split has no
continuous record of past errors, so this option rejects it.

### Continue a Julia fit for missing wind

Use a completed chronological run with the default Julia trainer. Keep the
later assessment sealed. The command reads the verified training files and
creates a new file. It checks the original tree bytes and the held-fold
predictions for each of hours two through seven. The first issue allowed
is one hour plus the embargo after the final training target. The output
directory must support hard links so a concurrent job cannot overwrite
a finished file.

```sh
julia --project="$F/native" "$F/storm.jl" wind-gap norm "$STORM_HOME/wind-gap.model"
julia --project="$F/native" "$F/test/check_wind_gap.jl" norm "$STORM_HOME/station-carry.txt" "$STORM_HOME/wind-gap.model"
julia --project="$F/native" "$F/storm.jl" outages norm 2014 2019 1 recovery --station "$STORM_HOME/station-carry.txt" --station-response --dst-lag --index-gap --wind-gap "$STORM_HOME/wind-gap.model"
```

Use the station file fitted with `--carry` on this run. The paired check
keeps the original recovery, station and delayed-input options on both
sides. It compares the received examples with both wind feeds removed,
including unchanged forecasts. For each lead, the study leads together
and all seven leads together, it reports the errors before and after,
a 95% interval for their RMSE difference from 4,000 draws of 27-day
blocks and the range after dropping one week at a time. Blocks begin
on 1 January 2014. Sparse groups may have only one occupied block.

The strict outage command still counts every loss against the five
references. Run `outages-all` as well to include hour five. The
`--wind-gap FILE` option works in chronological `default` and `recovery`
forecast replays. It rejects storm exclusion splits, other trainers and
a file from a different parent. To use the continuation in the forecast
API, pass its path as `wind_gap` when loading the same packaged fit.
See the [forecast guide](../../docs/src/storm-forecaster.md).

### Test delayed wind against persistence and two equations

Use a chronological run, the station fit from `--carry` and the ground
fit for the same archive. Keep assessment after 2019 sealed. Set
`MODEL_NORM` to the directory of the matching packaged storm fit.

```sh
julia --project="$F/native" "$F/test/check_delay_consensus.jl" norm "$STORM_HOME/station-carry.txt" "$STORM_HOME/ground.txt" "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages norm 2014 2019 0 recovery --station "$STORM_HOME/station-carry.txt" --station-response --ground "$STORM_HOME/ground.txt" --dst-lag --index-gap --plasma-relaxation --plasma-partition --delay-consensus
```

The first command pairs the original archive forecasts with and without
the change. Supplying the final directory also runs the public forecast
twice at every unused five-minute archive issue starting at or below
−50 nT. The check assigns one wind delay per issue with a separate
random stream using the training distribution. The two forecasts share
the same available observations. This second schedule revisits the same
storms. It measures sensitivity to the timing of interruptions.

With the measured wind fit, the original schedule had 94 such delayed
starts. Root mean square error fell from 13.329 to 13.047 nT at hour
two and from 17.523 to 17.106 nT at hour three. The latter difference
from the best reference was under 0.002 nT. All five changed predictions
improved, but the 95% block interval for the combined change reached
zero. The strict outage test still fails in other groups.

Across 13,139 rescheduled issues, 225 hourly errors decreased in magnitude
and 199 increased. The combined root mean square error fell from 12.6176
to 12.6127 nT. The 95% interval for the change from 4,000 draws of
27-day blocks was −0.00952 to −0.00108 nT. The separate interval for
hour two included zero. The mean absolute error fell by 0.00253 nT.
These development results include repeated observations of storms used
to select the rule. They do not measure performance on new storms.

Use `--delay-consensus` only for chronological `default` and `recovery`
replays from 2014 onwards. Repeat with `outages-all` to include hour five.
The [forecast guide](../../docs/src/storm-forecaster.md) describes how
to specify a cutoff at forecast time.

### Test a sustained southward field during a plasma interruption

Use the same chronological fit and input files as for delayed wind.
The third command runs the strict comparison at all seven leads.

```sh
julia --project="$F/native" "$F/test/check_plasma_injection.jl" norm "$STORM_HOME/station-carry.txt" "$STORM_HOME/ground.txt" "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages norm 2014 2019 0 recovery --station "$STORM_HOME/station-carry.txt" --station-response --ground "$STORM_HOME/ground.txt" --dst-lag --index-gap --plasma-relaxation --plasma-partition --delay-consensus --plasma-injection
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 0 recovery --station "$STORM_HOME/station-carry.txt" --station-response --ground "$STORM_HOME/ground.txt" --dst-lag --index-gap --plasma-relaxation --plasma-partition --delay-consensus --plasma-injection
```

The first command compares point forecasts with and without the option.
It checks the seven-hour warning thresholds and counts new hourly
crossings and false alarms. Supply the model folder to repeat the test at
each unused five-minute archive issue starting at or below −150 nT.
It uses one random delay of 1,805 to 5,760 minutes per issue, followed
by five fixed delays. Each schedule is scored separately.

The rule uses the constant decay time of 7.7 hours in the Burton
reference. For a driving field E in mV/m above 0.5, write
Q = 5.4(E − 0.5) in nT per hour. Starting at D₀, the equation
dD/dt = −Q − D/τ gives D(t) = D₀ − (Q + D₀/τ) τ (1 − exp(−t/τ)).
Average this solution over the forecast hour. Two other estimates
use the relaxing and predicted drivers. Use the least negative
estimate as a lower bound on any downward change. The constant
input alone can greatly overstate the decline.

The gap to equilibrium falls to one fifth after τ log(5) hours.
The elapsed southward run must be shorter than this. The use of a
fraction of the gap follows the saturation argument in
[Podladchikova and Petrukovich](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2012SW000786).
The constant time scale, field tests and limits on the change are
development choices. See `plasma_injection!` for their exact values.
Use `--plasma-injection` only in chronological `default` or `recovery`
replays from 2014 onwards.

In the 2014–2019 archive replay, only two of 3,889 interruptions
changed, both on 17 March 2015. For the 34 starts at or below −50 nT
with plasma older than 30 hours, root mean square error fell from
9.629 to 7.864 nT at hour two and from 12.980 to 12.040 nT at hour
three. Both new hourly crossings of −200 nT verified. The hour-two
comparison on seven targets at or below −100 nT still lost to the
best reference, 14.143 versus 12.927 nT. Removing the week of the
March storm erased the entire gain.

On the separate schedule of 222 severe starts, the random delay
reduced the combined error from 21.772 to 21.042 nT. There were 43
smaller and 14 larger absolute errors. All eight additional hourly
crossings of −200 nT verified. Only two weeks contributed changes.
The 95% interval from 27-day blocks extended to zero. The 24-hour
and 30-hour delays left all forecasts unchanged. These repeated starts
share storms with the original schedule and with development of the rule.
The full outage test still reports losses.

### Test a gap in the minute index

Add `--index-gap` to a development replay in `default` or `recovery` mode.
For a paired comparison, run the following from the same environment.
Use the chronological fit and then the fit that excludes storms reaching
−200 nT. Replace `ext200` with the local name of that fit.

```sh
julia --project="$F/native" "$F/test/check_index_gap.jl" norm
julia --project="$F/native" "$F/test/check_index_gap.jl" ext200
```

The Julia check compares hour six with and without the option, including
all unchanged forecasts. It reports the best reference and resamples
paired weeks 5,000 times. For forecasts starting at or below −50 nT in
the received view of an earlier fit, the chronological comparison improved from 22.420 to
22.204 nT over 51 forecasts. The separate storm exclusion test worsened
from 50.811 to 50.825 nT over 22 forecasts. Both results come from
development data. Keep the option off for a sealed evaluation.

The correction uses the differences between point forecasts and the
equation at hours five through seven. To reproduce the eligibility limits
and threshold checks, see `index_gap_point!` in `src/storm_forecaster/forecaster.jl`.
The full outage check still scores all scheduled forecasts, including
those for which the live function `forecast_if_current` would return
`nothing`.

### Check hours five and six without the minute index

For a chronological run, add `--index-trend` to `--index-gap` in
`default` or `recovery` mode. Start in 2014 or later and leave the
assessment sealed. Set `MODEL_NORM` to the matching packaged fit.

```sh
julia --project="$F/native" "$F/test/check_index_trend.jl" norm 1 "$MODEL_NORM"
julia --project="$F/native" "$F/test/check_index_trend.jl" norm 0 "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery --index-gap --index-trend
```

The paired comparison uses the same sixth-hour smoothing on both
sides. Supplying the model folder also checks unused five-minute
issues. For that schedule both views use the latest hour whose end
precedes issue by at least 65 minutes. The received comparison skips
windows in which the displayed Dst version changes. Each score keeps
the corresponding observations together in 27-day blocks.

For each lead h, form the difference between the point prediction and
the storm equation. Interpolate these differences between hours four
and seven and between hours three and seven. The longer line receives
weight 1/(h − 2), and the shorter line receives the rest. Both give
the original value for a linear sequence. Take half the distance to
the interpolation. Add one quarter of the confirmed trend, limited
to one hour of passive recovery before it decays on a 7.7-hour time
scale. Halve the total adjustment at hour six, which was already
smoothed. The weights and decay time are development choices.

On the measured-wind Julia fit, the 2014–2019 comparison included
49 received storm starts with the minute index missing. Error at
hour five fell from 20.356 to 19.966 nT against 20.082 nT for the
best reference. At hour six it fell from 22.808 to 22.612 nT against
22.775 nT. On the eight targets at or below −100 nT at hour six,
49.111 nT still exceeded the reference error of 46.904 nT. In the
archive, the correction changed 65 of 128 storm starts.

At the additional start times, root mean square error across hours
five and six fell from 15.369 to 15.346 nT in the archive (11,505
starts) and from 16.739 to 16.694 nT in the received view (9,034
starts). Leaving out any one week preserved both improvements. The
95% intervals for the changes from 4,000 draws of 27-day blocks
were −0.080 to +0.042 and −0.102 to +0.028 nT. Both include zero.
For starts at or below −100 nT, the sixth-hour mean absolute error
rose by 0.037 and 0.017 nT, respectively. Keep this option off by
default. These checks reuse development years.

### Check a simultaneous interruption of all feeds

Set `MODEL_NORM` to the model directory exported for the same chronological
fit. The replay verifies that directory and the input stores before
reconstructing earlier forecasts. The option works in `default` and
`recovery` from 2014 with the assessment sealed.

```sh
julia --project="$F/native" "$F/test/check_silence_alignment.jl" norm 0 "$MODEL_NORM"
julia --project="$F/native" "$F/test/check_silence_alignment.jl" norm 1 "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery --silence-alignment "$MODEL_NORM"
```

The check compares the default fit with and without alignment, first on
the original interruptions and then on a second schedule. Every eleven
hours it takes an ordinary full-hour issue as the last contact. It picks
one unused issue between 65 and 355 minutes later, skipping received
windows where the displayed Dst version changes. It computes all points
before it builds the verification targets. The schedules share storms.
The summaries retain unchanged points and report paired changes with
27-day calendar blocks and single-week omissions. Lead zero pools
the seven hours.

For a gap of g minutes and lead h hours, compare the two trajectories
at t = min(60h, 420 − g) minutes from issue and t + g minutes from the
earlier contact. Interpolate means by the fraction of each hour covered.
Let A be the earlier point minus the current one at that target and B
the same difference for the storm equation. The point adjustment is

```text
clamp((A + B) / 4 * exp((t - 60h) / 462), -10, 10)
```

Screen for an onset using constant driving E in mV/m. Write
F = −7.7 × 5.4 × (E − 0.5) for E > 0.5. With a 7.7-hour lifetime
and no pressure change, the equation dD/dt = (F − D)/7.7 gives
D₁ = F + (D − F) exp(−1/7.7) after one hour. Use D₁ only for
this check. When the current level D has fallen since contact and
F < D, discard positive adjustments under either condition.

* D > −50 nT and D₁ ≤ −50 nT. The last contact preceded an expected onset.
* D ≤ −50 nT and t < 60h. The target lies beyond the shared interval.

This treats the remaining discrepancy after the shared interval as a
passively decaying ring-current contribution. Use the original
trajectories for every lead. The update preserves the hourly and
minimum classes at −30, −50, −100, −150, −200, −250 and −300 nT.
The [forecast guide](../../docs/src/storm-forecaster.md) gives the
receipt and storm conditions.

### Check the first forecast after loading

Run this check in a fresh Julia process with the package environment
instantiated. Supply a trained model folder or omit it to test the
bundled model.

```bash
julia --startup-file=no --project="$F/../.." "$F/test/latency.jl" MODEL_FOLDER
```

The check loads the package and the model, prepares a 40-day synthetic
history and times the first Dst forecast before any warm-up call. It reuses
the wind history and workspace. It also times the wind-speed estimate with
48 hours of plasma missing and with extended memory just past five days.
It reports model loading separately, checks 100 more calls against each
first result and fails if any forecast takes a second or more.
The offline `verify` command checks agreement
on stored issues and reports mean timing after warm-up.

### Check alert timing and equation-only ranges

Use the same run, source tables and sealed dates as for the other checks. Both commands
read the stored results without changing a model, raising an alert or updating the service.

```sh
julia --project="$F/native" "$F/storm.jl" watches norm 2014 2019 1 default
julia --project="$F/native" "$F/storm.jl" fallback norm
```

`watches` accepts the same view and replay options as `outages`, in `default` or
`recovery` mode. It checks ordinary full-hour forecasts. A point alert uses the lower of
the starting level and the forecast minimum. For thresholds of −30, −50, −100 and
−200 nT the report counts point alerts and the extra hours covered by a 5%, 10%, 20%
or 30% watch. Watches use the forecaster's seven-hour crossing probability. The
probability must lie between the largest hourly probability and their sum, and can
increase only by the probability available across the seven hours between levels.
This also applies at −30 nT, where the watches are hypothetical.
An episode ends at the first quiet
or missing forecast hour. A crossing in any of its seven-hour windows confirms a hit.
A miss requires complete observations throughout. Use `hits/resolved` for the episode
hit fraction and `hit_hours/known_hours` for the hourly fraction. A zero denominator
means that the fraction is unknown.

For advance warning, an onset requires 24 preceding observed hours above the threshold
and seven preceding forecasts. Lead time counts uninterrupted alert hours immediately
before onset, up to 48 hours. At each probability threshold this includes point alerts.
The median includes zero for storms with no advance warning.

`fallback` estimates the five error quantiles and the four parameters for delayed or
missing measurements used when no trees are available. The fit uses the training split
alone. It reports training and assessment coverage of the 90% intervals at hours 1, 2,
4, 7 and for the minimum (column 8), with and without the added uncertainty. Each
reported group has at least 60 complete outcomes. Both commands honor `HOLD_SCORES`
and the date restrictions. They supplement the strict assessment.

## Development trial

The modes below leave the model files and the service unchanged. The development storms influenced
the choice of rules and cannot establish performance on future storms. Keep the later period sealed.

| Mode | Forecast |
|---|---|
| `default` | The saved point forecasts and distributions |
| `recovery` | Only the optional plasma correction on the original point forecasts |
| `clock` | The earlier trial using the errors of previous days and two published equations |
| `adaptive` | The clock trial with pressure and delayed Dst adjustments |
| `trial` | The adaptive trial with the plasma correction |

Each interval controller and the clock trial use only outcomes that
can settle on the Dst scale in use at issue. In the received replay,
the monthly reference changes at the start of day nine from February
2011 onward. At 17 UTC on day eight the last two target hours reach
125 minutes of age after that change. Keep both scores on their original
scale. Omit them from later feedback, including after a long interruption.
The archive controller uses the observed hour after 60 minutes.

The clock trial makes these adjustments.

- For quiet station estimates, use the past 90 days of errors at the same UTC hour. Each lead uses only outcomes
  available by the last received page. Shrink the correction as the predicted minimum approaches storm conditions.
- With wind more than seven hours old and a recent station estimate, average the first forecast with the latest
  level. With fresh wind and an uncertain start, the O’Brien–McPherron share can rise to one half by hour seven.
  During predicted recovery with a missing minute index, cap this share at one quarter.
- During a gap in storm measurements, widen the upper side of the first interval for quiet forecasts.
  For the seven-hour warning, mix the fitted distribution with one centered on the Burton minimum within
  the band from −200 to −50 nT. Keep the probabilities at the edges and the lower bound from each hour.

### Check sensitivity to particular storms

Use the ordinary fit for the first command. The other three commands use separate fits
that exclude Dst at or below −200 nT, Dst at or below −100 nT, and driving at or above
10 mV/m, respectively. Rebuild every fit after changing the input archive. Each command
accepts `clock`, `adaptive` or `trial`. These diagnostics leave the evaluation criteria unchanged.

```sh
julia --project="$F/native" "$F/storm.jl" sensitivity norm trial BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" exclusion ext200 trial
julia --project="$F/native" "$F/storm.jl" exclusion ext100 trial
julia --project="$F/native" "$F/storm.jl" exclusion extw10 trial
```

The first report checks how the errors change after removing one storm or one week.
It counts distinct issue and lead pairs in overlapping groups. It also tests the pressure,
plasma, delayed Dst and warning rules. The 95% interval for trial RMSE minus the best
reference RMSE uses 10,000 draws of whole groups. Each draw chooses its best reference
again. Julia uses the same sampling routine as the full-hour check with seed 3. The
original analysis drew multinomial counts with another stream, so interval endpoints
can differ. Holdout reports show all seven leads in both views. Holdout periods are
discontinuous, so replay disables the correction based on past errors for these splits.

The Julia outage report counts every overlapping group with 1 to 29 targets. For each small loss
it removes one represented week at a time and chooses the best remaining reference again. Losses
confined to a single week are listed separately. Losing any comparison still blocks the outage check.
For the stress tests below, set `MODEL_NORM` to the packaged ordinary model. Each simulated outage
uses the same storm hours and all five controls receive the same degraded inputs.

### Test pressure and delayed Dst

The optional adaptive trial keeps the original run available as a control. All measurements come from
the issue-time table. Use the same development stores as above. Both outage checks still return a
failure status on the development data.

```bash
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 adaptive BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 adaptive BASELINE_ROOT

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

These rules are experimental. The live service keeps its existing selection.

### Test a rapid fall with delayed plasma

In Julia, `StormForecaster.forecast(model, history, issue; known, plasma_recovery=true)` enables
only the experimental correction for delayed plasma. The model identity ends in
`+plasma-recovery` for a fitted model. The default is off. Equation-only forecasts are unchanged.
The offline trial below adds the same correction to the adaptive trial. The final command
compares it to the adaptive control and replays the Julia API on the severe starts.

```bash
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 trial BASELINE_ROOT
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 trial BASELINE_ROOT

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
starting standard error in nT capped at four. The full weight applies throughout
the last usable five-minute bin, at ages 7,200–7,204 minutes, and when plasma is
missing. Keep the estimated minimum, intervals and probabilities unchanged.

This rule was selected on development data. In the received outage comparison only
two distinct issues changed. With additional plasma delays of 0, 1, 3, 8, 16, 24, 48,
72 and 96 hours imposed on a common set of storm starts, only three issues changed.
Some individual first-hour errors increased. Multiple delays or leads from one storm
are dependent observations. Both strict outage checks still fail.

### Station forecasts when both wind feeds are missing

The optional station model predicts the change from the current station estimate
to the first hourly Dst value. Fit it from a chronological run, using a new file.
Keep the post-2019 evaluation sealed.

```bash
julia --project="$F/native" "$F/storm.jl" station norm "$STORM_HOME/station.txt"
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 trial BASELINE_ROOT --station "$STORM_HOME/station.txt"
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 trial BASELINE_ROOT --station "$STORM_HOME/station.txt"
```

The same option works with `outages` and `full`. In Julia, pass
`station_model=load_station_model(path)` to `forecast` with a fitted storm model.
The file records the input order, coefficients, first eligible issue, sample count and
checksum. The forecast identity includes the first 16 hexadecimal digits of the checksum.
Use the same file for assessment and forecasting.

Fit on ordinary training rows with as-received index data, positive station error
estimates and complete station inputs. The predictors use the current level, changes in
the index and Dst, index variability, offset, uncertainty and UTC time. They exclude wind
and forecasts trained on the target. Scale each column by its root mean square with a
floor of 0.001. For n examples spanning w distinct seven-day blocks, add n/√w times
the sum of squared coefficients, including the intercept, to the squared error loss.
Leave 168 hours after the final training target before the first permitted forecast.

The station model alone applies when the field is unavailable, the plasma is missing or
at least five days old, and the index is at most ten minutes old. The field expires
after two days. Both missing streams use the age marker of 7,200 minutes. The last
usable plasma bin can also have an age of 7,200–7,204 minutes before it expires.
The regression requires complete inputs and a positive station error no larger
than 18.541033 nT at single precision, the maximum in the 2012–2013 training
sample. Larger errors can drive the linear fit to a physical limit. The service
skips that fit and still uses the reported uncertainty for its intervals.
The first point can lower the predicted minimum.

To also test a second-hour adjustment, write a separate version 2 file.

```bash
julia --project="$F/native" "$F/storm.jl" station norm "$STORM_HOME/station-carry.txt" --carry
```

Use this file with `--station` in replay or with `station_model` in Julia. Its checksum
includes the version. With both wind feeds lost and a level at or below −50 nT,
let A and B be the original first two points and C the first station prediction.
Average B + (C − A), which retains the predicted change, and (B + C)/2, which
moves halfway toward C. Keep B if replacing it would change which of the four
storm thresholds it reaches. The second point can also lower the minimum.
Neither version changes hours three to seven, probabilities or intervals.
Without `--carry` the file and second point retain their original form.

In the 2014–2019 development replay, 2,460 of 2,461 qualifying issues had complete
inputs. Across all 2,461, first-hour RMSE fell from 3.498 to 3.410 nT against the
uncorrected trial. Among 51 starts at or below −50 nT it fell from 8.734 to 7.937 nT.
Those starts covered only 29 weeks. The weekly resampling interval for the latter
difference includes zero. The archive view was unchanged. Both strict outage checks
still fail, so this remains a development option.

### First-hour ground correction during a long plasma outage

This optional experiment uses the archive view and a chronological split.
Keep the original archive store with the training table. Julia verifies its
ground index, hourly Dst and time origin against the training record.

```bash
julia --project="$F/native" "$F/storm.jl" ground norm "$STORM_HOME/ground.txt"
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 recovery BASELINE_ROOT --station-response --dst-lag --plasma-relaxation --ground "$STORM_HOME/ground.txt"
```

The fit uses first-hour errors from held-out training folds at ordinary
starts of −50 nT or lower. The 26 inputs describe recent index changes
and the differences between the five-minute index and hourly Dst over
the past week. The ridge penalty uses the number of distinct weeks.
The first eligible issue follows the entire parent training period and
the 168-hour gap. Use a new file for each fit.

In Julia pass `ground_model=load_ground_model(path)` to `forecast` with
the matching fitted model. The index must have zero reported error.
Both the index and field must be at most ten minutes old, the last hourly
Dst must be current and plasma must be over 30 hours old. The adjustment
applies only to levels in (−100, −50] nT when the original first-hour
forecast exceeds −100 nT. It can lower the seven-hour minimum and leaves
the other hourly points, probability estimates and ranges unchanged.

In the development comparison, first-hour RMSE on 34 starts at or below
−50 nT during prolonged plasma loss fell from 6.764 to 6.488 nT. The best
reference reached 6.603 nT. The choice of storm levels was informed by
these years. The second and seventh hours still missed the reference and
the strict outage assessment still failed.

### Second-hour ground activity during the same outage

For a file covering both hours, keep the complete archive with the run.
The trainer verifies the wind columns, rebuilds the trees for each
held-out fold, checks its ordinary second-hour points against the saved
forecasts, then repeats the forecasts with two days of plasma removed.

```bash
julia --project="$F/native" "$F/storm.jl" ground norm "$STORM_HOME/ground2.txt" --activity
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 recovery BASELINE_ROOT --station-response --dst-lag --plasma-relaxation --ground "$STORM_HOME/ground2.txt"
```

This file requires `plasma_relaxation=true` with the Julia forecast API.
The second-hour fit uses the root mean square of five-minute and hourly
index changes over the previous one, six and 24 hours. A seventh term
compares the forecast with a 12-hour exponential recovery at the current
activity level. A weighted ridge fit predicts the residual. Julia reduces
its magnitude by 1.96 times the standard error estimated by leaving out
one week at a time, stopping at zero. The fit file stores a triangular
factor of the resulting covariance matrix.

The field, index, Dst and plasma age requirements are the same as for
hour one. The second hour requires a starting level at or below −50 nT.
For starts above −100 nT a predicted fall is left unchanged. The fit
rejects any change in either hour’s classification at −50, −100, −200
or −300 nT. The separate minimum can move lower. Ranges and storm odds
remain unchanged.

On the 34 development starts the two-hour file gave a first-hour RMSE of
6.496 nT. It changed 26 second-hour points. Second-hour RMSE
fell from 9.615 to 9.456 nT. A 95% interval for the change from 10,000
weekly resamples was [−0.426, 0.032] nT. The best control reached 8.111 nT.
The years used to select the rule enter this comparison. Both hours are
experimental and the strict outage assessment still fails.

### Test weak driving during a long plasma outage

Use `--plasma-relaxation` with `assess`, `full` or `outages`. It works alone and with
the station model. To run both corrections on the same trial, use

```bash
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 trial BASELINE_ROOT --station "$STORM_HOME/station.txt" --plasma-relaxation
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 trial BASELINE_ROOT --station "$STORM_HOME/station.txt" --plasma-relaxation
```

In the Julia API set `plasma_relaxation=true` when calling `forecast` with a fitted
model. The rule requires a starting level at or below −50 nT, current driving below
2 mV/m, field and index ages at most ten minutes, and plasma older than 30 hours.
It gives a one-sixth share to the Burton equation with relaxing wind in hours two
through five. The minimum can move down to match a lower hourly point. This rule
leaves the other hours, intervals and odds unchanged. If both plasma options are
enabled, the rapid-fall correction runs first.

To reproduce the choice of hours and weight, use the matching model folder and run
`julia --project="$F/native" "$F/test/check_relaxation.jl" norm "$MODEL_NORM"`.
The calculation imposes a 48-hour plasma delay on ordinary archive storm starts. In five chronological comparisons starting in 2001, 2004, 2007, 2010
and 2013, only hours two through five improved in every window. The mean fitted
share for those hours over 8,687 earlier weak-driving starts was 0.1674. The base
model used those years for training. These comparisons informed the rule and cannot
establish its performance on future storms.

On 34 archive storm starts with plasma older than 30 hours, 25 qualified.
Across all 34, three-hour RMSE fell from 12.940 to 12.537 nT. The strongest
reference scored 12.601 nT. The one-, two- and seven-hour comparisons still
failed. Repeating one storm at several delays does not supply independent events.
Keep this correction off by default.

### Split the current during a prolonged plasma delay

Use the fixed seventh-hour weights for chronological archive forecasts
from 2014-01-01 00:00 UTC. They use training data through 2013. The
forecast API and replay reject earlier use. Add `--plasma-partition` to
`--plasma-relaxation` in `default` or `recovery`. The corresponding
`forecast` options are `plasma_partition=true` and `plasma_relaxation=true`.
In addition to the weak-driving limits above, require a usable ground level,
zero reported level error and Dst less than one hour old. The adjustment
leaves the ranges and odds alone. It rejects a change across −50, −100,
−200 or −300 nT and lowers the minimum if necessary.

Let `Y = level + 11 = F + S` in nT. Use the ten-minute index mean on the
Dst scale as the level at the end of the latest ground bin. The fast
and slow components obey `X' = −X/τ − g w b`, where `b = max(−Bz,0)`
in nT arrives ten five-minute bins after measurement. The pairs `(τ,w)`
are (3 h, 0.8) and (24 h, 0.2). These time constants and the split of
the input are modeling choices. For `r = exp(−1/(12τ))`, one step gives
`X[n+1] = r X[n] − g τ w (1−r) b[n+1]`.

To find the present fast component F and the response g per hour, sum
the preceding inputs separately for each component as
`B(k) = τ w (1−r) Σ(r^(j−1) b[1−j], j=1…k)`. Substitution of `S = Y−F`
in the two recurrences gives a linear observation for each lag k, with
`a = (r_fast/r_slow)^k`.

```text
r_fast^k Y[−k] − a Y = (1−a) F + (B_fast(k) + a B_slow(k)) g
```

Use half-hour lags through six hours. Estimate the earlier level by
adding the change in the ten-minute index mean to Y. Skip a missing
mean or a lag missing more than a quarter of its field measurements.
Count other missing inputs in the fit as zero. Minimize the sum of squared
residuals plus `(F−Y/2)^2/4 + 100(g−2)^2`, with `Y ≤ F ≤ 0` and `0 ≤ g ≤ 6`.
The penalty alone gives the solution when no lag qualifies.

Advance from the last ground bin to issue and through seven hours.
Use measured fields up to their own cutoff. Fill holes with the last
half-hour mean of b and let this mean decay with a six-hour time constant
after the cutoff. Average the twelve endpoint pairs during hour seven
and subtract 11 nT. Give the result a 3/8 share, halved unless O'Brien
and McPherron with predicted driving agrees on the direction of change.
When the nominal fifth percentile is at or below −100 nT, use only a
1/32 share of that percentile with the original point.

Reproduce the weight selection and run the ordinary outage comparison
with the matching packaged model.

```sh
julia --project="$F/native" "$F/test/check_plasma_partition.jl" norm "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 0 recovery --plasma-relaxation --plasma-partition
```

The check delays plasma 48 hours at ordinary archive starts of −50 nT
or lower with fresh field, index and Dst, zero level error and seven
observations. It retains starts outside the weak-driving gate with
unchanged points. The point trees and second-opinion fit exclude the
issue year's fold. The quantile trees separately exclude the corresponding
paired-year fold. The equation, spread and range scaling use the full training
period. In three-year periods from 1995 through 2013 and on their pooled
targets of −100 nT or lower, minimize the worst fractional change in
squared error. Reject any increase in any period, including its severe
targets when present. Search shares 0…32 divided by 32 for the projection
and 0…8 divided by 128 for the lower tail. The check refits the weights
of this particular rule. Other time constants, cutoffs and comparison
rules were explored during development.

On 13,678 training issues the error fell from 20.028 to 19.950 nT.
Fitting the shares on earlier issues with a 176-hour gap also improved
each of five later training periods beginning in 2001, 2004, 2007, 2010
and 2013. In 2014–2019 the imposed delays gave 18.258 and 18.246 nT
on 2,780 issues. These replays reuse storms and informed development.
On the 34 scheduled starts the seventh-hour error fell from 12.943 to
12.507 nT. The best reference gave 12.546 nT. Removing one week at a
time erased the lead over the best remaining reference in eight of
21 cases. The strict outage test still fails. Keep this option off by
default.

The fixed shares apply only to the chronological run. For a storm holdout,
call the check with the holdout run name and its own model folder. With
the −200 nT holdout the refit on 14,334 training issues selected two
zero shares. It left all 2,074 delayed test forecasts unchanged.

### Station response during delays and storms

The additional `station_response=true` option works in the Julia API and in
`default` and `recovery` replays. The other modes already adjust the same points.
In development, compare the following command with the same call omitting
`--station-response`. Both runs require the same model, station file and rows.

```sh
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 1 recovery BASELINE_ROOT --station "$STORM_HOME/station.txt" --station-response
```

The first two rules need a station estimate at most ten minutes old with positive reported
error. For partial wind loss the first rule needs the station model. If the field
is more than seven hours old and the current level is above −50 nT, average the
first-hour station forecast and the original point. Excluding complete outages,
this changed 1,100 received forecasts in 2014–2019. First-hour RMSE fell from
3.381 to 3.305 nT. The change was negative in each of the six years. Using the
same blend during storms added a loss on eight starts and was rejected.

The second rule uses the pressure term from the offline trial. It requires a
starting level at or below −50 nT, driving of at least 2 mV/m and both wind
streams at most ten minutes old. Square the past hour's mean root pressure
to obtain P in nPa. The weight is (P²−9)/(P²+9). At lead h from five to seven,
use the nominal median m and fifth percentile q to set s = (m−q)/1.64485.
Subtract (h−4)/3 times the weight times s times the standard normal density at
(−100−m)/s from the point. Missing pressure leaves the forecast unchanged.
The nominal range includes the reported station error. A user-supplied width
does not change the point. The largest positive `level_error` among the received
training rows in 2012 and 2013 was `18.541033f0` nT. Compare at Float32 precision
in both the service and replay. Larger errors still widen the ranges but
disable this pressure correction. Otherwise the width alone can drive the
point to the physical limit even when wind and station readings stay fixed.

Of 437 full-hour starts affected, seven-hour RMSE fell from 21.586 to 20.844 nT.
It rose in 2014 and 2017. The 95% weekly bootstrap interval for the pooled
change included zero. These are development results. Keep the option off by
default and retain all outage comparisons in the assessment.

Check paired first-hour errors on affected rows and hours five through seven
on affected ordinary full-hour starts with
`julia --project="$F/native" "$F/test/check_station_response.jl" norm "$STORM_HOME/station.txt"`.
It resamples whole weeks 5,000 times.

A third rule applies to a zero-error index up to ten minutes old and hourly
Dst at least an hour late. If the start is above −50 nT and a lead point
forecasts a storm below −50 nT, give the O’Brien equation with predicted
driving one percentage point of weight for each nT below that threshold,
up to 50%. Use the same relaxing pressure as the reference equation.
Keep the original two-hour point when the newest plasma observation trails
the newest field measurement by at least 180 minutes. The three-hour speed
window then contains no measurement. The gap is measured between the two
observations, so it stays the same between five-minute updates.

In a development simulation, hourly Dst was delayed three hours and plasma
six or 24 hours. The starts had a minute index at or below −20 nT or a field
magnitude of at least 10 nT in the preceding hour. Removing the blend at
hour two reduced RMSE by 0.023 and
0.016 nT respectively on 310 and 353 forecast crossings in 2014–2019.
The 95% intervals from resampling weeks included zero. Removing the blend
at all leads raised the pooled error at hours three through seven.
The simulation omitted the windows of the storms reaching −200 nT.

On the original 2014–2019 archive comparison the exception changed no point.
The crossing rule still affected 29 issues. For a four-hour delay, six-hour RMSE on
636 issues fell from 9.448 to 8.328 nT. Several years showed higher errors
among the few changed forecasts. All three longer plasma outage losses
remained. To repeat the archive assessment use

```sh
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 recovery BASELINE_ROOT --station-response --dst-lag --plasma-relaxation
```

### Check a falling ground index during wind interruptions

The `--ground-decline` option requires chronological `default` or
`recovery` forecasts from 2014 onward. It is off by default. To compare
the fitted corrections, use the same storm, wind, station and ground
fits in both runs. Set `STATION` to the station carry fit, `GROUND` to
the ground fit and `GAP` to the corresponding wind gap file. The received
view uses the station fit and omits the separate ground fit.

```sh
julia --project="$F/native" "$F/test/check_ground_decline.jl" norm 0 "$MODEL_NORM" "$GAP" "$STATION" "$GROUND"
julia --project="$F/native" "$F/test/check_ground_decline.jl" norm 1 "$MODEL_NORM" "$GAP" "$STATION" "$GROUND"
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery --station "$STATION" --station-response --dst-lag --index-gap --index-trend --delay-consensus --plasma-injection --wind-gap "$GAP" --dst-offset --silence-alignment "$MODEL_NORM" --ground-decline
```

The paired check reconstructs the gains from training predictions. It
uses targets ending by the start of 2007 and a base model fitted with
interleaved folds through 2013. For a linear decline, the mean of the
first hour differs from the starting value by half the hourly rate.
The median of the three ground rates must be more negative than this
implied rate. The smaller decline supported by the excess rate and the
last equation error drives a decaying input. The response is averaged
over each forecast hour. The fit takes the smaller nonnegative gain
across the two views and allows no increase with lead time.

The additional 2014–2019 schedule uses ordinary hours in both views,
excluding all original outage times. It includes the issue at midnight
on 1 January 2014, whose last completed hour belongs to 2013. The two
views use the same random draws for the type and duration of each loss.
All forecasts precede construction of the verification targets. Hours
and storms can overlap between schedules. Compare the results for field
delays, missing plasma and missing wind separately. The two schedules
are development checks. A change in mean error can hide losses on
individual cases. Repeat the strict command without `--ground-decline`
to see which comparisons change.

### Check short declines when both wind feeds are delayed

Use the same measured table and history stores as for `norm`. Leave the
post-2019 assessment sealed. Create a fresh `$STORM_HOME/runs/cal`
folder and save this earlier split in its `split.json`. Set `MODEL_CAL`
to a new model folder.

```json
{"train": [720, 105000], "test": [105192, 166559]}
```

```sh
julia --project="$F/native" --threads=4 "$F/storm.jl" train cal 720 105000
julia --project="$F/native" "$F/storm.jl" package cal "$MODEL_CAL" "early calibration"
julia --project="$F/native" "$F/storm.jl" verify cal "$MODEL_CAL"
julia --project="$F/native" "$F/test/check_short_decline.jl" calibrate cal "$MODEL_CAL"
```

The calibration uses training outcomes ending before 2007. For each
delay or loss of both wind feeds it compares two forecasts from the
same omitted group of trees. The second restores the wind available
at issue and keeps the ground inputs fixed. A constant ground offset
cancels from the ten-minute difference. Divide that difference by
one sixth of an hour and limit the fall to 50 nT per hour.

For each of the first three leads, regress the forecast change and
the observed residual separately on this rate through the origin.
Omit one calendar year or one 27-day block at a time. Use the smallest
slope across omissions, both responses, both types of interruption and
both data views. The calibration requires zero station uncertainty.
The forecast also accepts supported station estimates. The additional
five- and fifteen-minute checks were chosen during 2014–2019 development.

Use the `norm` fits from the previous check for the following comparisons.
Run the strict test with and without `--short-decline`.

```sh
for v in 0 1; do
    for schedule in original hours rotating long; do
        julia --project="$F/native" "$F/test/check_short_decline.jl" "$schedule" norm "$v" "$MODEL_NORM" "$GAP" "$STATION" "$GROUND"
    done
done
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 1 recovery --station "$STATION" --station-response --dst-lag --index-gap --index-trend --delay-consensus --plasma-injection --wind-gap "$GAP" --dst-offset --silence-alignment "$MODEL_NORM" --ground-decline --short-decline
```

The original check distinguishes all outage rows from issued forecasts.
The second schedule repeats the full-hour test above. The other two
use ordinary issue times between hours, excluding all original outage
times in either view. One holds the wind at a cutoff that resets every
25 hours. The other withholds the last 25 days of wind. The schedules
share storms and verification hours. They measure sensitivity to issue
times and missing inputs.

Across the seven leads the changes in root mean square error (RMSE)
and mean absolute error (MAE) were small. Negative changes mean lower
error. Values are in nT. The first row includes the withheld cases for
comparison with the strict test. The other rows use issued forecasts.

| Schedule | Archive RMSE | Archive MAE | Received RMSE | Received MAE |
|---|---:|---:|---:|---:|
| Original | −0.00098 | −0.00019 | −0.00140 | −0.00034 |
| Full hours | −0.00211 | −0.00059 | −0.00192 | −0.00096 |
| Rotating cutoff | −0.00466 | −0.00166 | −0.00540 | −0.00273 |
| 25 days without wind | −0.00405 | −0.00138 | −0.00396 | −0.00186 |

For the original schedule, both errors rose among the changed forecasts
in 2016 in the archive and in 2018 in the received view. MAE also rose
for received wind delays overall. The strict comparisons still lost
160 of 646 groups in the archive and 120 of 609 in the received view.
Keep this option off for a baseline run.

### Check point estimates when Dst arrives late

Use `forecast(...; dst_offset=true)` with a fitted model. The option
adjusts the first three point estimates. The separate `--dst-lag`
option below adjusts the distribution. Both are off by default.

```sh
julia --project="$F/native" "$F/test/check_dst_offset.jl" norm 0 "$MODEL_NORM"
julia --project="$F/native" "$F/test/check_dst_offset.jl" norm 1 "$MODEL_NORM"
julia --project="$F/native" "$F/storm.jl" outages-all norm 2014 2019 0 recovery --dst-offset
```

The first two commands compare paired forecasts in the chronological
2014–2019 development period. The archive run also tests starts on the
hour and half hour outside the original delayed-Dst schedule. At each
candidate start it withholds two to six hourly reports and screens on
the resulting ground estimate (at or below −40 nT). It computes every
forecast before constructing the targets. It reports both affected
and unchanged forecasts together, with a separate row for starts at
or below −50 nT. Different issue times can share the same storm.

Repeat the last command without `--dst-offset` to compare the strict
outage results. A smaller average error does not imply that every lead
and storm subgroup beats the best reference. The command exits with
a failure when any required comparison fails.

### Range when hourly Dst is delayed

Use `forecast(...; dst_lag=true)` in Julia. For a paired development comparison,
repeat the following command without `--dst-lag`. The flag can also accompany
`--station` and `--plasma-relaxation`. The `trial` and `adaptive` modes already
adjust delayed Dst and reject a second calibration.

```sh
julia --project="$F/native" "$F/storm.jl" assess norm 2014 2019 0 recovery BASELINE_ROOT --dst-lag
```

The estimated offset between the minute index and hourly Dst grows less reliable
as the hourly reading ages. Let L be the number of complete hours late, capped
at six. For L ≥ 1, the first-hour median moves a fraction (L−1)/10 of the way
from the current offset to the six-hour average. At normal score z, a distance
r from the median becomes sqrt(r² + Lz²) nT, on the same side of the new median.
This uses the same offset and additional variance as the earlier offline trial.
It requires a minute index at most ten minutes old with zero reported error.

The lowest fitted knot and its extrapolation retain their original values.
The correction runs only when this knot is above −50 nT and the second adjusted
knot stays above the first. The storm probabilities, hourly point estimates and
expected minimum therefore stay fixed. The equation-only fallback is unchanged.
Use `replay_distribution(d,h,i)` for the complete distribution. The seven
reported quantiles alone do not specify its preserved lower slope.

To compare 90% interval scores on every eligible 2014–2019 issue, run
`julia --project="$F/native" "$F/test/check_dst_lag.jl" norm`. This also checks
that the points and storm probabilities agree exactly, and resamples whole
weeks for the paired change in score. These are development comparisons.

Of 3,773 eligible archive forecasts, 3,207 changed. The central 90% interval
contained 3,388 observations, up from 3,221. Its mean width rose from 11.44
to 12.77 nT and its mean interval score fell from 16.84 to 16.37 nT. The
95% interval for the paired score change was −0.70 to −0.25 nT. This check
leaves the point forecast comparisons open. The option is off by default.

### Check full hours

The `full` and `assess` commands exit nonzero on any of the following
failures at 1, 2, 3, 4, 6 or 7 hours.
The two checks cover the selected data view and period. They do not authorize deployment.

- C2 requires paired hours in each requested year, at least 50 pairs per lead overall and no
  higher RMSE than the best deciding reference in any deciding group with at least 50 pairs.
  With 1,000 or more pairs the 95% interval for each difference must be finite and below zero.
  If the upper endpoint is close enough to zero for rounding to change the decision, the check
  uses exact sums of squared errors for the same weekly draws and the same 97.5th percentile.
- C3 requires the before-onset warning comparisons to pass at both −50 and −100 nT. A threshold
  with no qualifying storms fails.
- C4 requires better mean CRPS and Brier scores than both stored mixtures and the O’Brien–McPherron
  reference with historical errors. Require 20 or more events at each of −50 and −100 nT for
  the Brier comparisons. Also check −200 nT when it has at least 20 events.
- C5 requires 88–92% coverage overall and at least 85% in each group known at issue with 200
  or more pairs. Check for complete, ordered intervals and a lower mean interval score than
  both stored mixtures on the paired hours.

C4 compares the Brier scores for the stored probabilities. C5 compares
interval scores before rounding. Close comparisons use exact sums for
these two scores. The full-hour report prints only after all seven leads
and the onset comparisons have been evaluated.

### Solar-wind speed during a long plasma outage

Run the comparison on the existing archive and real-time wind stores.

```sh
julia --startup-file=no --project="$F/native" "$F/test/check_outage_speed.jl"
```

At 00 and 12 UTC, hide the last 48, 96 or 168 hours of plasma. Compare
`forecast_outage_speed` with holding its current half-hour speed estimate
fixed. Both estimates use the same magnetic field. Require at least nine
observations per target hour and pair all seven hours. The report counts
issues without adequate magnetic data separately from incomplete targets.
The 95% intervals resample paired 35-day blocks 10,000 times.

Development RMSE in km/s for 2014–2019 is pooled across the seven leads.
Each delay uses 4,188 issues as received and 3,154 in the archive.

| Missing plasma | Held estimate, received | Rotation blend, received | Held estimate, archive | Rotation blend, archive |
|---|---:|---:|---:|---:|
| 48 h | 73.06 | 68.36 | 73.94 | 69.27 |
| 96 h | 81.60 | 74.35 | 83.40 | 76.25 |
| 168 h | 85.75 | 77.42 | 87.14 | 78.96 |

The blend reduced speed error at each lead in each view, including
the earlier comparisons through 2013. It preserves the original 600 km/s
class and therefore cannot recover missed crossings. Feeding a speed
adjustment into the Dst model gave mixed results. This comparison is
separate from the strict Dst outage check.

To compare `extended_memory=true` against the default rotation estimate,
add `--extended-memory` to the command. The delays are 7,205 minutes
(the first sample past the five-day cutoff), 144, 168 and 216 hours.
For this comparison the report gives all delays in minutes and uses
the default rotation estimate as its baseline. The extension keeps the
older speed and field history with weight (240 − age in hours) / 120
between days five and ten. It retains the default for an hourly field
of at least 15 nT or a change in the 600 km/s classification.

For seven days without plasma, pooled RMSE in 2014–2019 fell from
77.42 to 75.87 km/s as received and from 78.96 to 78.22 km/s in the
archive. The respective 95% intervals for the changes were
[−3.42, 0.30] and [−2.65, 1.17] km/s. Both include zero. The option
remains experimental and has no effect on Dst.

### Magnetic estimates during a plasma outage

Use the Julia trainer on the virtual L1 archive. Select a new output
directory. The fit needs the wind store alone. For the comparison,
set `STORM_REALTIME_STORE` to the received wind store and `MEASURED` to
the archive built on the spacecraft clock.

```sh
export STORM_ARCHIVE_AXIS=virtual_l1
export STORM_ARCHIVE_STORE="$STORM_HOME/archive"
fit="$STORM_HOME/outage-model"
julia --startup-file=no --project="$F/native" "$F/test/fit_outage_wind.jl" "$fit"
for model in rolling "$fit/outage_wind.txt"
do
  julia --startup-file=no --project="$F/native" "$F/test/check_outage_wind.jl" "$model" virtual_l1 "$STORM_ARCHIVE_STORE"
  julia --startup-file=no --project="$F/native" "$F/test/check_outage_wind.jl" "$model" measured "$MEASURED"
  julia --startup-file=no --project="$F/native" "$F/test/check_outage_wind.jl" "$model" received "$STORM_REALTIME_STORE"
done
```

The rolling comparison refits every three years from 1998 through 2013.
The frozen fit uses starts every six hours from February 1995. Its last
target precedes 1 January 2014 by more than 176 hours. For each start
the trainer hides 48, 96 or 168 hours of plasma. The field profile
requires the latest vector, at least four valid vectors in each of the
two most recent half hours and 54 in six hours. For total field strength
`B` and unit direction `b`, magnitude variation is
`Var(B)/mean(B)^2` and direction variation is `1 - norm(mean(b))^2`.
These distinguish a turn at fixed strength from compression along a
fixed direction.

For speed, the seven residuals relative to rotation are projected on
`1` and `j-4`, where `j` is the forecast hour. Divide their sum by seven
and their inner product with `j-4` by 28. Fit the two coefficients by
ridge regression on 59 features, including the intercept. Only baselines
below 600 km/s and fields below 15 nT enter that fit. Both limits are
also enforced at issue. Pressure uses the first 21 features, a separate
fit at each lead and a half weight on 2 nPa. Scores retain 2 nPa on
every paired hour without a pressure estimate. The supported rows
are reported separately. No replacement value enters the Dst forecast.

For 2014–2019, each comparison used the same complete seven-hour
observations at 00 and 12 UTC. Of 4,382 requested starts on the received
clock, 4,337 had usable field coverage, 4,188 paired for speed and 4,158
for pressure. The following are development results. The comparisons
informed method development, including the checks on rapid field rises.

| Plasma gap | Rotation RMSE (km/s) | Adjusted RMSE (km/s) | 95% interval for change (km/s) | Pressure RMSE (nPa) |
|---|---:|---:|---:|---:|
| 48 h | 68.36 | 60.97 | [−8.56, −6.19] | 1.183 |
| 96 h | 74.35 | 65.68 | [−9.97, −7.36] | 1.177 |
| 168 h | 77.42 | 68.56 | [−10.62, −7.06] | 1.176 |

The 2 nPa reference scored 1.273 nPa. The intervals use 10,000 paired
resamples of 27-day blocks. The script also gives 35-day intervals,
per-hour scores, counts of worse forecasts and results by regime.
Some small fast-wind groups lost pressure accuracy at individual leads.
In the 218 cases with a rise of at least 50% between adjacent 15-minute
means, the 48-hour speed change was −1.22 km/s with interval
[−4.89, 2.47]. The speed correction preserves the 600 km/s classification.
The model stays optional.

### Check outage performance

The `outages` and `assess` commands exit nonzero on a failed comparison after
printing the report. The check requires paired observations for each of the seven outage types and each
quarter of the hour at every scored lead. It counts an outage loss even with one paired observation. For
outage groups with at least 200 targets it also requires at least 85% coverage. Within each quarter the
point forecast must beat the best reference and coverage must be between 85% and 95%, inclusive.
An invalid forecast or unordered quantiles stop both scorers even in ordinary reporting mode.
Strict checks also require finite reference forecasts, start levels and a single data view.
The outage check rejects unrecognized loss codes, invalid ages and arrivals after issue.
Missing observations may still prevent pairing.

For persistence, use the latest usable ground level. If it is unavailable, scan
the 240 completed hours before issue for the newest Dst received by the cutoff.
The service stops reporting Dst age after five days. This limit does not shorten
the ten-day comparison window. With no reading in that window, the reference
starts at −11 nT. The two comparison equations carry an old value for at most
24 hours. Regenerate the reference files after changing the input history.

The current development trial fails the outage check. This option checks only outages and quarter hours.

### Learn weights from earlier storms

To reproduce the separate received-input experiment, set `PRIVATE` to a **new** directory outside the
repository. The first command creates it. Keep the CSV private because it contains observations.

```bash
julia --project=. --check-bounds=yes "$F/test/storm_rows.jl" "$MODEL_NORM" "$PRIVATE"
julia --project="$F/native" "$F/storm.jl" blocks "$PRIVATE/pairs.csv" BASELINE_ROOT
```

All six versions of an issue stay in one storm. A gap longer than seven days starts another storm.
For each sensor condition and lead, minimize the sum of storm mean squared errors plus
`1000 * sum(w^2)` in squared nT. The nonnegative weights on the original forecast, persistence and
the two equations with predicted wind sum to at most one. The trial gets the remainder. The fit uses
only starts at or below −50 nT as estimated under that condition. It first becomes available seven days
plus 485 minutes after a storm's last issue. A delayed page delays access to the fit as well.

The paired experiment and the ordinary outage report use different samples. A lower error on the paired
sample cannot override a loss in the ordinary report. These weights remain experimental.

## Supplementary Julia diagnostics

### Inspect the pre-2020 input stores

Use the ingestion project to print the historical coverage summaries. The
`shown` calculation compares the two rounded levels before choosing a version
by day of the month. Station coverage uses the order in `minutes.txt` and the
eighth column for Dst4. No later hours enter these summaries.

```sh
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" ace MINUTES/ACE
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" spacecraft MINUTES/DSCOVR
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" stations "$STORM_HOME/stations"
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" shown KYOTO_FILE "$F"
julia --project="$F/ingestion" "$F/diagnostics/input_quality.jl" latitude LOCATIONS
```

The latitude report fits the historical two-sided wave on records through
December 2019 and lists long gaps, periods and residual errors. Its last
gap can differ from the full archive, which has later observations. Append
`CHECK.npy` to compare the file hours and filled hours separately with an
hourly XYZ array of shape `(hours, 3)` starting at 1995-01-01 00:00 UTC.
This report does not reconstruct positions available at forecast time.

### Compare forecasts and groups of storms

Keep the later assessment sealed and leave `HOLD_SCORES` unset when scoring.
The commands below read the existing runs and stores. They write no model,
controller state or forecast history. Use the native checks above for decisions.
These extra tables describe the same samples and make retrospective selections explicit.

To inspect the two annual exports and their time labels, run

```sh
julia --project="$F/native" "$F/diagnostics/annual_counts.jl" BASELINE_ROOT
julia --project="$F/native" "$F/test/anchor_reference.jl" "$STORM_HOME/archive" BASELINE_ROOT
```

The inventory counts rows by run and lead and missing values by column.
It includes only issues from 2014–2019 whose seventh target is still in that period.
The anchor check compares `latest_dst_nt` with the archive during the first week
of 2014, both at the issue hour and one hour earlier.

For additional bootstrap tables, use one or more runs in `default` mode.
Replace `RUN1 RUN2` with run names whose test rows are disjoint. All runs must
use the same issue table. Each keeps its own fitted tail and reference errors.
The interval controller follows the combined series in issue order.

```sh
julia --project="$F/native" "$F/diagnostics/collection.jl" full 2014 2019 0 BASELINE_ROOT norm
julia --project="$F/native" "$F/diagnostics/collection.jl" outages 2014 2019 1 norm
julia --project="$F/native" "$F/diagnostics/collection.jl" watches 2014 2019 1 RUN1 RUN2
```

`full` and `outages` return a failing status if the corresponding native comparison fails.
The warning tables show the operating points matched on the evaluated outcomes.
Do not use those retrospective cutoffs for live alerts. The confidence intervals use
whole weeks, or whole storms for held-out storm reports. The diagnostic resampling
uses the native streams. The historical implementation used different random draws
for some intervals.

Use `training` for the training years and `excluded` for a split with `leave_out` or
`leave_out_wind`. Training diagnostics share estimates with the fitted model,
including equation and calibration parameters. In the exclusion report, conditions
selected on future outcomes and the lowest verified hour of each storm are descriptive.

```sh
julia --project="$F/native" "$F/diagnostics/fit_components.jl" norm
julia --project="$F/native" "$F/diagnostics/regimes.jl" training norm 0
julia --project="$F/native" "$F/diagnostics/regimes.jl" excluded ext200
julia --project="$F/native" "$F/diagnostics/check_months.jl" norm 1
julia --project="$F/native" "$F/diagnostics/size_of_errors.jl" norm
julia --project="$F/native" "$F/diagnostics/later_wind.jl"
```

The component report reads the saved single-precision stage outputs. Wind,
pressure and equation errors can differ in their last digits from the values
printed during historical training before rounding. It reconstructs the training
wind ranks and the second equation's fold coefficients, then reports errors and
interval coverage on the run's test rows. The eighth target is the lowest level
in the next seven hours. The fraction outside the fitted 99.8% interval uses
the training calibration sample. Only the fit log reports this fraction.

The monthly table compares six controller step sizes. The error-scale study fits
alternative Gaussian scales on a training subset and shows the retrospective minimum
loss over the original multipliers on each sample. Neither updates the deployed
calibration. The wind study uses the first `19 * 365` days of five-minute archive
measurements beginning in 1995.

### Paired development diagnostics

`trial_details.jl` accepts `clock`, `adaptive` or `trial` with either view. The
`blocked` comparison requires view `1` and the private paired CSV from the earlier
storm experiment. All four use the `norm` run for 2014–2019.

```sh
julia --project="$F/native" "$F/diagnostics/trial_details.jl" trial 1
julia --project="$F/native" "$F/diagnostics/trial_details.jl" blocked 1 "$PRIVATE/pairs.csv" BASELINE_ROOT
julia --project="$F/native" --check-bounds=yes "$F/test/trial_cases.jl"
```

For the before-onset Brier scores, `original` uses the unmodified forecasts.
`historical` repeats the paired table with the original hourly probabilities
and the candidate distribution at the two band limits. `current` uses the
candidate distributions throughout, as in the full-hour check.
`trial_cases.jl` uses both views of the ordinary development split. It makes
temporary cases for `test/check_trial.jl`, which independently checks the
clock, pressure and plasma recovery adjustments and the probability of crossing.

## Historical reference

The original Python research scripts and their tests remain available to reproduce earlier experiments
and to check Julia results independently. They have their own dependency file. They are outside the
Julia path for data preparation, fitting, verification, scoring and serving. The historical copies of
the sensitivity and plotting scripts still use their original environments. A run made with the old launcher has a
different checkpoint format. Start a fresh directory for the Julia trainer.

The range trees receive the same single-precision inputs used during fitting. The service
rounds the equation and corrected values at the table boundaries before computing the two
differences for the trees. It retains the original precision of the point forecasts.
Recheck older deployments at tree thresholds when upgrading the service.

The packaged model and its checksum list are the unit of deployment. Floating-point reductions in
independent fits can differ across platforms. Reuse the same verified model on all serving hosts.
Keep issue histories and run folders private.
