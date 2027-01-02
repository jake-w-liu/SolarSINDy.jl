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

### Check the first forecast after loading

Run this check in a fresh Julia process with the package environment
instantiated. Supply a trained model folder or omit it to test the
bundled model.

```bash
julia --startup-file=no --project="$F/../.." "$F/test/latency.jl" MODEL_FOLDER
```

The check loads the package and the model, prepares a 40-day synthetic
history and times the first forecast before any warm-up call. It reuses
the wind history and workspace. It reports model loading separately, checks
100 more calls against the first result and fails if any forecast takes a
second or more.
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
Julia path for data preparation, fitting, verification, scoring and serving. For a sensitivity check in Julia,
use the `storm.jl sensitivity` command above. A run made with the old launcher has a different
checkpoint format. Start a fresh directory for the Julia trainer.

The range trees receive the same single-precision inputs used during fitting. The service
rounds the equation and corrected values at the table boundaries before computing the two
differences for the trees. It retains the original precision of the point forecasts.
Recheck older deployments at tree thresholds when upgrading the service.

The packaged model and its checksum list are the unit of deployment. Floating-point reductions in
independent fits can differ across platforms. Reuse the same verified model on all serving hosts.
Keep issue histories and run folders private.
