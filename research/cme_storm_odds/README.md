# Fit, scores and yearly refit of the storm odds

## Julia workflow

Use Julia 1.13.5 or later in the 1.x series from the repository root. The package environment
supports downloading observations, rebuilding forecast windows, fitting, annual checks, scoring
and replay of service logs. The commands below never install a candidate in the live service.

```sh
P=research/cme_storm_odds
export STORM_ODDS_HOME="$HOME/storm_odds_data"
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. --check-bounds=yes "$P/test_odds.jl"
julia --project=. --check-bounds=yes "$P/test_fetch_inputs.jl"
julia --project=. "$P/odds.jl" fetch 2026-12-01
julia --project=. "$P/odds.jl" all 2026-12-01 "$STORM_ODDS_HOME/run-2026-12"
```

The date is the first excluded UTC day and must start a month. The raw folder defaults to
`$STORM_ODDS_HOME/raw`. Set `STORM_ODDS_RAW` to use a different archive. Fetch checks existing files,
downloads missing ones and records receipts. Use `fetch DATE --refresh` for revised sources.
An update must pass the reader and retain at least 90% of the previous usable measurements.
Use a private archive. A source can change after the research run.

If a local writer exits during an update, rerun `fetch` for the same period.
The reader refuses an unfinished update. The next writer checks the interrupted
operation and recovers the data and receipt together. Leave unfamiliar files and
changed recovery records intact for inspection. Recovery covers process interruption
on a local filesystem. It has not been tested against power loss.

The other `odds.jl` commands take an exclusive date and a **new result directory**. They read the raw
files directly and check their hashes again before publishing the results locally. Each result
includes the input hashes, run settings and SHA-256 checksums of the outputs.

| Command | Output |
|---|---|
| `tables` | Four pairs of CSV files of windows and CMEs. Row numbers begin at one. Times are hours since 1 January 2000 UTC. |
| `fit` | A research fit of version 2.1 in `research_only.toml`. It has no annual approval. |
| `score` | Annual predictions on all eligible windows from 2023 and paired skill comparisons with 27-day block intervals. |
| `historical-score` | Reproduce the earlier window cutoffs and treatment of constant predictors in the comparison regression. |
| `refit` | `candidate.toml` only after data, fit, physical, previous-year and file checks pass. A failure exits unsuccessfully. |
| `all` | Tables, annual refit and scores together. |

For `refit` and `all`, the optional last argument is the TOML file in current use. It defaults to
`deploy/cme_storm_odds/model_live.toml`. The note in that file identifies the end of training.
A candidate with less training history is refused. A year that the model in use has already seen
cannot support a fair comparison with a model fitted without that year.

The fit uses the 20 nT censoring rule and the three independent causes described below. Julia
computes the likelihood gradient and minimizes it by BFGS with backtracking. The yearly field
exponents remain fixed at one. The free-parameter Hessian must be positive definite and the
largest estimated Newton displacement must be at most 0.1 standard errors. Different optimizers
can reach slightly different coefficients. The development check compares probabilities as
well as coefficients.

Every current fit uses the corrected cone bounds, ACE averages and field exclusions. A predictor
that never varies in a training group is omitted from the comparison regression. Dividing a
rounding error by the old scale floor of 10⁻⁹ could otherwise shift a prediction at a different
lead time. The deployed storm model has no such standardization step.

`historical-score` preserves earlier input conventions for reproduction only. At a time
between [five-minute OMNI timestamps](https://omniweb.gsfc.nasa.gov/html/omni_min_data.html)
it could include measurements from the unfinished interval. It also used a small time offset
at the Dst boundary. All current fits and scores require the entire OMNI interval to have
ended by issue and allow an additional hour after an hourly Dst interval ends. These checks
affect the inputs to the fit. The SYM-H outcome windows are unchanged.

For daily ACE files, the historical branch also retains the original component-by-component
means and limits. A magnitude computed that way could combine three disjoint sets of minutes.
Current fits require 20 minutes with all three valid magnetic components in the same hour.

### Check a candidate and the annual scores

The writer requires a usable yearly field for the service fallback and a range for each
measured input. It validates the temporary TOML and creates a new file by hard link on the
same volume. On a filesystem without hard links, choose another result location.

```sh
julia --project=. "$P/check_odds.jl" 2020-01-01 --number 200 --seed 5 --parameters CANDIDATE.toml
julia --project=. "$P/check_results.jl" parameters CANDIDATE.toml CURRENT.toml
julia --project=. "$P/check_results.jl" summary SCORE_DIR
julia --project=. "$P/check_results.jl" calibration SCORE_DIR
```

`check_odds.jl` samples eligible windows without replacement from each of the four populations
before the exclusive date. Use `--raw DIR` to select another local archive. Julia compares
the service and research probabilities at seven thresholds for all three frozen files and
the optional candidate. A maximum difference of 10⁻⁶ or more fails the check. For missing
annual fields it reports the effect of using 5.5 nT separately from the service fallback.
The Julia sampler uses its own random stream. This checks agreement of the computations
and says nothing about forecast skill.

`parameters` reports the largest relative difference between two compatible TOML files.
`summary` reads `probabilities.csv` from `score`, `historical-score` or `all` and prints counts,
skill and version 2.1's gain in percentage points. `calibration` groups version 2.1 launch
forecasts by the probability of exceeding 100 nT. Both write CSV to standard output.
To apply the historical display cuts, append
`--published TABLES_DIR "$P/events_2023_2026.txt"` to either command. Use matching CSV window
tables from `tables` or `all` with the same data and end date. The cuts select catalogue
IDs and real-time CMEs through 30 June 2026 at 21:46 UTC. They leave daily windows intact.
These cuts alone cannot reproduce earlier inputs or fits.

### Replay the service record

Use a copy of the service's `log` folder. Never mix a rehearsal with a service record.
These dates are for a historical rehearsal. They provide no independent forecast evidence.

```sh
julia --project=. "$P/odds.jl" rehearse 2026-06-01 2026-12-01 NEW_REHEARSAL
julia --project=. "$P/odds.jl" replay 2026-06-01 2026-12-01 NEW_REHEARSAL/log NEW_REPLAY
```

A rehearsal defaults to hourly issues. Append `--step 0.5` to `rehearse` for the earlier
half-hour schedule. The interval in hours must resolve to a positive whole number of
milliseconds. The end date stays exclusive.

The replay rebuilds each issue from the catalogue, recorded states and timestamps. Missing
state records use the historical measurements. It retains withdrawals, checks duplicates and
rejects malformed logs. It writes the three frozen versions' probabilities at all seven depths.

For an independent comparison with the original study, use its archived `random.npz`,
`realtime.npz` and `daily.npz` tables ending on 1 December 2026. Julia's NPZ reader is in the
separate storm research environment. This comparison needs no tree library or Python runtime.

```sh
E=research/storm_forecaster/native
julia --project="$E" -e 'using Pkg; Pkg.instantiate()'
julia --project="$E" --check-bounds=yes "$P/test_compare.jl"
julia --project="$E" "$P/compare.jl" 2026-06-01 2026-12-01 LOG_FOLDER CONTROL_TABLES NEW_COMPARISON
```

This writes the recorded and recomputed odds, both controls, expected and observed counts,
calibration ratios, skill, differences and block intervals. The original comparison uses the
archived controls including their historical arithmetic. The [registered plan](NEXT_TEST.md)
and its original program are preserved. Its first eligible launches are in January 2027.

For a supplementary comparison append `--parameters CANDIDATE.toml` to `compare.jl`. It writes
`additional_probabilities.csv`, `additional_scores.csv` and `additional.toml` separately.
The metadata give the model hash and, where known, the number of issues before training
ended. These results never enter the registered decision. Replay uses the archived field
when the service record lacks it and 5.5 nT if both are missing. Keep the original control
archives and the three frozen parameter files unchanged.

### Recheck the one-time constants

`constants.jl` reads local files and prints the reconstructed values, the grid of arrival
errors and the loss changes from eleven separate refits. It writes no model. The ordinary
archive must cover the catalogues through January 2023, including late filings. The two
extra sources are `donki/shocks/YYYY-MM.json` and `icme/icmetable2.htm`. If they are absent,
the first command below explicitly downloads them into a **new private directory**. It
checks the responses and records receipts and hashes. With both sources in the ordinary
archive, omit that command and `--extra`.

```sh
julia --project="$E" "$P/fetch_constants.jl" --out NEW_EXTRA_DIR
julia --project="$E" "$P/constants.jl" --raw RAW_DIR --extra NEW_EXTRA_DIR
```

The original listed cone values are confined to this reconstruction. The sensitivity fits
use current Julia windows by default. For the historical inputs append `--archive TABLES_DIR`
with the original December 2026 `random.npz`, `catalogue.npz` and `realtime.npz`. Both paths
use only windows closing before 1 January 2023. Revised sources and different optimizers
can change the reconstructed numbers.

### Offline tests

After instantiating the two environments above, run these checks with synthetic inputs.
The acquisition test uses a local substitute for every request.

```sh
julia --project=. --check-bounds=yes "$P/test_reference.jl"
julia --project=. --check-bounds=yes "$P/test_write_model.jl"
julia --project=. --check-bounds=yes "$P/test_check_odds.jl"
julia --project=. --check-bounds=yes "$P/test_check_results.jl"
julia --project=. --check-bounds=yes "$P/test_summary.jl"
julia --project=. --check-bounds=yes "$P/test_rehearsal.jl"
julia --project="$E" --check-bounds=yes "$P/test_additional.jl"
julia --project="$E" --check-bounds=yes "$P/test_constants.jl"
julia --project="$E" --check-bounds=yes "$P/test_fetch_constants.jl"
```

`test_reference.jl` covers the 37 historical checks. To exercise its causality check on a
private local archive, append `--data 300 --raw RAW_DIR --until 2020-01-01`. The test changes
future measurements and filings in memory and checks that the forecast inputs stay fixed.
It neither downloads data nor evaluates forecast skill.

## Historical research reference

The rest of this file documents the original studies, including their commands, environments and
recorded results. Their older programs remain available as an independent check.

The storm service of this package states the odds of a geomagnetic storm for the next three days. The operator of a
power grid may postpone work on a transformer because of such a number. The number comes from a formula with eighteen
fitted weights. They stand in the file `deploy/cme_storm_odds/model_live.toml`.

Two questions follow from this. The first one is where the weights come from, and how good their odds are. The second
one is how long the weights stay valid. The Sun changes from year to year. Spacecraft are replaced by others. The
analysts who describe the eruptions of the Sun change their habits. The weights therefore have to be fitted again from
time to time, and somebody has to find out whether the new ones are sound.

The programs in this folder answer both questions from public data. They download the data and rebuild the forecasts of
the years 2010 to 2026 with what was known at the time. Then they fit the weights and score the odds. One command
repeats this work every year. It checks its own result and says whether the new weights can be used.

The page `docs/src/cme-storm-odds.md` of the manual explains the formula itself.

## Words that this text uses

**CME.** A coronal mass ejection is a cloud of gas and magnetic field that the Sun throws into space. If it comes
towards the Earth, it needs between one and four days.

**Catalogue.** NASA keeps a public list of CMEs, the database DONKI. An *analysis* in this catalogue gives the speed,
the direction and the half angle of a CME. These values describe a cone, and the Earth lies inside or outside of it. The
analysis also gives the time at which the CME passes a distance of 21.5 solar radii. A *simulation* is a computer run of
the solar wind with one or more of these CMEs. It says whether and when they reach the Earth.

**SYM-H and Dst.** Both are indices of the disturbance of the Earth's magnetic field. They become negative in a storm.
SYM-H has one value for every minute, and Dst has one for every hour.

**Depth.** The depth of a window of time is the lowest SYM-H in this window with the sign changed. It is given in nT.

**Window.** Every forecast belongs to one time of issue and one window of 24 to 48 hours. The window can open at once or
some days later. The forecast gives the odds that the depth of the window exceeds a level such as 50, 100 or 200 nT.
This text calls a window with a depth of more than 100 nT a *storm of 100 nT*.

**Skill.** A forecaster who knows nothing about the present can still state how often storms occurred in the past. The
skill says which part of the squared error of this constant forecast a better method removes. It is 100 % for a perfect
forecast and 0 % for a method that is no better than the constant. The *ranked skill* does the same for the sum of the
errors at the seven levels 30, 50, 75, 100, 150, 200 and 300 nT.

## What you need

- Python 3.11 or later with the packages `numpy`, `scipy` and `pandas`. The programs were tested with Python 3.14.4,
  numpy 2.5.5, scipy 1.18.1 and pandas 3.1.2, and with no other versions.
- Linux. On a computer with Windows the programs run in the Windows Subsystem for Linux, where they were tested.
- Julia 1.13.5 or newer for one program, `same_odds.py`. It needs no Julia package.
- 1.2 GB of free disk space for the downloads and the results.
- 2 GB of free memory. The largest program used 820 MB.
- One processor. The matrix library of `numpy` may take more of them. The variable `OMP_NUM_THREADS=1` prevents this. We
  fitted the weights with one and with two processors, and they agreed to ten digits.

All programs write to one folder. The environment variable `STORM_ODDS_HOME` names it. Without this variable the
programs use the folder `storm_odds_data` below the present folder. Start in the folder of the package:

```bash
export STORM_ODDS_HOME=$HOME/storm_odds_data
cd research/cme_storm_odds
```

## The programs in their order

The following times were measured with one processor of a laptop that was busy with other work. A program that has the
computer for itself needs hardly more than its processor time.

| Program | Time that passed | Processor time | Memory | What it writes |
|---|---|---|---|---|
| `test_chain.py` | 22 s | 17 s | 170 MB | nothing |
| `fetch.py --constants --daily` | 52 min for the complete download | not measured | 170 MB | 1.1 GB in `raw` |
| `tables.py` | 75 s | 56 s | 560 MB | 2.9 MB in `tables` |
| `fit.py` | 21 s | 9 s | 160 MB | a parameter file in `results` |
| `score.py` | 31 s | 23 s | 200 MB | 1.5 MB in `results` |
| `constants.py` | 55 s | 50 s | 240 MB | nothing |
| `same_odds.py` | 4.1 min | 2.1 min | 690 MB | 5.8 MB in `results` |
| `test_chain.py --data 300` | 5.2 min | 3.4 min | 820 MB | nothing |
| `refit.py` without a download | 2.0 min | 75 s | 690 MB | 2.9 MB in `tables_repaired`, a parameter file in `results` |
| `rehearsal.py` for six months | 8.0 min | 2.1 min | 360 MB | 8.8 MB in `rehearsal` |
| `next_test.py` for the same months | 95 s | 41 s | 390 MB | 0.1 MB in `results` |

### 1. Test the programs without data

```bash
python test_chain.py
```

The tests make their own small data files, so that nothing has to be downloaded. Their expected results come from hand
calculations or from general rules. Among other things they compare the gradient of the fit with finite differences.
They replace every value that was measured or published after the time of issue by a wild number and check that no input
changes. They also damage raw files and check that the readers refuse them.

### 2. Download the data

```bash
python fetch.py --constants --daily
```

This command asks for 2,688 files with 1.1 GB in total. It uses two connections at the same time. You can stop it and
start it again at any time, because it keeps every complete file. A new answer replaces an old file only if the readers
can use it and if it holds at least nine tenths of the values of the old one. The file `raw/receipts.csv` records the
time, the address, the size and the SHA-256 of every answer.

| Data | Source | Used for | When a forecast may use it |
|---|---|---|---|
| CMEs, analyses, simulations | catalogue DONKI of NASA/CCMC | cones and simulated arrivals | an analysis from the time at which it was filed, a simulation one hour after its end |
| hourly solar wind and energetic ions of the spacecraft ACE, as they were shown in real time | archive of the NOAA files at NASA | state near the Earth at the time of issue | 6 minutes after the end of the hour |
| hourly field strength and Dst | OMNI set of NASA/SPDF | mean field of the last year; Dst of the last hours, of one solar rotation ago and of the last half year | the field after 45 days, Dst one hour after the end of the hour |
| solar wind in steps of five minutes | OMNI set | stand-in for missing hours of ACE | see the weak points below |
| SYM-H of every minute | OMNI set, through CDAWeb of NASA | outcome of a window | never, it is only the outcome |
| shocks near the Earth, and the list of CMEs near the Earth by Richardson and Cane | DONKI, Caltech | `constants.py` only | never |

The strength of the field at the time of issue is that of the hourly mean of the three components. The hourly files hold
it in this form, and the service forms it in the same way. If you use your own data, do the same. The mean of the
strengths of the single minutes is larger, by 0.67 nT on average in the 32,712 hours from January 2023 to November 2026.
With this other definition the odds expect 356 instead of 344 storms of 50 nT on the 1,426 first days of these years,
while 288 occurred.

The option `--constants` adds the last line of this table. The option `--daily` adds the files of ACE with every single
measurement since March 2026, which the yearly refit needs. The chapter "Data and their conditions of use" of the manual
page `docs/src/storm-service.md` says who may use these data and for what.

The sources sometimes correct old values. The file `raw_files.sha256` therefore holds the checksums of our download of
24 December 2026. This command names every file that is different today:

```bash
(cd $STORM_ODDS_HOME/raw && sha256sum --check --quiet) < raw_files.sha256
```

### 3. Build the windows

```bash
python tables.py
```

A fit needs many pairs of a forecast and an outcome. This program makes them. It places times of issue in the past,
collects every input as it was known at that time, and reads the depth of the window from SYM-H. There are four kinds of
windows.

| Kind | Windows | Meaning |
|---|---|---|
| `random` | 48,872 | a random time of issue in every twelve hours, with four windows that open 0, 18, 42 and 66 hours later and last 24, 36 or 48 hours |
| `catalogue` | 1,671 | three times of issue for each of 557 CMEs whose cone contains the Earth in the catalogue of today; the window opens 6 hours before the arrival that the older forecast of this package expects, and lasts 36 hours |
| `realtime` | 3,696 | three times of issue for each of 1,232 CMEs that a forecaster would have expected at the Earth at that time; the window opens 12 hours before the arrival that was expected then, and lasts 48 hours |
| `daily` | 18,252 | the first, second and third day after a random time of issue in every day; only for scores, not for the fit |

The three times of issue of a CME are its *launch*, the *day before* and the *opening*. The launch is the first time at
which a forecast was possible. The day before is 24 hours before the expected arrival. The opening is the moment at
which the window opens.

### 4. Fit the weights

```bash
python fit.py --compare ../../deploy/cme_storm_odds/model_live.toml
```

This command repeats the fit of the weights that the service uses. It takes all windows of the first three kinds that
end before 1 December 2026. These are 54,239 windows. The new file is `results/model_2026-12-01.toml`. The option
`--compare` prints how far its numbers are from the served ones. With our download the largest relative difference was
1.8 · 10⁻⁸. A later download can give a larger difference, because the sources correct old values.

The next command fits the weights to the windows before 1 January 2026 only. Such a fit has not seen the year 2026, so
that it can be tested on this year.

```bash
python fit.py --until 2026-01-01
```

The recipe of the fit is frozen. It has five rules.

1. The weights make the observed depths as probable as possible. A depth below 20 nT counts only as "below 20 nT".
2. Windows overlap, and several of them can contain the same storm. A `random` window therefore counts with the weight
   1/12 and a window of the other two kinds with 1/6.
3. A small penalty keeps every weight near zero that the data do not need. It is 3/2 times the square of a weight for
   other activity and for the storm in progress, and 1/2 times the square for the size of a CME.
4. Two weights are not fitted. The strength of a CME and of the other activity grows in proportion to the mean magnetic
   field of the last year.
5. Every fit starts from the fit to the windows before 2023. The search stops a little before the exact minimum, at a
   distance of less than 0.001 standard errors. The start therefore belongs to the recipe. Another version of `numpy` or
   `scipy` could change the last digits for the same reason.

### 5. Score the odds

```bash
python score.py
```

A model must not be judged on the windows from which it learned. This program therefore forecasts every year from 2023
to 2026 with weights that were fitted to the windows before that year. It compares version 2.1, which the service uses,
with four other methods.

- **Version 1** is the first version of the model, as it was delivered.
- **Version 2** has two more inputs for a CME that is due within about a day. It was replaced because its odds of a deep
  storm could fall when the measured field rose.
- **The regression** is a plain logistic regression with seventeen inputs.
- **The past average** is the share of storms in the windows before the year of the forecast. The program prints its
  scores as well. They lie between 0.4 and 3.9 %, and the following table leaves them out.

The table gives the skill in percent for storms of 50 nT, for storms of 100 nT, and the ranked skill. The constant
forecast of the comparison is the share of storms before 2023.

| Forecast | Version 1 | Version 2 | Version 2.1 | Regression |
|---|---|---|---|---|
| 540 `realtime` CMEs, launched from January 2023 to June 2026, at launch | 12.1 / 12.6 / 10.9 | 13.9 / 21.0 / 15.4 | 13.9 / 20.7 / 15.3 | 7.8 / 8.8 / 6.8 |
| the same, the day before | 23.1 / 28.0 / 23.2 | 22.1 / 31.7 / 25.4 | 22.1 / 32.8 / 25.7 | 19.9 / 12.2 / 15.3 |
| the same, at the opening | 34.7 / 41.1 / 34.7 | 32.2 / 37.8 / 33.7 | 29.9 / 41.0 / 34.0 | 29.6 / 32.4 / 29.1 |
| 199 `catalogue` CMEs of the same time, at launch | 27.7 / 18.7 / 18.5 | 25.2 / 30.4 / 23.6 | 25.3 / 29.4 / 23.2 | 15.5 / 10.9 / 9.9 |
| the same, the day before | 44.1 / 34.4 / 31.8 | 37.2 / 42.1 / 34.9 | 38.4 / 42.7 / 35.2 | 34.6 / 18.5 / 19.3 |
| the same, at the opening | 56.1 / 60.3 / 50.8 | 48.5 / 56.6 / 48.3 | 47.5 / 60.4 / 49.6 | 51.3 / 47.8 / 40.8 |
| 1,426 days from January 2023 to November 2026, first day | 44.8 / 38.7 / 42.2 | 44.3 / 35.5 / 42.5 | 43.7 / 36.8 / 42.4 | 42.5 / 28.6 / 41.0 |
| second day | 18.1 / 15.0 / 17.5 | 19.1 / 16.0 / 21.2 | 19.4 / 16.1 / 21.3 | 18.5 / 10.6 / 18.4 |
| third day | 9.8 / 4.8 / 9.5 | 12.4 / 5.3 / 14.5 | 12.6 / 5.4 / 14.6 | 9.1 / 2.6 / 10.8 |

The program also prints the 95 % interval of every number. These intervals are wide. For the 540 CMEs at launch the
skill of version 2.1 at 100 nT is 20.7 % with an interval from 8.4 to 28.9 %. Storms come in groups, and all windows of
one rotation of the Sun share the same storms. The intervals therefore come from random draws of whole blocks of 27
days.

The last table of the program shows what followed the stated odds. It takes the 739 forecasts of version 2.1 at launch,
which belong to the 540 `realtime` and the 199 `catalogue` CMEs. Several of these windows can contain the same storm.

| Stated odds for a storm of 100 nT | Forecasts | Mean of the odds | Storms that followed |
|---|---|---|---|
| below 5 % | 177 | 3 % | 17 (10 %) |
| 5 to 10 % | 173 | 7 % | 15 (9 %) |
| 10 to 20 % | 177 | 14 % | 31 (18 %) |
| 20 to 30 % | 88 | 25 % | 31 (35 %) |
| 30 to 40 % | 54 | 35 % | 22 (41 %) |
| 40 to 50 % | 42 | 44 % | 18 (43 %) |
| 50 % and more | 28 | 65 % | 21 (75 %) |

The names of the `catalogue` CMEs are stored in `events_2023_2026.txt`, as the catalogue stood in the middle of 2026.
With the option `--all` the program scores every CME up to the end of the tables.

### 6. Repeat the numbers that are frozen

```bash
python constants.py
```

Some numbers of the model were fitted once to the CMEs before 2023 and have not been changed since then. This program
computes them again and prints them beside the values in `settings.py`. All of them come out equal to the printed digit.

| Number | Value | How it was obtained |
|---|---|---|
| Hours from 21.5 solar radii to the Earth at 600 km/s | exp(4.239) = 69.3 | straight line through the logarithms of speed and travel time of 298 CMEs that the catalogue links to a shock at the Earth |
| Exponent of the speed in the travel time | −0.314 | the same line |
| Hours that are added to a simulated arrival | 4.3 | mean delay of the shock against the simulation, for 245 of these CMEs |
| Seven weights of the chance to reach the Earth | −2.28, 1.17, −0.27, 2.18, 0.82, 0.34, 0.92 | logistic regression with 1,959 CMEs of 2012 to 2022, of which 277 disturbed the Earth |
| Four weights of the same chance for a young CME without a simulation | −0.17, 1.88, −0.97, 1.14 | the same with 1,969 CMEs and their first cone |
| Range of the arrival times that the service states | from −23.6 to 26.7 hours with a simulation, from −26.5 to 49.3 hours without one | 5 and 95 % points of the errors of 259 and 49 CMEs |

Four further numbers were set by hand. One is the weight 0.65 of the simulated arrival. The other three describe how the
chance of an arrival rises and falls at the borders of a window. The program shows how the fit to the windows before
2023 changes when one of them is moved. The measure is the loss, which is the negative logarithm of the likelihood. A
change of 2 is the usual limit of a 95 % interval.

| Number | Value | Another value | Change of the loss |
|---|---|---|---|
| Weight of the simulated arrival | 0.65 | 0.5 | −0.9 |
| Softness of the borders | 8.5 hours | 12.5 hours | −8.4 |
| Shift of the opening | 10 hours | 20 hours | −9.9 |
| Shift of the end | 6 hours | 14 hours | −3.3 |

Three of the four numbers are therefore not at their best value. They stay as they are, because all scores in this text
belong to them. A later version of the model could fit them.

One more number was chosen by hand. The model uses the measured strength of the magnetic field up to 20 nT and bends
larger values towards a limit of 50 nT. This limit matters only in the strongest storms. From October 2000 to December
2022 the three-hour mean of the field exceeded 35 nT in only eight periods. On average over these periods, 77 % of the
windows of 24 hours that followed contained a storm of 200 nT. With a limit of 40, 50 and 80 nT the model expected such
a storm with odds of 53, 56 and 61 %. The error of its mean depth was 108, 125 and 164 nT. The value of 50 nT was taken
as a compromise between the two.

Four of these eight periods lie before 23 August 2004, when the measured field had a wrong direction (see "Known errors
of the data"). We therefore repeated the comparison with the definitive southward field of the same spacecraft. The odds
became 53, 57 and 61 %, and the errors became 116, 136 and 176 nT. The choice stays the same. The programs in this
folder do not contain this comparison, because it needs data from before 2010.

### 7. Compare with the served program

```bash
python same_odds.py
```

The service runs a program in Julia, `src/cme_storm_odds/CMEStormOdds.jl`. This command gives 800 windows of all years
with the raw catalogue entries to both programs. Each program has to find the valid entries, the chance to reach the
Earth, the arrival and the odds on its own. The largest difference of the odds was 4 · 10⁻¹⁶. If the command `julia` is
not on the search path, the environment variable `JULIA` can name the program.

### 8. Search for a look into the future

```bash
python test_chain.py --data 300
```

A test on past data is worthless if an input contains something that was published only later. This command takes 300
random windows of the downloaded data. For each of them it replaces every value and every catalogue entry that was
published after the time of issue by a wild one. No input of any window may change.

## The yearly refit

### When

The slowest source decides. On 23 December 2026 the values of SYM-H reached to 30 November, those of Dst to 15 December,
and those of the hourly field to 21 November. The windows up to 1 January can therefore hardly be fitted before the end
of January. If the refit starts too early, it says that windows have no outcome and refuses the new file. It can simply
be started again some weeks later.

### The command

```bash
python refit.py --until 2026-12-01
```

The date is the first day of a month, and all windows that end before it take part. In a real refit it is the first of
January of the present year. The program downloads what is missing, builds the tables, fits the weights and checks them.
With complete data it took 2 minutes. With the option `--no-download` it uses the files that are there.

The weights in use are read from `deploy/cme_storm_odds/model_live.toml`. If the service uses another file, name it with
the option `--served`. The new file is `results/refit_DATE.toml`. If a check fails, it is `results/refused_DATE.toml`
instead. If a file of the data is missing or damaged, no new file is written. The program never changes a file of the
service.

### How to read the result

The program prints the result of every check. The last part of its output begins with the word RECOMMENDATION. After a
refusal this part repeats the reasons. The exit status is 0 if the new file can be used and 1 if it was refused.

| Part | Question | What is allowed, and what occurred from 2010 to 2026 in brackets |
|---|---|---|
| 1. Data | Has every window an outcome? | all of them |
| | Do the hourly means of SYM-H follow Dst in every year? | correlation of at least 0.8 (0.88 to 0.99), slope from 0.7 to 1.15 (0.80 to 0.99), difference of the mean levels up to 10 nT (−5 to 5) |
| | Are the medians of the last year usual? | field from 2.5 to 9 nT (3.6 to 6.1), speed from 320 to 560 km/s (362 to 466), logarithm of the ion flux from −1.3 to 1.5 (−0.74 to 0.52) |
| | How many windows of the last year lack an input? | up to 10 % (3.6 %) |
| | Did the number of CMEs collapse? | at least 15 % of the year before (24 % in 2018) |
| | Do the speeds of the CMEs fit their simulated travel times? | speed times travel time from 0.75 to 1.35 of the distance of the Earth (0.86 to 1.20) |
| | Are the widths of the CMEs usual? | median half angle from 12 to 38 degrees (18 to 32) |
| | Did the real-time field have the right direction? | turned against the OMNI set by up to 40 degrees in three days and by up to 20 degrees in the median of 27 days (15), agreement of the directions of at least 0.5 in three days, and of at least 0.85 in the median of the year (0.92 to 0.95) |
| 2. Fit | Did the search find the smallest loss? | up to 0.1 standard errors from the minimum (0.001) |
| 3. Parameters | How far did a weight move away from the one in use? | up to 4 standard errors (2.3 from one year to the next) |
| 4. Rules | Do the odds lie between 0 and 1, and do they fall with the depth? | in all windows of the last year |
| | Do they never fall when the window becomes longer, with the same inputs, or when one more CME is on file? | up to 0.01 points for the longer window, nothing for the CME |
| | Do those of the first day never fall when the measured field, speed, southward field or Dst depth rises? | up to 3 points (1.8 points for the speed while the field points north) |
| 5. Last year | Is a fit that has not seen the last year better than the constant forecast? | mean ranked skill above 0 |
| | Is it as good as the weights in use? | up to 0.5 points worse, or a difference within its 95 % interval; not judged if the weights in use have seen a part of this year |

The fifth part needs the most care. It prints the skill, the number of storms that occurred, and the number that the
odds expected. One year holds few storms, so that these numbers scatter widely. The year from December 2025 to November
2026 is an example. At launch the odds expected 78 storms of 50 nT, and 57 occurred. The ranked skill at launch was 4 %,
with an interval from −16 to 18 %. The launch forecasts of this year were therefore hardly better than the constant
forecast. The first day had a skill of 40 %, with an interval from 25 to 50 %. One such year is no reason to change the
recipe. If the numbers point in the same direction for several years, the recipe itself has to be studied again.

We tried the refit on nine damaged copies of the data. It refused every one of them. The damages were these:

- a file that ended too early
- a wrong sign of SYM-H
- a field that was three times too strong
- a field that was turned by 90 degrees for eight days, and one that was turned by 32 degrees for three months
- speeds in miles per second, once in one year and once in four years
- outcomes that belonged to other days
- outcomes that were not published yet

### How to use the new file

1. Test the new file with the served program. This command reads the file that the refit has just written:

   ```bash
   python same_odds.py --parameters $STORM_ODDS_HOME/results/refit_2026-12-01.toml
   ```

2. Copy the new file next to the old one and give it a name that contains its date. Do not overwrite `model_live.toml`.
   You can then go back to it at any time, and the tests of the package contain reference values that belong to it.
3. Set the variable `SOLARSINDY_OUTLOOK_MODEL` of the storm service to the new file and start the service again. The
   file `storm_outlook.json` of the service then names the new file by the first ten digits of its SHA-256.
4. The log of the service shows from when on the new file was used. The column `model` of
   `outlook_states_YYYY-MM.csv` holds the same ten digits for every outlook.

### If the refit is refused

- **A file is damaged or missing.** Remove the file that the message names and start again.
- **Windows have no outcome.** The source has not published SYM-H for the last weeks yet. Start again later.
- **The field had a wrong direction.** The message names the periods. Enter them in the list `TURNED_FIELD` of
  `settings.py` and start again. The windows of these days are then left out. The OMNI set appears later than the
  real-time field, so that the last days of the year may not be compared yet. If the error reaches up to them, enter
  these days as well. We ran this search for every year from 2010 to 2026. It gave one false alarm, for 5 April 2020. It
  looks at three days at a time, so that a wrong direction on a single day can stay unnoticed. It missed 24 and 25 April
  2015 and 10 August 2026, and it found only a part of the period in June 2016.
- **Another check of the data fails.** Compare the source with its documentation. A new unit, a new column or a new
  instrument is the usual reason. Do not widen the limits before the reason is known.
- **A weight moved too far, or a rule is broken.** Keep the weights in use. Look first for an error in the data of the
  last year, because a sound year moves no weight by more than about two standard errors.

## The next honest test

The years 2023 to 2026 had been looked at before versions 2 and 2.1 were made. They are therefore no independent test,
and only the future can provide one. The file `NEXT_TEST.md` fixes its rules. The service keeps the record that the test
needs. The following two commands try the test on a record that is made up from the downloaded data for June to November
2026:

```bash
python rehearsal.py --from 2026-06-01 --until 2026-12-01
python next_test.py --service $STORM_ODDS_HOME/rehearsal --from 2026-06-01 --until 2026-12-01
```

The result of the rehearsal says nothing about the quality of the odds, because the weights have seen these months.

## Known errors of the data

Three errors of the data were found after the fit of the served weights. The served weights stay as they are. The
programs `tables.py`, `fit.py` and `score.py` keep the errors, because they repeat the served fit. With the option
`--repaired` they remove them. `refit.py` always removes them, so that the refit of January 2027 will be the first one
without them.

### The real-time field of ACE had a wrong direction in some periods

The spacecraft measures three components of the magnetic field. Storms need a component that points south. In the daily
real-time files the field was turned about the line from the Sun to the Earth by about 32 degrees from the beginning of
these files until 23 August 2004. In single later weeks it was turned by up to 180 degrees, so that a southward field
appeared as a northward one. The hourly files, from which the fit takes its input, contain the same error. It was found
on 24 December 2026 by comparison with the definitive field of the same spacecraft. The weeks known at first lay in
January, February and May 2012, in October and November 2015, from 31 July to 14 September 2017 and from 16 to 21
February 2025. Our own comparison added shorter periods, among them 8 to 14 May 2013, 14 to 19 August 2014, 11 to 25
August 2016 and 10 August 2026. The list `TURNED_FIELD` in `settings.py` holds all 17 periods from 2010 on.

The fit begins in 2010, so that the years before 2005 do not matter for it. The error reaches the model only through the
input that describes the southward field at the time of issue. The table counts the windows that were issued in one of
these periods.

| Windows | All | In the weeks known at first | In all 17 periods |
|---|---|---|---|
| `random`, for the fit | 48,872 | 828 (1.7 %) | 1,304 (2.7 %) |
| `catalogue`, for the fit | 1,671 | 22 (1.3 %) | 27 (1.6 %) |
| `realtime`, for the fit | 3,696 | 63 (1.7 %) | 77 (2.1 %) |
| `daily`, for the scores | 18,252 | 306 (1.7 %) | 486 (2.7 %) |
| `catalogue`, scored from 2023 on | 711 | 0 | 2 |
| `realtime`, scored from 2023 on | 1,806 | 5 | 13 |
| `daily`, scored from 2023 on | 4,278 | 18 | 27 |

A fit without the windows of the weeks known at first moves no weight by more than 0.26 standard errors. The odds of the
`realtime` and `daily` windows from 2023 on change by 0.14 points in the mean and by 0.94 points at most for storms of
50 nT. For storms of 100 nT they change by 0.07 and 0.78 points. Without the windows of all 17 periods the largest step
of a weight is 0.31 standard errors, and the odds change by at most 1.1 points. The scores rise a little. For the CMEs
at launch the ranked skill of version 2.1 is 15.8 % instead of 15.2 % for the same 538 windows.

### The hourly files of ACE changed in March 2026

Until 12 March 2026 these files held the mean of an hour. Since then they hold the mean of the last minutes of the hour
only. The service reads the single minutes and is not affected. The repaired tables use the files with every measurement
from March 2026 on. This moves no weight by more than 0.09 standard errors.

### Some cones contain numbers that stand for a missing value

In 173 of the 21,351 sets of cone values a number such as a half angle of 999 degrees stands for a missing value. The
served program refuses such a set, but the fit of the served weights used it. A fit without these sets moves no weight
by more than 0.02 standard errors.

### All repairs together

With all three repairs together the largest step of a weight is 0.34 standard errors. The odds of the `realtime` and
`daily` windows from 2023 on change by at most 1.4 points. You can repeat this comparison:

```bash
python tables.py --repaired
python fit.py --repaired --compare ../../deploy/cme_storm_odds/model_live.toml
python score.py --repaired
```

The second command prints a relative difference of 21 % for the weight of the wind speed. This weight is close to zero,
and the change is only 0.03 of its standard error.

## Known weak points

### The odds

- **Moderate storms are expected too often.** From 2023 to 2026 version 2.1 expected between 6 and 29 % more storms of
  50 nT than occurred, depending on the kind of window. On the first day it also expected 87 storms of 100 nT, and 63
  occurred.
- **The deepest storms are expected too rarely at launch.** For the 739 CMEs at launch the odds expected 22 windows with
  a storm of 200 nT, and there were 46. These windows belong to only seven storms, so that chance may explain the
  difference.
- **Low odds at launch do not mean safety.** Where the odds of a storm of 100 nT were below 5 %, such a storm still
  followed in 17 of 177 windows. In 12 of these 17 cases another CME that left the Sun later was due at that time.
- **Extreme storms are an extrapolation.** The years of the fit hold only few of them. If an input lies outside the
  range of the fit, the service says so.
- **The served weights cannot be tested on the past.** They have seen all windows up to November 2026.
- **The same CME counts twice if the catalogue lists it under two names.** This happened in 3 clear cases among 8,991
  CMEs.
- **The odds can fall where they should not.** We made each of the 48,872 `random` windows longer by 1 to 12 hours. The
  odds became lower in 765 of them, which is 1.6 %. The fall was larger than 0.17 points in 27 windows, and the largest
  one was 2.3 points. It occurred in June 2024, one rotation of the Sun after the great storm of May 2024. The reason is
  the input that looks back by one rotation. A longer window looks back at more hours, and their mean Dst can be
  weaker. A higher wind speed also lowers the odds by up to 1.8 points while the field points north. During a storm a
  weak southward field can lower the odds of the second and the third day by up to 18 points, and a faster wind can lower
  them by up to 9 points. The reason is the equation that lets the present storm fade. It fades faster under a stronger
  electric field, and a weak one adds less than this takes away.

### The data of the fit

- **The real-time field had a wrong direction in 17 periods.** The section above gives the numbers.
- **Values stand in that were not public at the time.** Where hours of ACE are missing, the values of the OMNI set in
  steps of five minutes take their place. Publication followed weeks later. At the earlier window cutoffs this
  affected 10.5 % of the `random`, 8.3 % of the `catalogue`, 8.6 % of the `realtime` and 10.3 % of the `daily`
  issue times. Some of the five-minute averages also extended past issue. Current fits use only completed
  intervals. The service has other spacecraft for such hours.
- **Dst is the later, corrected one.** The service reads the first published values, which can differ from it.
- **The catalogue changes without notice.** The mark for the most accurate analysis and the code of the measured feature
  can change without a new time of filing. Between a copy of July 2026 and one of December 2026 the code had changed in
  35 of 5,954 analyses. With the older codes 7 of the 3,696 `realtime` windows get other values.
- **Some analyses stand twice in the catalogue.** For 149 analyses the catalogue holds two entries with the same number
  and the same version, one for the leading edge of the cloud and one for its shock. The programs here and the service
  use the entry that comes later in the list. For 8 CMEs the cone of a forecast therefore depends on the order of the
  list. This concerns 58 `random`, 7 `realtime` and 27 `daily` windows, and no `catalogue` window.
- **A window keeps at most 20 CMEs.** This cut 8 of all windows. The service keeps all CMEs.
- **The spacecraft change.** All fits rest on ACE, which has been in space since 1997. The service now receives most of
  its values from the newer spacecraft SOLAR-1. A comparison in 24 quiet hours gave a speed that was 13 km/s lower and a
  field that was 0.5 nT weaker than those of ACE. No comparison during a storm was made. If the real-time files of ACE
  end, the refit will refuse the data because the ions are missing. The readers then have to be extended for the new
  spacecraft.

### The scope of this folder

- It repeats the fit and not the choice of the inputs. This choice was made with the windows before 2023.
- It does not contain the random forest that this package used before. Its scores stand in the manual page on the storm
  odds.
- The odds refer to SYM-H. The service converts them to the hourly Dst for its web page.
- The model is meant for windows of 24 to 48 hours.

## Files

| File | Content |
|---|---|
| `settings.py` | folder, addresses of the sources, periods, list of the turned field, frozen numbers |
| `sources.py` | readers of the raw files, measured series, catalogue |
| `fetch.py`, `tables.py`, `fit.py`, `score.py`, `constants.py`, `refit.py` | the programs described above |
| `model.py` | the formula, its fit and its parameter file |
| `same_odds.py`, `same_odds.jl` | comparison with the served program |
| `test_chain.py` | tests |
| `NEXT_TEST.md`, `next_test.py`, `rehearsal.py` | plan of the next test, the program for it, and a made-up record to try it |
| `versions/` | the parameter files of versions 1, 2 and 2.1; they are never changed |
| `events_2023_2026.txt` | names of the 199 `catalogue` CMEs in the table of scores |
| `raw_files.sha256` | checksums of the raw files of 24 December 2026 |
