# Fit, scores and yearly refit of the storm odds

The storm service of this package states the odds of a geomagnetic storm for the next three days. The operator of a
power grid may postpone work on a transformer because of such a number. The number comes from a formula with eighteen
fitted weights. They stand in the file `deploy/cme_storm_odds/model_live.toml`.

Two questions follow from this. The first one is where the weights come from, and how good their odds are. The second
one is how long the weights stay valid. The Sun changes from year to year. Spacecraft are replaced by others. The
analysts who describe the eruptions of the Sun change their habits. The weights therefore have to be fitted again from
time to time, and somebody has to find out whether the new ones are sound.

The programs in this folder answer both questions from public data. They download the data and rebuild the forecasts of
the years 2010 to 2026 with what was known at the time. Then they fit the weights and score the odds. One command
repeats this work every year. It checks its own result and refuses weights that fail a check. No command changes a file
of the service.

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

## Use

The programs need Julia 1.13.5 or later in the 1.x series and the environment of the package. Start in the root of the
repository. The downloads hold 1.1 GB.

```sh
P=research/cme_storm_odds
export STORM_ODDS_HOME="$HOME/storm_odds_data"
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. --check-bounds=yes "$P/test_odds.jl"
julia --project=. "$P/odds.jl" fetch 2026-12-01
julia --project=. "$P/odds.jl" all 2026-12-01 "$STORM_ODDS_HOME/run-2026-12"
```

The date is the first day that does not count, and it must begin a month. The downloads go to `$STORM_ODDS_HOME/raw`, or
to the folder that `STORM_ODDS_RAW` names. Every other command reads these files, checks their hashes at the end once
more, and writes its results into a **new folder** together with the hashes of all inputs and outputs.

| Command of `odds.jl` | Result |
|---|---|
| `fetch DATE [--refresh]` | The raw files. It keeps every file that is there and asks only for missing ones. With `--refresh` it asks for all files again. |
| `tables DATE FOLDER` | The windows and their CMEs in four pairs of CSV files. Times are hours since 1 January 2000 UTC. |
| `fit DATE FOLDER` | The weights of version 2.1 in `research_only.toml`, without any approval |
| `score DATE FOLDER` | Forecasts of every year from 2023 on with weights that have not seen it, and their skill |
| `historical-score DATE FOLDER` | The same with the time limits of the inputs as in the study of December 2026 |
| `refit DATE FOLDER [MODEL]` | The yearly refit. It writes `candidate.toml` only if every check passes. |
| `all DATE FOLDER [MODEL]` | `tables`, `refit` and `score` together; nothing is written if the refit is refused |
| `rehearse FIRST STOP FOLDER [--step HOURS]` | The record that the service would have kept in a past period |
| `replay FIRST STOP LOG FOLDER` | The odds of the three frozen versions, computed again from a record of the service |

`MODEL` is the parameter file in use, by default `deploy/cme_storm_odds/model_live.toml`. `DATE` must not lie before the end
of the windows from which this file has learned. For the default file this is 1 December 2026.

A new download replaces an old file only if the readers can use it and if it holds at least nine tenths of the earlier
values. If a download was interrupted, start it again for the same period. The next run finds the unfinished step and
completes or removes it. Leave files that it does not recognize in place, because they may come from another program.

Two further programs look at the results.

```sh
julia --project=. "$P/check_odds.jl" 2020-01-01 --number 200 --seed 5 --parameters CANDIDATE.toml
julia --project=. "$P/check_results.jl" parameters CANDIDATE.toml CURRENT.toml
julia --project=. "$P/check_results.jl" summary SCORE_FOLDER
julia --project=. "$P/check_results.jl" calibration SCORE_FOLDER
```

`check_odds.jl` asks whether the service and these programs give the same odds. It draws 200 windows of each kind, and the
program of the service has to choose the cones and to find the arrivals and the odds on its own. A difference of one
millionth or more is an error. `parameters` prints how far two parameter files are apart. `summary` and `calibration` print
the tables of the section on scores. With `--published CSV_FOLDER "$P/events_2023_2026.txt"` they use the CMEs of the
published table, where `CSV_FOLDER` holds the output of `tables`. The numbers still differ a little from the published ones,
because those contain the windows with a wrong field that every command now leaves out.

The remaining tests use invented data and no network. Four of them read archives in the format of NumPy, so they need the
environment of the storm forecaster.

```sh
E=research/storm_forecaster/native
julia --project="$E" -e 'using Pkg; Pkg.instantiate()'
for name in reference write_model check_odds check_results summary rehearsal fetch_inputs; do
  julia --project=. --check-bounds=yes "$P/test_$name.jl"
done
for name in compare additional constants fetch_constants; do
  julia --project="$E" --check-bounds=yes "$P/test_$name.jl"
done
```

`test_reference.jl` can also search real data for a look into the future. With `--data 300 --raw RAW --until 2020-01-01`
it takes 300 windows, replaces every value that was published after the time of issue by a wild one, and checks that no
input changes.

## Data

| Data | Source | Used for | When a forecast may use it |
|---|---|---|---|
| CMEs, analyses, simulations | catalogue DONKI of NASA/CCMC | cones and simulated arrivals | an analysis from the time at which it was filed, a simulation one hour after its end |
| hourly solar wind and energetic ions of the spacecraft ACE, as they were shown in real time | archive of the NOAA files at NASA | state near the Earth at the time of issue | 6 minutes after the end of the hour |
| hourly field strength and Dst | OMNI set of NASA/SPDF | mean field of the last year; Dst of the last hours, of one solar rotation ago and of the last half year | the field after 45 days, Dst one hour after the end of the hour |
| solar wind in steps of five minutes | OMNI set | stand-in for missing hours of ACE | after the end of the five minutes, see the weak points below |
| SYM-H of every minute | OMNI set, through CDAWeb of NASA | outcome of a window | never, it is only the outcome |
| shocks near the Earth, and the list of CMEs near the Earth by Richardson and Cane | DONKI, Caltech | `constants.jl` only | never |

The strength of the field at the time of issue is that of the hourly mean of the three components. The hourly files hold
it in this form, and the service forms it in the same way. If you use your own data, do the same. The mean of the
strengths of the single minutes is larger, by 0.67 nT on average in the 32,712 hours from January 2023 to November 2026.
With this other definition the odds expect 356 instead of 344 storms of 50 nT on the 1,426 first days of these years,
while 288 occurred.

The sources sometimes correct old values. The file `raw_files.sha256` therefore holds the checksums of our download of
24 December 2026. This command names every file that is different today. It passes over 231 files that only `constants.jl`
and the Python programs of the registered test need:

```sh
(cd "$STORM_ODDS_HOME/raw" && sha256sum --check --quiet --ignore-missing) < "$P/raw_files.sha256"
```

Dst and SYM-H come from Kyoto. The page `docs/src/storm-forecaster.md` of the manual states their conditions of use.

## The windows

A fit needs many pairs of a forecast and an outcome. The programs place times of issue in the past, collect every input as
it was known at that time, and read the depth of the window from SYM-H. There are four kinds of windows. The numbers are
those of December 2026, before the days with a wrong field were left out.

| Kind | Windows | Meaning |
|---|---|---|
| `random` | 48,872 | a random time of issue in every twelve hours, with four windows that open 0, 18, 42 and 66 hours later and last 24, 36 or 48 hours |
| `catalogue` | 1,671 | three times of issue for each of 557 CMEs whose cone contains the Earth in the catalogue of today; the window opens 6 hours before the arrival that the older forecast of this package expects, and lasts 36 hours |
| `realtime` | 3,696 | three times of issue for each of 1,232 CMEs that a forecaster would have expected at the Earth at that time; the window opens 12 hours before the arrival that was expected then, and lasts 48 hours |
| `daily` | 18,252 | the first, second and third day after a random time of issue in every day; only for scores, not for the fit |

The three times of issue of a CME are its *launch*, the *day before* and the *opening*. The launch is the first time at
which a forecast was possible. The day before is 24 hours before the expected arrival. The opening is the moment at
which the window opens.

## The fit

The recipe of the fit is frozen. It has five rules.

1. The weights make the observed depths as probable as possible. A depth below 20 nT counts only as "below 20 nT".
2. Windows overlap, and several of them can contain the same storm. A `random` window therefore counts with the weight
   1/12 and a window of `catalogue` or `realtime` with 1/6.
3. A small penalty keeps every weight near zero that the data do not need. It is 3/2 times the square of a weight for
   other activity and for the storm in progress, and 1/2 times the square for the size of a CME.
4. Two weights are not fitted. The strength of a CME and of the other activity grows in proportion to the mean magnetic
   field of the last year.
5. Every fit starts from the fit to the windows before 2023. The search must end at a minimum, at most 0.1 standard errors
   away from the exact place.

Another computer or another method of search can stop at slightly different weights, so compare the odds and not only the
weights.

## Scores

A model must not be judged on the windows from which it learned. Every year from 2023 on is therefore forecast with
weights that were fitted to the windows before that year. The study of December 2026 compared version 2.1, which the
service uses, with four other methods.

- **Version 1** is the first version of the model, as it was delivered.
- **Version 2** has two more inputs for a CME that is due within about a day. It was replaced because its odds of a deep
  storm could fall when the measured field rose.
- **The regression** is a plain logistic regression with seventeen inputs.
- **The past average** is the share of storms in the windows before the year of the forecast. Its scores lie between 0.4
  and 3.9 %, and the following table leaves them out.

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

The 95 % intervals of these numbers are wide. For the 540 CMEs at launch the skill of version 2.1 at 100 nT is 20.7 % with
an interval from 8.4 to 28.9 %. Storms come in groups, and all windows of one rotation of the Sun share the same storms.
The intervals therefore come from random draws of whole blocks of 27 days.

The next table shows what followed the stated odds. It takes the 739 forecasts of version 2.1 at launch, which belong to
the 540 `realtime` and the 199 `catalogue` CMEs. Several of these windows can contain the same storm.

| Stated odds for a storm of 100 nT | Forecasts | Mean of the odds | Storms that followed |
|---|---|---|---|
| below 5 % | 177 | 3 % | 17 (10 %) |
| 5 to 10 % | 173 | 7 % | 15 (9 %) |
| 10 to 20 % | 177 | 14 % | 31 (18 %) |
| 20 to 30 % | 88 | 25 % | 31 (35 %) |
| 30 to 40 % | 54 | 35 % | 22 (41 %) |
| 40 to 50 % | 42 | 44 % | 18 (43 %) |
| 50 % and more | 28 | 65 % | 21 (75 %) |

## The numbers that are frozen

Some numbers of the model were fitted once to the CMEs before 2023 and have not been changed since then. `constants.jl`
computes them again and prints them beside the values in use. It needs two lists that the service never reads, so the
first command downloads them into a new folder. Both commands use the environment `E` of the tests above.

```sh
julia --project="$E" "$P/fetch_constants.jl" --out NEW_FOLDER
julia --project="$E" "$P/constants.jl" --raw "$STORM_ODDS_HOME/raw" --extra NEW_FOLDER
```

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

The table comes from the windows of December 2026. `constants.jl` reads them with `--archive NPZ_FOLDER`, where
`NPZ_FOLDER` holds the tables `random.npz`, `catalogue.npz` and `realtime.npz` of that time. Without this option it builds
the windows anew and leaves the days with a wrong field out.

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
windows of 24 hours that followed contained a storm of 200 nT. With a limit of 40, 50 and 80 nT the model expected such a
storm with odds of 53, 56 and 61 %. The error of its mean depth, however, grew from 108 to 125 and 164 nT. The value of
50 nT is a compromise between the two. The programs in this folder do not repeat this comparison, because it needs data from
before 2010.

## The yearly refit

### When

The slowest source decides. On 23 December 2026 the values of SYM-H reached to 30 November, those of Dst to 15 December,
and those of the hourly field to 21 November. The windows up to 1 January can therefore hardly be fitted before the end
of January. If the refit starts too early, it says that outcomes are missing and writes no file. Start it again some weeks
later with new downloads.

### The command

```sh
julia --project=. "$P/odds.jl" fetch 2027-01-01 --refresh
julia --project=. "$P/odds.jl" refit 2027-01-01 "$STORM_ODDS_HOME/refit-2027-01"
```

In a real refit the date is the first of January of the present year. The option `--refresh` is necessary, because the
yearly files of an earlier download end some weeks before that download, and `fetch` alone keeps every file that is there.
The refit does not download anything. It reads the weights in use, builds the windows, fits new weights and checks them. The
new file is `candidate.toml` in the new folder. If a check fails, the program names the reason, ends with an error and writes
no file.

### What is checked

| Part | Question | What is allowed, and what occurred from 2010 to 2026 in brackets |
|---|---|---|
| 1. Data | Has every window an outcome? | all of them |
| | Do the hourly means of SYM-H follow Dst in every year? | correlation of at least 0.8 (0.88 to 0.99), slope from 0.7 to 1.15 (0.80 to 0.99), difference of the mean levels up to 10 nT (−5 to 5) |
| | Are the medians of every year usual? | field from 2.5 to 9 nT (3.6 to 6.1), speed from 320 to 560 km/s (362 to 466), logarithm of the ion flux from −1.3 to 1.5 (−0.74 to 0.52) |
| | How many windows of a year lack an input? | up to 10 % (3.6 %) |
| | Did the number of CMEs collapse? | at least 15 % of the year before (24 % in 2018) |
| | Has the catalogue a gap? | a CME with an analysis in every month since June 2010, and a simulation in every month with more than ten such CMEs |
| | Do the speeds of the CMEs fit their simulated travel times? | speed times travel time from 0.75 to 1.35 of the distance of the Earth (0.86 to 1.20) |
| | Are the widths of the CMEs usual? | median half angle from 12 to 38 degrees (18 to 32) |
| | Did the real-time field have the right direction? | turned against the OMNI set by up to 40 degrees in three days and by up to 20 degrees in the median of 27 days (15), agreement of the directions of at least 0.5 in three days, and of at least 0.85 in the median of the year (0.92 to 0.95) |
| 2. Fit | Did the search find the smallest loss? | up to 0.1 standard errors from the minimum |
| 3. Parameters | How far did a weight move away from the one in use? | up to 4 standard errors (2.3 from one year to the next) |
| 4. Rules | Do the odds lie between 0 and 1, and do they fall with the depth? | in all windows of the last year |
| | Do they never fall when the window becomes longer, with the same inputs, or when one more CME is on file? | up to 0.01 points for the longer window, nothing for the CME |
| | Do those of the first day never fall when the measured field, speed, southward field or Dst depth rises? | up to 3 points (1.8 points for the speed while the field points north) |
| 5. Last year | Is a fit that has not seen the last year better than the constant forecast? | mean ranked skill above 0 |
| | Is it as good as the weights in use? | up to 0.5 points worse, or a difference within its 95 % interval; not judged if the weights in use have seen a part of this year |

The fifth part needs the most care. One year holds few storms, so these numbers scatter widely. One bad year is no reason
to change the recipe. If the numbers point in the same direction for several years, the recipe itself has to be studied
again.

In December 2026 the first version of the refit was tried on nine damaged copies of the data, and it refused every one of
them. Among the damages were a file that ended too early, a wrong sign of SYM-H, a field that was three times too strong or
turned for some days, speeds in miles per second, and outcomes that belonged to other days. The checks here have the same
limits, and the tests repeat a part of the damages on invented data.

### How to use the new file

1. Test the new file with the program of the service:

   ```sh
   julia --project=. "$P/check_odds.jl" 2027-01-01 --parameters "$STORM_ODDS_HOME/refit-2027-01/candidate.toml"
   ```

2. Copy the new file next to the old one and give it a name that contains its date. Do not overwrite `model_live.toml`.
   You can then go back to it at any time, and the tests of the package contain reference values that belong to it.
3. Use the new file for a single outlook with `julia --project=. examples/cme_storm_outlook.jl --model FILE`. The storm
   service, which is not part of this repository yet, takes the file from the variable `SOLARSINDY_OUTLOOK_MODEL`. The column
   `model` of its record `outlook_states_YYYY-MM.csv` then holds the first ten digits of the SHA-256 of the file.

### If the refit is refused

- **A file is damaged or missing.** Remove the file that the message names and run `fetch` again.
- **Windows have no outcome.** The source had not published SYM-H for the last weeks when the files were downloaded. Start
  again later with `fetch DATE --refresh`.
- **The field had a wrong direction.** The message names the days. Enter them in the list `MASKED` of `odds.jl` and start
  again. The windows of these days are then left out. The OMNI set appears later than the real-time field, so the last days
  of the year may not be compared yet. If the error reaches up to them, enter these days as well. In the years from 2010 to
  2026 the search gave one false alarm, for 5 April 2020. It looks at three days at a time, so a wrong direction on a
  single day can stay unnoticed. It missed 24 and 25 April 2015 and 10 August 2026.
- **Another check of the data fails.** Compare the source with its documentation. A new unit, a new column or a new
  instrument is the usual reason. Do not widen the limits before the reason is known.
- **A weight moved too far, or a rule is broken.** Keep the weights in use. Look first for an error in the data of the
  last year, because a sound year moves no weight by more than about two standard errors.

## The next honest test

The years 2023 to 2026 had been looked at before versions 2 and 2.1 were made. They are therefore no independent test,
and only the future can provide one. The file `NEXT_TEST.md` fixes its rules, and the service keeps the record that the
test needs. The test counts the CMEs that leave the Sun from 1 January 2027 on.

The rules name the program `next_test.py`, and they promise that it will not be changed. It is therefore kept as it was
registered, together with the seven Python files that it needs (`fetch.py`, `tables.py`, `fit.py`, `model.py`, `score.py`,
`settings.py` and `sources.py`). They are the only programs of this folder that are not written in Julia, and nothing else
uses them. They need Python 3.11 or later with `numpy`, `scipy` and `pandas`. `NEXT_TEST.md` gives the commands, which
start in this folder.

The same calculation exists in Julia as an independent check. Both comparison methods learned from the windows before
1 December 2026. `NPZ_FOLDER` therefore holds the tables `random.npz`, `realtime.npz` and `daily.npz` of the study, which
`tables.py` writes to `$STORM_ODDS_HOME/tables`. Always work with a copy of the folder `log` of the service.

```sh
julia --project=. "$P/odds.jl" rehearse 2026-06-01 2026-12-01 NEW_REHEARSAL --step 0.5
julia --project=. "$P/odds.jl" replay 2026-06-01 2026-12-01 NEW_REHEARSAL/log NEW_REPLAY
julia --project="$E" "$P/compare.jl" 2026-06-01 2026-12-01 NEW_REHEARSAL/log NPZ_FOLDER NEW_COMPARISON
```

The first command makes up the record of a past period from the downloaded data, as `rehearsal.py` did when the rules were
written. The third one writes the odds, the observed and expected numbers of storms, the skill and its intervals. Such a
rehearsal says nothing about the quality of the odds, because the weights have seen these months. With
`--parameters CANDIDATE.toml` the comparison also scores a refitted file, in tables of its own that do not belong to the
test.

## Known errors of the data

Three errors of the data were found after the fit of the served weights. These weights stay as they are, whereas every
Julia command that builds windows for a fit or a score removes the errors first. The refit of January 2027 will therefore be
the first one without them.

**The real-time field of ACE had a wrong direction in some periods.** The spacecraft measures three components of the
magnetic field. Storms need a component that points south. In 17 periods from 2010 on the real-time field was turned about
the line from the Sun to the Earth, by up to 180 degrees, so that a southward field appeared as a northward one. This was
found on 24 December 2026 by comparison with the definitive field of the same spacecraft. The list `MASKED` in `odds.jl`
holds these periods, and the windows that were issued in them are left out. They are 2.7 % of the `random` and of the
`daily` windows, 1.6 % of the `catalogue` and 2.1 % of the `realtime` windows. Without them the largest step of a weight is
0.31 standard errors, and the odds from 2023 on change by at most 1.1 points.

**The hourly files of ACE changed in March 2026.** Until 12 March 2026 these files held the mean of an hour. Since then
they hold the mean of the last minutes of the hour only. From March 2026 on the programs therefore use the files with every
single measurement, as the service does. This moves no weight by more than 0.09 standard errors.

**Some cones contain numbers that stand for a missing value.** In 173 of the 21,351 sets of cone values a number such as a
half angle of 999 degrees stands for a missing value. The service refuses such a set, and so do these programs. This moves
no weight by more than 0.02 standard errors.

With all three repairs together the largest step of a weight is 0.34 standard errors, and the odds of the `realtime` and
`daily` windows from 2023 on change by at most 1.4 points.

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
  odds became lower in 765 of them, which is 1.6 %, and the largest fall was 2.3 points. The reason is the input that looks
  back by one rotation of the Sun. A longer window looks back at more hours, and their mean Dst can be weaker. A higher wind
  speed also lowers the odds by up to 1.8 points while the field points north. During a storm a weak southward field can
  lower the odds of the second and the third day by up to 18 points, and a faster wind can lower them by up to 9 points. The
  equation that lets the present storm fade causes this. It fades faster under a stronger electric field, and a weak field
  adds less than this takes away.

### The data of the fit

- **Values stand in that were not public at the time.** Where hours of ACE are missing, the values of the OMNI set in
  steps of five minutes take their place. Publication followed weeks later. This affected about one in ten times of issue.
  The service has other spacecraft for such hours.
- **Dst is the later, corrected one.** The service reads the first published values, which can differ from it.
- **The catalogue changes without notice.** The mark for the most accurate analysis and the code of the measured feature
  can change without a new time of filing. Between a copy of July 2026 and one of December 2026 the code had changed in
  35 of 5,954 analyses. With the older codes 7 of the 3,696 `realtime` windows get other values.
- **Some analyses stand twice in the catalogue.** For 149 analyses the catalogue holds two entries with the same number
  and the same version, one for the leading edge of the cloud and one for its shock. The programs here and the service
  use the entry that comes later in the list. For 8 CMEs the cone of a forecast therefore depends on the order of the
  list.
- **A window of a fit keeps at most 20 CMEs.** This cut 8 of all windows. The service keeps all CMEs.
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
| `odds.jl` and `julia/` | the commands of the table above: `archive.jl` and `fetch.jl` read and download, `windows.jl` builds the windows, `likelihood.jl` and `model.jl` fit, `score.jl` and `quality.jl` judge, `replay.jl` reads the record of the service |
| `check_odds.jl`, `check_results.jl` | comparison with the program of the service, and the tables of a result |
| `constants.jl`, `fetch_constants.jl` | the frozen numbers and the two lists that they need |
| `compare.jl` | the registered test, calculated independently in Julia |
| `NEXT_TEST.md`, `next_test.py` and seven Python files | the rules of the registered test and its unchanged program |
| `test_*.jl`, `reference_tests/` | tests |
| `versions/` | the parameter files of versions 1, 2 and 2.1, which are never changed |
| `events_2023_2026.txt` | names of the 199 `catalogue` CMEs in the table of scores |
| `raw_files.sha256` | checksums of the raw files of 24 December 2026 |
