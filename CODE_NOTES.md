# Notes on the code

These notes say how the package is developed, what was found wrong and repaired, and why some parts look the way they do. Notes
on parts that no longer exist are in the history of the repository, up to commit `9b35acb`.

## How the package is developed

- Julia 1.13.5 is the lowest supported version. The tests run with the newest release of Julia 1 on Linux, Windows and macOS.
- Every finished and tested part goes to `main`. A change of a forecast needs a comparison with the forecasts before it, on data
  that were not used to choose the change.
- The tests check behaviour. They compare numbers with independent results, keep later information out of every forecast, reject
  malformed input, read back saved models, and check the dashboard and the end of owned processes. Counts of tests, hashes of
  source files and measurements of memory are not tests here.
- A tolerance or an expected number in a test changes only when an independent calculation shows that it was wrong.
- `src/static_stack.jl`, the function `build_inertial_sindy_calibration_table` and the files in `deploy/` belong to forecasts
  that were already issued. They stay as they are.

## Julia 1.13.5 and present dependencies (27 December 2026)

The package had supported Julia 1.12.6 and 1.13.1 with fixed old versions of some libraries. It now needs Julia 1.13.5 and uses
the newest release of every dependency. `Project.toml` names the lowest version that was tested instead of one exact version.
The table lists what the new libraries do differently and how the package keeps its behaviour.

| Library | Difference | Treatment |
|---|---|---|
| Julia 1.13, Statistics 1.11.5 | `sum` and `mean` add 16 or more numbers in another order, so the last digit of a mean can differ. The same holds for some quantiles that lie between two values. | This is accepted. The program that draws the published figures compares stored quantiles with a tolerance of 10⁻¹². Of the live forecasts of October and November 2026, 468 were computed again from their stored inputs with the old and the new code. They agree within 4 × 10⁻¹⁴ nT. |
| Julia 1.13.5 | `findfirst(==(t), r)` and `findlast(==(t), r)` throw a `MethodError` when `r` is a range of `DateTime` or `Date`. This is a fault of Julia itself. | The package searches for times only in vectors. New code uses `collect(r)` or calculates the position. |
| JSON | JSON3 is no longer maintained. Its successor JSON.jl returns text keys when a program walks through an object, and it keeps `1.0` as a decimal number where JSON3 usually made an integer. | Programs that need symbols convert the keys. The evidence archive writes whole numbers as integers before it forms a digest. All digests of the live record were formed again and agree. |
| JSON, times | A `DateTime` is written as `2026-01-02T03:04:05` instead of `2026-01-02T03:04:05.0`. | Nearly all programs turn times into this text themselves. Only the file of `examples/cme_storm_outlook.jl --json` changes. |
| CSV 1.3, damaged files | A quotation mark that is never closed swallows the rest of the file without an error. Surplus fields of a row are dropped, and text behind a closing quotation mark is kept. The old version stopped or made the damage visible. | `read_table` refuses such files with the number of the row. The dashboard uses the same function. |
| CSV 1.3, times | Times are read as `Timestamp`, and they are written as `2026-01-02T03:04:05` instead of `2026-01-02T03:04:05.0`. | `read_table` returns `DateTime`. `write_table` keeps the old text, because digests of some tables depend on it. |
| CSV 1.3, empty text | An empty text is written as `""` and read back as text. | `write_table` leaves the field empty, which is read as `missing`, as before. |
| CSV, files in use | The library maps larger files into memory. Windows refuses to rewrite such a file until the garbage collector has removed the mapping, so a program that rewrote a table it had just read failed now and then. | `read_table` always reads the whole file. A test rewrites a file directly after it was read, with the garbage collector switched off. |
| EvoTrees 0.20 | `max_depth` counts the splits. It used to count the levels of nodes with the leaves, so the same number now gives trees with one more level. | `gbm_fit` translates the number and keeps its meaning. |
| EvoTrees 0.20, stored models | The package can no longer load models that it stored with version 0.18. | `src/boosted_trees.jl` reads the six served files and evaluates their trees. On 49,200 test rows every forecast equals that of version 0.18.7 in every bit. |
| PlotlySupply 2.2 | Only the figure programs need it. | It has an environment of its own in `validation/`. |
| CommonDataFormat 0.6 | A variable of a spacecraft file is now read when it is needed, and records that the file does not store are given as fill values. | Only the paper on coronal mass ejections reads such files. Its comparison was computed again from the 980 original files, and all four tables came out byte for byte as before. |
| Plotly.js 4.4 | The toolbar of a plot offers to upload the chart to an outside server, and a map zooms to its points. | The dashboard switches both off. Its download script and the page accept only the file with the known digest. |

`Pkg.test()` runs every test file in a module of its own and shares the files out to several processes. This takes five
minutes with five processes. The tests of 26 December took 70 minutes in one process.

## Retired parts

These programs were neither served nor used by a paper. They were removed on 27 December 2026, and commit `9b35acb` is the last one
with them:

- the archival chains for forecasts from completed minute data, with their duration models, point fits, artifact formats and
  certificates;
- the older line of hourly corrections on top of the static stack (`static_stack_history`, `_residual`, `_boost`, `_driver`,
  `_arrival`, `_core_path`, `_error_state`, `_error_exogenous`, `_shadow_chain`, and its cross-fit program);
- the programs that archived receipts from L1, with their entries in the service files;
- the first collector for coronal mass ejections in `tools/cme_prospective`. `research/cme_storm_odds` holds the rules of the
  test that follows it.

At the end of 2026 the storm forecaster had nearly twenty optional corrections, all of them off by default. They concerned lost plasma
data, late Dst, missing minute indices, station estimates without wind, quiet periods and the order of storm onsets. They were removed on
2 January 2027 with their fits, tests and replay modes, and so were the experiments with start values from the stations alone, the LightGBM
engine and the Python programs of the training. Each correction changed the errors by a few thousandths of a nT, and it had been chosen on
the same storms that judged it. A tool for real facilities needs one tested method. The last commit with these parts is `e58aa95`.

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

## Present storm level from magnetic observatories (27 December 2026)

`src/dst_now/DstNow.jl` estimates the storm index Dst of this moment from the minute values of up to seven magnetic
observatories. The page `docs/src/present-storm-level.md` explains the method and its tests. The monitor and the
dashboard do not use it yet.

| File | Content |
|---|---|
| `src/dst_now/DstNow.jl` | the module, which needs only the standard library |
| `deploy/dst_now/dstnow_parameters.txt` | the fitted numbers as text, with the years of the fits in its first line |
| `test/reference/dst_now/test_case.bin` | one storm issue with the numbers of a separate program in Python. It holds only data of the U.S. Geological Survey, which are in the public domain |

The parameters were fitted in Python. These programs are not in the repository yet.

A change has to respect these points:

- Every input counts only from the time at which it was received. `QuickLookStore` keeps this time for each value, and
  a value counts as settled when it was received at least 125 minutes after the beginning of its hour.
- A station whose minutes enter the estimate must also be examined. A first version examined the newest minutes only when a station had
  delivered six of them, and a false jump in the last minutes moved the index by hundreds of nT.
- With four or fewer stations a false judgement costs as much as a fault that nobody sees. A new rule therefore needs both
  kinds of tests: artificial faults, and real sudden changes without a fault.
- Stations that share a data service can fail together and form the majority. The newest settled quick-look value then decides, if two other
  stations confirm it. A rule of this kind must be tried on all storms of many years. In a strong storm a station without a fault can
  lie far from Dst, Tucson for example by 270 nT on 29 October 2003. A fixed limit would take it for faulty.

## Storm forecaster (27 December 2026)

`src/storm_forecaster/StormForecaster.jl` forecasts the storm index Dst for each of the next seven hours. It uses the solar wind at L1 and
the present storm level. The page `docs/src/storm-forecaster.md` explains the method. The monitor and the dashboard do not use it yet.

| File | Content |
|---|---|
| `storm_equation.jl`, `core_runs.jl`, `zero_level.jl` | the storm equation, its runs from the time of issue, and the zero level that the last two weeks show |
| `wind_spread.jl` | the 64 winds that may follow the newest measurement |
| `history.jl`, `issue_state.jl`, `inputs.jl` | the data known at a time of issue, and the inputs of the trees |
| `second_equation.jl` | the equation of O'Brien and McPherron, which takes a part of the forecast in deep storms |
| `trees.jl`, `distribution.jl`, `forecaster.jl` | evaluation of the trees, ranges and chances, and the forecast itself |
| `range_control.jl` | the slow correction of the ranges in live use |
| `sensors.jl`, `noaa_feed.jl` | checks of the real-time measurements, the choice between several spacecraft, and the reader of NOAA's feed |
| `research/storm_forecaster/` | the programs that make the training data, train the model and test it |

### Rules that the code follows

| Item | Rule |
|---|---|
| Units | field in nT (GSM), speed in km/s, density in cm⁻³, temperature in K, pressure in nPa, V·B in mV/m, Dst in nT, all times in UTC |
| Times | A wind value belongs to the time at which the spacecraft measured it. Hour `h` of Dst is the mean over the hour that begins at `h`. Forecast hour 1 is the 60 minutes that begin at the time of issue. At a full hour this is an hour of the index. Between the full hours it is the mean of SYM-H over these 60 minutes, moved by the present difference between Dst and SYM-H. |
| Causality | A forecast uses only what had arrived at its time of issue. The training follows the same rule. It also contains issues between two full hours and issues with lost data. |
| Order | The seven quantiles of a range never cross. The chance of a deeper level is never larger than that of a weaker one. The chance of the lowest hour is at least that of each single hour. |
| Missing values | A number that no sensor can have measured is a missing value, also in a record that is marked as good. |
| Damaged files | A model whose checksums do not match is refused. The storm equation alone needs no file. |

### Decisions about the data, and their evidence

| Decision | Evidence |
|---|---|
| The real-time field of ACE before 24 August 2004 is turned back by 32.4 degrees about the line from the Sun to the Earth. | 202,851 hours in which the real-time and the definitive field of this spacecraft both exist. The turn has a constant part of 32.39 ± 0.48 degrees. The provider reports a change of the processing at 00:00 UTC on 24 August 2004, and the turn ends there in the data. |
| This field is also turned back by 3 degrees plus the latitude of the spacecraft above the ecliptic, at all times and in live use. | The turn follows the latitude in each of the 23 years from 2004 to 2026. The correction lowers the hourly error of V·Bs by 17 to 28% in five periods. The storm equation alone gains 0.21 nT [0.14, 0.30] in 2005 to 2013. The cause of the error is not known. |
| The field is the mean over all spacecraft that agree. Their southward parts are averaged separately. | Three independent views of the same wind in 32,167 hours of 2016 to 2026. The hourly V·Bs of ACE lies 0.189 mV/m from the wind that they share, that of DSCOVR 0.236, and the mean of the southward parts 0.151. |
| A field that points more than 30 degrees away from the others over a day is left out. | Seventeen periods between 2011 and 2026 in which the real-time field of ACE was turned, by up to 180 degrees. The provider marked 99.0% of these 204,836 minutes as good, and the others with a warning about the attitude. |
| Speeds below 330 km/s are not used while most of them are too hot for their speed. Above 330 km/s the limit is 40 times the usual temperature. | 29,505 false minutes of 2001 to 2026. The rule finds 97% of them and costs 0.4% of the true minutes. |
| A spacecraft whose speed contradicted the others is not used until it agrees again, for at most a day. | 2022 to 2026: an hour after a contradiction 71% of the speeds of DSCOVR were wrong, and an hour after an agreement 0.7%. |
| The density is that of IMAP while its long-term flux is right, and otherwise the geometric mean of the others. | Error of the square root of the pressure: IMAP 0.19, ACE 0.34, DSCOVR 0.47, mean of the last two 0.30 nPa^0.5 |
| The wind that follows the last measurement returns to its ordinary value, V·B with a time constant of 6 hours and the pressure with 10 hours. | The decay of both after strong driving in 1995 to 2013. With a constant wind the first forecast hour was 20 to 28 nT too deep after 18 to 24 hours without data. |
| The zero level of Dst is learned from the last two weeks. | The values that are shown in real time move to another level about once a month, by up to 32 nT in 2020. |

### Rules for a later change

- A change of the inputs, of the sensor checks or of the choice between spacecraft needs a new record, new tables and a new training.
  `research/storm_forecaster/README.md` gives the order. The training calls the same functions as the live forecast.
- Results for 2020 and later years may be computed only with a method that was fixed before.
- Each new data series is compared with an independent one before it is used. The turned field of ACE was found only after results had
  been computed with it.

### Known limits

- After the first hour, the wind that decides the outcome has mostly not been measured at the time of issue.
- In a radiation storm all plasma sensors at L1 can fail together, as on 12 November 2025.

## Storm forecast service (27 December 2026)

The storm service downloads the measurements every five minutes, checks them and makes four products: the storm forecast for seven hours, the outlook for the next days,
the limits for the ground field, and its own state. The page `docs/src/storm-service.md` describes its use. The dashboard shows the products. The hourly monitor stays as it
was, and the dashboard uses it when the storm service has no valid forecast.

| File | Content |
|---|---|
| `app/storm_service.jl` | the start file |
| `app/src/storm_service/feeds.jl`, `downloads.jl`, `stores.jl` | sources, downloads, and the stored minutes of the last weeks |
| `app/src/storm_service/cycle.jl` | one cycle: start value, choice of the wind, forecast |
| `app/src/storm_service/products.jl`, `outlook.jl`, `ground.jl` | the published files |
| `app/src/storm_service/verification.jl` | comparison of the forecasts with the values that follow |
| `app/src/storm_service/service.jl` | the loop, the lock and the restart |
| `app/src/storm.jl`, `app/public/storm.js`, `app/public/ground.js` | the products on the dashboard and in the messages |

### Rules that the code follows

| Item | Rule |
|---|---|
| Start | The storm level comes from the magnetic observatories. When they are silent, the last level is carried forward for up to 24 hours. |
| Limits | No forecast is made when neither the field at L1 nor the storm level is newer than six hours. The product then says why. |
| Missing values | Impossible numbers are missing values. So are values that repeat for longer than any real series does. |
| Failure of a part | A failed source, outlook or ground forecast never stops the storm forecast. |
| Clock | The computer's clock is trusted. A difference of more than two minutes to the data services is reported. |

### Decisions about the data, and their evidence

| Decision | Evidence |
|---|---|
| Ground data that stand still for 5 minutes in the auroral zone, or for 15 minutes elsewhere, are missing. | In the adjusted data of 2025 and 2026 no auroral station repeats its values for 5 minutes, and the longest run elsewhere has 11. With a hanging feed the 90% limits held in 65, 38 and 25% of the storm hours after 10, 30 and 60 minutes, instead of 88%. |
| The outlook uses the strength of the hourly mean field vector. | The hourly data of its fit hold this quantity (79,315 hours of ACE, median difference 0.000 nT). The mean of the strengths of single minutes is 0.5 to 0.7 nT higher on average, and up to 21 nT higher in single hours. |
| A quick-look value of Dst counts 125 minutes after the beginning of its hour. | It still changes before that time. |

### Repairs of the monitor and the dashboard made with this change

| Area | Defect | Change |
|---|---|---|
| Hourly monitor | Two retry limits were counted from a remembered time. After the clock had been set back they blocked the retries for as long as the clock was behind. | A remembered time that lies in the future no longer counts. |
| Record lock of the monitor | Its test could fail on a busy computer, and it could not notice an owner that never refreshes the lock. | The test holds the lock longer than the time after which it counts as abandoned. |
| Page | The banner waited for the hourly status, which took up to 48 s while the server compiled. | The page draws the storm forecast first. |
| Page | One lost answer of the page's own server withdrew a notice, and the browser told it again a minute later. | The last answer counts until its product ends. |
| Page | Labels in capitals turned nT and Bz into NT and BZ. | Labels keep the letters of units and symbols. |
| Status | A damaged record of the hourly forecasts silenced the alert of the storm forecast. | The record is marked as unreadable, and the other sources go on. |
| Data services | Requests to NOAA and USGS ended after 1 to 5 s, too early while the server compiled. | Limits of 10 and 15 s. The requests run in the background, so the page does not wait. |
| Stored answers | After the clock had been set back, old answers counted as new. | One rule for all of them: a time in the future is not fresh. |
| Messages | The storm service failed during a storm, the hourly forecast was quiet, and an all-clear followed. | A service in use without a valid forecast makes the state unknown, and the message says why. |
| Messages | A stronger class at the same alert level was not told. | A source that names a class not told yet gives a message. |
| Messages | Single readings of the field and the speed at L1 switched the messages on and off, 342 to 1,585 times a year. | A reading keeps its level for three hours, and these two do not count beside a valid storm forecast: 80 to 168 times a year. |
| Messages | The state after a start was never told, not even in the middle of a storm. | The first evaluation is silent only when it is quiet. |
| Ground alert | Only the newest minute counted, once in five minutes. | The largest rate of the last 30 minutes counts. |
| Ground alert | College in Alaska stood in for Fredericksburg. There, 18 nT/min is reached in a quarter of all half hours. | Only stations at middle latitudes stand in, and the message names the substitute. |
| Exported ground forecaster | It was never used for live forecasts, because its inputs had another time reference than the live data. | Removed with its models. `GroundRate` replaces it. |

### Known limits

- The Dst values and the data of the INTERMAGNET stations may not be used commercially without permission.

## Audit of 22 December 2026

A fresh audit covered the core package, the operational validation chain, the
live forecaster, the launcher and the dashboard. Each defect below was reproduced
before it was changed. Some rows describe programs that were removed on 27 December. They are the completed-source,
duration and point-fit programs, the archive of L1 receipts and the prospective monitor of coronal mass ejections.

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
| Unused files | No tracked code ran the initial A tool (`tools/actual_a_chain`), its tests and eleven further files. | They are removed. |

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

## Older decisions that still hold

- **Annual source tables.** `tools/paper_source_schemas/SuperlearnerAnnualSchema.jl` reads the twelve annual tables of the Dst
  paper. Six of their columns have older names. The program accepts exactly these six, rejects duplicate headers and checks the
  digest of every table first.
- **Clock of the solar image labels.** `tools/source_clocks/JSOCTime.jl` converts the labels of the Joint Science Operations
  Center from atomic time to UTC. Its table of leap seconds is valid from 1 January 2009 to 27 June 2027, and later labels
  are refused until the table is extended.
- **Extraction of the OMNI file.** Julia reads the columns itself, so that no `awk` is needed on Windows. The text of every number
  stays as it is in the source.
- **HTTP 2.** Requests check certificates and host names, and they have limits for the time to connect and the time without data.
  HTTP 1 is not used any more, because it needs a library that Windows may block.
- **Local copies.** A missing table that is not kept in the repository is named in the test output. It never counts as passed.
