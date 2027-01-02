# Storm forecast service

The storm service forecasts the ring current index Dst for the next seven hours and repeats this every five minutes. It is
meant for operators of power grids, data centres, pipelines and other facilities that have to prepare for a geomagnetic
storm. Each forecast gives

- the mean Dst of each of the next seven hours, with a range that should contain the outcome in 90% of the cases,
- the lowest value that these seven hours are expected to reach,
- the chances that Dst falls to −50, −100, −200 and −300 nT or lower,
- an alert level, and a watch when a stronger storm is possible.

Every half hour the service also makes an [outlook for the next three days](#Outlook-for-the-next-three-days). It gives the chance of a storm on each day and lists the
eruptions of the Sun that are on their way to the Earth.

Dst describes the whole Earth. The rate at which the magnetic field changes at one place, which drives the currents in a
power line, depends also on local currents that Dst does not contain. After each storm forecast the service therefore gives
[limits for this rate](#Limits-for-the-ground-field) at 14 observatories for the next thirty minutes.

## Start and stop

```bash
bin/solarsindy start storm        # start the service in the background
bin/solarsindy start dashboard    # start the page at http://127.0.0.1:8723 that shows it
bin/solarsindy status             # what is running, and how old the newest forecast is
bin/solarsindy once storm         # one forecast in the foreground, printed as JSON
bin/solarsindy stop storm
```

`bin/solarsindy start` without a target starts the service, the hourly monitor and the page. For a permanent installation use
`bin/solarsindy install-service` (macOS), the systemd unit `deploy/solarsindy-storm-service.service` or
`deploy/docker-compose.yml`.

The service requests up to 26 completed days of ACE measurements at startup. As it runs it builds up 62 days of solar wind
and spacecraft positions. This lets the forecast select spacecraft using the observations available on each day. Keep the
store when restarting. A new installation can recover an earlier estimate of Dst only from the bulletin it can retrieve,
which may already contain revisions.

The first forecast waits for historical data. In a cold start on Linux under WSL with two Julia threads,
the first Dst forecast appeared after 112 seconds. The peak resident memory over two cycles was 1.64 GiB.
These are measurements from one run. Download times and memory needs vary. For the development model,
the forecast calculation took 15 ms on average after loading, excluding downloads and startup.

The service needs outgoing connections to `services.swpc.noaa.gov`, `sohoftp.nascom.nasa.gov`, `geomag.usgs.gov` and `imag-data.bgs.ac.uk`. The outlook also needs
`ccmc.gsfc.nasa.gov` and `spdf.gsfc.nasa.gov`, and both use `wdc.kugi.kyoto-u.ac.jp`.

| Setting | Meaning | Default |
|---|---|---|
| `SOLARSINDY_STORM_DIR` | folder for data, forecasts and logs | `var/storm_service` |
| `SOLARSINDY_STORM_WATCH_CHANCE` | chance of a storm class from which on a watch is given | `0.2` |
| `SOLARSINDY_STORM_MODEL` | folder of the trained model | `deploy/storm_forecaster` |
| `SOLARSINDY_OUTLOOK_MODEL` | parameter file of the outlook; `none` switches the outlook off | `deploy/cme_storm_odds/model_live.toml` |
| `SOLARSINDY_GROUND_MODEL` | model of the limits for the ground field; `none` switches them off | `deploy/ground_rates/model.txt` |

Two settings belong to the dashboard. Its messages have [a section of their own](#Messages) below.

| Setting | Meaning | Default |
|---|---|---|
| `SWM_WEBHOOK_URL` | web address that receives the messages | none |
| `SOLARSINDY_GROUND_STATIONS` | magnetic observatories near the facility, for the ground reading and the limits; the first one with current data is used | `FRD,BOU,NEW,BSL,TUC` |

## The files

The service replaces `storm_forecast.json` in one step, so a reader never sees half a file. The page and the address
`/api/storm` of the dashboard use this file, and any other program can read it too. They need nothing else for the storm forecast and its alert level:
when the hourly monitor stops, or when its record is damaged, the page and the messages go on with the forecast of the service.

| Field | Content |
|---|---|
| `issued`, `valid_until` | time of issue (UTC), and the time after which the forecast is out of date (15 minutes later) |
| `status` | `normal`, `reduced data` or `no forecast` |
| `remarks` | sentences for the operator about everything that makes this forecast weaker than usual |
| `alert` | alert level and watch, see below |
| `now` | present Dst from up to seven ground stations, with its standard error |
| `hours` | for each hour: `from`, `to`, forecast `value`, 90% range from `low` to `high`, `median`, and `odds` |
| `lowest_of_seven_hours` | the same for the lowest of the seven hourly values |
| `equation_alone` | forecast of the storm equation without the learned correction |
| `wind` | newest solar wind at the point L1. `field_from`, `plasma_from` and `density_from` name the spacecraft, or say `mean of several` |
| `minutes_since_newest` | age of the newest data of each kind |
| `score_of_last_days` | errors of the forecasts of the last 30 days, and the share of outcomes inside the ranges |
| `recent` | course of the last 48 hours for a picture |

`service_status.json` tells for each data source when it answered last and what went wrong.
A request that never left the queue stays due. The service asks the stations that have waited longest first.
An orderly exit marks the last successful snapshot as `stopped`. A failed cycle keeps its error.
A crash or forced process termination may leave the last snapshot unchanged. Check `bin/solarsindy status`
to see which processes are running and check the validity time before using a forecast.

The folder `log` keeps every
forecast (`forecasts_YYYY-MM.csv`), every comparison with the final quick-look value (`comparisons_YYYY-MM.csv`), every outlook
(`outlooks_YYYY-MM.csv`), and for each half hour the limits for the ground field with the rate that followed (`ground_YYYY-MM.csv`). The entries of the CME catalogue change without notice, so `catalogue_YYYY-MM.jsonl` records each new, corrected or withdrawn entry with the time when the service first saw it. `outlook_states_YYYY-MM.csv` holds the solar wind, the ions and the Dst on which each
outlook rested, and the name of its parameter file.
With this record any method can be tested later on what was known at the time.

All values are on the scale of the quick-look Dst of the World Data Center for Geomagnetism, Kyoto. About once a month the
centre counts all shown values from a new zero level, usually a few nT from the old one. The service takes the new level over with
the next values, and its forecasts follow. For some hours the present value may then differ from older forecasts by this change.

## The clock of the computer

The service takes the time from the clock of the computer and compares it with the clocks of the data centres. The clock should be right within two minutes. A larger error
is reported with every forecast, and the forecast then counts as one with reduced data: with a wrong clock the service asks for the wrong times and misses the newest measurements.

When the clock is set, the forecasts follow it at once and stay at their rhythm of five minutes. No data and no alert are lost by the change. After a clock has been
set back, a time of issue can stand twice in the logs. The later line is then the valid one.

## Alert level and watch

| Level | Name | Dst |
|---|---|---|
| 0 | quiet | above −30 nT |
| 1 | minor storm | −30 nT or lower |
| 2 | moderate storm | −50 nT or lower |
| 3 | intense storm | −100 nT or lower |
| 4 | extreme storm | −200 nT or lower |

The alert level uses the lowest of the current Dst estimate and the forecast minimum.
It rises at once. Only forecasts less than 60 minutes old can keep the alert at a higher level.
A watch names a more severe class when the probability of reaching it meets
`SOLARSINDY_STORM_WATCH_CHANCE`. Watches begin at the moderate class.

The table counts watch-only episodes in 52,145 hourly forecasts from 2014 to 2019 using reconstructed
real-time inputs and fixed forecast ranges. Each cell gives the number of episodes and the percentage
in which Dst reached that threshold within a forecast window. At the default 20% setting, Dst reached
−50 nT in 151 of 523 moderate watch-only episodes.

| Minimum probability | Moderate or stronger | Intense or stronger | Extreme |
| --- | --- | --- | --- |
| 5% | 914 (18.3%) | 141 (9.2%) | 13 (15.4%) |
| 10% | 784 (20.8%) | 103 (13.6%) | 7 (28.6%) |
| 20% | 523 (28.9%) | 54 (22.2%) | 5 (40.0%) |
| 30% | 309 (37.9%) | 35 (31.4%) | 2 (0.0%) |

For each column, an episode is an unbroken run of hours when the probability reached the setting
and the point alert remained below that class. An episode can count in more than one column.
The hourly replay cannot measure the extra updates a five-minute service makes. In live operation
the ranges also change as recent outcomes arrive. Few episodes reached the extreme class.

## Limits for the ground field

A fast change of the magnetic field at the ground drives currents in power lines, pipelines and long cables. The service gives upper limits for the largest change of the horizontal field from one minute to the next,
in nT/min, within the next thirty minutes. It does so for 14 observatories of the U.S. Geological Survey, from Barrow in Alaska to Guam and Puerto Rico. It uses the last day of measurements of all
observatories and the solar wind at L1, which needs between 20 and 90 minutes to reach the Earth.

The limits stand in `ground_forecast.json`. The address `/api/ground` of the dashboard gives the same content together with the warning for the station of the facility.

| Field | Content |
|---|---|
| `issued`, `from`, `to` | time of issue, one minute after the newest minute of the observatories, and the thirty minutes that follow it |
| `valid_until` | end of these thirty minutes, at most 15 minutes after the file was written |
| `status`, `remarks` | as for the storm forecast |
| `shock_ahead` | true when the wind at L1 shows a shock that reaches the Earth within the thirty minutes or has just arrived |
| `stations` | the numbers of each observatory, see the next table |
| `last_days` | number of finished half hours of the last seven days at all observatories, and the share in which the 90% limit held |

| Field of an observatory | Content |
|---|---|
| `limit90`, `limit95`, `limit99` | upper limits for the largest rate, with target coverage of 90%, 95% and 99% |
| `median` | the largest rate is higher than this in half of all cases |
| `chances` | chances that the largest rate passes 18, 42, 66 and 90 nT/min |
| `expected_level` | the highest of these four levels that is expected to be passed, 0 for none |
| `last_30_minutes` | largest rate measured in the last thirty minutes |
| `last_days` | as above, for this observatory alone |
| `minutes_since_newest`, `data` | age of its newest minute at the time of issue, and `raw` when the usual (`adjusted`) data were silent |
| `weak` | true when data come from fewer than seven observatories and the solar wind is missing; in a storm the limits are then too low |

Read `to` before acting on a warning. The half hour begins at `issued`, even if the file reaches you later. For example, a forecast issued at 14:00 UTC uses ground measurements through 13:59 and covers the one-minute changes at 14:01 through 14:30. A file received at 14:03 has 27 minutes left in that window. The dashboard stops using it at `valid_until`, which can be earlier than `to`.

Each ground forecast gives a fresh `expected_level`. The notification system can keep an earlier warning in effect for three hours, as described below. This does not extend the forecast window.

A level counts as expected from a chance of 16% to 44% on. The exact value depends on the level, on the region and on whether the level has been passed in the last half hour. These values gave the best balance between
events that were announced and false alarms in the years 2001 to 2020. A facility for which a missed event is much worse than a false alarm should act on the 99% limit or on a lower chance.

At an observatory the service raises the limits after a miss and lowers them after a hit. For a forecast issued at 14:00, the earliest update is at 14:31. All thirty one-minute changes must be available. The service waits up to one day from issue for missing observations. It leaves incomplete cases out of both the update and the coverage count.

The correction uses each issued forecast once. For `last_days` the service keeps the first set of forecasts it issues in each half hour of the clock. Each station with a complete outcome contributes one case. A failed write of the forecast file adds no case.
[The page on this forecast](ground-rates.md) describes the method.

At twelve observatories, the 90% limit held in 90.6% of 2,453,458 forecasts issued every minute across seven test months in 2025 and 2026. In seven other months, with forecasts every five minutes, it held in 90.5% of 486,024 cases. In storm hours (Kp of 5− or higher) the shares fell to 89.1% and 88.5%.

**The limits are least reliable when a disturbance begins suddenly.** In the first test the 90% limit held in only 38.1% of 65,983 sudden rises. In the second it held in 42.1% of 14,592. We counted a rise when the largest rate in the next half hour passed the 95th percentile for that station and month, while the preceding half hour had stayed at or below it. We can identify these cases only afterwards. A disturbance that starts in the Earth's magnetic field may give no advance sign at L1.

How large the currents in a network become depends on the ground below it and on the network itself. This forecast knows neither.

## Outlook for the next three days

The strongest storms follow coronal mass ejections (CMEs). A CME is a cloud of gas and magnetic field that the Sun throws out, and it needs between one
and four days to reach the Earth. The service reads the catalogue in which NASA lists them. From the speed and the direction of each CME, from the simulated arrival time, from the
present solar wind and from the activity of the last year it computes the chance that Dst falls to −50, −100, −200 and −300 nT or lower. It does so for each of the
next three windows of 24 hours. The page shows them as "the next three days", and the file `storm_outlook.json` holds them for other programs.

| Field | Content |
|---|---|
| `days` | three windows of 24 hours from the time of issue on, each with `odds`, and with the lowest hourly Dst to expect (`median`, and its 90% range from `low` to `high`) |
| `cmes` | every CME that points to the Earth: speed, direction, chance that it reaches the Earth, expected arrival with the range that holds 90% of the arrivals, and the same numbers as for a day for the time around its arrival |
| `notice` | announcement of a strong storm, see below |
| `catalogue` | state of the catalogue, see the next table |
| `catalogue_newest` | when the newest entry of the catalogue was filed |
| `status`, `remarks` | as for the forecast |
| `valid_until` | three hours after the time of issue |

| `catalogue` | Meaning |
|---|---|
| `ok` | both lists of the catalogue were read, and nothing speaks against them |
| `quiet` | no CME in the last nine days; a second request for 60 days shows that the catalogue works |
| `stale` | no new entry for several days although there were many CMEs before; the catalogue is probably not kept up to date |
| `partial` | a part of the catalogue is missing: a list could not be read, or it is empty although the other list shows that it should not be |
| `unavailable` | no CME could be read at all |

With `stale`, `partial` and `unavailable` the chances may be too low, and `remarks` says so. After a catalogue that could not be read the service tries again ten minutes later. If the staff of the catalogue
stops for one or two days, nothing but `catalogue_newest` shows it. In 2022–2026 the longest pause was five days.

The first window begins with the next seven hours, for which the storm forecast above knows more, because it rests on the wind that is measured at L1. The chance of the first window therefore joins two parts:
the chance of the seven-hour forecast, and the chance that the method of the outlook gives for the other 17 hours. It is never lower than the chance of the seven-hour forecast. The same holds for the window of a CME that is open
already. In a test on 2,191 days of 2014–2019 this lowered the mean square error of the chances of −50 nT by 6% against taking the larger of the two chances.

**A low chance is no all-clear.** The direction of the magnetic field inside a CME decides how strong the storm becomes, and nobody can measure it before the CME reaches L1. Some storms also follow a CME that starts
after the outlook was made. The outlook tells when it is wise to have staff and spare capacity ready. The forecast for the next seven hours tells when to act.

A **notice** says that a strong storm may come on one of the three days. It is given from a chance of 15% for an intense storm and from a chance of 5% for an extreme storm, and it is held for six hours after the
last outlook that gave it. In the webhook and in the message of the browser it counts two levels less than a storm that is forecast for the next hours. The table shows what these limits would have meant with one outlook a day.

| Notice | Years | Notices per year | Followed by such a storm | Storms named before they began | Named a day ahead or more |
|---|---|---|---|---|---|
| intense storm, −100 nT | 2011–2022 | 3.6 | 39% | 11 of 24 | 8 |
| intense storm, −100 nT | 2023–2026 | 17.9 | 32% | 13 of 24 | 7 |
| extreme storm, −200 nT | 2011–2022 | 0.8 | 8% | 1 of 1 | 0 |
| extreme storm, −200 nT | 2023–2026 | 6.9 | 22% | 6 of 6 | 1 |

The chances for 2011–2022 come from fits without the years in question, those for 2023–2026 from fits to earlier years only. The two limits were chosen after a look at these numbers, so a new period may give somewhat worse ones.

**How good the chances were.** In 2011–2022 storms came about as often as the chances said. In 2023–2026, years that no fit had used, the chances for −50 and −100 nT were too high on average: 607 windows of 24 hours reached
−50 nT, and the chances added up to 734. For −100 nT the numbers were 125 and 153, for −200 nT 27 and 21.

The method describes the lowest one-minute value of the index SYM-H. The service converts it to the hourly Dst with the relation found in the years 2011–2026, in which the
one-minute value of a storm lies about 11% deeper.

## Messages

The dashboard can send messages to a web address of the facility (`SWM_WEBHOOK_URL`). An open page shows them too, if the browser is allowed to do so. The dashboard looks at all sources every five minutes and forms one
alert level from them. The level is the highest that any source gives:

| Source | Level |
|---|---|
| storm forecast, lowest expected Dst | 1 minor, 2 moderate, 3 intense, 4 extreme |
| watch: a stronger storm has a chance of at least 20% within seven hours | one less than its class |
| notice of the outlook for the next three days | two less than its class |
| storm that the planetary index Kp shows, as NOAA reports it | 1 for G1 and G2 (Kp of 5 and 6), 2 for G3 (7), 3 for G4 (8), 4 for G5 (9) |
| ground field at the station, largest change of the last 30 minutes | 1 from 18 nT/min, 2 from 42, 3 from 66, 4 from 90 |
| limits for the ground field at the station, level expected within 30 minutes | 1 for 18 and 42 nT/min, 2 for 66, 3 for 90 |

A message is sent when

- **the level changes.** At a first start in the middle of a storm the message comes at once.
- **a stronger storm becomes possible at the same level.** An expected intense storm and a watch for an extreme storm both give level 3. The second message names the extreme storm.
- **the storm service fails.** If it gave a forecast within the last day and gives none now, the state is unknown, and the message says why. The dashboard then shows the forecast of the hourly monitor. A quiet hourly
  forecast ends no storm.
- **the danger is over.** The level of the storm forecast falls when no forecast of the last 60 minutes has reached it. A high value from NOAA, from the ground station or from its limits counts for three hours. If the
  source then has no data, the state is unknown, and a message says so. After a day without data the old value is forgotten, and the other sources decide alone.

The ground reading and the limits come from Fredericksburg (`FRD`). When this station gives no data, the next one of Boulder, Newport, Stennis and Tucson stands in for it, and the message names it. A facility elsewhere names its own stations of
the U.S. Geological Survey in `SOLARSINDY_GROUND_STATIONS`, for example `SIT` for Sitka. No station near the auroral zone stands in unasked, because the field passes 18 nT/min there on ordinary days. On about 120 days
between 2021 and 2024 it did so in a quarter of all half hours at College in Alaska, and in 0.7% of them at Fredericksburg.

The field and the speed of the wind at L1 give no level of their own while the storm forecast works, because it uses both. Single readings change too often for that: in six years between 2003 and 2025 they would
have raised and ended an alert 340 to 1,585 times a year. While the hourly forecast stands in, they give level 1 for three hours like the values from NOAA.

## When data are missing

Every forecast uses what has arrived. If a source fails, the service goes on with the others, widens the ranges as far as
such failures have cost accuracy in the past, and says so in `remarks`.

- **A spacecraft fails or contradicts the others**: it is left out, and the others go on. This needs three spacecraft, because two others have to agree against it.
  [How the choice is made](storm-forecaster.md#Several-spacecraft-and-faulty-sensors) is described with the method.
- **Two spacecraft contradict each other, and there is no third one**: nothing shows which one is right. The forecast uses the mean of both fields, and `remarks` names them when the contradiction has lasted for half an hour.
  If one of them measures the wrong direction, the mean can hold only half of the southward field, so look at both spacecraft before you rely on a low forecast.
- **One of the two feeds of a spacecraft fails**: the magnetic field and the plasma data arrive separately. What still arrives is used.
- **No plasma data from L1**, which happens in the strongest storms: the speed is estimated from the magnetic field.
- **No data from L1 at all**: the forecast assumes ordinary wind, and the ranges grow.
- **Ground stations fail or contradict each other**: a single wrong station is left out, and `remarks` names it. With four stations or fewer nothing outvotes a single station, so the service weighs how likely
  a fault is against a real disturbance, and the ranges grow until one of the two is ruled out. If the stations contradict the quick-look values, the ranges contain the difference.
- **All ground stations are silent**: the last estimate of the storm level is carried forward with the wind that arrives, for up to a day, and `remarks` names its time. A final quick-look value of a later hour replaces it.
- **A quick-look value arrives too early or too late**: the centre changes a value for about two hours, so it counts only from 125 minutes after the beginning of its hour on. Until then the ground stations tell the present Dst.
- **The quick-look values do not arrive**: the service reads them from a copy at NOAA. When the newest value there is more than three hours old, it asks the data centre in Kyoto directly.
  Without both it goes on with the ground stations, and the present value becomes less exact from day to day.
- **A station changes the kind of its data**: some institutes publish their values under two names, which differ by a constant. When one name falls silent, the service reads the
  other one. It keeps both apart and uses the station again after about twelve hours.
- **The catalogue of CMEs cannot be read**: the outlook says so, and its chances then contain only the usual activity and the present solar wind. The forecast for the next seven hours does not depend on the catalogue.
- **No new outlook is made**: the last one counts for three hours and gives no notice after that. A notice that was in force until then is held for another three hours, and the message that ends it says that the outlook is missing.
- **No trained model**: the storm equation alone makes the forecast, and the product says so.
- **An observatory is silent for half an hour**: the service reads its raw data instead. Without these it gives no limits for this observatory. The others keep theirs.
- **The data of an observatory or a spacecraft stand still**: a feed that hangs repeats its last value, and a repeated value looks like perfect quiet. At an observatory the same value for 5 minutes in the auroral zone, or for 15 minutes
  elsewhere, counts as missing; at a spacecraft 15 minutes do. `minutes_since_newest` grows during this time, and `remarks` names the observatories.
- **The disk is full, or a log cannot be written**: the forecasts, the alert level and the limits go on. `service_status.json` then reports an error. A line that was cut off by a crash or a full disk stays in the log as
  an incomplete line, and the next record begins on a new one.
- **The solar wind has gaps**: the limits for the ground field become less certain. `remarks` says so when more than half of the last three hours are missing, or when no speed has arrived for an hour.
- **An instrument at the ground fails**: a jump at one station that no comparable station shows is taken out, and a station that is noisy on a quiet day is left out and named in `remarks`.
- **The limits for the ground field cannot be made**: the storm forecast goes on without them. `service_status.json` and the page say why.
- **Neither the magnetic field at L1 nor the storm level for six hours**: the status is `no forecast`. Even the first hour of a forecast would then lie more than six hours after the newest measurement. The dashboard then shows the forecast of the hourly monitor, says that the storm forecast is missing, and calls the state unknown.

## Data and their conditions of use

The service reads data of several institutions. Their conditions apply to everyone who runs it, and they are not the same.

| Data | Used for | Conditions |
|---|---|---|
| Solar wind and energetic ions at L1 from ACE, SOLAR-1 and IMAP, and the positions of these spacecraft, distributed by the NOAA Space Weather Prediction Center | wind, outlook | public domain |
| Coronal mass ejections and simulated arrivals from the DONKI database of NASA, and the solar wind archive OMNI | outlook | public domain, with acknowledgement; the database asks for contact before its content is published |
| Magnetic field at 14 observatories and the index Dst4, from the USGS Geomagnetism Program | present Dst (Honolulu, San Juan, Guam, Tucson), limits for the ground field | public domain |
| Magnetic field at Kakioka (Japan Meteorological Agency), Güímar (Instituto Geográfico Nacional, Spain) and Hyderabad (CSIR-National Geophysical Research Institute, India), through INTERMAGNET | present Dst | licence CC BY-NC 4.0: free for research and other uses that are not commercial, with acknowledgement; commercial use needs the written permission of the institute that runs the station |
| Quick-look Dst of the World Data Center for Geomagnetism, Kyoto | present Dst, comparison of past forecasts, outlook | free for science, with acknowledgement; the centre does not allow commercial applications |

The model of the storm forecast is fitted to the indices Dst and SYM-H of the World Data Center in Kyoto.
The model of the limits for the ground field has learned from the definitive minute values of the years 2001 to 2020 in the INTERMAGNET Reference Data Set 1991–2020
(doi:10.5880/INTERMAGNET.1991.2020, licence CC BY-NC) and from later values of the U.S. Geological Survey.

A company that wants to use the service for its own operation therefore has to ask the World Data Center in Kyoto and the
institutes of the three stations for permission first. It should also ask INTERMAGNET about the model of the limits, or train this model again on the data of the U.S. Geological Survey alone. The software itself is not affected by
these conditions.

## How good the forecasts are

The following figures describe development years, 2014 to 2019. The model learned from 1995 to 2013.
We chose parts of the method using these results. Performance on new storms remains unverified.

| Inputs | Common hours | One-hour RMSE | Seven-hour RMSE |
| --- | --- | --- | --- |
| Archive measurements | 52,088 | 2.42 nT | 8.18 nT |
| Reconstructed real-time measurements | 51,656 | 2.80 nT | 8.33 nT |

RMSE is the square root of the mean squared error in Dst. Large errors count more. The average can
hide problems during storms. For reconstructed inputs and observed Dst at or below −100 nT, the
seven-hour RMSE was 52.19 nT over 113 hours. The O’Brien–McPherron equation with predicted wind
gave 51.88 nT on the same hours.

At 11 false warnings each, the new forecast gave 1.64 hours of continuous warning on average before
14 archive storms reached −100 nT. The Burton equation with predicted wind gave 2.50 hours.
Data gaps also matter. When the latest storm level was one to three hours old, the one-hour
90% range covered 196 of 231 outcomes (84.85%) in the reconstructed record.

## Limits

- The solar wind is measured at L1, about 30 to 60 minutes before it reaches the Earth. What follows later is unknown at the
  time of issue. The first hour is therefore forecast much better than the seventh, and the depth of an extreme storm is
  usually underestimated until its driving wind has passed L1.
- In a separate test we excluded every storm reaching −200 nT from training.
  The seven-hour ranges covered 80% of outcomes in seven such storms with reconstructed inputs.
  When the starting level was already at or below −200 nT, seven-hour RMSE rose to 40.6 nT over
  72 issues, compared with 39.3 nT for O’Brien–McPherron with relaxing wind.
- The limits for the ground field hold for the 14 observatories. The model has not been tested at other places.
- The outlook cannot tell the strength of a single storm days ahead. It tells how often storms follow in situations like the present one.
