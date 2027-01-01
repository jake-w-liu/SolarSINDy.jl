# Forecasts from recorded observations

See the [storm forecaster](storm-forecaster.md) for the method, development results and conditions of use.

## Forecast from a packet of observations

`SolarSINDy.StormSnapshots` builds the history that was visible at a chosen
issue time and runs the seven-hour development model locally. It makes no
network requests and sends no alerts. Use the receipt time recorded by your
collector. A measurement time alone cannot establish when the measurement
became available.

From the package root, save the following as `snapshot.json`. This small
example uses only hourly Dst. Its newest value is too recent to be treated
as settled.

```json
{
  "schema": "SolarSINDy.snapshot.v1",
  "issued": "2017-01-03T00:05:00Z",
  "dst": [{
    "received": "2017-01-03T00:05:00Z",
    "hours": ["2017-01-02T22:00:00Z", "2017-01-02T23:00:00Z", "2017-01-03T00:00:00Z"],
    "values": [-35.0, -25.0, -20.0]
  }]
}
```

```sh
julia --project=. examples/storm_snapshot.jl snapshot.json
```

Use `-` to read standard input. With `--stream`, put one complete JSON
object on each line. The model loads once. Each packet produces one line
on standard output. No observations pass from one packet to the next.
The command exits with 0 when it issued every forecast and 2 when it
withheld at least one. Invalid input stops the command with code 1 before
writing a result for the invalid packet. Treat codes 1 and 2 as distinct
from quiet conditions.

In JSON, use UTC times ending in `Z`, including seconds and optionally up to
three decimal places. The Julia interface also accepts UTC `DateTime` values.
Issue times must be multiples of five minutes. The three page lists below
are optional. Every page needs `received`. Supply the available history
from midnight UTC 46 days before the issue day through the issue itself.
Pages outside that receipt window have no effect. Within the window, late
corrections may change earlier measurements. Page order is immaterial.

* Each `wind` page contains one or both of `mag` and `plasma`. These are
  arrays in the NOAA one-minute RTSW format. Keep the original `time_tag`
  (UTC by default), `source` and `overall_quality`. The magnetic fields
  `bx_gsm`, `by_gsm`, `bz_gsm` and `bt` are in nT. Plasma uses
  `proton_speed` in km/s, `proton_density` in particles per cubic centimetre,
  and `proton_temperature` in K. The reader recognizes SOLAR1, DSCOVR,
  IMAP and ACE. As a conservative timing rule, the minute beginning at
  the full tag must end by receipt and at least five minutes before issue.
  A row starting at 00:04:10 is therefore ineligible for 00:10. Identical
  rows in one receipt count once. Conflicting copies for the same instrument,
  minute and product leave that reading missing until a later receipt.
  ACE field and plasma readings dated between 13:00 UTC on 12 May 2006
  and 13:00 UTC on 13 May are omitted, including the first endpoint and
  excluding the second. The [provider reported early time tags](https://soho.nascom.nasa.gov/sdb/ace/daily/README)
  with only an approximate offset.
* A `dst` page gives UTC hour starts in `hours` and Dst in nT in `values`.
  The arrays must have equal length. A quick-look value must have matured
  for 125 minutes from the start of its hour on the clock of the page.
  Downloading an old page again cannot advance that clock. Even at the same
  receipt time, a newer page cannot advance the clock of an older one.
  As in DstNow, a run of twelve or more identical mature values
  counts as a stuck feed. Only its first value is retained. Missing
  hours do not break the run. A station estimate can fill a discarded hour.
  When DstNow produces a valid station estimate, the history also omits
  mature hours that its station checks rejected. A later page can
  supply a corrected value.
* Each `stations` page provides a configured observatory code in `station`,
  the first UTC minute in `first`, and consecutive one-minute horizontal
  field measurements in nT in `values`. Use the name `DST4` for the Dst4
  series. Use `null` for missing minutes. A station can supply the latest
  level before an hourly Dst value has matured. Simultaneous incompatible
  station or Dst values are an error.

If the collector has ACE positions, add the optional top-level array
`ace_positions`. Each record has a UTC hour start `hour`, a receipt
`received` and the spacecraft's GSE latitude `latitude_deg` in degrees.
For example, a record can contain the following fields.

```json
{"hour":"2017-01-02T20:00:00Z","received":"2017-01-02T20:05:00Z","latitude_deg":2.5}
```

The position first contributes at 21:00 UTC. Each field hour uses the
most recent position valid and received by the start of that hour. A
revision cannot change earlier rotations. Conflicting copies at one
receipt are an error. The reader holds a position for up to 48 hours.
After that it needs at least 165 days of orbital history to extrapolate
the periodic motion. It can use 200 days of history before an anchor
up to 200 days old, so supply up to 400 additional days before the wind
history. With insufficient data the mean rotation is used. The optional
`input.ace_rotation` reports the latitude available at the newest field
hour when ACE is the reported source or a possible contributor to a
merged field. It is null without an applicable latitude.

```jldoctest snapshots
julia> using SolarSINDy.StormSnapshots, Dates

julia> model = load_snapshot_model();

julia> issue = DateTime(2017,1,3,0,5);

julia> page = (received=issue, hours=[DateTime(2017,1,2,22), DateTime(2017,1,2,23), DateTime(2017,1,3)], values=[-35.,-25.,-20.]);

julia> request = (schema="SolarSINDy.snapshot.v1", issued=issue, dst=[page]);

julia> reply = forecast_snapshot(model,request);

julia> (reply.status, length(reply.forecast.hourly), reply.input.ages_minutes.dst)
("issued", 7, 65)

julia> empty_reply = forecast_snapshot(model,merge(request,(dst=[],)));

julia> (empty_reply.status, empty_reply.forecast)
("withheld", nothing)
```

The response identifies the model, the issue time and the digests of the
model and station parameters when present. `input` gives the ages in
minutes at issue, the latest contributing spacecraft, the stations and
receipt times for the latest station estimates, and the estimated error of
the current ground level. A null age indicates a lost series. `wind_used`
counts ingested rows, including later revisions, before instrument checks.
`wind_skipped` counts rejected rows in the supplied receipt window.
A withheld response contains `forecast: null`. An issued response gives
the mean, 5th, 50th and 95th percentiles in nT and the probabilities of
falling to or below `levels_nt`, in that order of thresholds, for each
hour and for the minimum over all seven hours.

### Identify the wind assumption

A fitted Dst forecast can use a wind fallback. For example, a recent
Dst measurement can support an issue even if no magnetic field arrived.
To see which wind inputs the equation used, load the model with
`load_snapshot_model(; report_driving=true)` or use the matching command.

```sh
julia --project=. examples/storm_snapshot.jl --report-driving snapshot.json
julia --project=. examples/storm_receipts.jl --report-driving forecast receipts 2017-01-03T00:05:00Z
julia --project=. examples/storm_receipts.jl --report-driving replay receipts --adaptive < issues.txt
```

On an issued packet, `forecast.driving` reports the following fields.

| Field | Meaning |
|---|---|
| `source` | `fitted` for the wind fit, `relaxation` for a return from recent driving toward quiet or `quiet` when no usable recent driving remains |
| `reason` | `none` for the fit, `no_model` for a missing wind fit or `no_scale` if the fit lacks a positive, finite product of speed and magnetic field strength |
| `origin` | UTC end of the last available five-minute Bz bin at L1, or `null` without a bin |
| `hourly_mv_m` | Seven electric field inputs in mV/m, in order after the last bin. A fitted model predicts hourly means. Relaxation uses hourly midpoints. The quiet assumption uses 0.35 mV/m throughout. |

The wind clock can start before the issue time. The seven Dst hours start
at issue. A quiet assumption gives no evidence that the wind is quiet.
Check `source` separately from the Dst `method`. A withheld response still
has no forecast.

The option leaves Dst estimates, intervals, probabilities and receipt
hashes unchanged. It changes the replay hash, including for an initial
withheld issue. Use the same setting when checking a sequence or
restoring a checkpoint. Leave it off to reproduce existing packets.

## Reusing a model and history

`load_snapshot_model()` verifies the packaged files. A missing or damaged
file is an error by default. Choose `--equation` or `--no-stations` to
omit the fitted model or station estimator explicitly. Use `--model` and
`--stations` for other files. The optional `--fallback` permits missing
files. A damaged model still fails verification. Check the reported method
and digests on every result.

For repeated calls in Julia, keep the model in memory.
`snapshot = prepare_snapshot(model,request)` retains the timed history.
Pass it to `forecast_snapshot(model,snapshot)`. To carry station estimates
forward, collect nonmissing `snapshot.station` values and supply them as
`previous` when preparing the next snapshot. Rebuild these estimates if the
station parameters change. A mature Dst update supersedes the estimate for
that hour.

For repeated issues on a single UTC day, `prepare_wind_cache(day,pages; ace_positions=())`
stores the wind history received through the start of the previous day.
Pass the returned object as `wind_cache` and send only wind pages and
positions received after its boundary. An overlapping receipt is an error. Revisions to old
measurements remain valid and cause a fresh calculation when needed.
One cache can serve several independent callers. Rebuild it at the next
UTC day boundary. Treat the model, snapshots and cache as read-only.
When issuing a forecast, Julia checks these arrays against their contents
at load or preparation time. Reload a changed model and prepare new inputs
from the original observations if a check fails. Each station estimate uses
a private cache of regression weights. Do not edit shared arrays while
another task is preparing or issuing a forecast.

## Capture and replay NOAA responses

Create an empty directory on a local filesystem that supports hard links.
Run each capture separately, with a synchronized UTC clock. Each invocation
makes one request and writes one complete response. The three endpoints
supply [minute wind measurements](https://services.swpc.noaa.gov/json/rtsw/)
and [hourly Dst](https://services.swpc.noaa.gov/products/kyoto-dst.json).

```sh
julia --project=. examples/storm_receipts.jl capture receipts mag
julia --project=. examples/storm_receipts.jl capture receipts plasma
julia --project=. examples/storm_receipts.jl capture receipts dst
```

The collector records a separate completion time for each response.
It rejects a clock that moves backwards during a transfer. It allows 60 seconds per request and up to 16 MiB per decoded
body. Check for errors and monitor the space available on disk. The
collector leaves earlier responses in place.

Use a five-minute UTC boundary for the offline forecast. For example,
with a historical directory containing responses through 00:05 UTC on
3 January 2017, run

```sh
julia --project=. examples/storm_receipts.jl forecast receipts 2017-01-03T00:05:00Z
```

A later download cannot supply an earlier issue. The command uses
the packaged storm model, wind and mature hourly Dst. It has no station
estimates or ACE positions. For those inputs use the packet interface.
Check the source ages before acting on a result. The exit status is 0
for a forecast, 2 when the forecast is withheld and 1 on error.

Keep the file set and the returned `receipts.sha256` with the model
digest. Supply the receipt hash as a final argument to require the same
set on replay. Each filename binds the product and completion time to
the response bytes. The reader checks each file when it reads it. A
wind cache reuses bytes already checked, and verifies the list of files
in that prefix. Use a wind cache only with its original directory.
The public receipt hash also works on a copy of an archive. When
`forecast_receipts` encounters matching files in a different directory,
it reads and checks those files again. For a fresh check of all bytes
in the same directory, replay without the cache.
Treat the directory as a private archive and keep it unchanged during
a replay. A checksum alone cannot establish the source of the data.

The command `julia --project=. examples/storm_receipts.jl replay receipts`
reads one UTC issue per line from standard input. Supply an optional
receipt hash after the time, separated by a space. Keep the issues in
chronological order. Each output line contains one complete result. The
process stops on an error, with preceding results already written.

For a sequence of issues in a Julia process, reuse the history returned
by `forecast_receipts`. The first call checks all available files. Each
subsequent call verifies the earlier file list, reads the new responses
and revisits wind pages that have yet to clear the five-minute delay.
The reader keeps up to 16 such pages with a combined body size of at
most 2 MiB. It reads larger batches from the checked files. Every issue
applies its own measurement cutoff, including when a page stays in memory.
A change to an earlier reading can trigger a fresh run of the sensor
checks. At UTC midnight the reader drops expired observations and
restarts the filters on the retained minutes. It counts usable wind rows
by measurement day and all delivered rows by receipt day. Older minutes
in a retained file still count as skipped. If the overlapping file list
has changed across days the reader builds the history from disk again.
Omit the cache to verify all bytes against their filenames.

```julia
using SolarSINDy.StormSnapshots
model = load_snapshot_model(; stations=nothing)
first_issue = forecast_receipts(model, "receipts", "2017-01-03T00:05:00Z")
next_issue = forecast_receipts(model, "receipts", "2017-01-03T00:10:00Z";
                              cache=first_issue.cache)
next_issue.result.status
```

Start again without a cache to reread all files or to move back in time.
Treat returned caches as read-only. Before reusing one or saving a
checkpoint, Julia checks the cached observations, pending rows and sensor
state for changes in memory. If a check fails, discard the cache. For
adaptive forecasts, restore the last verified checkpoint or restart the
replay. The check has no effect on receipt or forecast hashes and does
not check for edits to the original files on disk.
The cache keeps only observations and sensor history. Each call uses
the supplied model, and no forecast is sent to an external service.

## Update ranges as observations arrive

Use `--adaptive` to test delayed feedback during an offline replay.
The default replay keeps the model's original ranges.

```sh
julia --project=. examples/storm_receipts.jl replay receipts --adaptive < issues.txt
```

The first forecast uses the fitted ranges. Each forecast issued on the
hour then waits for seven hourly Dst values. A later issue uses only the
mature quick-look values available at that time. For example, the forecast
at 00:00 UTC targets the hours starting at 00:00 through 06:00. The first
hour can update the ranges at 02:05 at the earliest. An early bulletin
still needs a later observation on a new page. Keeping it in memory for
125 minutes cannot make it mature.

A miss adds 0.009 to the log width for that hour ahead. A hit subtracts
0.001. These steps balance at 90% coverage. The controller clips the log
width between −0.5 and 0.9. It uses the bounds actually issued and the
first mature value it sees for each target. Subsequent revisions do not
change that score. The minimum needs all seven values. A missing hour
expires when it falls out of the history. It and the incomplete minimum
receive no score. The updates change the ranges and storm probabilities.
They leave the point forecasts unchanged. Check coverage on your own
chronological data before relying on these updates.

Issues between hours and withheld issues can deliver observations for
earlier forecasts. They add no new targets. Repeating the last issue with
the same inputs leaves the state unchanged. If an earlier file in the
overlap changes, start a new replay. Keep the archive append-only.

```julia
using SolarSINDy.StormSnapshots
model = load_snapshot_model(; stations=nothing)
state = RangeReplay(model)
a = forecast_receipts(state, "receipts", "2017-01-03T00:00:00Z")
b = forecast_receipts(a.replay, "receipts", "2017-01-03T02:05:00Z")
b.result.feedback
```

The eight entries in `widths`, `learned` and `expired` refer to hours one
through seven, then the minimum. `pending` counts forecasts awaiting at
least one hourly outcome. To repeat the run after a restart, keep each
issue time, `receipts.sha256` and `feedback.sha256` on one line, separated
by spaces. Include withheld issues. Run the same command from the first
line with the same model, software and archive. The third field checks
the sequence of forecasts and updates. A difference in the reported
numbers, including a change in floating-point arithmetic, can change the
hash. The command stops before writing a mismatched result.

### Restarting from a saved issue

A checkpoint avoids replaying the entire issue list after a restart.
Use an existing local directory that supports hard links. Save each
forecast and the checkpoint digest together. On restart, use the digest
from the last record your application accepted. Selecting a file by
modification time can skip or repeat an issue after a crash.

```julia
saved = save_replay_checkpoint(b.replay, "states")
# In a new process, load the same model and use the retained digest.
restored = restore_replay(model, "receipts", "states", saved.sha256)
next_issue = forecast_receipts(restored, "receipts", "2017-01-03T02:10:00Z")
```

The streaming command can write the state before each result. Keep
`checkpoint.sha256` from the output, including on withheld issues.

```sh
julia --project=. examples/storm_receipts.jl replay receipts --adaptive --checkpoints states < issues.txt
julia --project=. examples/storm_receipts.jl replay receipts --adaptive --checkpoints states --resume "$DIGEST" < more.txt
```

The checkpoint contains the controller, pending targets and any quiet
history. It stores no model, cache or station data. Restoration reads the
receipts in the last issue's history, verifies their bytes and inventory,
then repeats that forecast and checks its replay hash. A different model,
feedback mode or inconsistent archive stops recovery. To check receipts
that predate the active history, run the original issue list from the
beginning with both hashes on every line.

Treat the returned replay as read-only. Changing a pending interval,
a pending forecast or the accumulated quiet-period errors in memory
can affect a later update even if the current forecast stays the same.
The service checks those values before it retries, advances or saves
the replay. If the check fails, restore the last verified checkpoint
or rebuild the replay from the receipts.

The first input after a restart may repeat the last issue. A repeat
must match and adds no observations. Deduplicate downstream by
`feedback.sha256` if delivery of the last result was uncertain. A new
step writes a separate file of at most 512 KiB. The command never deletes
old states. Keep the directory private, retain the digests separately
and account for disk space when choosing a retention period. A digest
verifies only the state it identifies. It cannot tell whether you
selected the latest one.

## Correct persistent errors in quiet periods

A forecast can stay a few nT too high or too low over several weeks.
The optional quiet correction estimates this offset separately for each
lead. It requires a fitted model. To test it, replay the same issues twice,
first with `--adaptive` alone and then with the extra flag.

```sh
julia --project=. examples/storm_receipts.jl replay receipts --adaptive --quiet-bias < issues.txt
```

From Julia, start with `RangeReplay(model; quiet_bias=true)`. Keep the
same options when restarting from the issue list. The two runs have
different replay hashes. Use the receipt hashes to check that both runs
saw the same pages.

Only issued forecasts on the UTC hour contribute errors. For each target,
subtract the original fitted mean from the first mature observed Dst.
Using the original fit avoids feeding the correction back into itself.
Each error has a limit of 18 nT times the square root of the lead in hours.
The controller uses up to 60 complete issue days within the current UTC
year. It leaves at least five days plus nine hours between these days and
the new forecast. When a ground data age reaches the five-day reporting
limit it leaves eleven days plus nine hours. For wind it leaves 26 days
plus nine hours. The longer separation takes precedence.

The controller divides each sum by the number of errors plus 504.
This gives zero bias the weight of three weeks of hourly forecasts.
The seven values in `feedback.quiet_shifts_nt` are the proposed shifts,
each limited to 2.5 nT times the square root of the lead in hours.
A withheld issue has no shifts. Stale inputs, disagreement with the
equation and a wide spread among wind histories reduce the adjustment.

The adjustment vanishes if the starting level or any hourly mean is
at or below −50 nT, or the current driver reaches 2 mV/m. A corrected
mean cannot cross −50, −100, −150, −200 or −300 nT. Other cutoffs, such
as −30 nT, can change. The forecast minimum falls if needed to stay at or
below all seven means. The correction leaves the adaptive intervals and
probabilities unchanged. Check the results on your own observation
sequence before using this experimental option.

## Snapshot API

```@docs
SolarSINDy.StormSnapshots
SolarSINDy.StormForecaster.ACEOrbit
SolarSINDy.StormSnapshots.SnapshotModel
SolarSINDy.StormSnapshots.load_snapshot_model
SolarSINDy.StormSnapshots.capture_receipt
SolarSINDy.StormSnapshots.receipt_request
SolarSINDy.StormSnapshots.RangeReplay
SolarSINDy.StormSnapshots.save_replay_checkpoint
SolarSINDy.StormSnapshots.restore_replay
SolarSINDy.StormSnapshots.forecast_receipts
SolarSINDy.StormSnapshots.prepare_wind_cache
SolarSINDy.StormSnapshots.prepare_snapshot
SolarSINDy.StormSnapshots.forecast_snapshot
SolarSINDy.StormForecaster.snapshot_wind
SolarSINDy.StormForecaster.snapshot_state
```
