# Storm forecaster

`SolarSINDy.StormForecaster` forecasts the storm index Dst for the next seven hours from the solar wind at L1 and from
the [present storm level](present-storm-level.md). This page describes the method and the
Julia interface.

## Why the first hours can be forecast well

A spacecraft at L1 measures the solar wind 30 to 75 minutes before it reaches the Earth. The wind that will drive the
next half hour to hour is therefore known when a forecast is made. The forecaster keeps this wind at its five-minute resolution. An
hourly average would mix wind that has already acted with wind that is still on its way.

What follows after the newest measurement is not known. The forecaster draws 64 possible winds from what followed in similar
situations of the training years, and lets the equation below run with each of them. The spread of these runs tells how much the unknown wind
matters at this moment. It is small in quiet times and large when the magnetic field at L1 points strongly south.

## The storm equation

The index is the sum of the magnetic effect of the ring current and of the pressure of the solar wind,

```math
D = D_1 + D_2 + b\sqrt{P} - c_0 .
```

``P`` is the dynamic pressure. The ring current has a part ``D_1`` that decays within hours and a part ``D_2`` that decays within days,

```math
\frac{dD_1}{dt} = -(1-f)\,Q(E, P) - \frac{D_1}{\tau(E)}, \qquad
\frac{dD_2}{dt} = -f\,Q(E, P) - \frac{D_2}{\tau_2} .
```

Here ``E = V B_s`` is the solar wind speed times the southward part of the magnetic field, in mV/m. The energy input ``Q`` begins above a
threshold ``E_0``, levels off at very strong driving and grows with the pressure,

```math
Q = a\,\frac{x}{\sqrt{1 + (x/E_s)^2}}\left(\frac{P}{3\,\mathrm{nPa}}\right)^{p}, \quad x = \max(E - E_0, 0), \qquad
\tau(E) = \tau_{\min} + \frac{\tau_{\mathrm{extra}}}{1 + E/E_\tau} .
```

Three constants are limits that no fit to ordinary storms can determine: ``E_s = 50`` mV/m, ``\tau_{\min} = 2.4`` h and ``\tau_2 = 80`` h. They were
chosen on storms that the fit had not seen. The other coefficients follow from the errors one to seven hours ahead.

### Integrating a five-minute bin

For a term with source ``s`` and lifetime ``\tau``, the equation within one bin is ``\dot x=s-x/\tau``. Holding the measured driver fixed over the bin
permits an exact step. With ``\Delta=1/12`` hour and ``z=\Delta/\tau``, multiplying
the equation by ``e^{t/\tau}`` and integrating gives the endpoint. Integrating
the resulting trajectory once more gives the bin mean.

```math
\begin{aligned}
a &= (1-e^{-z})/z, & b&=(1-a)/z, \\
x_{\rm end} &= x_0 e^{-z} + \Delta s a, &
\bar{x} &= x_0 a + \Delta s b .
\end{aligned}
```

The implementation uses a series near zero, where subtracting two nearly
equal values would lose the contribution of the source. For a custom
`StormEquation`, select `integration=:analytic` to use these expressions for
both components. The original fits use `integration=:euler` with endpoint
averaging. The default `:auto` preserves that choice unless a decay time
can fall below one step. In that case it switches to the analytic step.
Explicit Euler rejects those short lifetimes because a free decay could
reverse sign. The integration method is part of the fit. Switching it on
a trained model would also change the inputs to the fitted trees.

## The zero level

Dst is counted from quiet days, and the level of these days is not the same in every month and at every hour of the day. In the values that are
shown in real time it changes by about 6 nT from month to month, and in some months it has been wrong by 30 nT for weeks. An equation that takes such
a level for a storm lets it decay, and the forecast then moves away from the values that will be shown.

The forecaster therefore runs the equation over the measured wind of the past alone and compares the result with the index of the last two weeks. The difference
shows the present level and its course over the day. The runs of the forecast start relative to this level and return to it.

## From the equation to the forecast

1. **Start value.** The mean of a minute-scale index over the last ten minutes, moved to the scale of Dst. If these minutes are missing, the
   equation carries the last known level forward with the wind that has arrived since. Beyond the newest wind measurement the driving returns to its ordinary
   value with a time constant of six hours, and the pressure with ten hours. This is how the wind went on after strong driving in 1995 to 2013.
2. **Wind that follows.** Boosted trees predict the mean of ``E`` and the pressure for each of the next seven hours, and 64 possible courses of ``E`` are drawn
   around the prediction.
3. **Correction.** Boosted trees predict the difference between Dst and the mean of the 64 runs.
4. **Deep storms.** When Dst has already fallen more than 100 nT below the zero level, a part of the forecast comes from a second, simpler
   equation [(O'Brien and McPherron, 2000)](https://doi.org/10.1029/1998JA000437). Its share is zero in the first hour and grows with the depth of the storm and with the
   hour, up to 80%. For the later hours of such storms, whose wind is unknown, this equation was the better guide in tests on
   storms that the trees had never seen. The share also rises when Dst falls below the level down to which the training holds enough examples, about
   -300 nT, and reaches 80% within the next 50 nT. A storm of that size gives the trees nothing to compare with, so most of the forecast then rests on
   the simpler equation.
5. **Ranges and chances.** Further trees predict seven quantiles of the remaining error, in units of an expected size. The size grows with
   the spread of the 64 runs, so the ranges also widen in storms beyond those of the training. The lowest of the seven hours cannot lie above any single hour.
   The chance of reaching a threshold at least once lies between the largest hourly chance and the sum of the seven hourly chances,
   capped at one. Between two thresholds the increase cannot exceed the sum of the increases for the seven hours.
   For example, if no hour has any probability between −100 and −50 nT, neither can the minimum.
   The three reported quantiles of the minimum invert the same curve.
6. **Slow correction in live use.** With `RangeControl`, update each target once its observation is available.
   A miss increases its requested width. An observation inside the interval decreases it.

Let ``S`` be the sum of the seven hourly probabilities at a threshold and
``B`` the larger of the fitted probability for the minimum and the largest
hourly probability. At the four standard thresholds and the earliest
of the eight quantiles at each of 1, 5, 25, 50, 75, 95 and 99 percent,
we subtract the running maximum of ``S-B`` (starting at zero) from ``S``.
This retains as much of ``B`` as the hourly increments allow.
For other thresholds we interpolate ``B`` linearly in ``S``, apply the
same bound on the increase and retain the largest hourly probability
as a lower bound. No independence assumption is needed.

The eighth width scales the distances from the median of this curve to
its fifth and 95th percentiles. It leaves the seven hourly forecasts
alone. A requested endpoint can go only as far as the hourly
probabilities allow. For example, if the probability at the lower end
already equals the sum of the hourly probabilities, widening the range
can move only the upper end.

Let ``C`` be the curve before this adjustment, ``m`` its median and
``S_m=S(m)``. To widen one side we mix ``C`` with the line
``1/2+0.45(S-S_m)/7`` until the requested endpoint has its target
probability. We keep the larger probability on the left and the smaller
on the right. To narrow a side we translate ``C`` vertically until it
meets the target, subject to the bound from the median. The probability
must stay at least ``S-S_m+1/2`` on the left and at most that value on
the right. Both operations keep the slope with respect to ``S`` between
zero and one. The bounds from the largest hourly probability and the
hourly sum still apply. The starting observation contributes its own
uncertainty independently of these width factors.

The training also contains hours in which the wind, the plasma data, the minute index or the newest Dst values were taken away, or all of them together. One model therefore serves
all these situations, and its ranges know what a loss of data costs.

For pressure and for runs driven by the predicted mean field, the equations
need a value every five minutes. New fits place the mean for hour ``h``
at minute ``60h-30`` after the last observation and interpolate linearly
between those midpoints. The 64 sampled winds have their own within-hour
profiles.
The curve reaches the seventh mean at minute 390, holds it until minute
420 and then relaxes toward quiet wind. An exact midpoint needs only
its own value. The older fitted model retains the interpolation used to
train its trees, including a contribution of 0.1% from hour six at the
end of the curve.

## Several spacecraft and faulty sensors

Up to four spacecraft measure the wind at L1 at the same time. The NOAA reader
identifies a spacecraft by its name, ignoring case and surrounding whitespace.
It counts duplicate records once. Conflicting copies of the same product for the
same minute leave that measurement missing until a later update resolves it.
The merge requires distinct spacecraft and aligned five-minute arrays.

- **Each spacecraft alone.** The vector length may exceed the reported field strength by at most
  5% plus 1 nT, subject to a 500 nT ceiling. This check precedes the ACE rotation,
  which mixes the east-west and north-south components. Repeated values and sudden speed
  jumps without a stronger magnetic field are held back. In a strong radiation storm a plasma sensor
  can report a slow wind that does not exist. Such readings are far too hot for their speed, and this gives them away. The density is moved to the scale of the archive
  with the help of its median over the last ten days, because the real-time sensors miss a part of thin wind.
  The real-time field of ACE is turned about the line to the Sun by 3 degrees plus about one degree for each degree that the spacecraft stands north of the ecliptic. Nobody has explained this error yet.
  It is taken off with the known position of the spacecraft, which brings the hourly driving 17 to 28% nearer to that of the final data.
- **Three or more spacecraft against each other.** A value is left out when its mean over the last hour lies far from that of two others that agree with each other. Far means 20% for the speed,
  40% of the field strength and at least 5 nT for the strength and for the north-south part of the field, and a factor of eight for the density. A field with the wrong sign is found within an hour in this way.
  The limit for the density is so wide because sensors without a fault differ by up to a factor of seven in slow, dense wind, and the two that agree can both be wrong.
- **Two spacecraft against each other.** A field that points more than 30 degrees away from the other one over a day is left out. The preferred spacecraft is the first one in the order SOLAR-1, DSCOVR, IMAP, ACE.
  Before a day has passed, the mean of both fields is used although they contradict each other. In 2016–2026 this mean was nearer to the field at a third spacecraft than either of them or the more southward one.
  A contradiction that lasted half an hour or longer filled 0.03% of this time.
- **The speed.** Two speeds contradict each other when they differ by more than 15%, both over the last hour and over the last 15 minutes. The one that more others confirm is used, and the other one stays out until it
  agrees again, for at most a day. The short time matters for a shock, which the spacecraft see one after the other: the means of the last hour then differ although both sensors are right.
- **What is used.** The magnetic field is the mean over all spacecraft that remain. Their southward parts are averaged separately, because only the southward part
  drives a storm and opposite signs would cancel in the mean. Tied speeds follow the order SOLAR-1, IMAP, ACE, DSCOVR.
  For density, IMAP takes priority when its flux agrees with the archive and it has enough history.
  Otherwise the code uses the geometric mean of the eligible sensors.
  A spacecraft that delivered less than half as many values as the best one in the preceding twenty days only fills gaps.

The mean field was chosen because it is closer to what independent spacecraft share. From 2016 to 2026 the hourly driving ``V B_s`` of ACE lay 0.19 mV/m from the driving that ACE, DSCOVR and the
spacecraft Wind had in common, that of DSCOVR 0.24 mV/m, and the mean of ACE and DSCOVR 0.15 mV/m.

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

### Reusing a model and history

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

### Capture and replay NOAA responses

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
The cache keeps only observations and sensor history. Each call uses
the supplied model, and no forecast is sent to an external service.

### Snapshot API

```@docs
SolarSINDy.StormSnapshots
SolarSINDy.StormForecaster.ACEOrbit
SolarSINDy.StormSnapshots.SnapshotModel
SolarSINDy.StormSnapshots.load_snapshot_model
SolarSINDy.StormSnapshots.capture_receipt
SolarSINDy.StormSnapshots.receipt_request
SolarSINDy.StormSnapshots.forecast_receipts
SolarSINDy.StormSnapshots.prepare_wind_cache
SolarSINDy.StormSnapshots.prepare_snapshot
SolarSINDy.StormSnapshots.forecast_snapshot
SolarSINDy.StormForecaster.snapshot_wind
SolarSINDy.StormForecaster.snapshot_state
```

## Use from Julia

```jldoctest storm
julia> using SolarSINDy, Dates

julia> S = SolarSINDy.StormForecaster;

julia> bins = 40 * 288;                              # 40 days of five-minute means

julia> south(j) = j > bins - 24 ? -12.0 : 1.0;       # two hours of strong southward field at the end

julia> bz = south.(1:bins); by = zeros(bins); bx = zeros(bins); b = abs.(bz);

julia> speed = fill(500.0, bins); density = fill(5.0, bins); temperature = fill(1e5, bins); pressure = fill(2.5, bins);

julia> index = fill(-10.0, bins); dst = fill(-10.0, 40 * 24);

julia> h = S.StormHistory(DateTime(2026, 1, 1), bx, by, bz, b, speed, density, temperature, pressure, index, 0, dst);

julia> f = S.forecast(S.equation_only_model(), h, 40 * 1440);

julia> f.hourly[1] > f.hourly[2] > f.hourly[3]       # the storm deepens
true

julia> all(f.low[1:7] .< f.hourly .< f.high[1:7])
true

julia> size(f.odds)                                  # -50, -100, -200, -300 nT for seven hours and their lowest value
(4, 8)
```

For live use, call `S.forecast_if_current(model, h, t; known=k)`. This
requires a magnetic-field measurement (Bz), an hourly Dst observation or
a minute index on the Dst scale within the last six hours. The limit
includes exactly 360 minutes. Supply the actual receipt cutoffs in `k`.
A recent plasma reading alone is insufficient. If the result is `nothing`,
show that the forecast is unavailable. Never turn that result into a
quiet reading or a zero probability.

The lower-level `forecast` function still computes estimates for longer
gaps so that tests can measure errors across the entire outage record.

The trained model is loaded with `S.load_storm_model("deploy/storm_forecaster")`. The equation alone needs no files. The trained ranges know how old the data are. The equation alone has a simpler rule: its ranges
grow with the age of the storm level, and with the hours for which the wind is missing as well.

If neither ground index supplies a level from the last day, the equation-only
forecast runs the preceding 24 hours of wind. It starts with zero fast current,
the slow current from the earlier wind and the pressure at the start of that
window. This keeps a change in pressure alone from creating a decaying storm.
Older hourly values can still inform the quiet baseline. Throughout a wind-only
start, the fit uses observations already received within the two weeks before
issue. Their weights decay with age from issue, even as the reported age of
the last Dst reading reaches the five-day cutoff. These values never initialize
the storm itself. Fitted models retain their training conventions for both steps.

For the equation-only intervals the one-day limit uses the midpoint of the
hourly Dst measurement, as it does for the starting level. When neither index
qualifies, the model adds 8 nT of uncertainty in quadrature. The reported
error of the minute index contributes only if that index supplied the start.

By default, loading fails if any of the seven model files is missing. To keep issuing forecasts during
a missing-file outage, call `S.load_storm_model(folder; on_missing=:equation)`. This option logs a
warning naming the absent files and uses only the built-in equations. Check `f.identity` for
`"storm-equation"` and keep these forecasts separate when evaluating the trained model. Restore the
complete folder and reload to resume trained forecasts. A malformed checksum list or a checksum
mismatch in a present file still stops loading.

### Ranking possible onsets

A storm already in progress can keep the probability of a low Dst high
for several hours. To rank new onsets separately, use the experimental
`result = S.forecast_with_onset_priority(model, h, t; known=k)` for issues
from 1 January 2014 UTC. The same freshness checks apply as for
`forecast_if_current`. A stale issue returns `nothing`.

Use `result.forecast` for probabilities, intervals and watches. The separate
`result.priority` matrix ranks forecasts at each fixed threshold and lead.
Rows correspond to −50 and −100 nT and columns to hours one through seven.
Recent low values reduce the score because a new onset requires 12 preceding
hours above the threshold. A score has no probability interpretation. This
function sets no alert threshold and sends no alerts.

### Sixth hour without a minute index

To test the fitted Dst forecast when the minute index is missing, pass
`index_gap=true` to `forecast_if_current` or `forecast`. The option is
off by default. It requires a storm level of −50 nT or lower, a minute
index age of at least five days, an hourly Dst reading 65 to under 125
minutes old and newer measurements of both the field and the plasma.

At each hour let the correction be the point forecast minus the equation
forecast. The new sixth-hour estimate adds a weighted mean of the
corrections at hours five, six and seven to the equation at hour six.
The weights are ¼, ½ and ¼. This keeps the equation's response to a
sudden change in the wind. If the result would cross a storm threshold,
the original point stays in place. The seven-hour minimum can fall.
The other hourly points, ranges and warning probabilities stay fixed.

This is a development option. For 51 storm starts with the minute index
removed from the 2014–2019 received data, the sixth-hour root mean square
error fell from 22.420 to 22.204 nT. The best reference scored 22.345 nT.
For the eight forecasts with an observed sixth-hour Dst at or below
−100 nT, the revised error of 49.188 nT still exceeded the reference
error of 46.664 nT. The two groups can overlap.

### Station forecasts during a wind outage

The optional station model uses only ground measurements and time of day to predict
the change in Dst over the first hour. The Julia trainer in
`research/storm_forecaster/` writes the separate station file. Use the file fitted
for your data release and check its earliest valid UTC issue before a replay.

```julia
station = S.load_station_model(path)
f = S.forecast(model, history, issue; known=limits, station_model=station)
```

For the station model alone the field must be unavailable and the plasma unavailable or at least five
days old. A field reading expires after two days. The service reports a missing
stream as 7,200 minutes old. The index must be at most ten minutes old, with a
positive station error estimate and complete inputs. An error above 18.541033 nT
at single precision exceeds the training range and disables the station regression.
The reported uncertainty still contributes to the intervals.

The default station file changes only the first hour. A file trained with
`storm.jl station NAME NEW_FILE --carry` can also change hour two for starts at
or below −50 nT. It averages two estimates. One adds the first-hour correction
to the second point and the other moves that point halfway toward the station
estimate. The second point stays unchanged if the adjustment would cross a
storm threshold or change whether it is reached. Either hour can lower the
forecast minimum. Hours three to seven, intervals and odds stay unchanged.
The forecast identity records the selected model. Both options are experimental
and disabled by default.

### Station estimates with a delayed field or strong driving

The experimental option `station_response=true` requires an index at most
ten minutes old. With a positive station error it uses two point corrections.

- If a `station_model` is supplied and the field is more than seven hours late,
  a level above −50 nT allows the first hour to use an equal blend of the two
  forecasts. Complete wind loss still gives the station model full weight.
- At or below −50 nT, driving of at least 2 mV/m and field and plasma ages up to
  ten minutes allow a pressure correction at hours five through seven. This
  calculation uses the nominal interval even when the range controller is active.
  It skips the pressure correction when the station standard error exceeds
  18.541033 nT at the precision of the training table. The ranges still
  account for the reported error.

With a zero-error index and hourly Dst at least an hour late, the option can
also adjust a predicted storm onset. When the starting level is above −50 nT
and an hourly point falls below −50 nT, the second equation with predicted
driving gets up to half the weight at that lead. Hour two keeps its original
forecast when plasma measurements trail field measurements by at least three
hours, leaving the entire speed window empty.

These rules can lower the predicted minimum. They leave the uncertainty
intervals and storm probabilities unchanged. The option defaults to false. When enabled,
the fitted model adds `+station-response` to the forecast identity.

### First hour when only the plasma feed is old

The optional ground model estimates the first-hour error from recent changes in
the index and its offset from hourly Dst. Train the separate file with the Julia
`ground` command in `research/storm_forecaster/`. Use the matching base model and
a UTC issue at or after `ground.available`.

```julia
ground = S.load_ground_model(path)
f = S.forecast(model, history, issue; known=limits, ground_model=ground)
```

The fit applies with plasma over 30 hours old, a current hourly Dst, and field
and index readings at most ten minutes old. It requires a zero reported index
error, a starting level above −100 and at most −50 nT, and a first-hour forecast
above −100 nT. The correction can lower the predicted minimum. Other hourly
points, ranges and odds remain unchanged. This experiment is off by default.

### Second hour when the plasma feed is old

To fit both hours, append `--activity` to the Julia `ground` command.
A two-hour file requires `plasma_relaxation=true` in the forecast.

```julia
ground = S.load_ground_model(path)
f = S.forecast(model, history, issue; known=limits, ground_model=ground,
               plasma_relaxation=true)
```

The second hour uses the same timing and measurement quality checks. It
can change for starting levels at or below −50 nT. Above −100 nT it
requires a second-hour forecast at least as high as the starting level.
The change depends on variability in the previous day of ground readings.
The fit discounts changes that depend heavily on a single week. A change
that would cross a storm threshold at either hour is discarded. The model
leaves ranges and probabilities unchanged. This option is experimental.

### Weak driving during a long plasma outage

With `plasma_relaxation=true`, a fitted model gives the Burton equation with relaxing
wind a one-sixth share in the second through fifth hourly forecasts. The starting
level must be at or below −50 nT, the driving below 2 mV/m and the plasma more than
30 hours old. Both the magnetic field and the ground index must be at most ten
minutes old. The forecast minimum can fall with the corrected points. The odds and
intervals remain unchanged. This experimental option is off by default.

For forecasts from 2014-01-01 00:00 UTC, `plasma_partition=true` can
also adjust the seventh hour. Use it with `plasma_relaxation=true` in
the archive view. Both follow the same wind limits. The seventh hour also
requires a usable ground level, zero reported index error and hourly Dst
less than one hour old. Its weights were fitted on data through 2013.

The adjustment estimates how much of the initial disturbance decays
quickly and how much persists. It uses six hours of magnetic field and
ground measurements. A nominal fifth percentile at or below −100 nT
instead gives a small weight to that percentile. Changing a live interval
width has no effect on the point. The adjustment cannot cross a storm
threshold. It can lower the minimum and leaves odds and intervals
unchanged. Its identity ends in `+plasma-partition`. This experimental
option is off by default.

### Delayed hourly Dst

The experimental option `dst_lag=true` recalibrates the first hour's distribution
when the hourly index is at least an hour late. It requires a usable minute index
no more than ten minutes old with zero reported level error, as in the archive.
Keep the actual standard error for station estimates.

The calibration leaves the lowest fitted quantile and its extrapolation unchanged.
It skips the issue if that quantile is at or below −50 nT or the adjustment would
cross it. This keeps all four storm probabilities and the point forecasts fixed.
The central interval, median and the corresponding ranges for the lowest hour can
change. The option is off by default. A fitted model records `+dst-lag` in the
forecast identity when the option is enabled.

### Wind speed and pressure during a long plasma outage

`forecast_outage_speed` gives seven hourly mean speeds at L1. It runs
separately from the Dst forecast. It requires a magnetic field no more than
ten minutes old, enough recent total-field measurements and a plasma gap
of at least 48 hours. Supply the same history and data cutoffs as for Dst.

```julia
S = SolarSINDy.StormForecaster
k = S.known_at(t; plasma_delay=48*60)  # simulate a two-day plasma outage
wind = S.forecast_outage_speed(h,t; known=k)
if !isnothing(wind)
    @show wind.hourly wind.source
end
```

The baseline holds the current speed estimate constant. Each hour gets
one quarter of its estimate from the preceding solar rotation when at
least 44 of the 72 five-minute speeds in its six-hour window are available.
The window ends 27 days before the target hour ends. The original receipt
cutoff applies even to those older measurements. To preserve the baseline
classification at 600 km/s, the forecast retains the baseline whenever
the blend would cross that threshold. See the per-hour source flags.

For a plasma gap longer than five days, set `extended_memory=true` to
let the previous speed estimate fade until day ten. For example, use
`S.forecast_outage_speed(h,t; known=S.known_at(t; plasma_delay=7*1440), extended_memory=true)`
for a seven-day delay. The weight decreases from one to zero over days
five to ten. The option leaves the default forecast in place when the
latest hourly field is at least 15 nT or the adjustment would change the
600 km/s classification. The returned `baseline` always gives the
original held estimate. With the option enabled, `plasma_age` can
include the age of an older speed in minutes.

For a locally trained magnetic model, pass the fit explicitly.

```julia
fit = S.load_outage_wind_model("outage_wind.txt")
wind = S.forecast_outage_speed(h,t; known=k, wind_model=fit, include_pressure=true)
if !isnothing(wind)
    @show wind.hourly wind.model_checksum
    @show wind.pressure_source wind.pressure_npa
end
```

The fit uses the six hours of magnetic measurements ending at the newest
available Bz. Changes in field strength and turns of the field enter
separately. A linear trend allows the speed correction to change over
the seven forecast hours. The correction fades as the field approaches
15 nT, the baseline approaches 600 km/s, or the proposed speed approaches
either limit of 250–2500 km/s. It preserves the original fast-wind flag.
When the magnetic history is too short, the speed keeps its original
value and source. An issue before the fit's availability raises an error.

Pressure is a separate estimate in nPa. The model gives the fitted
pressure and a 2 nPa reference equal weight. A disabled or unsupported
estimate gives `pressure_npa=nothing`. Check `pressure_source` before use.
The research folder contains the Julia fitting and replay scripts. The
package never loads a fit automatically or feeds this estimate into Dst.

This experimental comparison covers simulated plasma gaps. It gives
no independent alert at 600 km/s. The wind-speed estimate has not been
validated as a replacement input to the storm equations.

### API reference

```@docs
SolarSINDy.StormForecaster
SolarSINDy.StormForecaster.StormHistory
SolarSINDy.StormForecaster.KnownUntil
SolarSINDy.StormForecaster.known_at
SolarSINDy.StormForecaster.StormEquation
SolarSINDy.StormForecaster.StormModel
SolarSINDy.StormForecaster.load_storm_model
SolarSINDy.StormForecaster.StationModel
SolarSINDy.StormForecaster.load_station_model
SolarSINDy.StormForecaster.GroundModel
SolarSINDy.StormForecaster.load_ground_model
SolarSINDy.StormForecaster.equation_only_model
SolarSINDy.StormForecaster.forecast
SolarSINDy.StormForecaster.forecast_if_current
SolarSINDy.StormForecaster.forecast_with_onset_priority
SolarSINDy.StormForecaster.forecast_outage_speed
SolarSINDy.StormForecaster.OutageWindModel
SolarSINDy.StormForecaster.load_outage_wind_model
SolarSINDy.StormForecaster.StormForecast
SolarSINDy.StormForecaster.STORM_LEVELS_NT
SolarSINDy.StormForecaster.chance_of_lowest
SolarSINDy.StormForecaster.RangeControl
SolarSINDy.StormForecaster.range_widths
SolarSINDy.StormForecaster.learn!
```

## Development results

The included model was trained on the 1995–2013 archive. Its last training issue was in December 2013.
For the 52,088 common development hours in 2014–2019 the root mean square errors were 2.42 nT at one hour and
8.18 nT at seven hours. The earlier mixture gave 3.49 and 9.66 nT on the same hours.

Strong storms remain difficult. With inputs as received and outcomes at or below −100 nT, the model gave
46.66 and 52.19 nT at six and seven hours. The O'Brien–McPherron equation with predicted wind gave 46.48 and
51.88 nT. Across 14 archive storms reaching −100 nT, the mean continuous warning was 1.64 hours, against
2.50 hours for the Burton equation with predicted wind. Both gave 11 false warnings.

When the simulated storm level stopped updating for one to three hours, the one-hour range covered
196 of 231 observations (84.85%), below the required 85%. Three other comparisons also fell short.

| Missing or delayed input | Starting Dst | Lead | Hours | Model RMSE (nT) | Best reference RMSE (nT) |
|---|---|---:|---:|---:|---:|
| Wind delayed by 16 to 30 hours | All | 1 h | 342 | 3.38 | 3.36 (last level) |
| No wind | ≤ −50 nT | 1 h | 51 | 8.77 | 8.72 (last level) |
| No minute index | ≤ −50 nT | 6 h | 51 | 22.47 | 22.39 (O'Brien–McPherron with predicted wind) |

These results describe model development. The operational monitor still uses the earlier mixture.

## Training

`research/storm_forecaster/` holds the programs that train and test the model. Its README gives the data they need and their order.

## Conditions of use

The model and the archived test case use [Dst](https://doi.org/10.17593/14515-74000) and
[SYM-H](https://doi.org/10.14989/267216) from the World Data Center for Geomagnetism, Kyoto.
The [data terms](https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html) allow scientific use and exclude commercial applications
of the indices. Contact the centre before using real-time quick-look data in publications or presentations.
The centre gives [citation instructions](https://wdc.kugi.kyoto-u.ac.jp/wdc/cresample.html).

The solar wind data come from
NASA and NOAA and are in the public domain. The page on the present storm level states [the conditions for the data of the
observatories](present-storm-level.md#Conditions-of-use-of-the-data).
