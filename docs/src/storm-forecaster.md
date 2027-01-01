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

See [forecasts from recorded observations](storm-receipts.md) for the
JSON packet, sensor checks and commands to capture and replay NOAA
responses. The guide also shows how to update forecast ranges from
delayed hourly Dst and how to test a correction for persistent errors in quiet periods.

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

julia> f.driving.source, f.driving.reason
(:relaxation, :no_model)

julia> all(isfinite, f.driving.hourly) && all(isnan, f.driver)
true
```

Wind and Dst use different clocks. The first Dst hour starts at `f.time`.
The first wind hour starts at `f.driving.origin`, the end of the newest
available magnetic field bin. After a long delay some or all of those
wind hours can already have passed. With no Bz the origin is `nothing`.

Use `f.driving.hourly` for the seven solar wind inputs in mV/m.
With `:fitted` driving, the forecast can draw many wind histories around
the fitted means. With `:relaxation`, the equation uses the recent
driving at L1 and an exponential return to 0.35 mV/m with a three-hour
time constant. It samples this return at the middle of each wind hour.
With `:quiet`, even the recent driving is unavailable. Treat this as
missing information when making decisions. The raw tree outputs in
`f.driver` remain available for reproducing historical comparisons and
are all `NaN` when either fallback is active. Older forecasts constructed
by hand without wind metadata have `f.driving === nothing`.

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

This is a development option. On an earlier fit, for 51 storm starts with the minute index
removed from the 2014–2019 received data, the sixth-hour root mean square
error fell from 22.420 to 22.204 nT. The best reference scored 22.345 nT.
For the eight forecasts with an observed sixth-hour Dst at or below
−100 nT, the revised error of 49.188 nT still exceeded the reference
error of 46.664 nT. The two groups can overlap.

### Hours five and six with a missing minute index

For a fitted model, add `index_trend=true` to the index-gap option.
Use this only in development, starting on 1 January 2014 UTC.

```julia
limits = S.known_at(issue; index_delay=14405, dst_delay_hours=1)
p = S.forecast_if_current(model, history, issue;
                          known=limits, index_gap=true, index_trend=true)
```

The same age and storm limits apply. The adjustment smooths the
corrections at hours five and six using hours three, four and seven.
The storm equation still supplies the physical response at each hour.

The model compares the observed change over the last available hour
with the change predicted by the equation. If the error has the same
sign as the three-hour trend, part of that trend carries forward.
The three-hour change ends at the estimated current level. The longer
the delay and the forecast lead, the smaller the contribution.

Compared with `index_gap=true` alone, the option preserves the hourly
and minimum classifications at −30, −50, −100, −150, −200, −250 and
−300 nT. The minimum can decrease within its class. Prediction intervals
and probabilities stay fixed. The identity adds `+index-trend`. This
is off by default. The [training guide](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/storm_forecaster/README.md#check-hours-five-and-six-without-the-minute-index)
gives the paired results and the remaining errors.

### Forecasting through a simultaneous interruption

When all four feeds stop, the same observations can yield different
estimates for the same future hour as the outage continues. Use
`silence_alignment=true` to compare the current estimate with the one
that the fitted model could make at the last contact. This development
option is available from 1 January 2014 UTC.

```julia
# The last successful poll received wind and index bins with a
# five-minute delay. Keep exactly those receipt limits during the gap.
limits = S.known_at(last_contact)
f = S.forecast_if_current(model, history, issue;
                          known=limits, silence_alignment=true)
```

Use the actual cutoffs from that poll. A missing sample inside a current
feed is a different situation. The model infers the last contact as five
minutes after the common field and plasma cutoff. It requires a usable
Bz value at that cutoff and a minute index at most ten minutes old at
contact. No later ground observation may be included.

The option waits for at least an hour of silence and for the last
measured wind to reach Earth. Both ground readings must be over an
hour old. Driving must exceed 0.5 mV/m and both starting levels must
exceed −100 nT. A second calculation uses the same receipt limits
and wind history at the earlier time. It adds work only on eligible
issues. It uses neither later error feedback nor later range settings.

The comparison matches the clock hours that each forecast covers.
It averages the differences in the point estimates and in the storm
equation, then applies half of that average, up to 10 nT. Beyond the
last shared hour the difference decays with a 7.7-hour time constant.
An onset check uses the change since contact and a one-hour
projection with the last driving held fixed. When the storm is
deepening and this projection crosses −50 nT, the earlier forecast
cannot raise the current point. Once the storm has reached −50 nT,
that restriction applies beyond the shared interval while injection
still exceeds loss and the level is falling.

An update that would change a warning class is discarded. The minimum
may fall. The intervals and probabilities stay fixed. The six-hour
freshness check still applies. If `f === nothing`, withhold the forecast.

### Hours two to seven without either wind feed

You can fit two continuations of the Julia point model and supply them
as one file. Use the original storm model directory and its matching
continuations. A different parent fit, a damaged file or an issue before
the fit became available raises an error. The forecast identity includes
the first 16 hexadecimal digits of the continuation checksum.

```julia
model = S.load_storm_model(folder; wind_gap=path)
f = S.forecast_if_current(model, history, issue; known=limits)
```

This option requires a missing magnetic field, plasma at least five days
old or missing, a minute index at most ten minutes old and Dst less than
125 minutes old. The starting station error must be positive and within
the training support. The archive starts with zero station error stay
unchanged. You can also pass `wind_gap=path` to `load_snapshot_model`.

Each continuation adds 150 trees per fold. One uses the original weights.
The other assigns half the total weight to interrupted feeds. If both
predict a change in the same direction, the smaller change applies to
the learned part of that hour. The first hour, any point already moved
by an earlier adjustment, and the uncertainty distributions stay fixed.
A change that crosses −30, −50, −100, −150, −200, −250 or −300 nT is
discarded. A lower hourly value can lower the seven-hour minimum.

In a 2014–2019 development replay with the measured wind fit, the six
study leads from 2,461 received starts without wind had a combined root
mean square error of 8.112 nT, down from 8.147 nT. The difference stayed
negative after removing any one of 313 weeks. Of 14,766 paired errors,
5,008 decreased in magnitude and 4,439 increased. Just five targets at
hour six reached −100 nT. Removing the week of 17 March 2015 erased the
gain on those severe cases. The option is off by default.

### Hours two and three with delayed wind

If both wind feeds arrive late, pass their actual cutoff to the forecast.
For example, this call simulates a 90-minute interruption. The option uses
a fitted model and requires an issue on or after 1 January 2014 UTC.

```julia
limits = S.known_at(issue; wind_delay=90)
f = S.forecast_if_current(model, history, issue; known=limits, delay_consensus=true)
```

Both cutoffs must match and be more than ten minutes behind the issue.
The last field and plasma samples must have the same age. The minute
index must be at most ten minutes old, with zero station error, and
hourly Dst less than an hour old. The starting level has to be above
−150 nT and at or below −50 nT.

The method compares each forecast with persistence and four trajectories.
Two equations each run with a relaxing driver and with the predicted
driver. A change requires all five estimates to lie on the same side of
the forecast. The nearest estimate limits the change. With wind up to
two hours old, the ground index must also have moved sharply in that
direction. With a cutoff at least twelve hours beyond the wind travel
time, at least two of three recent ground trends must support it.
The method skips intermediate delays.

The option adds `+delay-consensus` to the forecast identity. It can
change hours two and three and lower the minimum. It preserves the
seven thresholds listed above, odds and forecast intervals. It is off
by default. In 2014–2019 only three of 94 scheduled archive storm
starts with delayed wind changed. A single storm on 22 June 2015
accounted for most of the gain. See the development comparison in the
[training guide](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/storm_forecaster/README.md#test-delayed-wind-against-persistence-and-two-equations).

### Falling Dst during a long plasma interruption

Use `plasma_injection=true` only with a fitted model for development
issues from 1 January 2014 UTC. Supply the actual plasma cutoff.

```julia
limits = S.known_at(issue; plasma_delay=2880)
f = S.forecast_if_current(model, history, issue; known=limits, plasma_injection=true)
```

The cutoff must lag the issue by more than ten minutes. The most recent
plasma sample must be more than 30 hours and less than five days old.
The field and minute index must be at most ten minutes old. Hourly Dst
must be less than one hour old. The starting level must be at or below
−150 nT with zero reported station error.

A strong southward field, falling ground measurements and an
underestimate of the recent decline can justify lower points at hours
two and three. The change stops at the least negative of three
estimates based on the storm equation. The predicted minimum can
fall within its original warning class. **An individual hour can
cross a threshold** if the original minimum already reached it.
Intervals and probabilities stay fixed. The forecast identity adds
`+plasma-injection`.

This option is off by default. All four changes on the original
archive schedule came from the storm of 17 March 2015. See the
[development tests](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/storm_forecaster/README.md#test-a-sustained-southward-field-during-a-plasma-interruption).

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

### Point estimates when the hourly report is late

Use `dst_offset=true` with a fitted model from 2014 onward to adjust
hours one through three during a storm. This option is independent of
`dst_lag`. It changes the forecast identity by adding `+dst-offset`.

For a complete hour, the offset is Dst minus the mean SYM-H over that
hour. Applying the latest offset to newer SYM-H readings can carry a
short-lived difference into every forecast. The option moves the first
three point estimates a quarter of the way from the latest offset to
the average of the usable offsets in the last six reported hours. The
change is at most 5 nT. If driving exceeds 0.5 mV/m, it only permits
a downward adjustment.

The starting estimate must be at or below −50 nT. The latest Dst
observation must be at least two hours old and less than seven hours
old. The field, plasma and minute index must all be at most ten minutes
old. Supply the actual index uncertainty. An estimated Dst value or
nonzero level error rules out this correction.

An adjustment that would cross a warning threshold is discarded for
that hour. A new lower point can lower the reported minimum. The
intervals, median and event probabilities stay fixed.

### Falling ground index during a wind interruption

Use `forecast(model, history, issue; known=limits, ground_decline=true)`
to try a point correction with a fitted model. This option is off by default.
It adds `+ground-decline` to the forecast identity and requires an issue
on or after 1 January 2014 UTC. Pass the actual field and plasma receipt
cutoffs. One must be at least 30 minutes old. Missing samples alone do
not establish an interruption.

The starting level must come from an index at most ten minutes old,
with hourly Dst less than an hour old. An estimated hourly Dst or an
unsupported station uncertainty rules out the correction. The index
must have fallen over the last 15, 30 and 60 minutes, and the equation
must have overestimated the latest index in a one-hour hindcast.
The first forecast hour must also show a decline. If the median of the
three measured rates is steeper than the rate implied by that first mean,
the correction can lower hours one through three by at most 2.92 nT.
Each hour keeps its warning class. The minimum can fall. Probabilities,
intervals, the median and hours four through seven stay fixed.

This is a development option. An average improvement can include higher
error at individual hours and during some types of wind interruption.
See the [paired comparisons](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/storm_forecaster/README.md#check-a-falling-ground-index-during-wind-interruptions)
for the separate tests with measured and received wind.

### Short declines when both wind feeds are delayed

With a fitted model, `forecast(...; short_decline=true)` uses the latest
five-minute ground readings to adjust the first three hourly points.
It is off by default and adds `+short-decline` to the forecast identity.
Use it for development from 1 January 2014 UTC. When both corrections
are enabled, this one follows `ground_decline`.

Both wind receipt cutoffs must lag the issue by at least 30 minutes.
The last magnetic field reading must be old enough that even after
its estimated flight time it predates the latest ground reading by
at least 70 minutes. The ground index must be five or ten minutes old
and the hourly Dst less than an hour old. The correction skips estimated
Dst, unsupported station uncertainty and starting levels at or below
−50 nT.

The latest reading must be lower than the readings five and ten minutes
earlier. The latest ten-minute mean must also be lower than the mean
15 minutes earlier. The earlier mean can use one valid reading. The
change over ten minutes gives an hourly rate capped at a fall of
50 nT per hour. A point can fall by at most 1.96 nT, and the forecast
minimum can fall with it. Points at or below −100 nT, warning classes,
hours four through seven, intervals and probabilities stay fixed.

The [paired tests](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/storm_forecaster/README.md#check-short-declines-when-both-wind-feeds-are-delayed)
show small average gains. They do not establish a gain during severe storms.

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

The [storm forecast API](storm-forecast-api.md) lists the forecast types,
models, options, range controller and probability queries.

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
