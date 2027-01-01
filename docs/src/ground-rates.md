# Limits for the rate of change of the ground field

`SolarSINDy.GroundRate` forecasts how fast the magnetic field at the ground will change during the next thirty minutes. It covers fourteen
observatories of the U.S. Geological Survey. This page describes the method, its tests and the Julia interface.

## What is forecast

A magnetic field that changes induces an electric field in the ground. The electric field drives currents through power lines, pipelines and long cables. These currents grow with the rate at which the
magnetic field changes.

The forecast concerns one number for each observatory: the largest rate of the thirty minutes after the time of issue. The rate of a minute follows from the changes ``\Delta X`` and ``\Delta Y`` of the northward
and the eastward component since the minute before,

```math
r = \sqrt{\Delta X^2 + \Delta Y^2},
```

in nT/min. The largest rate of half an hour cannot be known exactly in advance. The module therefore gives its whole probability distribution, which answers two questions:

- Which rate will be passed in only one of ten such half hours? This is the 90% limit. Limits at any other level follow in the same way.
- How likely is it that the rate passes 18, 42, 66 or 90 nT/min? These four levels are the usual ones for tests of such forecasts ([Pulkkinen et al. 2013](https://doi.org/10.1002/swe.20056)).

## The method

If ``R`` is the largest rate, the module describes ``\log(1 + R)`` by three parts,

```math
\log(1 + R) = c + s\,z .
```

The centre ``c`` and the spread ``s`` come from two groups of regression trees with 1,600 and 600 trees. All observatories share them. The number ``z`` is random, and a table holds its distribution. The table has a row
for each of 48 situations. They differ in the region of the observatory, in the size of the centre and in the question whether a shock in the solar wind is about to arrive. Limits and chances follow from these three
parts. At a repeated residual, the chance of exceeding the corresponding rate uses the highest probability level at that residual.
For nonnegative rates below the first tabulated value, the exceedance probability stays at its empirical maximum of 0.999.
The loader checks the residual table, the input columns and the structure of each tree before any forecast.

The trees read four kinds of inputs:

1. **The observatory itself**: the largest and the mean rates of the last minutes and hours, up to one day back, and how far the field lies from its usual value. These inputs matter most.
2. **The other observatories**: the largest rates in the auroral zone, at middle and at low latitudes, and sudden changes that all stations show.
3. **The solar wind that has been measured at L1**, at its computed time of arrival. Most of the wind that reaches the Earth within the thirty minutes has already passed L1. A shock in it is known about 20 to 50
   minutes before it arrives.
4. **Place and time**: magnetic latitude and longitude, local time and season.

The model was fitted to the years 2001 to 2024. Every input can be missing in part. The trees have learned from cases without any wind, and the module still gives limits when some observatories are silent.

### Faults of the instruments

A fault of an instrument can move its reading by hundreds of nT within a minute. Such a jump would look like an extreme disturbance. The module compares each large change with the other observatories of
similar latitude. It takes the change out when no other station shows anything like it. It also names stations whose data are noisy on a quiet day, so that the caller can leave them out.

During radiation storms the instrument that measures the speed of the wind at L1 can report speeds that are much too low. The module recognises such readings by their temperature. After a strong jump of the magnetic
field at L1 without a usable speed it assumes a fast shock, so that the warning does not come too late.

### Learning from past forecasts

A forecast is finished thirty-one minutes after its issue. The module then compares the 90% limit with the outcome. Each observatory has one correction for quiet and one for disturbed times. It rises a little when
the limit was passed, and it falls by a ninth of this amount when the limit held. The correction comes to rest where one limit in ten is passed.

The correction stays within fixed bounds. It lowers the limits by at most 0.1 and raises them by at most 1, in units of the spread ``s``. Without bounds an instrument that stands still would teach the module day after day
that all limits are too high. After thirty days of such a fault only 23% of the 90% limits would hold on the first good day. With the bounds 91% hold. The bounds also help in ordinary times, because a long quiet period
no longer lowers the limits so far that they fail in the next disturbance. They were chosen with forecasts for 2023 and 2024, made by a model that had been fitted to the years 2001 to 2022.

Use a positive, finite issue interval in minutes when creating a `Corrector`. If a minute is missing, pass `NaN` to `settle!` to retire
the pending forecast without changing the estimate. An invalid update leaves it pending. Keep a single owner for each corrector
and serialize its updates. `save_corrector` writes a separate temporary file beside the destination, reads it back and replaces the
previous file only if the saved correction and all pending forecasts match.

## How it was tested

The model was fitted to data up to December 2024, and every test month lies later. The tests cover the twelve observatories for which an earlier method of this project exists. That method is a linear
regression for each observatory, with the ground field and the wind as inputs and with the same kind of correction from past forecasts.

A 90% limit can be wrong in two ways. It can be passed too often, or it can lie so high that it says little. The *loss* joins both: a rate above the limit costs nine times as much as a rate that lies as far below
it, on the scale ``\log(1 + R)``. The brackets hold 95% intervals from whole blocks of five days. Storm hours are those with an index Kp of 5− or more.

| Test months | Forecasts | | Loss against the earlier method | Limits that held | Earlier method |
|---|---|---|---|---|---|
| March, May, October, December 2025; April, October, November 2026 | 2,453,458, one every minute | all | 17.2% lower [15.9, 18.7] | 90.6% | 89.5% |
| | | storm hours | 26.5% lower [22.6, 31.5] | 89.1% | 83.6% |
| February, July, August 2025; February, May, June, August 2026 | 486,024, one every five minutes | all | 16.4% lower [15.1, 17.8] | 90.5% | 89.6% |
| | | storm hours | 21.9% lower [17.9, 26.5] | 88.5% | 82.4% |

The months of the second row had not been used by anyone before this test. In both rows the loss was lower than that of the earlier method in each of the 83 pairs of an observatory and a month.

Both rows had first been scored without bounds for the correction. The bounds were then chosen with the years 2023 and 2024, and they changed no value of the table by more than half a percentage point.

**How much the size of the model matters.** For comparison we fitted a much simpler set of 400 trees with 40 of the inputs. It reaches about four fifths of the improvement. In the months of the second row the full model has a loss that is
3.7% [2.9, 4.4] lower than that of the simple one, in storm hours 6.7% [2.9, 11.0] and in half hours with a sudden rise 12.7% [8.9, 16.1].

**Warnings.** A warning is raised when the chance of a rate passes a fixed value, which was chosen on the years 2001 to 2020. An event is the first half hour with such a rate after a quiet hour. The table holds for the months of the first row, and
the values of the earlier method stand in parentheses.

| Observatories | Rate above | Events | Announced | Mean time of warning | Minutes with a false warning, as a share of all minutes with a warning |
|---|---|---|---|---|---|
| auroral zone (4) | 18 nT/min | 1,121 | 88% (85%) | 21.5 min (19.9 min) | 53% (61%) |
| | 42 nT/min | 985 | 89% (81%) | 21.2 min (18.4 min) | 57% (66%) |
| | 66 nT/min | 738 | 87% (78%) | 19.7 min (17.7 min) | 61% (73%) |
| | 90 nT/min | 565 | 88% (75%) | 19.3 min (16.3 min) | 62% (75%) |
| middle and low latitudes (8) | 18 nT/min | 85 | 66% (60%) | 11.9 min (10.7 min) | 71% (89%) |
| | 42 nT/min | 7 | 29% (29%) | 6.1 min (5.3 min) | 85% (85%) |

More than half of the minutes with a warning are false in this strict sense. In 70 to 84% of the false ones the rate still passed half of the level.

## What it cannot do

- **Sudden beginnings.** The limits are least reliable in the half hour in which a disturbance begins. In the half hours with a sudden rise only 38% of the 90% limits held in the first group of test months and 42% in the second. The
  earlier method reached 24% and 25%. Such a group is chosen by what happened later, so 90% cannot be expected of it, but a user has to know it. A disturbance that comes with a shock is announced by the wind at L1, and
  then about nine in ten limits held. One that begins in the Earth's own magnetic field has no such sign.
- **Rare strong rates at middle and low latitudes.** Rates above 42 nT/min occurred there in only seven events in seven months. These are too few to show a gain over the earlier method. The chances of such rates are also stated too high
  there: they added up to 287 forecasts with such a rise, and 199 had one.
- **No wind and few stations at the same time.** With fewer than seven observatories and no wind of the last half hour, the limits are too low in a storm. In a test of an earlier fit of the same model with the station's own data alone, only 71% of
  the 90% limits held in storm hours.
- **Other places.** The module has been tested at its fourteen observatories only. A place far from all of them needs a test of its own.

## Use from Julia

The module needs one-minute values of the last 26 hours. They stand on one grid of minutes, and `NaN` marks a missing one.

```julia
using SolarSINDy, Dates

rates = SolarSINDy.GroundRate
model = rates.load_forecaster("deploy/ground_rates/model.txt")
memory = rates.Corrector(model; minutes=5)                       # for one forecast every five minutes

# start: time of the first minute.  x_bou, y_bou: northward and eastward field in Boulder [nT], and so on for the other observatories
ground = Dict("BOU" => (x_bou, y_bou), "FRD" => (x_frd, y_frd), "CMO" => (x_cmo, y_cmo))
# solar wind by the time of measurement: field [nT, GSM], speed [km/s], density [1/cm³], temperature [K], distance of the spacecraft [radii of the Earth]
wind = (bx=bx, by=by, bz=bz, bt=bt, v=speed, n=density, t=temperature, x=distance)
issue = start + Minute(length(x_bou))                            # one minute after the last one of the grid

for forecast in rates.outlooks(model, ground, wind, start, issue)
    shift = rates.correction(memory, forecast)                   # what the outcomes have taught
    println(forecast.station, ": 90% limit ", round(rates.limit(model, forecast, 0.90; shift); digits=1), " nT/min, chance of more than 18 nT/min ",
            round(rates.probability(model, forecast, 18); digits=2))
    rates.record!(memory, model, forecast)                       # to be compared with the outcome later
end
```

One call takes about 15 milliseconds after the first one. An observatory without a value of its own in the last thirty minutes gets no forecast.

## Conditions of use of the model file

The model has learned from the definitive minute values of the years 2001 to 2020 in the INTERMAGNET Reference Data Set 1991–2020 ([doi:10.5880/INTERMAGNET.1991.2020](https://doi.org/10.5880/INTERMAGNET.1991.2020)) and from later values
of the U.S. Geological Survey. The licence of the reference data set, CC BY-NC, excludes commercial uses. A company should therefore ask INTERMAGNET before it uses the model file, or fit the model again to the data of the
U.S. Geological Survey alone. The program itself is not affected.

## Reference

```@docs
SolarSINDy.GroundRate
SolarSINDy.GroundRate.load_forecaster
SolarSINDy.GroundRate.Forecaster
SolarSINDy.GroundRate.outlooks
SolarSINDy.GroundRate.Outlook
SolarSINDy.GroundRate.limit
SolarSINDy.GroundRate.probability
SolarSINDy.GroundRate.shock_ahead
SolarSINDy.GroundRate.alert_cutoff
SolarSINDy.GroundRate.noisy_stations
SolarSINDy.GroundRate.Corrector
SolarSINDy.GroundRate.correction
SolarSINDy.GroundRate.record!
SolarSINDy.GroundRate.settle!
SolarSINDy.GroundRate.save_corrector
SolarSINDy.GroundRate.load_corrector
```
