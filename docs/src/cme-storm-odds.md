# Storm odds of coronal mass ejections

`SolarSINDy.CMEStormOdds` gives the chance of a geomagnetic storm for windows of one or two days, up to three days ahead. The program
`examples/cme_storm_outlook.jl` prints the outlook of this moment. This page describes the method and the Julia interface.

## What can be known days ahead

A coronal mass ejection (CME) needs between one and four days from the Sun to the Earth. Telescopes in space see it leave. They show its speed, its direction and its width. They cannot show the
direction of the magnetic field inside it, and this direction decides whether the field couples to that of the Earth. Two CMEs that look the same can therefore lead to an extreme storm or to none.

The method accounts for this. It does not forecast one storm. It gives a probability distribution of the largest disturbance in a window of time, and this distribution is wide.

## The method

The size of a disturbance is the depth of the minimum of the one-minute index SYM-H, in nT. Three independent causes can lead to it, and the deepest one counts.

1. **Other activity.** Fast solar wind, or a CME that nobody has reported.
2. **The storm that is already in progress.** It decays, or the present solar wind feeds it.
3. **Every CME of the last six days in the catalogue.** Each has its own chance to reach the Earth, its own chance to arrive inside the window and its own distribution of sizes.

If ``F_1`` and ``F_2`` are the probabilities that the first two causes stay below the size ``y``, and if CME number ``i`` reaches the Earth with probability ``r_i``, arrives inside the window with
probability ``a_i`` and then stays below ``y`` with probability ``G_i(y)``, the disturbance stays below ``y`` with probability

```math
P(Y \le y) = F_1(y)\,F_2(y)\,\prod_i \bigl[1 - r_i\,a_i\,(1 - G_i(y))\bigr].
```

The arrival time combines the simulation of the solar wind that NASA publishes with an estimate from the speed of the CME. The strength of the first and the third cause follows the mean magnetic
field of the solar wind over the last year, because the same CME makes a weaker storm in a weak solar cycle.

All inputs are those that were on file at the time of issue. The same call can therefore repeat a forecast of the past.

## How it was tested

The parameters were fitted to the years up to 2022 and then used, with a new fit for every year, for launches from January 2023 to June 2026. The table compares the squared error of the chances (Brier score) with that
of a forecast that always states the usual frequency. A value of 100% would be a perfect forecast, and 0% is no better than the usual frequency. It holds for the 540 CMEs that the catalogue showed on a way to the
Earth, issued when the CME was entered, one day before the expected arrival, and when the window of its arrival opened.

| Issued | Chance of −50 nT | Regression | Random forest | Chance of −100 nT | Regression | Random forest |
|---|---|---|---|---|---|---|
| when the CME was entered | 14% | 8% | −2% | 21% | 9% | 5% |
| one day before its arrival | 22% | 20% | −2% | 33% | 12% | 5% |
| when its window opened | 30% | 30% | −2% | 41% | 32% | 5% |

These figures belong to the original experiment. The Julia research tools can repeat the archived comparison and run annual refits. For new comparisons, the regression omits predictors that are constant in a training group. The forecast service continues to use the deployed parameter file. See the [Julia training and replay guide](https://github.com/jake-w-liu/SolarSINDy.jl/blob/main/research/cme_storm_odds/README.md).

The regression is a logistic regression with 17 inputs from the CME, its simulated arrival and the present state near the Earth. The random forest uses the speed, the direction and the width of the CME alone and is the model that this package used before.
For windows of 24 hours, with and without a CME, the values are 44%, 19% and 13% for −50 nT and 37%, 16% and 5% for −100 nT on the first, second and third day.

- **The years are not a pure test.** Version 1 of the method had been compared with them before versions 2 and 2.1 were made. A clean test can only use launches after the version was fixed, that is from January 2027 on.
  The folder `research/cme_storm_odds` holds its rules and its program.
- **In the last year the forecasts at launch were hardly better than the usual frequency.** A fit that had not seen the year from December 2025 to November 2026 expected 78 storms of −50 nT at launch, and 57 occurred.
  Its skill over all depths together was 4%, with a 95% interval from −16% to 18%. For the first day it was 40% (25% to 50%). One year holds few storms, so these numbers scatter widely.
- **Moderate storms near the arrival.** For −50 nT, version 1 was better in 2023–2026 when the window opened (35% instead of 30%). In 2010–2022 it was the other way round, so the newer version stays in use.
- **A low chance at launch is no all-clear.** Of the windows with the lowest chances one in ten still had an intense storm, mostly from a CME that left the Sun later.
- **Two entries for one CME count twice.** The catalogue lists the same CME under two names now and then: 3 clear cases among 8,991 CMEs in 16 years.
- **A stronger magnetic field at L1 never lowers the chance.** This held in 60,000 random situations. In version 2 a stronger field lowered the chances of a deep storm when a strong CME was due, although the stronger
  field is the first sign of its arrival. Version 2.1 leaves out the two inputs that caused it. Its scores in all years are the same within their uncertainty.
- **Two other measurements can lower it.** While the field points north, a higher wind speed lowers the chance by up to 1.7 percentage points. During a storm, a weak southward field or a faster wind lowers the chance for the second
  and the third day by up to 18 points, because the storm equation then lets the present storm fade faster.

## Use from Julia

```julia
using SolarSINDy, Dates

odds, live = SolarSINDy.CMEStormOdds, SolarSINDy.LiveInputs
model = odds.load_model("deploy/cme_storm_odds/model_live.toml")
now = Dates.now(UTC)

catalogue = live.fetch_catalogue(now)              # coronal mass ejections and simulated arrivals from NASA
state = live.fetch_state(now)                      # solar wind, energetic ions and Dst
o = odds.outlook(model, state.state, catalogue.cmes, now; catalogue=catalogue.status, simulations=catalogue.simulations)

o.days[1].odds.below_100                           # chance of SYM-H below -100 nT in the next 24 hours
o.cmes                                             # every CME that points to the Earth, with its arrival
```

These chances refer to SYM-H. Dst is an hourly mean, so its minimum is less deep. A storm of depth ``D`` in Dst has on average a depth of ``1.106\,D + 1.6`` nT in SYM-H.

```@docs
SolarSINDy.CMEStormOdds
SolarSINDy.CMEStormOdds.load_model
SolarSINDy.CMEStormOdds.outlook
SolarSINDy.CMEStormOdds.daily_outlook
SolarSINDy.CMEStormOdds.forecast
SolarSINDy.CMEStormOdds.storm_odds
SolarSINDy.CMEStormOdds.storm_size
SolarSINDy.CMEStormOdds.mean_storm_size
SolarSINDy.CMEStormOdds.event_window
SolarSINDy.CMEStormOdds.arrival
SolarSINDy.CMEStormOdds.Arrival
SolarSINDy.CMEStormOdds.CME
SolarSINDy.CMEStormOdds.ConeFit
SolarSINDy.CMEStormOdds.Simulation
SolarSINDy.CMEStormOdds.EarthState
SolarSINDy.CMEStormOdds.earth_state
SolarSINDy.CMEStormOdds.HourlySeries
SolarSINDy.CMEStormOdds.hourly_means
SolarSINDy.CMEStormOdds.vector_strength
SolarSINDy.CMEStormOdds.yearly_mean_field
SolarSINDy.CMEStormOdds.missing_inputs
SolarSINDy.CMEStormOdds.outside_fit
SolarSINDy.CMEStormOdds.merge_entries
SolarSINDy.CMEStormOdds.qualifies
SolarSINDy.CMEStormOdds.simulations_down
SolarSINDy.CMEStormOdds.StormModel
SolarSINDy.CMEStormOdds.StormForecast
```

## Live sources

```@docs
SolarSINDy.LiveInputs
SolarSINDy.LiveInputs.fetch_catalogue
SolarSINDy.LiveInputs.fetch_state
SolarSINDy.LiveInputs.read_donki
SolarSINDy.LiveInputs.read_state
SolarSINDy.LiveInputs.read_kyoto_month
SolarSINDy.LiveInputs.read_omni_year
```
