# Present storm level

`SolarSINDy.DstNow` estimates how strong a geomagnetic storm is at this moment. It needs the minute values of a few magnetic observatories and works at any
minute of the hour. This page describes the method, its tests and the Julia interface.

## Why an estimate is needed

A geomagnetic storm strengthens the ring current, which flows around the Earth at a height of several Earth radii. This current lowers the horizontal magnetic field near
the equator. The index Dst is the mean of this change over an hour, in nT. A strong storm therefore has a strongly negative Dst.

The World Data Center for Geomagnetism in Kyoto publishes a quick-look value for every hour. It cannot appear before the hour has ended, and it still changes
until about two hours after the beginning of its hour. A forecast that starts from the last settled value is therefore one to two hours behind. That is
too late in a storm. In 398 storms since 1963 Dst fell by 50 nT or more within two hours, and the largest fall was 266 nT.

The observatories themselves report much earlier. Their newest minute is two to fifteen minutes old. The module derives the present index from them.

## The method

A storm changes the horizontal field at all low latitudes at the same time, and the change is largest at the magnetic equator. Every observatory also has a
field of its own and a daily variation, which have nothing to do with the storm. The module separates the two and then combines the observatories.

1. **Level of each observatory.** For each hour of the day the module compares the observatory with the quick-look values of the last 25 days. What remains
   after the storm part has been taken away is the usual level of this observatory at this hour. Recent days count most.
2. **Combination.** The deviations of all observatories that have a value for a minute are combined by a linear regression. The weights were fitted to the years
   2012 to 2019, and every set of observatories has its own. When an observatory joins or falls silent, the module passes from one set to the other without a step.
3. **Comparison with the index.** The newest settled quick-look values show how far the estimate lies from the published index. This difference is taken into account, and it
   counts less with every hour that has passed since.
4. **The index Dst4.** The U.S. Geological Survey computes an index of its own for every minute, from the observatories Honolulu, San Juan, Hermanus and Kakioka. It arrives 15 to 23 minutes late.
   The module joins it with its own estimate. The share follows from the errors that both had during the last day.
5. **The running hour.** The part of the running hour that nobody has measured yet is forecast from the latest minutes.

The result holds the value of the last finished hour, the value of the running hour and an index for every minute of the last hour. Each value has a standard
deviation and a range that should hold the true value in nine of ten cases.

### Faults of the observatories

An instrument can jump by hundreds of nT within a minute. Such a fault looks like the beginning of a storm, or it can hide one.

With five or more observatories the majority decides. One that lies too far from the others is left out until it agrees with them again.

With four or fewer the majority proves little. The one that differs may be at fault. It may also be the only one that lies on the side of the Earth where the storm
begins. The module works out both cases and compares how probable they are. Instruments jump at once, and storms grow, so a sudden change speaks for a fault. When
all observatories jump in the same minute, a shock has arrived, and only what goes beyond this common jump counts. Two more witnesses are the level that the solar wind lets
expect and the quick-look values that have come in since. When the evidence does not decide, the estimate lies between both cases, and its range covers them.

The three observatories of the INTERMAGNET network report about ten minutes later than the four of the U.S. Geological Survey. The newest minutes therefore often
come from the four alone, and the module examines them in this second way.

Several observatories can also fail together, for example when the data service that they share sends wrong numbers. They can then be the majority. The newest settled quick-look
value decides in this case. When it contradicts the majority, and at least two other observatories confirm it, the majority is left out. Each observatory returns as soon as a later
quick-look value confirms it. A strong storm is deeper on one side of the Earth than on the other, so observatories without a fault can lie far from the index as well. An observatory is
therefore left out only when it lies much farther from the settled value than the others do.

Quick-look values can be wrong as well. A value that all observatories contradict is not used. The result gives the probability that an observatory is at fault, and its notes say what was left
out.

## How it was tested

The tests repeat what the module would have seen at the time. For each hour one minute was drawn at random as the time of issue. The module then received only what had arrived by that minute.
Values of the U.S. Geological Survey were 2 minutes old, those of the INTERMAGNET network 12 minutes, and Dst4 15 to 23 minutes. The quick-look values were those that the data center showed at that moment, as far as
its pages have been kept. For all other hours they were made from the final Dst with the monthly changes of its level that are usual in Kyoto. The outcome is the latest published Dst of the hour, on the level that the
quick-look values had at the time.

The table gives the root-mean-square error in nT for January 2020 to December 2026. The storm hours are those in which the outcome was at or below the given level.

| Estimate | Last finished hour, all | ≤ −50 nT | ≤ −100 nT | Running hour, all | ≤ −50 nT | ≤ −100 nT |
|---|---|---|---|---|---|---|
| Newest settled quick-look value | 5.1 | 14.2 | 25.0 | 7.9 | 22.7 | 40.4 |
| Storm equation of O'Brien and McPherron with the measured solar wind | 4.2 | 10.6 | 20.1 | 6.1 | 15.3 | 28.9 |
| This module with the four U.S. observatories | 1.9 | 4.0 | 7.0 | 3.2 | 6.6 | 11.1 |
| This module with seven observatories | 1.3 | 2.9 | 4.9 | 2.3 | 5.1 | 8.4 |
| This module with seven observatories and Dst4 | 1.2 | 2.3 | 3.7 | 2.0 | 4.5 | 7.0 |

There were 2,110 hours at or below −50 nT and 348 at or below −100 nT. In 2007 to 2011, with 42,138 hours, the error of the running hour was 1.8 nT with seven observatories. The equation had 4.6 nT and the newest settled
value 6.0 nT. The storm equation
([O'Brien and McPherron 2000](https://doi.org/10.1029/1998JA000437)) starts from the newest settled value.

The ranges should hold nine of ten outcomes. Over 2020 to 2026 they held between 87.7% and 94.6% of all hours and between 90.7% and 95.6% of the hours at or below −50 nT, depending on the observatories and on whether Dst4 was there.
Single years differ more. With seven observatories and Dst4 the ranges of the 120 storm hours of 2022 held only 75% for the last finished hour and 79% for the running one.

Real faults are rare, so faults were also made artificially. One observatory after another jumped, drifted, stood still or
sent wrong numbers, and half of these faults began in a storm. In about 1,200 hours at or below −50 nT with such a fault, the error of the last finished hour rose from 2.6 to 5.2 nT with seven
observatories and from 4.0 to 6.9 nT with four. The error of the running hour rose from 4.5 to 6.6 nT and from 6.4 to 10.0 nT. The opposite mistake is to take a real shock for a fault. At 5,560 moments shortly after 695 real
sudden changes, one of the observatories was wrongly suspected in 2.6% of the cases with seven observatories and in 2.0% with four.

### How far these numbers are independent

The weights of the observatories come from 2012 to 2019 and those of Dst4 from December 2022 to February 2025. The rules against faults were developed with 1991 to 2006 and 2012 to 2019. The years 2007 to 2011 and
2020 to 2026 were kept for one check at the end, and its rule was written down before. The version that was chosen first did not pass. In ten hours of 2021 to 2025 an instrument had jumped by 100 to 1,100 nT within its newest
minutes, and the module believed it. The ranges with Dst4 were also too narrow. After both had been repaired, the same check was made a second time. The table shows the result, which passed.

The second check is therefore not a fully independent one, because two of the faults had been found in the same years. An earlier version had also been developed with 2021 to 2025.

The rule for faults that several observatories share came last. It was found with invented data and had to leave the other results as they were. Two earlier forms did not. One took an observatory for
faulty when a storm was much stronger on its side of the Earth. The other one kept an observatory out for hours in a storm of January 2026, although later quick-look values had confirmed it. The present
form raises the errors without shared faults by at most 0.02% over all hours and 0.2% in storms. It was tested on the same years, so this is no independent test either. Independent evidence can only come
from a record of live estimates, which has not begun yet.

## What it cannot do

- **Small faults in the newest minutes.** A jump of less than about 30 to 50 nT in the newest minutes of a single observatory cannot be told from the beginning of a storm. The estimate then lies between both cases until more data arrive.
- **An observatory that jumps back and forth.** An observatory that was wrong is believed again as soon as a settled quick-look value confirms it. If it then jumps a second time, by less than about 90 nT, the
  comparison among the observatories does not reveal it. This happened at Guam on 2 September 2021. The estimate was then 6 nT wrong for the last finished hour and 9 nT for the running one, more than the stated range.
- **Faults that several observatories share.** Observatories that send their data through the same service can go wrong together. Which of them are right shows only when a quick-look value from the time of the
  fault has settled, about two hours later. Until then the module may believe the wrong ones. In 11,475 trials with five to seven observatories a step of 40 to 400 nT was added to all observatories of one data
  service, or to three or four drawn at random. The error of the last finished hour was 42 nT during the first two hours of the fault. After three hours it was 7 nT, as long as the newest settled value was at most
  three hours old. When the quick-look feed had stopped as well, the error was 94 nT, because nothing shows then who is right. The stated range nearly always shows this doubt. For this hour, an error above
  30 nT with a range of less than 30 nT on each side occurred three times.
- **The first half hour after a sudden change.** The index of the newest minutes then has an error of 14 nT with seven observatories and 16 nT with four. The module often cannot rule out a fault so early. In 35% of
  these cases with seven observatories, and in 58% with four, the range is at least 30 nT wide on each side.
- **Few observatories.** With only two of the U.S. observatories the error of the running hour was 13 to 21 nT at or below −100 nT, depending on the pair. With all four it was 11 nT.
- **Wrong quick-look values together with wrong station data.** In 32,000 trials with random damage to all inputs the module never stopped. In four of them it was more than 60 nT wrong and gave a range of less than 30 nT. Three
  of these had wrong quick-look values. In the fourth one all seven observatories drifted at the same time.
- **Old data.** There is no estimate when the newest usable minute is more than 45 minutes old, or when a single observatory has had no settled quick-look value for six hours.

## Use from Julia

Every observatory gives a series of minutes that begins at midnight UTC at least 25 days before the time of issue. `NaN` marks a missing minute.

```julia
using SolarSINDy.DstNow, Dates

model = load_parameters("deploy/dst_now/dstnow_parameters.txt")
now = DateTime(2026, 12, 26, 14, 37)                             # time of issue [UTC]
start = DateTime(Date(now)) - Day(25)                             # first minute of all series

# horizontal field [nT] with its times, as received until now
stations = Dict(name => minute_grid(start, now, times[name], field[name]) for name in ("HON", "SJG", "GUA", "TUC"))

# every answer of the quick-look feed as a whole, with the time at which it was received
published = QuickLookStore()
for (received, hours, values) in answers
    update!(published, received, hours, values)
end

result = nowcast(model, now, start, stations, published)
if result.status == "ok"
    println("last finished hour: ", round(result.last.value; digits=1), " ± ", round(result.last.half90; digits=1), " nT")
    println("running hour:       ", round(result.running.value; digits=1), " ± ", round(result.running.half90; digits=1), " nT")
    suspects = [name for (name, probability) in result.faulty if probability > 0.5]
    isempty(suspects) || println("probably at fault:  ", join(suspects, ", "))
end
```

An answer of the feed lists the hours of several days. A value counts as settled when it was received at least 125 minutes after the beginning of its hour, in an answer that also
holds a later hour. An answer without a newer hour shows that the feed is stuck.

One call takes about three milliseconds after the first one. The index Dst4 and the solar wind measured at L1 can be passed as `dst4` and `wind`. Both improve the
estimate, and it works without them.

## Conditions of use of the data

The module contains no measurements. Whoever runs it has to follow the conditions of the data services. Values of the U.S. Geological Survey are in the public domain. The World Data Center in
Kyoto allows the use of its quick-look values for scientific purposes and excludes commercial ones. The data of the INTERMAGNET observatories Kakioka, Guimar and Hyderabad have the licence CC BY-NC 4.0, which
excludes commercial use as well.

## Reference

```@docs
SolarSINDy.DstNow
SolarSINDy.DstNow.load_parameters
SolarSINDy.DstNow.Parameters
SolarSINDy.DstNow.QuickLookStore
SolarSINDy.DstNow.update!
SolarSINDy.DstNow.minute_grid
SolarSINDy.DstNow.wind_arrivals
SolarSINDy.DstNow.clean_station
SolarSINDy.DstNow.clean_dst4
SolarSINDy.DstNow.nowcast
SolarSINDy.DstNow.Nowcast
SolarSINDy.DstNow.quietest_days
SolarSINDy.DstNow.zero_level
```
