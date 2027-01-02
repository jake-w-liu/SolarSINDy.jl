# The next honest test of the storm odds

## Why a new test is needed

The storm odds of this package were scored on the years 2023 to 2026. The table in `README.md` gives the result. These
years were known before versions 2 and 2.1 of the model were made. Their choices could therefore follow the outcome,
even without any intention. The weights that the service uses have also learned from all windows up to November 2026. No
past data are left that could test them.

Only the future can give an independent answer. A test is honest if its rules are written down before the first result
is known. This file does that. It was written in December 2026, and it says what will be compared, how the result will
be measured, and when it will be read. The program `next_test.jl` computes the test. The section on changes at the end says
what was changed since then and why.

## Which CMEs and which days count

The test counts coronal mass ejections (CMEs) that leave the Sun on or after 1 January 2027 at 00:00 UTC. The time in
the name of the CME decides. The test also counts every day from this date on.

An earlier plan began in December 2026. The files, the rules and the program were complete only at the end of that
month, when its CMEs were known already. The month is therefore left out.

A window counts if it ends before the date of the evaluation and if SYM-H is published for it.

## What is compared

Three versions of the model take part. Their parameter files lie in the folder `versions`. They do not change until the
test is over. The SHA-256 of a file shows whether it is still the same.

| File | Version | SHA-256 |
|---|---|---|
| `model_version1.toml` | 1, the first delivered version | `0e6c16c2a79f23a4534306de634d5240abfc64bbcea0f7b20e7b7a463b2c3c0e` |
| `model_version2.toml` | 2, with two more inputs for a CME that is due within about a day | `dfbd6cdb139281f2e97ec2b5022e32d157d22f5d6fb94f951a238df2d2336f7c` |
| `model_version2.1.toml` | 2.1, the version that the service uses at the beginning of the test | `0f78c5bc388c307f210e19288149157f320c7278f9aa5a8d8cbb8d08f57a8a3c` |
| `comparison.toml` | the numbers of the two simple methods below | `1fc399282414c984174deccca21b49a53c991731364cdfd21919c4d5a60388e5` |

Two simple methods show whether the model is worth its effort. Both learned only from windows that ended before 1 December
2026, and their numbers are fixed.

- **The past average** states the share of storms that occurred in the past, for the same kind of window and the same
  time of issue.
- **The regression** is a logistic regression with seventeen inputs. The function `regression_row` in `julia/score.jl`
  computes them.

The random forest that this package used before does not take part. It needs the old program, and it was clearly worse
than the model in the years 2023 to 2026.

## Where the inputs come from

### The record of the service

The service makes an outlook every half hour. If the CME catalogue could be read only in part or not at all, it tries
again after ten minutes. Three files a month keep what the service knew and what it said. They lie in the folder `log`
in the data folder of the service. The variable `SOLARSINDY_STORM_DIR` names this data folder. The service never deletes
these files.

**`catalogue_YYYY-MM.jsonl`** holds the changes of the CME catalogue. NASA adds, corrects and withdraws entries, and the
catalogue does not say when. The service therefore compares every answer with the last one and writes one line for each
difference. A line is a JSON object with these fields.

| Field | Content |
|---|---|
| `asked` | time of issue of the outlook that saw the change, in UTC |
| `list` | `analyses` for the cones of CMEs, `simulations` for the simulation runs; with the ending `_60` for the second search |
| `id` | the first 16 digits of the SHA-256 of the entry |
| `entry` | the whole entry as the catalogue gave it; if this field is missing, the entry is no longer in the answer |
| `empty` | `true` in a line without `id`: the first answer of the month held no entry |

A changed entry appears as a new line with another `id`, together with a line that ends the old one. The service asks
for the last nine days only. An entry therefore also ends when its CME becomes older than that. The first answer of a
month is written in full for each list, so that each file can be read alone. If a list cannot be read when the month
begins, this happens with its first later answer. Until then the program uses the entries of the month before and says so.

Sometimes the answer for nine days lacks something that it should hold. It names no CME at all, or one of its two lists
is empty although the other one shows that it should not be. The service then asks for 60 days and takes from this answer
the CMEs of the last nine days. The record keeps the lists of this second search apart, and the program uses them at the
same times as the service.

In the test an entry counts from the time `asked` at which the service saw it first, even if it was filed earlier.

**`outlooks_YYYY-MM.csv`** holds the numbers of every outlook. An outlook has three lines for the coming three days,
with the names `day 1`, `day 2` and `day 3`. One line follows for every CME that is expected at the Earth. These are the
CMEs that left the Sun during the last six days and whose window is not over yet. Their cone contains the Earth, or a
simulation predicts their arrival.

| Column | Content |
|---|---|
| `issued` | time of issue in UTC |
| `window` | `day 1` to `day 3`, or the name of the CME in the catalogue |
| `opens`, `closes` | begin and end of the window |
| `odds_50`, `odds_100`, `odds_200`, `odds_300` | odds that the depth of the lowest one-minute SYM-H exceeds 50, 100, 200 and 300 nT |
| `low_nt`, `median_nt`, `high_nt` | according to the model, the lowest SYM-H of the window falls below these three values with a chance of 5, 50 and 95 % |
| `catalogue` | state of the CME catalogue: `ok`, `quiet`, `stale`, `partial` or `unavailable` |
| `speed_km_s`, `degrees_inside_cone`, `chance_to_reach`, `arrival` | values of the CME; empty for the three days |

The window of a CME reaches from 12 hours before to 36 hours after its expected arrival. It never opens before the time
of issue and lasts at least 24 hours. It moves when the expected arrival changes.

These odds are the numbers of the model itself. The web page of the service shows other numbers, because it converts
them to the hourly index Dst and joins them with the forecast of the next seven hours. This test judges the model and
not the web page.

**`outlook_states_YYYY-MM.csv`** holds the measured state near the Earth behind every outlook, in one line for each. An
empty column means that the service did not have this value.

| Column | Content |
|---|---|
| `issued` | time of issue in UTC, as in the other two files |
| `model` | the first ten digits of the SHA-256 of the parameter file |
| `dst` | mean hourly Dst of the last hours, nT |
| `field`, `wind_speed` | strength of the magnetic field in nT and speed of the solar wind in km/s |
| `southward` | southward part of the field in nT |
| `ions` | logarithm to the base 10 of the flux of energetic ions |
| `yearly_field`, `storm_share` | mean field of the last year in nT, and share of the hours with Dst below −50 nT during the last half year |

The test uses these values for all three versions. It therefore judges the odds under the conditions of the live
service, with the spacecraft and the first published values of Dst that the service had.

### Public archives

Three things come from the archives that the fit uses as well. `README.md` lists them.

- The outcome of a window comes from the one-minute SYM-H.
- The mean Dst of one solar rotation ago is an input that the record does not hold. The value of the archive can differ by
  some nanotesla from the one that the service had, because Dst is corrected later.
- The mean field of the last year and the share of stormy hours come from there if the record does not hold them. Only
  version 1 uses the share, and the service does not compute it.

If the record has no state for an outlook, the archives give all of it, with the same delays as in the fit. The program
prints for how many forecasts this was necessary. It also compares its odds with the announced ones and prints how far
they are apart.

### Damaged lines

A record of several years can hold lines that were cut when the computer stopped. The program leaves out every line that it
cannot read, and an entry of the catalogue without a readable name, number or time. It prints how many lines this concerned.
If the service was started again and issued an outlook twice for the same time, the later one counts.

## Which outlook counts

| Forecast | Rule |
|---|---|
| Launch | The first outlook that lists the CME. Its window must open later than this outlook. This window is kept for the two later forecasts. |
| Day before | The last outlook that was issued at least 12 hours before the window opens, or the outlook of the launch if no later one exists. |
| Opening | The last outlook that was issued before the window opens. |
| First, second and third day | The first outlook of every day in UTC. |

The odds are computed again from the record with each of the three frozen files. The later outlooks of the service place
the window of a CME anew. Their odds would therefore belong to other windows than the one that is kept. The computed
odds are the test. The announced odds are shown beside them.

If the service stood still, the last outlook before the gap counts. An outlook is valid for three hours. The program
states how many windows opened when the last outlook was older.

If the service could not read the catalogue at a time of issue, the forecast still counts. The record does not say which
of the two lists was missing. The program therefore uses the entries of the last answers. Its odds then rest on more than
the service knew at that moment, and they can differ much from the announced ones. The program states how many forecasts
this concerns.

The live reader of the service replaces an impossible time in the catalogue, such as an arrival after 200 hours. The
program does not repeat this step. From 2010 to 2026 the step concerned the time at 21.5 solar radii in 76 of 12,899
analyses and the arrival in 8 of 1,486 simulations. Only one of these entries is from 2023 or later.

The served program bends a measured field above 20 nT towards a limit of 50 nT, whichever parameter file it uses. The test
does the same for all three versions. The table of scores in `README.md` shows version 1 without this limit, as it was
delivered. The limit changes the skill of version 1 in this table by at most 0.1 points.

## Outcome and measures

The outcome of a window is its depth, which is the lowest one-minute SYM-H with the sign changed.

- **Storms and expected storms.** The sum of the odds is the number of storms that the model expected. The ratio of the
  observed number to this sum is 1 for honest odds. It is given for storms of 50 and of 100 nT.
- **Skill.** This is the part of the squared error of the past average that the model removes. It is given for storms of
  50 nT, for storms of 100 nT, and as the ranked skill over the levels 30, 50, 75, 100, 150, 200 and 300 nT.
- **Interval.** Every number gets a 95 % interval from 4,000 random draws of whole blocks of 27 days.

## The questions and what the sample can decide

A question is decided if the interval excludes the value that means "no difference". This value is 1 for the ratio and 0
for the skill and for the difference of two skills. If the interval contains it, the question is open. An open question
does not mean that the model has no skill. A decided question is no proof either. An exact 95 % interval would miss the
true value in 5 of 100 tests. Our intervals miss it more often, because a test holds only few blocks of 27 days. We drew
1,500 artificial tests from the years 2023 to 2026 for each length and each number. The interval missed the true value in
8 to 12 of 100 tests of one year, in 6 to 9 of 100 tests of two years, and in 5 to 9 of 100 tests of three years.

We estimated beforehand how large the sample must be. The estimate draws blocks of 27 days from the windows of January
2023 to November 2026. It assumes that the coming years resemble these years. They held 151 CMEs a year that count at
launch. The table gives the typical half width of the interval in percentage points of skill, and in brackets the share
of such tests that would decide the question.

| Question for version 2.1 | Value from 2023 to 2026 | 1 year | 2 years | 3 years | 5 years |
|---|---|---|---|---|---|
| Launch: is the ranked skill above zero? | 13.6 | 14.8 (30 %) | 10.7 (56 %) | 8.9 (65 %) | 7.1 (86 %) |
| Launch: is the skill at 100 nT above zero? | 19.4 | 23.0 (27 %) | 13.8 (52 %) | 11.2 (66 %) | 8.6 (88 %) |
| Launch: is the ranked skill higher than that of version 1? | 3.4 | 9.0 (15 %) | 6.1 (21 %) | 5.0 (24 %) | 3.8 (37 %) |
| Launch: is it higher than that of the regression? | 8.1 | 11.5 (23 %) | 8.2 (39 %) | 6.7 (56 %) | 5.3 (75 %) |
| First day: is the ranked skill above zero? | 42.4 | 9.6 (100 %) | 7.1 (100 %) | 5.8 (100 %) | 4.5 (100 %) |
| First day: is the skill at 100 nT above zero? | 36.8 | 23.2 (57 %) | 14.8 (87 %) | 11.9 (96 %) | 8.9 (100 %) |

The next table shows the typical interval of the ratio of observed to expected storms in the same way.

| Ratio for version 2.1 | Value from 2023 to 2026 | 1 year | 2 years | 3 years | 5 years |
|---|---|---|---|---|---|
| Launch, 50 nT | 0.87 | 0.64 to 1.09 (28 %) | 0.71 to 1.04 (34 %) | 0.73 to 0.98 (57 %) | 0.75 to 0.97 (70 %) |
| Launch, 100 nT | 1.16 | 0.47 to 1.71 (8 %) | 0.69 to 1.60 (12 %) | 0.76 to 1.51 (13 %) | 0.87 to 1.45 (20 %) |
| First day, 50 nT | 0.83 | 0.63 to 1.02 (44 %) | 0.68 to 0.97 (60 %) | 0.71 to 0.95 (79 %) | 0.74 to 0.92 (94 %) |
| First day, 100 nT | 0.73 | 0.36 to 1.02 (46 %) | 0.48 to 0.95 (63 %) | 0.52 to 0.90 (82 %) | 0.58 to 0.88 (95 %) |

One year is therefore enough for the skill of the first day. It is not enough for the launch forecasts. An earlier plan
had expected that one year could also answer whether the skill at launch is above that of the past average. The table
shows that seven of ten such tests would leave this question open.

The difference between versions 2.1 and 2 is so small that this test will hardly ever decide it. In 2023 to 2026 it was
0.2 points of ranked skill at launch.

The number of CMEs can also be much smaller than in the last years. In the quiet years 2016 to 2020 only 6 to 27 CMEs a
year met the conditions. The Sun has a period of about eleven years, and its activity will fall again.

## When the test is read

Whoever looks at a growing sample again and again will sooner or later see a difference that is only chance. Each
question therefore has one date.

| Date | Question | Main number |
|---|---|---|
| 1 January 2028 | Do the odds of the first day have skill? Do they expect the right number of storms? | ranked skill of the first day; the two ratios of the first day |
| when 450 launch forecasts are complete, at the latest on 1 January 2032 | Do the odds at launch have skill? Do they expect the right number of storms? | ranked skill at launch; the two ratios at launch |
| the same date | Which version is better at launch? | differences of the ranked skill between the three versions, and between version 2.1 and the regression |

The number 450 corresponds to three years with the activity of 2023 to 2026. All other numbers that the program prints
are additional information. They do not decide anything.

The operator of the service may run the program at any time to see whether the record is complete. Such a look must be
called an interim look wherever its numbers are shown.

Around the date of an evaluation the last windows have no outcome yet, because SYM-H is published some weeks later. The
evaluation is then made as soon as these values are there.

The test gives the numbers for a decision about the service. It does not make this decision.

## What will not be changed

- the three parameter files, the rules of this page and the levels of the storms
- the period and the recipe of the two comparison methods
- the start on 1 January 2027 and the dates of the evaluation
- the program `next_test.jl`, except for errors; every such change must be described with its reason and with its effect
  on the numbers

The service may use refitted weights from January 2027 on. They do not enter this test. The option `--parameters` of the
program scores such a file beside the three versions. The column `model` of the record shows when the service changed its
file. All announced odds after this time belong to the new weights.

A new version of the model needs its own test with its own starting date.

## How to run the test

Copy the folder `log` of the service first, and work with the copy. These commands compute the test at the beginning of
2028. They start in the root of the repository, and `README.md` explains the variable and the downloads.

```sh
export STORM_ODDS_HOME="$HOME/storm_odds_data"
julia --project=. research/cme_storm_odds/odds.jl fetch 2028-01-01 --refresh
julia --project=. research/cme_storm_odds/next_test.jl 2027-01-01 2028-01-01 LOG_FOLDER NEW_FOLDER
```

`LOG_FOLDER` is the copy. The program prints the results and writes them to `NEW_FOLDER`.

| File | Content |
|---|---|
| `scores.csv` | storms, expected storms, their ratio and the skill of every method for each time of issue, with the intervals |
| `differences.csv` | differences of the ranked skill between the versions, and between version 2.1 and the regression |
| `replay.csv`, `controls.csv` | the odds of every window by the three versions and by the two simple methods |
| `run.toml` | the period, and what the reader has to know about the record, such as the number of damaged lines |
| `inputs.sha256`, `record.sha256`, `frozen.sha256` | checksums of all files that were read |

## Changes since the registration

**2 January 2027.** No window of the test had an outcome at this time, because SYM-H of January was not published yet.

1. The Python program `next_test.py` was replaced by `next_test.jl`, because the whole package is now written in Julia. Both
   programs were run on three made-up records. The first one covers June 2015 and holds 108 windows. The second one is a copy of
   it with a gap of 30 hours, 47 damaged lines, a day without recorded states, an outlook that was issued twice, and a list of
   simulations that could not be read when the month began. The third one covers June to November 2026. It holds 792 windows
   and no measured states, so that the archives had to supply them. The two programs chose the same windows and counted the
   same damaged lines. In the first two records the odds of all methods agreed to eight decimal places. In the third one they
   differed by at most 0.002 percentage points. All printed scores and intervals were the same. Commit `e58aa95` of this
   repository still holds the Python program.
2. The two simple methods are now fixed numbers in `comparison.toml`. The first program would have computed them again at each
   evaluation, from the files of that day. The sources correct old values from time to time, so the comparison could have
   changed after the first results. The fixed numbers are those that the first program gave with the files of 24 December 2026.
3. An outlook that is issued exactly when a window opens does not count as the one before the opening. The rules above said so
   from the beginning, but the first program counted it. The two times would have to agree to the millisecond.
