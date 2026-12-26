"""The yearly refit in one command: new data, tables, fit, checks and a recommendation. It never replaces the served file.

usage: python refit.py --until DATE [--served FILE] [--no-download] [--keep-errors]

DATE is the first day of a month. All windows that end before it take part. Choose it so that the slowest source is
complete: the hourly values of the OMNI set appear about a month late. FILE is the parameter file in use; by default
deploy/cme_storm_odds/model_live.toml of the package. The new file is results/refit_DATE.toml, or
results/refused_DATE.toml if a check fails.

The known errors of the data that settings.py describes are removed first. --keep-errors leaves them in, as in the served
fit. The checks then ask five questions. Are the data sound? Did the search find the smallest loss? Do the parameters stay
near those in use? Do the odds obey the rules that every forecast must obey? And how good is this recipe in the last year
when it has not seen that year? The exit status is 0 if the new file can be used and 1 if it was refused.
"""
import argparse
import itertools
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from fetch import fetch
from fit import errors_and_distance, first_fit, fit, load_tables, write
from model import Model, read_parameters
from score import AT, DEPTHS, ISSUES, Blocks, errors, gain, shares, skill
from settings import FIRST_MONTH, HERE, RESULTS, TURNED_FIELD, VERSIONS
from sources import NAN, Damaged, date, hours, months
from tables import AU, OF_CME, WINDOW, Windows, build, end_date, fading_storm, save_tables

DEPLOYED = HERE.parents[1] / "deploy/cme_storm_odds/model_live.toml"
YEAR = 365 * 24.

# ---------------------------------------------------------------- limits of the checks
# They leave room around what occurred in the years 2010 to 2026 and in the yearly fits for 2023 to 2026. These values
# are given in brackets.
CORRELATION = .8                  # hourly SYM-H against Dst, for every year (0.88 to 0.99)
SLOPE = .7, 1.15                  # the same (0.80 to 0.99)
LEVEL = 10.                       # nT, mean difference of the two (-5 to 5)
MEDIANS = dict(                   # medians of a year
    field=(2.5, 9.),              # nT (3.6 to 6.1)
    speed=(320., 560.),           # km/s (362 to 466)
    ions=(-1.3, 1.5),             # logarithm of the flux (-0.74 to 0.52)
)
MISSING = .1                      # share of the windows of a year without an input (at most 0.036)
CATALOGUE_FROM = "2010-06-01"     # since then every month has a CME with an analysis (at least 1, in September 2018)
BUSY_MONTH = 10                   # a month with more CMEs than this has some with a simulation (at least 2)
FEWER_CMES = .15                  # CMEs of the last year as a share of those of the year before (at least 0.24, in 2018)
TRAVEL = .75, 1.35                # speed times simulated travel time, as a share of the distance of the Earth (0.86 to 1.20)
HALF_ANGLE = 12., 38.             # degrees, median of a year (18 to 32)
TURN = 40.                        # degrees; beyond it the direction of the real-time field counts as wrong (see README.md)
LASTING_TURN = 20.                # degrees, the same for the median of 27 days (at most 15)
AGREEMENT = .5                    # below it the direction counts as wrong as well
USUAL_AGREEMENT = .85             # median of the agreement in a year (0.92 to 0.95)
NEAR_MINIMUM = .1                 # standard errors (at most 0.001)
STEP = 4.                         # standard errors from the parameters in use (at most 2.3 from one year to the next)
FALL = .03                        # fall of the odds when a measured value rises (0.018, for the wind speed while the field
#                                   points north)
WORSE = .5                        # percentage points of the ranked skill


# ---------------------------------------------------------------- 1. data
def indices_agree(m, until):
    """Hourly means of SYM-H against Dst. Both measure the same storms, so that a wrong sign or unit shows at once."""
    first = hours(FIRST_MONTH)
    symh = np.nanmean(m.symh.between(first, until).reshape(-1, 60), 1)
    dst = m.hourly["dst"].between(first, until)
    year = np.array([date(first + 24 * day).year for day in range(len(symh) // 24)]).repeat(24)
    rows = []
    for y in np.unique(year):
        k = (year == y) & np.isfinite(dst) & np.isfinite(symh)
        rows.append((np.corrcoef(dst[k], symh[k])[0, 1], np.polyfit(dst[k], symh[k], 1)[0], np.mean(symh[k] - dst[k]), y))
    bad = [int(y) for r, s, level, y in rows if not (r >= CORRELATION and SLOPE[0] <= s <= SLOPE[1] and abs(level) <= LEVEL)]
    r, s, level, _ = np.array(rows).T
    text = (f"correlation {r.min():.2f} to {r.max():.2f}, slope {s.min():.2f} to {s.max():.2f}, "
            f"difference of the levels {level.min():.1f} to {level.max():.1f} nT")
    yield not bad, f"SYM-H and Dst agree in every year ({text})" if not bad else f"SYM-H and Dst do not agree in {bad} ({text})"


def years_before(until):
    """Begin and end of the last year before `until` and of all years before it since December 2010, the newest first."""
    end = until
    while end == until or end - YEAR >= hours("2010-12-01") - 24 * 5:
        yield end - YEAR, end
        end -= YEAR


def inputs_are_usual(tables, until):
    """Medians and gaps of the inputs in the windows of every year, the outcomes, and the number of CMEs."""
    lost = sum(int(np.isnan(T["depth"]).sum()) for T in tables.values())
    yield not lost, "every window has an outcome" if not lost else (
        f"{lost} windows have no outcome, because the source has no SYM-H for them yet. Start again in some weeks")
    T, gaps, medians = tables["random"], [], {name: [] for name in MEDIANS}
    for begin, end in years_before(until):
        year = T.take((T["opens"] >= begin) & (T["opens"] < end))
        for name, found in medians.items():
            known = year[name][np.isfinite(year[name])]
            found.append(np.median(known) if len(known) else NAN)
        gaps += [(np.isnan(year[name]).mean(), name, f"{date(begin):%Y-%m} to {date(end - 1):%Y-%m}")
                 for name in WINDOW if name not in ("depth", "storm_share")]
    # The smallest and the largest median are NAN if one year has no value at all. The comparison then fails, as it should.
    span = {name: (np.min(found), np.max(found)) for name, found in medians.items()}
    text = ", ".join(f"{name} {span[name][0]:.1f} to {span[name][1]:.1f} (allowed {a} to {b})" for name, (a, b) in MEDIANS.items())
    yield all(a <= span[name][0] and span[name][1] <= b for name, (a, b) in MEDIANS.items()), "medians of every year: " + text
    share, name, period = max(gaps)
    yield share <= MISSING, (f"missing inputs: at most {100 * share:.1f} % of the windows of a year ({name}, {period}; "
                             f"allowed {100 * MISSING:.0f} %)")
    start = np.unique(tables["daily"].c["start"])
    now = ((start >= until - YEAR) & (start < until)).sum()
    before = ((start >= until - 2 * YEAR) & (start < until - YEAR)).sum()
    yield now >= FEWER_CMES * before, (f"CMEs near the Earth or on their way to it in the daily windows: {now} in the last "
                                       f"year, {before} in the year before (allowed: a fall to {100 * FEWER_CMES:.0f} %)")


def catalogue_has_no_gap(catalogue, until):
    """Looks for months without an analysis, and for busy months without a simulation.

    The source sends an empty answer for a month without entries. A source that has lost its entries, or that ended some
    months ago, sends the same answer.
    """
    cmes, simulated = Counter(), Counter()
    for c in catalogue.cmes.values():
        if c.cones:
            month = f"{date(c.start):%Y-%m}"
            cmes[month] += 1
            simulated[month] += bool(c.runs)
    every = [f"{year}-{month:02d}" for year, month in months(hours(CATALOGUE_FROM), until)]
    empty = [m for m in every if not cmes[m]]
    alone = [m for m in every if cmes[m] > BUSY_MONTH and not simulated[m]]
    text = f"the catalogue has a CME with an analysis in {len(every) - len(empty)} of {len(every)} months"
    if empty:
        text += f"; it has NONE in {', '.join(empty)}"
    if alone:
        text += f"; it has CMEs but NO SIMULATION in {', '.join(alone)}"
    yield not empty and not alone, text


def catalogue_is_usual(catalogue, until):
    """Speeds and widths of the CMEs in every year.

    A CME travels a little slower or faster than at its start. Its speed times the simulated travel time therefore gives
    about the distance of the Earth. A speed in another unit does not.
    """
    cmes = [c for c in catalogue.cmes.values() if c.cones]
    start = np.array([c.start for c in cmes])
    width = np.array([c.cones[-1].half_angle for c in cmes])
    arrival = np.array([c.runs[-1].arrival if c.runs else NAN for c in cmes])
    way = np.array([c.cones[-1].speed for c in cmes]) * (arrival - start) * 3600 / AU
    shares_of_way, widths, bad = [], [], []
    for begin, end in years_before(until):
        k = (start >= begin) & (start < end)
        simulated = k & np.isfinite(way)
        if simulated.sum() >= 30:
            shares_of_way.append(np.median(way[simulated]))
            widths.append(np.median(width[k]))
            if not (TRAVEL[0] <= shares_of_way[-1] <= TRAVEL[1] and HALF_ANGLE[0] <= widths[-1] <= HALF_ANGLE[1]):
                bad.append(f"{date(begin):%Y-%m} to {date(end - 1):%Y-%m}")
    text = (f"speed times simulated travel time {min(shares_of_way):.2f} to {max(shares_of_way):.2f} of the distance of the "
            f"Earth (allowed {TRAVEL[0]} to {TRAVEL[1]}), median half angle {min(widths):.0f} to {max(widths):.0f} degrees "
            f"(allowed {HALF_ANGLE[0]:.0f} to {HALF_ANGLE[1]:.0f}); years with at least 30 simulated arrivals")
    yield not bad, f"CMEs of the catalogue: {text}" + (f"; WRONG in {', '.join(bad)}" if bad else "")


def direction_of_field(m, first, until):
    """Compares the direction of the real-time field across the line from the Sun to the Earth with the OMNI set.

    Returns for every day the turn in degrees and the agreement of the directions, which is 1 at best. Both come from the
    hours of three days, the day itself in the middle.
    """
    n = round((until - first) / 24)
    real = m.ace["bz"].between(first, until) + 1j * m.ace["by"].between(first, until)
    # The OMNI set gives its values for the front of the Earth's magnetic field, which the solar wind reaches later.
    parts = []
    for name in ("bz", "by"):
        x = m.five[name].between(first + .75, until + .75)
        x = np.concatenate([x, np.full(12 * 24 * n - len(x), NAN)]).reshape(-1, 12)
        parts.append(np.where(np.isfinite(x).any(1), np.nansum(x, 1) / np.maximum(np.isfinite(x).sum(1), 1), NAN))
    omni = parts[0] + 1j * parts[1]
    known = np.isfinite(real) & np.isfinite(omni)
    real, omni = np.where(known, real, 0), np.where(known, omni, 0)

    def three_days(x):
        return np.convolve(x.reshape(n, 24).sum(1), np.ones(3), "same")

    common, size = three_days(real * omni.conj()), np.sqrt(three_days(abs(real) ** 2) * three_days(abs(omni) ** 2))
    good = (three_days(known) >= 18) & (size > 0)
    return np.where(good, np.degrees(np.angle(common)), NAN), np.where(good, abs(common) / np.maximum(size, 1e-9), NAN)


def field_has_right_direction(m, until):
    """Looks for days of the last year with a wrong direction of the real-time field that are not listed yet."""
    first = until - YEAR
    turn, agreement = direction_of_field(m, first, until)
    day = first + 24 * np.arange(len(turn))
    listed = np.zeros(len(day), bool)
    for a, b in TURNED_FIELD:
        listed |= (day >= hours(a) - 24) & (day <= hours(b) + 24)
    lasting = pd.Series(np.where(listed, NAN, turn)).rolling(27, center=True, min_periods=9).median().to_numpy()
    wrong = ((abs(turn) > TURN) | (abs(lasting) > LASTING_TURN) | (agreement < AGREEMENT)) & ~listed
    usual = np.nanmedian(agreement)
    text = (f"direction of the real-time field in the last year: agreement with the OMNI set {usual:.2f} in the median; "
            f"{np.isnan(turn).sum()} days could not be compared")
    if wrong.any():
        i = np.flatnonzero(wrong)
        periods = ", ".join(f"{date(day[k[0]] - 24):%Y-%m-%d} to {date(day[k[-1]] + 24):%Y-%m-%d} (turn "
                            f"{np.nanmedian(turn[k]):.0f} degrees, agreement {np.nanmedian(agreement[k]):.2f})"
                            for k in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1))
        text += (f". It was wrong in these periods, which contain one more day before and after: {periods}. "
                 "Enter them in TURNED_FIELD of settings.py and start again")
    yield usual >= USUAL_AGREEMENT and not wrong.any(), text


# ---------------------------------------------------------------- 4. rules
# A fast CME with a simulated arrival six hours after the opening of the window.
STRONG = dict(arrival_speed=6., arrival_run=6., speed=1500., margin=30., longitude=0., half_angle=60., run=1., hit=1.,
              glancing=0., start=-40., age=40., own=0.)


def situations(values, cme=None):
    """Windows that are made up of the given values. Every other value is an ordinary one. `cme` is added to each window."""
    n = len(next(iter(values.values())))
    usual = dict(t=0., opens=0., closes=24., depth=NAN, season=0., recurrence=10., dst=15., storm_share=.03, yearly_field=6.,
                 field=5., speed=420., southward=0., ions=-.6)
    w = {name: np.broadcast_to(np.asarray(values.get(name, x), float), n) for name, x in usual.items()}
    w["electric"] = w["speed"] * w.pop("southward") * 1e-3
    storm = zip(w["dst"], w["electric"], w["opens"] - w["t"], w["closes"] - w["opens"])
    w["in_progress"] = np.array([fading_storm(*x) for x in storm])
    c = {name: np.full(n, cme[name]) if cme else np.zeros(0) for name in OF_CME}
    return Windows(w, {"row": np.arange(n if cme else 0), **c})


def one_more_cme(T):
    """The windows T, each with the CME STRONG in addition."""
    c = {"row": np.concatenate([T.c["row"], np.arange(T.n)])}
    for name, x in STRONG.items():
        since = T["opens"] if name in ("arrival_speed", "arrival_run", "start") else 0
        c[name] = np.concatenate([T.c[name], since + np.full(T.n, x)])
    return Windows(T.w, c)


def largest_falls(odds):
    """The largest fall of the odds of the first day when one measured value rises, over 27 or 36 situations each."""
    steps = dict(field=np.arange(1., 61), speed=np.arange(250., 1201, 25), southward=np.arange(0., 41),
                 dst=np.arange(-20., 401, 10))
    base = dict(field=(3., 10., 20., 40.), speed=(300., 450., 700.), southward=(0., 2., 10.), dst=(0., 50., 150.))
    falls = {}
    for name, x in steps.items():
        others = [k for k in base if k != name]
        combinations = np.array(list(itertools.product(*(base[k] for k in others))))
        values = dict(zip(others, combinations.repeat(len(x), 0).T), **{name: np.tile(x, len(combinations))})
        found = [odds(situations(values, cme)).reshape(len(combinations), len(x), -1) for cme in (None, STRONG)]
        falls[name] = max((np.maximum.accumulate(p, 1) - p).max() for p in found)
    return falls


def odds_obey_rules(M, p, tables, until):
    def odds(T):
        return M.odds(p, M.numbers(T), DEPTHS)

    T = tables["random"]
    T = T.take(T["opens"] >= until - YEAR)
    now = odds(T)
    good = (np.diff(now, axis=1) <= 0).all(1) & (now >= 0).all(1) & (now <= 1).all(1)
    yield good.all(), f"odds between 0 and 1 that fall with the depth: in {good.sum()} of {T.n} windows of the last year"
    change = (odds(Windows(dict(T.w, closes=T["closes"] + 6), T.c)) - now).min()
    yield change > -1e-4, f"change of the odds when the window is six hours longer: {100 * change:.2f} points or more; a fall is wrong"
    change = (odds(one_more_cme(T)) - now).min()
    yield change >= -1e-12, f"change of the odds when one more CME is on file: {100 * change:.2f} points or more; a fall is wrong"
    falls = largest_falls(odds)
    text = ", ".join(f"{name} {100 * x:.1f} points" for name, x in falls.items())
    yield max(falls.values()) <= FALL, (f"largest fall of the odds of the first day when a measured value rises: {text} "
                                        f"(allowed {100 * FALL:.0f})")


# ---------------------------------------------------------------- 5. the last year
def last_year(M, tables, until, used, blind):
    """How good is the recipe in the last year, with the parameters `blind` that have not seen it?

    The reference is the share of storms before that year. Prints one line for each group of windows. Returns the mean of
    the ranked skills, and by how much it is above that of the parameters `used`, each with its 95 % interval.
    """
    begin, parts, opens = until - YEAR, [], []
    print("  skill of the recipe without this year in percent (the ranked one with its 95 % interval), and storms\n"
          + " " * 40 + "50 nT  100 nT  ranked                 observed and expected at 50 nT, at 100 nT")
    for kind in ("realtime", "daily"):
        T = tables[kind].take(tables[kind]["opens"] >= begin)
        reference, storm, d = shares(tables[kind], T, begin), (T["depth"][:, None] > DEPTHS) * 1., M.numbers(T)
        methods = M.odds(blind, d, DEPTHS), M.odds(used, d, DEPTHS), reference
        for issue in ISSUES[kind]:
            k = T["issue"] == issue
            blocks = Blocks(T["opens"][k])
            e = {depth: [errors(p[k], storm[k], depth) for p in methods] for depth in (50, 100, "ranked")}
            s = {depth: skill(blocks, own, ref) for depth, (own, _, ref) in e.items()}
            counts = [f"{storm[k][:, AT[y]].sum():.0f} and {methods[0][k][:, AT[y]].sum():.0f}" for y in (50, 100)]
            name = f"{kind}, {issue} ({k.sum()} windows)"
            print(f"  {name:<36}{s[50][0]:7.1f}{s[100][0]:8.1f}{'%8.1f [%5.1f, %5.1f]' % s['ranked']}     {', '.join(counts)}")
            # every group counts equally in the mean
            parts.append(np.array(e["ranked"]) / e["ranked"][2].sum())
            opens.append(T["opens"][k])
    own, other, ref = np.concatenate(parts, 1)
    blocks = Blocks(np.concatenate(opens))
    return skill(blocks, own, ref), gain(blocks, own, other, ref)


def seen_until(note):
    """End of the windows of a fit, from the note in its parameter file. Without one the file may have seen everything."""
    found = re.search(r"windows of \S+ to (\d{4}-\d\d)", note)
    return hours(f"{np.datetime64(found[1]) + np.timedelta64(1, 'M')}-01") if found else np.inf


# ---------------------------------------------------------------- the whole refit
class Judge:
    """Prints the result of every check and collects the reasons against the new file."""

    def __init__(self):
        self.problems = []

    def __call__(self, results):
        for good, text in results:
            print(f"  {'passed' if good else 'FAILED'}: {text}", flush=True)
            if not good:
                self.problems.append(text)


def refit(until, served, download=True, repaired=True):
    """Returns the reasons against the new file. An empty list means that it can be used."""
    judge, name = Judge(), f"{date(until):%Y-%m-%d}"
    M, old, content = read_parameters(served)
    if M.version != "2.1":
        return [f"{served} belongs to version {M.version} of the model, but this refit makes version 2.1"]
    seen = seen_until(content["note"])
    if until < seen < np.inf:
        return [f"the parameters in use come from the windows before {date(seen):%Y-%m-%d}. A refit up to {name} would know "
                "less than they do. Choose a later date"]
    print(f"parameters in use: {served.name} ({content['note']})\n1. Data")
    if download:
        failed = fetch(hours(FIRST_MONTH), until, daily=repaired)
        if failed:
            return [f"{len(failed)} files could not be downloaded, the first one is {failed[0]}"]
    try:
        tables, builder = build(until, repaired=repaired)
    except (Damaged, FileNotFoundError) as e:
        return [str(e)]
    save_tables(tables, until, builder.cut, repaired)
    judge(indices_agree(builder.m, until))
    judge(inputs_are_usual(tables, until))
    tables = load_tables(tuple(tables), until, repaired)      # in single precision, as in every other fit
    training = {kind: tables[kind] for kind in ("random", "catalogue", "realtime")}
    judge(catalogue_has_no_gap(builder.catalogue, until))
    judge(catalogue_is_usual(builder.catalogue, until))
    if repaired:
        judge(field_has_right_direction(builder.m, until))

    print("2. Fit")
    first = first_fit(M, training)
    new, data = fit(M, training, until, first)
    se, distance = errors_and_distance(M, new, data)
    judge([(distance <= NEAR_MINIMUM, f"{len(data.length)} windows with {len(data.row)} CMEs; distance to the smallest loss "
                                      f"{distance:.4f} standard errors")])

    print("3. Parameters")
    step = np.divide(new - old, se, np.zeros(M.length), where=se > 0)
    i = np.abs(step).argmax()
    judge([(abs(step[i]) <= STEP, f"largest step from the parameters in use: {abs(step[i]):.1f} standard errors "
                                  f"({M.names()[i]}: {old[i]:.3f} to {new[i]:.3f}; allowed {STEP:.0f})")])

    print("4. Rules")
    judge(odds_obey_rules(M, new, tables, until))

    print(f"5. The year before {name}")
    blind = fit(M, training, until - YEAR, first)[0]
    own, better = last_year(M, tables, until, old, blind)
    judge([(own[0] > 0, "mean ranked skill of the recipe in this year, which it has not seen: %.1f [%.1f, %.1f] percent; it must "
                        "be better than the share of storms of the past, which has 0 percent" % own)])
    text = ("mean ranked skill of the recipe without this year minus that of the parameters in use: "
            "%+.1f [%.1f, %.1f] points" % better)
    if seen <= until - YEAR + 24:                             # a leap year is one day longer than YEAR
        judge([(better[0] > -WORSE or better[2] >= 0, text)])
    else:
        print(f"  not judged: {text}. The parameters in use have seen a part of this year, which favours them.")

    recent = [tables[kind].take(tables[kind]["opens"] >= until - YEAR) for kind in ("realtime", "daily")]
    change = np.abs(np.concatenate([M.odds(new, M.numbers(T), DEPTHS) - M.odds(old, M.numbers(T), DEPTHS) for T in recent]))
    for depth in (50, 100):
        x = 100 * change[:, AT[depth]]
        print(f"  with the new file the odds of this year for {depth} nT change by {x.mean():.1f} points in the mean and "
              f"by {x.max():.1f} at most")
    path = RESULTS / f"{'refused' if judge.problems else 'refit'}_{name}.toml"
    write(path, training, new, until, repaired)
    same = np.array_equal(new, read_parameters(path)[1])
    judge([(same, f"the file {path} holds {'the' if same else 'OTHER'} parameters of this fit")])
    return judge.problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", type=end_date, required=True)
    parser.add_argument("--served", type=Path, default=DEPLOYED if DEPLOYED.exists() else VERSIONS / "model_version2.1.toml")
    parser.add_argument("--no-download", action="store_true", help="use the files that are there")
    parser.add_argument("--keep-errors", action="store_true", help="keep the known errors of the data, as in the served fit")
    options, begun = parser.parse_args(), time.time()
    problems = refit(options.until, options.served, not options.no_download, not options.keep_errors)
    print(f"finished after {(time.time() - begun) / 60:.1f} min\n")
    if problems:
        print("RECOMMENDATION: keep the parameters in use. The new ones are refused:")
        print("\n".join("  - " + x for x in problems))
        older = RESULTS / f"refit_{date(options.until):%Y-%m-%d}.toml"
        if older.exists():
            print(f"The file {older} was made by an earlier run. It is not the result of this one.")
        sys.exit(1)
    print("RECOMMENDATION: the new file can be used. First run same_odds.py with it, so that the served program is tested "
          "with the same file.\nKeep the old file. The open test of NEXT_TEST.md goes on with the old files.")


if __name__ == "__main__":
    main()
