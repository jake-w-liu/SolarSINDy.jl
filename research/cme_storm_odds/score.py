"""Scores of the three versions of the model and of two simple methods, for launches from 2023 on.

usage: python score.py [--all] [--repaired]

Every year is forecast with parameters that were fitted to the windows that ended before that year. Only version 1 is used
as it was delivered, with one fit before 2023. Without --all the scores are those of the table in README.md. They cover the
real-time events up to 30 June 2026, the 199 catalogue events of events_2023_2026.txt, and the daily windows up to the end of
the tables. With --all every launch up to the end of the tables counts. With --repaired the tables without the known errors
of the data are used, for the fits and for the forecasts.

Skill is the part of the squared error, in percent, that a method saves against a constant: the share of storms in the
windows of the same kind and time of issue before 2023. The ranked skill sums the squared errors at the seven depths of
DEPTHS. The 95 % intervals come from 4,000 draws of whole blocks of 27 days, because windows of one rotation share storms.
"""
import argparse

import numpy as np

from fit import first_fit, fit, load_tables
from model import Model, logistic, read_parameters
from settings import CHOICES_END, HERE, RESULTS, VERSIONS
from sources import date, hours
from tables import expected_arrival

DEPTHS = np.array([30, 50, 75, 100, 150, 200, 300.])      # nT
AT = {50: 1, 100: 3, 200: 5}                              # places of the most used depths in DEPTHS
EVENT_ISSUES = ("launch", "day before", "opening")
ISSUES = dict(realtime=EVENT_ISSUES, catalogue=EVENT_ISSUES, daily=("day 1", "day 2", "day 3"))
TABLE_END = "2026-06-30T21:46"                            # last launch of the real-time events in the table of README.md
CLASSES = (0, .05, .1, .2, .3, .4, .5, 1.)                # limits of the classes of odds in the last table


# ---------------------------------------------------------------- the two simple methods
def regression_inputs(T):
    """Seventeen inputs of a plain logistic regression.

    They are the measured state, the season, the length of the window, and the number and highest speed of the CMEs that
    are due.
    """
    c, row = T.c, T.c["row"]
    arrival = expected_arrival(c["arrival_speed"], c["arrival_run"])
    due = ((c["margin"] >= 0) | (c["hit"] > 0)) & (arrival >= T["opens"][row] - 12) & (arrival <= T["closes"][row] + 6)
    number, fastest = np.bincount(row[due], minlength=T.n), np.zeros(T.n)
    np.maximum.at(fastest, row[due], c["speed"][due])

    def known(name, usual):
        return np.nan_to_num(T[name], nan=usual)

    memory = np.exp(-(T["opens"] - T["t"]) / 24)
    field, speed = np.log(np.maximum(known("field", 5.), 1)), known("speed", 420.)
    electric, ions = known("electric", 0.), np.clip(known("ions", -.6), -1.3, 4)
    return np.stack([
        np.log(np.maximum(known("in_progress", 15.), 10)), field, speed, electric, ions, known("dst", 15.),
        np.log(known("storm_share", .03) + .005), T["season"], np.log(T["closes"] - T["opens"]),
        memory, memory * field, memory * speed, memory * electric,
        np.minimum(number, 4), number > 0, np.where(number > 0, np.log(np.maximum(fastest, 200) / 600), 0),
        (number > 0) * ions], 1)


def logistic_fit(X, storm):
    """Logistic regression with a small penalty of the weights. Returns the function that gives the odds.

    Newton steps are halved until the likelihood grows.
    """
    centre, scale = X.mean(0), X.std(0) + 1e-9
    A = np.c_[np.ones(len(X)), (X - centre) / scale]
    share = np.clip(storm.mean(), 1e-5, .9)
    b = np.zeros(A.shape[1])
    b[0] = np.log(share / (1 - share))
    R = np.eye(len(b))
    R[0, 0] = 1e-6

    def value(b):
        return (storm * (A @ b) - np.logaddexp(0, A @ b)).sum() - .5 * b @ R @ b

    old = value(b)
    for _ in range(100):
        p = logistic(A @ b)
        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + R, A.T @ (storm - p) - R @ b)
        size = 1.
        while value(b + size * step) < old and size > 1e-6:
            size /= 2
        b = b + size * step
        new = value(b)
        if new - old < 1e-9:
            break
        old = new
    return lambda X: logistic(np.c_[np.ones(len(X)), (X - centre) / scale] @ b)


# Hours from the issue to the opening of the training windows, for every kind of time of issue.
LEADS = {"launch": (18, 100), "day before": (6, 30), "opening": (-1, 6),
         "day 3": (18, 100), "day 2": (6, 30), "day 1": (-1, 6)}


def regression_odds(random, events, until):
    """Odds of a regression that was fitted to the windows at random times before `until`.

    There is one fit for each depth and each class of lead time. `events` maps names to windows; the result has the same
    names.
    """
    T = random.take(random["closes"] < until)
    X, lead = regression_inputs(T), T["opens"] - T["t"]
    inputs = {name: regression_inputs(E) for name, E in events.items()}
    odds = {name: np.empty((E.n, len(DEPTHS))) for name, E in events.items()}
    for first, end in set(LEADS.values()):
        rows = (lead >= first) & (lead < end)
        fits = [logistic_fit(X[rows], (T["depth"][rows] > y) * 1.) for y in DEPTHS]
        for name, E in events.items():
            mine = np.array([LEADS[issue] == (first, end) for issue in E["issue"]], bool)
            if mine.any():
                odds[name][mine] = np.stack([f(inputs[name][mine]) for f in fits], 1)
    return odds


def shares(T, events, until):
    """Share of storms in the windows of T with the same time of issue that ended before `until`, for each of `events`."""
    old, out = T["closes"] < until, np.empty((events.n, len(DEPTHS)))
    for issue in np.unique(events["issue"]):
        out[events["issue"] == issue] = (T["depth"][old & (T["issue"] == issue), None] > DEPTHS).mean(0)
    return out


# ---------------------------------------------------------------- odds of all methods
def january(year):
    return hours(f"{year}-01-01")


def year_of_issue(T):
    return np.array([date(t).year for t in T["t"]])


def all_odds(tables, first_year=2023):
    """Odds of all methods for the windows that were issued from `first_year` on.

    Returns for each kind the windows, the odds of the reference and the odds by the name of the method.
    """
    kinds = tuple(ISSUES)
    training = {kind: tables[kind] for kind in ("random", "catalogue", "realtime")}
    new = {kind: tables[kind].take(year_of_issue(tables[kind]) >= first_year) for kind in kinds}
    methods = ("version 1", "version 2", "version 2.1", "regression", "past average")
    odds = {kind: {name: np.empty((new[kind].n, len(DEPTHS))) for name in methods} for kind in kinds}
    M, p, _ = read_parameters(VERSIONS / "model_version1.toml")
    for kind in kinds:
        odds[kind]["version 1"] = M.odds(p, M.numbers(new[kind]), DEPTHS)

    models = {"version " + v: Model(v) for v in ("2", "2.1")}
    first = {name: first_fit(M, training) for name, M in models.items()}
    for year in range(first_year, max(year_of_issue(new[kind]).max() for kind in kinds) + 1):
        rows = {kind: year_of_issue(new[kind]) == year for kind in kinds}
        now = {kind: new[kind].take(rows[kind]) for kind in kinds}
        for name, M in models.items():
            p = first[name][0]
            if january(year) > hours(CHOICES_END):
                p, _ = fit(M, training, january(year), first[name])
            for kind in kinds:
                odds[kind][name][rows[kind]] = M.odds(p, M.numbers(now[kind]), DEPTHS)
        regression = regression_odds(tables["random"], now, january(year))
        for kind in kinds:
            odds[kind]["regression"][rows[kind]] = regression[kind]
            odds[kind]["past average"][rows[kind]] = shares(tables[kind], now[kind], january(year))
    return {kind: (new[kind], shares(tables[kind], new[kind], january(first_year)), odds[kind]) for kind in kinds}


# ---------------------------------------------------------------- scores
class Blocks:
    """Draws whole blocks of 27 days with replacement and sums a quantity of the windows over them."""

    def __init__(self, opens, draws=4000, seed=20261223):
        blocks, self.block = np.unique((opens // 648).astype(int), return_inverse=True)
        self.n = len(blocks)
        self.draws = np.random.default_rng(seed).multinomial(self.n, np.ones(self.n) / self.n, draws).astype(float)

    def __call__(self, x):
        return self.draws @ np.bincount(self.block, x, self.n)


def interval(x):
    return tuple(np.nanpercentile(x, [2.5, 97.5]))


def errors(p, storm, depth):
    """Squared error of the odds of every window at one depth, or its sum over all depths for "ranked"."""
    if depth == "ranked":
        return ((p - storm) ** 2).sum(1)
    return (p[:, AT[depth]] - storm[:, AT[depth]]) ** 2


def skill(blocks, e, reference):
    """Part of the reference error that a method with the errors e saves, in percent, with its 95 % interval."""
    return 100 * (1 - e.sum() / reference.sum()), *interval(100 * (1 - blocks(e) / blocks(reference)))


def gain(blocks, e, other, reference):
    """How much more of the reference error the errors e save than the errors `other`, in percentage points."""
    drawn = 100 * (blocks(other) - blocks(e)) / blocks(reference)
    return 100 * (other.sum() - e.sum()) / reference.sum(), *interval(drawn)


def table(title, T, reference, odds, rows, best="version 2.1"):
    """Prints one table and returns its numbers: (method, depth) -> skill with its interval."""
    storm, blocks, out = (T["depth"][rows, None] > DEPTHS) * 1., Blocks(T["opens"][rows]), {}
    observed = ", ".join(str(int(storm[:, i].sum())) for i in AT.values())
    print(f"\n{title}: {rows.sum()} windows; deeper than 50, 100 and 200 nT: {observed}")
    heads = [f"{x} (2.1 better by)" for x in ("skill at 50 nT", "skill at 100 nT", "ranked skill")]
    print(" " * 14 + "  expected number of storms   " + "".join(f"{x:<48}" for x in heads))
    for name, p in odds.items():
        line = f"{name:<14}  " + "".join(f"{p[rows][:, i].sum():8.1f}" for i in AT.values()) + "    "
        for depth in (50, 100, "ranked"):
            e, ref, own = (errors(x[rows], storm, depth) for x in (p, reference, odds[best]))
            out[name, depth] = skill(blocks, e, ref)
            better = "" if name == best else " (%5.1f [%5.1f, %5.1f])" % gain(blocks, own, e, ref)
            line += "%5.1f [%5.1f, %5.1f]" % out[name, depth] + f"{better:<27}"
        print(line)
    return out


def what_followed(odds, depth, level=100):
    """Prints how often a storm followed, for classes of odds. Returns the numbers of forecasts and of storms."""
    print(f"\nall launch forecasts of version 2.1 by their odds for a storm of {level} nT\n"
          "  odds           forecasts   mean odds   storms that followed")
    place, out = np.digitize(odds, CLASSES[1:-1]), []
    for i, (a, b) in enumerate(zip(CLASSES, CLASSES[1:])):
        k = place == i
        n, storms = k.sum(), (depth[k] > level).sum()
        out.append((n, storms))
        if n:
            print(f"  {100 * a:3.0f} to {100 * b:3.0f} %   {n:6d}      {100 * odds[k].mean():5.1f} %      {storms:4d} ({100 * storms / n:.0f} %)")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="score every launch up to the end of the tables")
    parser.add_argument("--repaired", action="store_true", help="use the tables without the known errors of the data")
    options = parser.parse_args()
    every = options.all
    results = all_odds(load_tables(("random", "catalogue", "realtime", "daily"), repaired=options.repaired))
    listed = (HERE / "events_2023_2026.txt").read_text().split()
    saved, launch = {}, []
    for kind, name in dict(realtime="real-time events", catalogue="catalogue events", daily="daily windows").items():
        T, reference, odds = results[kind]
        rows = np.ones(T.n, bool)
        if kind == "realtime" and not every:
            rows = T["start"] <= hours(TABLE_END)
        if kind == "catalogue" and not every:
            rows = np.isin(T["id"], listed)
        for issue in ISSUES[kind]:
            table(f"{name}, {issue}", T, reference, odds, rows & (T["issue"] == issue))
        k = rows & (T["issue"] == "launch")
        launch.append([odds["version 2.1"][k][:, AT[100]], T["depth"][k]])
        columns = dict(odds, reference=reference, **{k: T[k] for k in ("depth", "opens", "t", "issue")})
        saved |= {f"{kind}|{k}": v for k, v in columns.items()}
    what_followed(*np.concatenate(launch, 1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"odds_by_year{'_repaired' if options.repaired else ''}.npz"
    np.savez_compressed(path, **saved)
    print(f"\nodds of every window: {path}")


if __name__ == "__main__":
    main()
