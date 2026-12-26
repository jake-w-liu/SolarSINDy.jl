"""Computes the next honest test from the record of the storm service. NEXT_TEST.md holds its rules.

usage: python next_test.py --service FOLDER --until DATE [--from DATE] [--parameters FILE]

FOLDER is the data folder of the service. The record lies in its subfolder log: catalogue_YYYY-MM.jsonl holds every change of
the CME catalogue, outlooks_YYYY-MM.csv the numbers of every outlook, and outlook_states_YYYY-MM.csv the measured state behind
them. Both dates are the first day of a month. The test counts CMEs that were launched from the first date on (2027-01-01
without --from) and windows that end before DATE.

The outcome comes from the public files, and so do the values that the record does not hold. "fetch.py --daily --until DATE"
must therefore run first, and tables.py for the comparison methods. FILE is a refitted parameter file that is scored beside
the three versions; it does not belong to the test.
"""
import argparse
import bisect
import csv
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from fit import load_tables
from model import LIMITS, read_parameters
from score import AT, DEPTHS, ISSUES, Blocks, errors, gain, interval, regression_odds, shares, skill
from settings import PERIODS, RAW, RESULTS, VERSIONS
from sources import NAN, Catalogue, Damaged, Measurements, date, hours
from tables import Builder, Rows, end_date

TEST_START = "2027-01-01"                      # first launch that counts
TRAINING_END = PERIODS[-1][1]                  # the comparison methods know the windows before this date
LOGGED = (50, 100, 200, 300)                   # depths of the odds in the log of the service, nT
HEADER = ["issued", "window", "opens", "closes", "odds_50", "odds_100", "odds_200", "odds_300", "low_nt", "median_nt",
          "high_nt", "catalogue", "speed_km_s", "degrees_inside_cone", "chance_to_reach", "arrival"]
STATES = ["issued", "model", "dst", "field", "wind_speed", "southward", "ions", "yearly_field", "storm_share"]
VALID = 3.                                     # hours for which an outlook is valid


# ---------------------------------------------------------------- the log of the outlooks
class Row(NamedTuple):
    """One window of an outlook as the service announced it."""
    opens: float
    closes: float
    odds: list


class Outlook(NamedTuple):
    issued: float
    status: str                                # state of the CME catalogue: ok, quiet, stale, partial or unavailable
    windows: dict                              # name of the window ("day 1" or the name of a CME) -> Row


def months_of(folder, name):
    """The files of the record with this name, in the order of their months."""
    files = sorted(folder.glob(name))
    if not files:
        sys.exit(f"next_test.py stops: there is no file {name} in {folder}")
    return files


def read_outlooks(folder):
    """All outlooks in the order of their issue, and the number of lines that cannot be read."""
    outlooks, unreadable = {}, 0
    for path in months_of(folder, "outlooks_????-??.csv"):
        with open(path, newline="") as f:
            lines = csv.reader(f)
            if next(lines, None) != HEADER:
                sys.exit(f"next_test.py stops: {path} does not begin with the known names of the columns")
            for x in lines:
                try:
                    issued, name, opens, closes = hours(x[0]), x[1], hours(x[2]), hours(x[3])
                    odds, status, complete = [float(v) for v in x[4:8]], x[11], len(x) == len(HEADER)
                except (ValueError, IndexError):
                    complete = False
                if complete:
                    outlooks.setdefault(issued, Outlook(issued, status, {})).windows[name] = Row(opens, closes, odds)
                else:
                    unreadable += 1            # for example the last line before the computer stopped
    return [outlooks[t] for t in sorted(outlooks)], unreadable


def read_states(folder):
    """The measured state behind each outlook, by the time of issue, and the number of lines that cannot be read.

    The names and the units are those of Builder.state. A value that the service did not have is NAN.
    """
    states, unreadable = {}, 0
    for path in sorted(folder.glob("outlook_states_????-??.csv")):
        with open(path, newline="") as f:
            lines = csv.reader(f)
            if next(lines, None) != STATES:
                sys.exit(f"next_test.py stops: {path} does not begin with the known names of the columns")
            for x in lines:
                try:
                    issued = hours(x[0])
                    dst, field, speed, south, ions, yearly, share = (float(v) if v else NAN for v in x[2:])
                except (ValueError, IndexError):
                    unreadable += 1
                    continue
                states[issued] = dict(dst=-dst, field=field, speed=speed, electric=speed * south * 1e-3, ions=ions,
                                      yearly_field=yearly, storm_share=share)
    return states, unreadable


# ---------------------------------------------------------------- the record of the catalogue
def start_of(name):
    """First sight of a CME: the time in its name."""
    return hours(name[:19])


def catalogue_of(analyses, simulations, seen=math.inf):
    """The catalogue of these entries, with the limits of the served program for the cone values."""
    names = {e["associatedCMEID"] for e in analyses}
    names |= {x.get("CMEID") or x.get("cmeid") for e in simulations for x in e["cmeInputs"] or []}
    return Catalogue({n: start_of(n) for n in names if n}, analyses, simulations, strict=True, seen=seen)


LISTS = ("analyses", "simulations")
SECOND = "_60"                                 # ending of the names of the two lists of the second search


def cmes_of(entry):
    """Names of the CMEs of an entry of either list."""
    if "associatedCMEID" in entry:
        return [entry["associatedCMEID"]]
    return [name for x in entry["cmeInputs"] or [] if (name := x.get("CMEID") or x.get("cmeid"))]


class Record:
    """The lists of the catalogue at any time, from the changes that the service has written.

    An entry counts from the time at which the service saw it first. An entry that the catalogue changes disappears and a new
    one takes its place. The service asks for the CMEs of nine days. When this answer lacks something that it should hold,
    the service asks for 60 days as well.
    """

    def __init__(self, folder):
        self.changes = {kind + ending: {} for ending in ("", SECOND) for kind in LISTS}
        self.unreadable, self.remarks = 0, []
        for path in months_of(folder, "catalogue_????-??.jsonl"):
            self.read_month(path)

    def read_month(self, path):
        begun, before = {}, {kind for kind, entries in self.changes.items() if entries}
        start = None                                           # time of the first line of the month
        for line in path.read_text().splitlines():
            try:
                x = json.loads(line)
                t, kind, entries = hours(x["asked"]), x["list"], self.changes[x["list"]]
                start = t if start is None else start
                if kind not in begun:
                    # The first answer of a month is written in full for each list. What it does not repeat is not on file
                    # any more.
                    begun[kind] = t
                    for changes in entries.values():
                        changes.append((t, None))
                if x.get("empty"):
                    continue
                name, entry = x["id"], x.get("entry")
                if entry is not None and catalogue_of(*(([entry], []) if kind.startswith("analyses") else ([], [entry]))).left_out:
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                self.unreadable += 1
                continue
            entries.setdefault(name, []).append((t, entry))
        for kind in LISTS:
            if kind not in begun or begun[kind] > start:       # the service could not read this list when the month began
                until = f"until {date(begun[kind]):%Y-%m-%d %H:%M}" if kind in begun else "in the whole month"
                known = "the entries of the month before are used" if kind in before else "its entries are unknown"
                self.remarks.append(f"{path.name}: the list of {kind} could not be read {until}; {known}")

    def held(self, kind, t):
        """The entries of one list that were on file at the time t, by their names in the record."""
        out = {}
        for name, changes in self.changes[kind].items():
            i = bisect.bisect_right(changes, t, key=lambda x: x[0]) - 1
            if i >= 0 and changes[i][1] is not None:
                out[name] = changes[i][1]
        return out

    def at(self, t):
        """The catalogue as the service knew it at the time t."""
        near = [self.held(kind, t) for kind in LISTS]
        catalogue = catalogue_of(*(x.values() for x in near), t)
        if not lacks_something(catalogue, *near, t):
            return catalogue
        far = [{name: e for name, e in self.held(kind + SECOND, t).items() if any(start_of(c) >= t - 216 for c in cmes_of(e))}
               for kind in LISTS]                              # CMEs of the last nine days that the second search brought
        return catalogue_of(*((b | a).values() for a, b in zip(near, far)), t)


def lacks_something(catalogue, analyses, simulations, t):
    """Whether the service asked a second time, for 60 days. This is the rule of the served program.

    It did so when the first answer held no CME, and when one of the two lists was empty although the other one shows that it
    should not be.
    """
    if not any(c.cones or c.runs for c in catalogue.cmes.values()):
        return True
    return not analyses or (not simulations and simulations_down(catalogue, t))


def simulations_down(catalogue, t):
    """Whether the list of simulations seems to be down at the time t. This is the rule of the served program.

    Of the CMEs that are one to four days old, one points to the Earth and no simulation has come in since its launch. Or
    there are five of them, and no simulation has come in for four days.
    """
    newest = max((r.known for c in catalogue.cmes.values() for r in c.runs if r.known <= t), default=-math.inf)
    due = [(c.start, c.cone(t)) for c in catalogue.cmes.values() if t - 96 < c.start <= t - 24 and c.cone(t)]
    return any(cone.margin >= 0 and start > newest for start, cone in due) or (len(due) >= 5 and newest <= t - 96)


# ---------------------------------------------------------------- the forecasts that count
class Forecast(NamedTuple):
    kind: str                                  # realtime or daily
    name: str                                  # name of the CME or the date
    issue: str                                 # launch, day before, opening, or day 1 to day 3
    outlook: Outlook
    opens: float
    closes: float
    odds: list                                 # the odds that were announced for this window, or an empty list


def forecasts(outlooks, first, until):
    """Selects the forecasts by the rules of NEXT_TEST.md."""
    times, out, launched, days = [o.issued for o in outlooks], [], set(), set()

    def last(t):
        """The last outlook that was issued at the time t or before."""
        return outlooks[bisect.bisect_right(times, t) - 1]

    for o in outlooks:
        for name, w in o.windows.items():
            if name.startswith("day ") or name in launched or start_of(name) < first:
                continue
            launched.add(name)
            if w.opens > o.issued and w.closes < until:
                before = last(max(w.opens - 12, o.issued))
                out.append(Forecast("realtime", name, "launch", o, w.opens, w.closes, w.odds))
                out.append(Forecast("realtime", name, "day before", before, w.opens, w.closes, []))
                out.append(Forecast("realtime", name, "opening", last(w.opens), w.opens, w.closes, []))
        day = f"{date(o.issued):%Y-%m-%d}"
        if day not in days and o.issued >= first:
            days.add(day)
            out += [Forecast("daily", day, issue, o, w.opens, w.closes, w.odds) for issue in ISSUES["daily"]
                    if (w := o.windows.get(issue)) and w.closes < until]
    return out


def windows_of(chosen, record, measurements, states):
    """The windows of the forecasts, each with everything that was known at its time of issue.

    The measured state is the one that the service recorded. The archives give it for outlooks without a record. They also
    give the mean field of a year and the share of stormy hours if the service did not have them, because both of them
    hardly change from day to day.
    """
    builder, rows, down, known = Builder(None, measurements), Rows(), [], {}
    for f in chosen:
        t = f.outlook.issued
        if t not in known:
            builder.catalogue = record.at(t)
            state = builder.state(t)
            if t in states:
                slow = {k: state[k] for k in ("yearly_field", "storm_share") if math.isnan(states[t][k])}
                state = states[t] | slow
            known[t] = state, builder.cmes(t), simulations_down(builder.catalogue, t)
        state, cmes, no_simulations = known[t]
        own = f.name if f.kind == "realtime" else None
        rows.add(builder.window(t, f.opens, f.closes, own, state, cmes), id=f.name, issue=f.issue)
        down.append(no_simulations)
    T = rows.windows()
    T.w["no_simulations"] = np.array(down)
    return T


# ---------------------------------------------------------------- results
def compare_with_log(T, odds, chosen):
    """How far are the odds that are computed now from those that were announced?"""
    k = np.array([bool(f.odds) for f in chosen])
    announced = np.array([f.odds for f in chosen if f.odds])
    difference = np.abs(announced[:, :2] - odds[k][:, [AT[50], AT[100]]])
    partial = sum(f.outlook.status in ("partial", "unavailable") for f in chosen)
    print(f"\nThe odds of version 2.1 as computed here against the announced ones, for {k.sum()} windows at launch and of days:")
    for i, depth in enumerate(LOGGED[:2]):
        x = 100 * difference[:, i]
        print(f"  {depth:3d} nT: difference {np.median(x):.2f} points in the median, {np.percentile(x, 95):.2f} or less in 95 % of "
              f"the windows, {x.max():.2f} at most")
    print(f"  forecasts for which the catalogue could be read only in part or not at all: {partial} of {len(chosen)}")


def show(title, T, odds, reference, announced):
    """Prints the answers to the three questions for the windows T."""
    storm, blocks = (T["depth"][:, None] > DEPTHS) * 1., Blocks(T["opens"])
    print(f"\n{title}: {T.n} windows in {blocks.n} blocks of 27 days")
    print(" " * 26 + "50 nT: storms, expected, ratio        100 nT: storms, expected, ratio       skill 50 nT          "
          "skill 100 nT         ranked skill")
    at = [AT[50], AT[100]]
    every = {name: p for name, p in odds.items()}
    if announced is not None:
        every = {"as announced": announced} | every
    e = {}
    for name, p in every.items():
        line = f"  {name:<22}"
        for i in at:
            ratio = storm[:, i].sum() / p[:, i].sum()
            line += "%4.0f %7.1f  %4.2f [%4.2f, %4.2f]      " % (storm[:, i].sum(), p[:, i].sum(), ratio,
                                                                 *interval(blocks(storm[:, i]) / blocks(p[:, i])))
        for depth in (50, 100) if name == "as announced" else (50, 100, "ranked"):
            e[name, depth] = errors(p, storm, depth)
            line += "%6.1f [%5.1f, %5.1f]" % skill(blocks, e[name, depth], errors(reference, storm, depth))
        print(line)
    versions = [name for name in odds if name.startswith("version")]
    pairs = [(b, a) for i, a in enumerate(versions) for b in versions[i + 1:]]
    pairs += [("version 2.1", name) for name in odds if name not in versions]
    for a, b in pairs:
        x = gain(blocks, e[a, "ranked"], e[b, "ranked"], errors(reference, storm, "ranked"))
        print(f"  {a} minus {b}, ranked skill: %.1f [%.1f, %.1f] points" % x)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--service", type=Path, required=True)
    parser.add_argument("--from", dest="first", type=end_date, default=hours(TEST_START))
    parser.add_argument("--until", type=end_date, required=True)
    parser.add_argument("--parameters", type=Path, help="a refitted file that is scored beside the three versions")
    options = parser.parse_args()
    log = options.service / "log"
    (outlooks, unreadable), record, (states, lost) = read_outlooks(log), Record(log), read_states(log)
    chosen = forecasts(outlooks, options.first, options.until)
    if not chosen:
        sys.exit("next_test.py stops: the record holds no window that counts")
    print(f"{len(outlooks)} outlooks from {date(outlooks[0].issued):%Y-%m-%d} to {date(outlooks[-1].issued):%Y-%m-%d}; "
          f"lines that cannot be read: {unreadable} of the outlooks, {lost} of the states, {record.unreadable} of the catalogue")
    late = sum(f.issue == "opening" and f.opens - f.outlook.issued > VALID for f in chosen)
    print("\n".join(record.remarks + [f"windows that opened when the last outlook was older than {VALID:.0f} hours: {late}"]))
    try:
        measurements = Measurements(RAW, options.until, repaired=True)
    except (Damaged, FileNotFoundError) as e:
        sys.exit(f"next_test.py stops: {e}")
    T = windows_of(chosen, record, measurements, states)
    tables = load_tables(("random", "realtime", "daily"), hours(TRAINING_END))
    known = sum(f.outlook.issued in states for f in chosen)
    print(f"measured state: from the record of the service for {known} forecasts, from the archives for {len(chosen) - known}")
    unknown = [f"{name} {np.isnan(T[name]).sum()}" for name in ("dst", "field", "speed", "electric", "ions", "yearly_field")]
    done = np.isfinite(T["depth"])
    print(f"{T.n} windows; missing inputs: {', '.join(unknown)}; left out because SYM-H is not published yet: {(~done).sum()}")
    T, chosen = T.take(done), [f for f, good in zip(chosen, done) if good]
    if not chosen:
        sys.exit("next_test.py stops: SYM-H is not published for any of these windows yet")

    odds = {}
    for path in [*sorted(VERSIONS.glob("*.toml")), *([options.parameters] if options.parameters else [])]:
        M, p, _ = read_parameters(path)
        M.limits = LIMITS                                    # the served program bends the field for every version
        name = f"version {M.version}" if path.parent == VERSIONS else path.stem
        odds[name] = M.odds(p, M.numbers(T), DEPTHS)
    odds = dict(sorted(odds.items()))
    kind = np.array([f.kind for f in chosen])
    parts = {k: T.take(kind == k) for k in ISSUES}
    regression = regression_odds(tables["random"], {k: E for k, E in parts.items() if E.n}, hours(TRAINING_END))
    compare_with_log(T, odds["version 2.1"], chosen)
    announced = np.full((T.n, len(DEPTHS)), np.nan)
    for i, f in enumerate(chosen):
        if f.odds:
            announced[i, [AT[50], AT[100], AT[200]]] = f.odds[:3]
    for k in ("realtime", "daily"):
        reference = shares(tables[k], parts[k], hours(TRAINING_END))
        for issue in ISSUES[k]:
            j = parts[k]["issue"] == issue
            rows = np.flatnonzero(kind == k)[j]
            if len(rows):
                mine = {name: p[rows] for name, p in odds.items()} | {"regression": regression[k][j]}
                show(f"{k}, {issue}", parts[k].take(j), mine, reference[j], announced[rows] if chosen[rows[0]].odds else None)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"next_test_{date(options.until):%Y-%m-%d}.npz"
    columns = {name: T[name] for name in ("id", "issue", "t", "opens", "closes", "depth")}
    np.savez_compressed(path, kind=kind, announced=announced, **columns, **odds)
    print(f"\nodds of every window: {path}")


if __name__ == "__main__":
    main()
