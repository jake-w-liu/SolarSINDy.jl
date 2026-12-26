"""Writes the record that the storm service would have kept in a past period, so that next_test.py can be tried on it.

usage: python rehearsal.py --from DATE --until DATE [--step HOURS]

Both dates are the first day of a month. For every half hour (or every step of HOURS) the program takes the entries of the
catalogue that had been filed by then and computes the outlook with version 2.1. The files of the record have the form of the
service and go to the folder rehearsal/log below the folder of the settings. Columns that next_test.py does not read stay
empty.

The result is no test of the forecast. The parameters have seen these months, and the catalogue is that of today. It lacks
entries that were withdrawn, and the marks of some analyses were set later.
"""
import argparse
import csv
import hashlib
import json
import sys

import numpy as np

from model import LIMITS, read_parameters
from next_test import HEADER, LISTS, LOGGED, STATES, catalogue_of, simulations_down, start_of
from settings import HOME, RAW, VERSIONS
from sources import Damaged, Measurements, date, hours, read_months, run_known
from tables import Builder, Rows, arrival_by_speed, end_date, expected_arrival


def filed_entries(first, until):
    """The entries of both lists: list, time from which it was public, launch of its CME, short name, content."""
    for kind in LISTS:
        for part in read_months(RAW, kind, first - 31 * 24, until):
            for e in part:
                if kind == "analyses":
                    known, names = hours(e["submissionTime"]), [e["associatedCMEID"]]
                else:
                    known, names = run_known(e["modelCompletionTime"]), [x.get("CMEID") for x in e["cmeInputs"] or []]
                starts = [start_of(name) for name in names if name]
                if starts:
                    yield kind, known, max(starts), hashlib.sha256(json.dumps(e).encode()).hexdigest()[:16], e


def windows_of_outlook(builder, t):
    """The windows of an outlook: three days, and one for every CME that points to the Earth and is not over."""
    windows = [(f"day {k + 1}", t + 24 * k, t + 24 * k + 24) for k in range(3)]
    for cme, cone in builder.catalogue.under_way(t):
        run = cme.run(t)
        simulated = run.arrival if run else np.nan
        if cone.margin >= 0 or np.isfinite(simulated):
            arrival = float(expected_arrival(arrival_by_speed(cone), simulated))
            if arrival + 36 > t:
                opens = max(t, arrival - 12)
                windows.append((cme.name, opens, max(arrival + 36, opens + 24)))
    return windows


def outlook(builder, M, p, t, state):
    """The odds of all windows of the outlook that is issued at the time t."""
    windows, cmes, rows = windows_of_outlook(builder, t), builder.cmes(t), Rows()
    for name, opens, closes in windows:
        rows.add(builder.window(t, opens, closes, name, state, cmes))
    T = rows.windows()
    T.w["no_simulations"] = np.full(T.n, simulations_down(builder.catalogue, t))
    return windows, M.odds(p, M.numbers(T), LOGGED)


def text_of(t):
    return date(t).isoformat(timespec="milliseconds")


def numbers_of(state):
    """The state in the order and the units of the record, with six digits. A missing value stays empty."""
    values = (-state["dst"], state["field"], state["speed"], state["electric"] / state["speed"] * 1e3, state["ions"],
              state["yearly_field"], state["storm_share"])
    return ["" if np.isnan(v) else f"{v:.6g}" for v in values]


def add_lines(path, header, lines):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        csv.writer(f).writerows([header, *lines] if new else lines)


def write_record(folder, first, until, step, measurements):
    """Writes the record of the outlooks from `first` to `until` and returns their number."""
    entries, builder = list(filed_entries(first, until)), Builder(None, measurements)
    M, p, _ = read_parameters(VERSIONS / "model_version2.1.toml")
    M.limits, last, times = LIMITS, {}, np.arange(first, until, step)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("catalogue_????-??.jsonl", "outlooks_????-??.csv", "outlook_states_????-??.csv"):
        for old in folder.glob(name):
            old.unlink()
    for t in times:
        oldest = 24 * (t // 24 - 9)                          # the service asks for the last nine days
        held = {(kind, name): e for kind, known, start, name, e in entries if known <= t and start >= oldest}
        path = folder / f"catalogue_{date(t):%Y-%m}.jsonl"
        anew = not path.exists()
        if anew:
            last = {}                                        # the first answer of a month is written in full
        with open(path, "a") as f:
            for kind in LISTS:
                if anew and not any(k == kind for k, _ in held):
                    print(json.dumps(dict(asked=text_of(t), list=kind, empty=True)), file=f)
            for kind, name in sorted(set(held) ^ set(last)):
                line = dict(asked=text_of(t), list=kind, id=name)
                print(json.dumps(line | (dict(entry=held[kind, name]) if (kind, name) in held else {})), file=f)
        last = held
        builder.catalogue = catalogue_of(*([e for (kind, _), e in held.items() if kind == k] for k in LISTS), t)
        state, month = builder.state(t), f"{date(t):%Y-%m}"
        add_lines(folder / f"outlooks_{month}.csv", HEADER,
                  [[text_of(t), name, text_of(opens), text_of(closes), *(f"{x:.4f}" for x in odds), "", "", "", "ok", "", "", "", ""]
                   for (name, opens, closes), odds in zip(*outlook(builder, M, p, t, state))])
        add_lines(folder / f"outlook_states_{month}.csv", STATES, [[text_of(t), "", *numbers_of(state)]])
    return len(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="first", type=end_date, required=True)
    parser.add_argument("--until", type=end_date, required=True)
    parser.add_argument("--step", type=float, default=.5)
    options = parser.parse_args()
    folder = HOME / "rehearsal/log"
    try:
        number = write_record(folder, options.first, options.until, options.step, Measurements(RAW, options.until, repaired=True))
    except (Damaged, FileNotFoundError) as e:
        sys.exit(f"rehearsal.py stops: {e}")
    print(f"{number} outlooks written to {folder}")


if __name__ == "__main__":
    main()
