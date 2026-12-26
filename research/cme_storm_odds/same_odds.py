"""Does the served Julia program give the same odds as the Python programs of this folder?

usage: python same_odds.py [--parameters FILE] [--module CMEStormOdds.jl]

Both programs read the same parameter files: the three versions of this folder, and FILE if it is given. Both get 800
windows from all years, 200 of each kind. For every window they get the measured state, the Dst of the last month and all
entries of the catalogue for the CMEs of these days, also the entries that were published after the time of issue. Each
program then has to find the entries that count, the chance to reach the Earth, the arrival and the odds on its own.

The Julia program refuses impossible cone values, such as a half angle of 999 degrees. This program refuses them here as
well. Julia is started with the name in the environment variable JULIA, or as "julia". The module is by default
src/cme_storm_odds/CMEStormOdds.jl of the package. The exit status is 0 if all odds agree to one millionth.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from fit import load_tables
from model import LIMITS, read_parameters
from settings import HERE, RAW, RESULTS, VERSIONS
from sources import Measurements, date, month_start, read_catalogue
from tables import Builder, Rows

DEPTHS = np.array([30, 50, 75, 100, 150, 200, 300.])


def milliseconds(t):
    """A time in milliseconds since the beginning of 2000, as text for the Julia program."""
    return "nothing" if t != t else str(round(t * 3.6e6))


def text(values):
    return " ".join(repr(float(x)) for x in values)


def write_window(file, builder, every, t, opens, closes, own, state):
    """One window with its state, the hourly Dst of the last month, and all entries of the CMEs around its issue."""
    southward = state["electric"] / state["speed"] * 1e3
    values = (-state["dst"], state["field"], state["speed"], southward, state["ions"], state["yearly_field"],
              state["storm_share"])
    print("window", *map(milliseconds, (t, opens, closes)), own, text(values), file=file)
    first = np.floor(t) - 700
    print("dst", milliseconds(first), text(builder.m.hourly["dst"].between(first, t)), file=file)
    for start, name in every.order:
        if not t - 150 <= start <= t + 24:
            continue
        print("cme", name, milliseconds(start), file=file)
        for c in every.cmes[name].cones:
            print("cone", milliseconds(c.known), c.speed, c.latitude, c.longitude, c.half_angle, milliseconds(c.time21),
                  int(c.marked), int(c.shock_front), max(c.number, 0), c.version, file=file)
        for r in every.cmes[name].runs:
            print("run", milliseconds(r.known), milliseconds(r.arrival), int(r.glancing), file=file)


def write_windows(path, number=200, seed=5):
    """Writes the windows for the Julia program and returns the same windows for this one."""
    tables = load_tables(("random", "catalogue", "realtime", "daily"))
    last = date(max(T["closes"].max() for T in tables.values()))
    until = month_start(last.year + last.month // 12, last.month % 12 + 1)
    builder = Builder(read_catalogue(RAW, until, strict=True), Measurements(RAW, until))
    every, rows, choice = read_catalogue(RAW, until), Rows(), np.random.default_rng(seed)
    with open(path, "w") as file:
        for T in tables.values():
            for i in choice.choice(T.n, number, replace=False):
                # Julia counts whole milliseconds.
                t, opens, closes = (round(T[k][i] * 3.6e6) / 3.6e6 for k in ("t", "opens", "closes"))
                own = str(T["id"][i]) if "id" in T.w else None
                state = builder.state(t)
                rows.add(builder.window(t, opens, closes, own, state))
                write_window(file, builder, every, t, opens, closes, own, state)
    return rows.windows()


def largest_difference(parameters, module, windows, T):
    """The largest difference of the odds at seven depths, and what the Julia program printed."""
    out = RESULTS / "same_odds_julia.txt"
    call = [os.environ.get("JULIA", "julia"), "--startup-file=no", HERE / "same_odds.jl", module, parameters, windows, out]
    done = subprocess.run([str(x) for x in call], capture_output=True, text=True, timeout=900)
    if done.returncode:
        sys.exit(f"Julia ended with an error:\n{done.stderr[-2000:]}")
    M, p, _ = read_parameters(parameters)
    M.limits = LIMITS                                         # the served program bends the field for every version
    return np.abs(np.loadtxt(out) - M.odds(p, M.numbers(T), DEPTHS)).max(), done.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--module", type=Path, default=HERE.parents[1] / "src/cme_storm_odds/CMEStormOdds.jl")
    options = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    windows = RESULTS / "same_odds_windows.txt"
    T = write_windows(windows)
    print(f"{T.n} windows with {len(T.c['row'])} CMEs; largest difference of the odds at {len(DEPTHS)} depths:")
    worst = 0.
    for path in [*sorted(VERSIONS.glob("*.toml")), *([options.parameters] if options.parameters else [])]:
        difference, message = largest_difference(path, options.module, windows, T)
        worst = max(worst, difference)
        print(f"  {path.name:<28}{difference:9.1e}   {message}", flush=True)
    print("the odds agree" if worst < 1e-6 else "THE ODDS DIFFER")
    sys.exit(int(worst >= 1e-6))


if __name__ == "__main__":
    main()
