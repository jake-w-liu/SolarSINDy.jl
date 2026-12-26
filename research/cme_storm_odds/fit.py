"""Fits version 2.1 of the model to the tables and writes its parameter file.

usage: python fit.py [--until DATE] [--out FILE] [--repaired] [--compare FILE]

Only windows that end before DATE take part (default: 2026-12-01, the date of the served parameters). FILE is by default
results/model_DATE.toml in the folder of the settings. The search for the smallest loss belongs to the recipe: it stops a
little before the exact minimum, so that another path would give slightly different numbers (see README.md). With
--repaired the tables without the known errors of the data are used, and the default name is model_DATE_repaired.toml.
--compare prints how far the numbers of the new file are from those of another parameter file.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from model import WEIGHT, Model, join, read_parameters, write_parameters
from settings import CHOICES_END, PERIODS, RAW, RESULTS
from sources import date, hours, month_start, read_years
from sources import join as join_series
from tables import Windows, end_date, folder_of, yearly_field


def load_tables(kinds=tuple(WEIGHT), until=0., repaired=False):
    """The tables that tables.py has written, without the windows that have no outcome.

    They must hold every window that ends before `until`.
    """
    folder, option = folder_of(repaired), " --repaired" if repaired else ""
    try:
        with np.load(folder / "random.npz") as z:
            end = float(z["until"])
    except FileNotFoundError:
        sys.exit(f"There are no tables in {folder}. Run tables.py{option} first.")
    if end < until:
        sys.exit(f"The tables end on {date(end):%Y-%m-%d}. Run tables.py{option} --until {date(until):%Y-%m-%d} first.")
    tables = {kind: Windows.load(folder / f"{kind}.npz") for kind in kinds}
    return {kind: T.take(np.isfinite(T["depth"])) for kind, T in tables.items()}


def training(M, tables, end):
    """All windows that end before `end`, in the form of the fit."""
    return join([M.numbers(T.take(T["closes"] < end), WEIGHT[kind]) for kind, T in tables.items()])


def first_fit(M, tables):
    """The fit to the windows before 2023, from which every other fit starts.

    Its curvature gives the directions of all later searches. Returns the parameters and these directions.
    """
    d = training(M, tables, hours(CHOICES_END))
    D = M.directions(M.curvature(M.minimise(d, M.start()), d))
    return M.minimise(d, M.minimise(d, M.start(), D), D), D


def fit(M, tables, until, first=None):
    """Parameters for the windows that end before `until`, and these windows in the form of the fit."""
    p, D = first or first_fit(M, tables)
    d = training(M, tables, until)
    return M.minimise(d, p, D), d


def errors_and_distance(M, p, d):
    """Standard error of every parameter, and the distance to the exact minimum of the loss in these units."""
    H, se = M.curvature(p, d), np.zeros(M.length)
    se[M.free] = np.sqrt(np.diag(np.linalg.inv(H)))
    step = np.linalg.solve(H, M.loss(p, d)[1][M.free])
    return se, np.abs(step / se[M.free]).max()


def ranges(tables, until):
    """The range of every state input that holds 99.9 percent of the windows of the fit."""
    inputs = dict(
        dst=lambda T: -T["dst"],
        yearly_field=lambda T: T["yearly_field"],
        field=lambda T: T["field"],
        wind_speed=lambda T: T["speed"],
        southward=lambda T: T["electric"] / T["speed"] * 1e3,
        ions=lambda T: T["ions"],
    )
    used = [T.take(T["closes"] < until) for T in tables.values()]
    return {k: np.nanpercentile(np.concatenate([f(T) for T in used]), [.05, 99.95]) for k, f in inputs.items()}


def field_at(t):
    """Yearly field at the time t, from the hourly files."""
    first = date(t).year - 2
    parts = read_years(RAW, "omni_hourly", first, date(t - 1).year)
    return yearly_field(join_series(parts, month_start(first, 1), 1)["field"], t)


def write(path, tables, p, until, repaired=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    note = f"version 2.1, windows of 2010-03 to {date(until - 1):%Y-%m}" + (", repaired data" if repaired else "")
    write_parameters(path, p, note, field_at(until), ranges(tables, until))


def numbers_of(content, prefix=""):
    """All numbers of a parameter file by their names."""
    out = {}
    for name, x in content.items():
        if isinstance(x, dict):
            out |= numbers_of(x, f"{prefix}{name}.")
        elif not isinstance(x, str):
            out |= {f"{prefix}{name}[{i}]": float(v) for i, v in enumerate(np.ravel(x))}
    return out


def compare(path, other):
    """Prints the largest relative difference between the numbers of two parameter files."""
    new, old = (numbers_of(read_parameters(p)[2]) for p in (path, other))
    if new.keys() != old.keys():
        sys.exit(f"{other} holds other numbers than {path}: {sorted(new.keys() ^ old.keys())}")
    apart = {k: abs(new[k] - x) / max(abs(x), abs(new[k]), 1e-300) for k, x in old.items()}
    worst = max(apart, key=apart.get)
    print(f"largest relative difference to the {len(old)} numbers of {other.name}: {apart[worst]:.1e} ({worst})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", type=end_date, default=hours(PERIODS[-1][1]))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repaired", action="store_true", help="use the tables without the known errors of the data")
    parser.add_argument("--compare", type=Path, metavar="FILE")
    options, begun = parser.parse_args(), time.time()
    until, repaired = options.until, options.repaired
    M, tables = Model("2.1"), load_tables(until=until, repaired=repaired)
    p, d = fit(M, tables, until)
    path = options.out or RESULTS / f"model_{date(until):%Y-%m-%d}{'_repaired' if repaired else ''}.toml"
    write(path, tables, p, until, repaired)
    distance = errors_and_distance(M, p, d)[1]
    print(f"{len(d.length)} windows with {len(d.row)} CMEs, loss {M.loss(p, d)[0]:.3f}")
    print(f"distance to the exact minimum: at most {distance:.4f} standard errors of a parameter")
    print(f"written to {path} in {time.time() - begun:.0f} s")
    if options.compare:
        compare(path, options.compare)


if __name__ == "__main__":
    main()
