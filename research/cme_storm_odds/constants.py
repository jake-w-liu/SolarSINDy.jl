"""Repeats the numbers of settings.py that were fitted once, on the CMEs before 2023, and that are frozen since then.

usage: python constants.py              needs the two additional lists of "python fetch.py --constants" and the tables

Travel time, shift of the simulated arrival, reach and spread are computed again and printed beside the frozen values.
Four other numbers were set by hand: the weight of the simulated arrival, and the softness and the two shifts of the
window. For them the program shows how the fit to the windows before 2023 changes when one of them is moved.
"""
import bisect
import math
import sys

import numpy as np

from fit import load_tables, training
from model import Model, logistic
from score import logistic_fit
from settings import ARRIVAL, CHOICES_END, FIRST_MONTH, RAW, REACH, SPREAD
from sources import NAN, Damaged, hours, read_catalogue, read_icme, read_months
from tables import arrival_by_speed, expected_arrival, first_on_file

END = hours(CHOICES_END)
LAST_LIST = hours("2023-02-01")        # simulations of the last CMEs of 2022 were filed in January 2023


def newest_versions(kind):
    """The newest version of every entry of a list, by name."""
    newest = {}
    for part in read_months(RAW, kind, hours(FIRST_MONTH), LAST_LIST):
        for e in part:
            old = newest.get(e["activityID"], e)
            if (e["versionId"] or 0) >= (old["versionId"] or 0):
                newest[e["activityID"]] = e
    return newest


def shocks_at_earth():
    """For every CME the times of the shocks at the Earth to which its catalogue entry is linked."""
    # a later version of a shock sometimes names another spacecraft, therefore only the newest one counts
    shocks = {name: hours(e["eventTime"]) for name, e in newest_versions("shocks").items() if e["location"] == "Earth"}
    return {name: [shocks[x["activityID"]] for x in e["linkedEvents"] or [] if x["activityID"] in shocks]
            for name, e in newest_versions("cmes").items()}


def geometry(cone):
    """The first two inputs of the reach."""
    m = min(max(cone.margin, -40), 40) / 20
    return m, max(m, 0)


def collect(catalogue, linked, listed):
    """The rows from which the numbers are fitted, for the CMEs before 2023.

    travel   speed, hours from 21.5 solar radii to the shock, shock minus simulated arrival
    reach    inputs of the reach at the first forecast, and whether the CME disturbed the Earth
    waiting  the same with the first cone alone
    spread   time of the disturbance, arrival from the speed, simulated arrival
    """
    rows = dict(travel=[], reach=[], waiting=[], spread=[])
    seen = [x for x, _ in listed]
    for cme in catalogue.cmes.values():
        if cme.start >= END or not cme.cones:
            continue
        shocks = linked[cme.name]
        i = bisect.bisect_left(seen, cme.start - 1)
        near = [disturbance for x, disturbance in listed[i:i + 4] if abs(x - cme.start) < 1]
        disturbed = bool(shocks or near)

        t = first_on_file(cme)
        cone, run = cme.cone(t) or cme.cones[0], cme.run(t)
        simulated = run.arrival if run else NAN
        hit = math.isfinite(simulated)
        later = [x for x in shocks if x > cme.start + 10]
        if later:
            rows["travel"].append((cone.speed, min(later) - cone.time21, min(later) - simulated))
        if cme.start >= hours("2012-01-01") and cone.margin >= -60:
            rows["reach"].append((*geometry(cone), hit, run is not None and not hit, hit and run.glancing,
                                  math.log(cone.speed / 600), disturbed))
        first = min(shocks or near or [0])
        in_range = cme.start + 10 < first < cme.start + 160 and (cone.margin >= -40 or hit)
        if cme.start >= hours("2010-03-01") and in_range:
            rows["spread"].append((first, arrival_by_speed(cone), simulated))
        cone = cme.cones[0]
        if cme.start >= hours("2012-01-01") and cone.margin >= -60:
            rows["waiting"].append((*geometry(cone), math.log(max(cone.speed, 50) / 600), disturbed))
    return {name: np.array(x, float) for name, x in rows.items()}


def compare(name, found, frozen, digits):
    found = np.round(found, digits)
    same = np.array_equal(found, np.array(frozen, float))
    verdict = "equal to the frozen values" if same else f"BUT the frozen values are {list(frozen)}"
    print(f"  {name:<52}{found.tolist()}, {verdict}")


def logit_weights(rows):
    """Constant and weights of a logistic regression with a small penalty. The last column of `rows` is the outcome."""
    X, y = rows[:, :-1], rows[:, -1]
    p = logistic_fit(X, y)(X)
    return np.linalg.lstsq(np.c_[np.ones(len(X)), X], np.log(p / (1 - p)), rcond=None)[0]


def travel_time(rows):
    speed, travel, error = rows.T
    k = (travel > 5) & (travel < 160)
    exponent, constant = np.polyfit(np.log(speed[k] / 600), np.log(travel[k]), 1)
    print(f"Travel time: {k.sum()} CMEs before 2023 that the catalogue links to a shock at the Earth, 5 to 160 h after "
          "they were at 21.5 solar radii")
    compare("log(hours at 600 km/s), exponent", [constant, exponent],
            [ARRIVAL["log_transit_600"], ARRIVAL["transit_exponent"]], 3)
    error = error[k & np.isfinite(error)]
    print(f"Shift: {len(error)} of these CMEs had a simulated arrival at the first forecast")
    compare("mean of shock minus simulated arrival, hours", [error.mean()], [ARRIVAL["simulation_shift"]], 1)


def reach(rows, waiting):
    print(f"Reach: {len(rows)} CMEs of 2012 to 2022 whose cone misses the Earth by less than 60 degrees; "
          f"{int(rows[:, -1].sum())} disturbed the Earth")
    compare("weights with the state at the first forecast", logit_weights(rows), REACH["standard"], 2)
    print(f"Reach by the first cone alone: {len(waiting)} CMEs, {int(waiting[:, -1].sum())} disturbed the Earth")
    compare("weights without a simulation", logit_weights(waiting), REACH["waiting"], 2)


def spread(rows):
    disturbance, by_speed, simulated = rows.T
    error, has_run = disturbance - expected_arrival(by_speed, simulated), np.isfinite(simulated)
    print("Spread: hours from the expected arrival to the disturbance; quantiles 5, 16, 50, 84, 95 %")
    for name, k in (("with_simulation", has_run), ("without_simulation", ~has_run)):
        s = SPREAD[name]
        frozen = [s["range90"][0], s["range68"][0], s["centre"], s["range68"][1], s["range90"][1]]
        compare(f"{name.replace('_', ' ')}, {k.sum()} CMEs", np.percentile(error[k], [5, 16, 50, 84, 95]), frozen, 1)

    def mean_error(weight):
        mixed = weight * (simulated + ARRIVAL["simulation_shift"]) + (1 - weight) * by_speed
        return np.abs(mixed - disturbance)[has_run].mean()

    weights = np.arange(0, 1.01, .05)
    best = weights[np.argmin([mean_error(w) for w in weights])]
    some = ", ".join(f"{mean_error(w):.1f} h with {w:.2f}" for w in (0, .35, .5, ARRIVAL["simulation_weight"], .8, 1))
    print(f"Weight of the simulated arrival, set by hand: mean absolute error of the {has_run.sum()} arrivals {some}; "
          f"smallest with {best:.2f}")


def numbers_set_by_hand():
    M, frozen = Model("2.1"), dict(ARRIVAL)
    tables = {kind: T.take(T["closes"] < END) for kind, T in load_tables().items()}

    def loss(**change):
        ARRIVAL.update(frozen, **change)
        data = training(M, tables, END)
        p = M.minimise(data, M.start())
        p = M.minimise(data, p, M.directions(M.curvature(p, data)))
        ARRIVAL.update(frozen)
        return M.loss(p, data)[0]

    print("Numbers set by hand: change of the loss of the fit to the windows before 2023 when one of them is moved.\n"
          "A negative number means a better fit. A change of 2 is the usual limit of a 95 % interval.")
    base = loss()
    moved = dict(simulation_weight=(.5, .8), softness=(6.5, 10.5, 12.5), opening_shift=(5., 15., 20.), end_shift=(2., 10., 14.))
    for name, values in moved.items():
        changes = ", ".join(f"{v}: {loss(**{name: v}) - base:+.1f}" for v in values)
        print(f"  {name:<18} frozen {frozen[name]:<5} {changes}")


def main():
    try:
        catalogue, linked = read_catalogue(RAW, LAST_LIST), shocks_at_earth()
        listed = read_icme(RAW / "icme/icmetable2.htm")
    except (Damaged, FileNotFoundError) as e:
        sys.exit(f"constants.py stops: {e}")
    rows = collect(catalogue, linked, listed)
    travel_time(rows["travel"])
    reach(rows["reach"], rows["waiting"])
    spread(rows["spread"])
    numbers_set_by_hand()


if __name__ == "__main__":
    main()
