"""Builds the tables of forecast windows: every input as it was known at the time of issue, and the outcome.

usage: python tables.py [--until DATE] [--repaired]             DATE is the first day of a month; default: 2026-12-01

The outcome of a window is its depth: the lowest one-minute value of the index SYM-H with the sign changed, in nT.
There are four kinds of windows.
  random      a time of issue in every twelve hours; windows of 24, 36 or 48 hours that open 0, 18, 42 and 66 hours later
  catalogue   CMEs whose cone contains the Earth in the catalogue of today; the window reaches from 6 hours before to
              30 hours after the arrival of the drag model
  realtime    CMEs whose cone contained the Earth, or that reached it in a simulation, on some day after the launch; the
              window reaches from 12 hours before to 36 hours after the arrival that was expected then
  daily       a time of issue in every day; its first, second and third day. These windows serve for scores only and not
              for the fit.
With --repaired the tables do not contain the three known errors of the data that settings.py describes. They are written
to a folder of their own. The other programs use them if they get the same option.
"""
import argparse
import math
import sys
import time

import numpy as np

from settings import ARRIVAL, CHOICES_END, PERIODS, RAW, REPAIRED_TABLES, TABLES, TURNED_FIELD
from sources import NAN, Damaged, Measurements, date, hours, read_catalogue, separation

# columns of a window: the measured state at the time of issue, the window itself, and the values of its CMEs
STATE = ("dst", "storm_share", "yearly_field", "field", "speed", "electric", "ions")
WINDOW = ("t", "opens", "closes", "depth", "season", "recurrence", "in_progress") + STATE
OF_CME = ("arrival_speed", "arrival_run", "speed", "margin", "longitude", "half_angle", "run", "hit", "glancing", "start",
          "age", "own")
MOST_CMES = 20                    # a window keeps at most this number of CMEs; the program that is served keeps all
ROTATION = 27.27 * 24             # rotation of the Sun as seen from the Earth, hours
RS, AU = 695700.0, 1.495978707e8  # radius of the Sun and distance to the Earth, km


class Windows:
    """Windows of one kind.

    `w` holds one array for each column. `c` holds the values of the CMEs of all windows one after another, and
    c["row"] the number of the window to which each of them belongs.
    """

    def __init__(self, w, c):
        self.w, self.c, self.n = w, c, len(w["t"])

    def __getitem__(self, name):
        return self.w[name]

    def take(self, rows):
        """The windows for which `rows` is true."""
        rows = np.asarray(rows, bool)
        keep = rows[self.c["row"]]
        c = {k: v[keep] for k, v in self.c.items()}
        c["row"] = (np.cumsum(rows) - 1)[c["row"]]
        return Windows({k: v[rows] for k, v in self.w.items()}, c)

    def save(self, path, until):
        w = {"w_" + k: v for k, v in self.w.items()}
        c = {"c_" + k: v if k == "row" else v.astype(np.float32) for k, v in self.c.items()}
        np.savez_compressed(path, until=until, **w, **c)

    @staticmethod
    def load(path):
        """Reads a saved table.

        The values of the CMEs are kept in single precision, as in the tables of the served fit. Their times are
        therefore rounded to 1/64 hour.
        """
        with np.load(path) as z:
            w = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
            c = {k[2:]: z[k] if k == "c_row" else z[k].astype(float) for k in z.files if k.startswith("c_")}
        return Windows(w, c)


# ---------------------------------------------------------------- small formulas
def mean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else NAN


def newest_mean(x):
    """Mean of the three newest values that are valid."""
    return mean(x[np.isfinite(x)][-3:])


def otherwise(x, y):
    return x if math.isfinite(x) else y


def arrival_by_speed(cone):
    hours_at_600, exponent = math.exp(ARRIVAL["log_transit_600"]), ARRIVAL["transit_exponent"]
    return cone.time21 + hours_at_600 * (cone.speed / 600) ** exponent


def expected_arrival(by_speed, simulated):
    """Weighted mean of the arrival from the speed and the simulated one. Without a simulation the first one counts."""
    corrected, weight = simulated + ARRIVAL["simulation_shift"], ARRIVAL["simulation_weight"]
    return np.where(np.isfinite(corrected), weight * corrected + (1 - weight) * by_speed, by_speed)


def yearly_field(hourly, t):
    """Mean field strength of the 365 days that end 45 days before t. NaN if half of the hours are missing.

    The delay is needed because the hourly values of the OMNI set appear about a month late.
    """
    x = hourly.between(t - 45 * 24 - 8760, t - 45 * 24)
    return mean(x) if np.isfinite(x).sum() > 4380 else NAN


def drag_hours(speed, wind=400.0, drag=0.2e-7, first=21.5 * RS):
    """Hours from 21.5 solar radii to the Earth in the drag-based model. NaN if the CME needs more than ten days."""
    excess = speed - wind

    def place(t):
        if abs(excess) < 1e-9:
            return first + wind * t
        return first + wind * t + math.copysign(1, excess) / drag * math.log1p(drag * abs(excess) * t)

    early, late = 0., 864000.
    if place(late) < AU:
        return NAN
    for _ in range(80):
        middle = (early + late) / 2
        early, late = (early, middle) if place(middle) > AU else (middle, late)
    return (early + late) / 7200


def fading_storm(dst, electric, lead, length, fade=6.0, step=0.5):
    """Lowest Dst, as a positive number, of a window if the present electric field (mV/m) fades with six hours.

    This is the equation of O'Brien and McPherron (2000) without the pressure of the solar wind.
    """
    d, t, lowest = -dst, 0., math.inf
    for _ in range(round((lead + length) / step) + 1):
        if t >= lead - 1e-9:
            lowest = min(lowest, d)
        e = electric * math.exp(-t / fade)
        source = -4.4 * (e - .49) if e > .49 else 0.
        recovery = 2.4 * math.exp(9.74 / (4.69 + e))
        d += step * (source - d / recovery)
        t += step
    return -lowest


# ---------------------------------------------------------------- one window
class Builder:
    """Makes windows from the catalogue and the measured values. `cut` counts windows with too many CMEs."""

    def __init__(self, catalogue, measurements):
        self.catalogue, self.m, self.cut = catalogue, measurements, 0

    def state(self, t):
        """The measured state that was known at the time t.

        Hourly Dst is known two hours after its stamp. Where the hourly values of ACE are missing, the five-minute
        values of the OMNI set stand in.
        """
        m, five, dst = self.m, self.m.five, self.m.hourly["dst"]
        past = dst.between(t - 24 * 180, t - 24)
        past = past[np.isfinite(past)]
        bz = m.newest_hours("bz", t, 3)
        south = mean(np.maximum(-(bz if np.isfinite(bz).sum() >= 2 else five["bz"].between(t - 3, t)), 0))
        speed = otherwise(newest_mean(m.newest_hours("speed", t, 4)), mean(five["speed"].between(t - 3, t)))
        return dict(
            dst=-mean(dst.between(t - 5, t - 2 + 1e-6)),
            storm_share=float((past < -50).mean()) if len(past) else NAN,
            yearly_field=yearly_field(m.hourly["field"], t),
            field=otherwise(newest_mean(m.newest_hours("bt", t, 4)), mean(five["bt"].between(t - 3, t))),
            speed=speed,
            electric=speed * south * 1e-3,                    # mV/m
            ions=newest_mean(np.log10(np.maximum(m.newest_hours("ions", t, 9), 1e-4))),
        )

    def cmes(self, t):
        """Name and values of every CME of the last six days as they were on file at the time t.

        A cone that misses the Earth by more than 40 degrees counts only with a simulated arrival.
        """
        out = []
        for cme, cone in self.catalogue.under_way(t):
            run = cme.run(t)
            hit = run is not None and math.isfinite(run.arrival)
            if cone.margin >= -40 or hit:
                out.append((cme.name, [
                    arrival_by_speed(cone), run.arrival if hit else NAN, cone.speed, cone.margin, cone.longitude,
                    cone.half_angle, run is not None, hit, run is not None and run.glancing, cme.start, t - cme.start]))
        return out

    def window(self, t, opens, closes, own=None, state=None, cmes=None):
        """All inputs and the outcome of a window. `own` is the name of the CME for which the window is made.

        `state` and `cmes` can be given if they are known already for this time of issue.
        """
        state = state or self.state(t)
        cmes = self.cmes(t) if cmes is None else cmes
        middle = date((opens + closes) / 2).timetuple().tm_yday
        a, b = opens - ROTATION - 24, closes - ROTATION + 24
        rotation = self.m.hourly["dst"].between(a, b)
        w = dict(
            state, t=t, opens=opens, closes=closes, depth=-self.m.lowest_symh(opens, closes),
            season=math.cos(4 * math.pi * (middle - 81) / 365.25),
            recurrence=-mean(rotation) if b <= t - 2 and np.isfinite(rotation).sum() >= 6 else NAN,
            in_progress=fading_storm(otherwise(state["dst"], 15.), otherwise(state["electric"], 0.), opens - t, closes - opens),
        )
        near = []
        for name, v in cmes:
            arrival = otherwise(v[1], v[0])                   # the simulated one, otherwise the one from the speed
            if name == own or opens - 60 <= arrival <= closes + 48:
                near.append(v + [name == own])
        # first the CME of the window, then those that point to the Earth, then the fastest ones
        near.sort(key=lambda v: (-v[11], -(v[3] >= 0 or v[7]), -v[2]))
        self.cut += len(near) > MOST_CMES
        return w, near[:MOST_CMES]


class Rows:
    """Collects windows and turns them into arrays."""

    def __init__(self):
        self.w, self.names, self.c, self.row = [], [], [], []

    def add(self, window, **names):
        """Adds a result of Builder.window. `names` are further columns, such as the kind of the time of issue."""
        w, c = window
        self.row += [len(self.w)] * len(c)
        self.c += c
        self.w.append([w[k] for k in WINDOW])
        self.names.append(names)

    def windows(self):
        w, c = np.array(self.w, float), np.array(self.c, float).reshape(-1, len(OF_CME))
        columns = {k: w[:, i] for i, k in enumerate(WINDOW)}
        columns |= {k: np.array([n[k] for n in self.names]) for k in self.names[0]}
        return Windows(columns, {"row": np.array(self.row, int), **{k: c[:, i] for i, k in enumerate(OF_CME)}})


# ---------------------------------------------------------------- the four kinds
def random_windows(builder, periods):
    out, last_issue = Rows(), -math.inf
    for first, end in periods:
        g, t, newest = np.random.default_rng(3), first, last_issue
        while t < end - 126:
            issue = t + 12 * g.random()
            lengths = [g.choice((24., 36., 36., 48.)) for _ in range(4)]
            t += 12
            if issue <= last_issue:
                continue
            state, cmes, newest = builder.state(issue), builder.cmes(issue), issue
            for lead, length in zip((0., 18., 42., 66.), lengths):
                out.add(builder.window(issue, issue + lead, issue + lead + length, None, state, cmes))
        last_issue = newest
    return out.windows()


def daily_windows(builder, until):
    out, g, t = Rows(), np.random.default_rng(11), hours("2010-04-01")
    while t < until - 100:
        issue = t + 24 * g.random()
        t += 24
        state, cmes = builder.state(issue), builder.cmes(issue)
        for day in range(3):
            opens = issue + 24 * day
            out.add(builder.window(issue, opens, opens + 24, None, state, cmes), issue=f"day {day + 1}")
    return out.windows()


def event_windows(builder, events, first, until):
    """Three windows for each event: issued when the event was first known, the day before it, and when it opens."""
    out, middle = Rows(), hours(CHOICES_END)
    for name, start, opens, closes, known, day in events:
        # a CME of 2022 whose window ends in 2023 belongs neither to the years of the choices nor to those of the test
        if start < first or closes >= until or start < middle <= closes:
            continue
        for issue, t in (("launch", known), ("day before", max(known, opens - day)), ("opening", opens)):
            out.add(builder.window(min(t, opens), opens, closes, name), id=name, issue=issue, start=start)
    return out.windows()


def first_on_file(cme):
    """Time at which a forecast of this CME could first be made.

    This is the time of its first simulation, or else of its first analysis. It is twelve hours after the start if the
    analysis was filed much later.
    """
    if cme.runs:
        return max(cme.runs[0].known, cme.start + 1)
    analysis = min((c.known for c in cme.cones if c.number >= 0), default=math.inf)
    return analysis if analysis - cme.start < 96 else cme.start + 12


def catalogue_events(catalogue):
    """CMEs whose cone contains the Earth in the catalogue of today, with the window of the older forecast of this package.

    Every event is a tuple: name, start, opening and end of the window, first time of issue, and the number of hours
    before the opening at which the forecast of the day before is issued.
    """
    seen = set()
    for e in catalogue.latest:
        name = e["activityID"]
        analyses = [x for x in e["cmeAnalyses"] or [] if isinstance(x["speed"], (int, float)) and x["speed"] > 0]
        if not analyses or name in seen:
            continue
        x = next((x for x in analyses if x["isMostAccurate"]), analyses[0])
        if None in (x["latitude"], x["longitude"], x["halfAngle"]):
            continue
        start, travel, measured = hours(e["startTime"]), drag_hours(x["speed"]), x["time21_5"]
        t21 = hours(measured) if measured else start
        if separation(x["latitude"], x["longitude"], t21) > x["halfAngle"] or not math.isfinite(travel):
            continue
        seen.add(name)
        arrival = t21 + travel + (0 if measured else 19.5 * RS / x["speed"] / 3600)            # the way from 2 to 21.5 radii
        yield name, start, arrival - 6, arrival + 30, first_on_file(catalogue.cmes[name]), 18


def realtime_events(catalogue):
    """CMEs that a forecaster would have expected at the Earth within four days after the launch.

    The window lies around the arrival that was expected when the CME first pointed to the Earth. CMEs that were taken
    out of the catalogue later are left out. The events have the form of catalogue_events.
    """
    kept = {e["activityID"] for e in catalogue.latest}
    for cme in catalogue.cmes.values():
        if cme.name not in kept:
            continue
        for t in sorted({max(x.known, cme.start + .5) for x in [*cme.cones, *cme.runs]}):
            if t > cme.start + 96:
                break
            cone, run = cme.cone(t), cme.run(t)
            simulated = run.arrival if run else NAN
            if cone and (cone.margin >= 0 or math.isfinite(simulated)):
                arrival = float(expected_arrival(arrival_by_speed(cone), simulated))
                if arrival - 12 > t:
                    yield cme.name, cme.start, arrival - 12, arrival + 36, t, 12
                break


# ---------------------------------------------------------------- all tables
def periods_until(until):
    """The periods of the settings up to `until`, and a new one if `until` lies after them."""
    periods = [(hours(a), hours(b)) for a, b in PERIODS]
    last = periods[-1][1]
    return [(a, min(b, until)) for a, b in periods if a < until] + ([(last, until)] if until > last else [])


def turned(t, periods=TURNED_FIELD):
    """Whether one of the three hours that give the southward field at the times of issue t lies in one of `periods`."""
    newest, out = np.floor(np.asarray(t) - 1.1), np.zeros(np.shape(t), bool)
    for first, last in periods:
        out |= (newest >= hours(first)) & (newest - 2 < hours(last) + 24)
    return out


def build(until, raw=RAW, kinds=("random", "catalogue", "realtime", "daily"), repaired=False):
    """The tables of all windows that end before `until`, and the builder with the catalogue and the measurements.

    With `repaired` the tables do not contain the known errors of the data (see settings.py).
    """
    b = Builder(read_catalogue(raw, until, strict=repaired), Measurements(raw, until, repaired))
    first = hours(PERIODS[0][0])
    make = dict(
        random=lambda: random_windows(b, periods_until(until)),
        catalogue=lambda: event_windows(b, catalogue_events(b.catalogue), first, until),
        realtime=lambda: event_windows(b, realtime_events(b.catalogue), first, until),
        daily=lambda: daily_windows(b, until),
    )
    tables = {kind: make[kind]() for kind in kinds}
    if repaired:
        tables = {kind: T.take(~turned(T["t"])) for kind, T in tables.items()}
    return tables, b


def folder_of(repaired):
    return REPAIRED_TABLES if repaired else TABLES


def save_tables(tables, until, cut, repaired=False):
    folder_of(repaired).mkdir(parents=True, exist_ok=True)
    for kind, T in tables.items():
        T.save(folder_of(repaired) / f"{kind}.npz", until)
        storms = [int((T["depth"] > x).sum()) for x in (50, 100, 200)]
        print(f"{kind:<10} {T.n:6d} windows, {len(T.c['row']):6d} CMEs in them; deeper than 50, 100, 200 nT: {storms}")
    print(f"windows with more than {MOST_CMES} CMEs, of which {MOST_CMES} were kept: {cut}")
    lost = sum(int(np.isnan(T["depth"]).sum()) for T in tables.values())
    if lost:
        print(f"windows without an outcome, because the source has no SYM-H for them yet: {lost}. The other programs leave them out")


def end_date(text):
    """Reads a date of the command line, which must be the first day of a month."""
    t = hours(text)
    if date(t).day != 1 or date(t).hour or date(t).minute:
        raise argparse.ArgumentTypeError("the date must be the first day of a month")
    return t


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", type=end_date, default=hours(PERIODS[-1][1]))
    parser.add_argument("--repaired", action="store_true", help="remove the known errors of the data")
    options, begun = parser.parse_args(), time.time()
    try:
        tables, builder = build(options.until, repaired=options.repaired)
    except (Damaged, FileNotFoundError) as e:
        sys.exit(f"tables.py stops: {e}")
    save_tables(tables, options.until, builder.cut, options.repaired)
    print(f"written to {folder_of(options.repaired)} in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
