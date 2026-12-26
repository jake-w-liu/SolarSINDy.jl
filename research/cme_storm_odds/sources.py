"""Readers of the public files. A damaged file is refused with a message that names the file and the reason.

All times are hours since 1 January 2000, 00:00 UTC. A value that is missing or marked as bad is NaN.
"""
import bisect
import calendar
import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from settings import FIRST_MONTH, LAST_VALUES_FROM

ORIGIN = dt.datetime(2000, 1, 1)
NAN = float("nan")


class Damaged(ValueError):
    """A file that cannot be used. `reason` says why."""

    def __init__(self, path, reason):
        super().__init__(f"{path} is damaged: {reason}. Remove this file and run fetch.py again.")
        self.reason = reason


# ---------------------------------------------------------------- times
def hours(text):
    """Hours since 2000 of a time such as 2026-12-01 or 2026-12-01T14:30Z."""
    return (dt.datetime.fromisoformat(text.replace("Z", "")) - ORIGIN).total_seconds() / 3600


def date(t):
    return ORIGIN + dt.timedelta(hours=float(t))


def month_start(year, month):
    return hours(f"{year}-{month:02d}-01")


def hours_of_month(year, month):
    return 24 * calendar.monthrange(year, month)[1]


def months(first, until):
    """The months from the one that contains `first` to the one before `until`, as pairs (year, month)."""
    a, b = date(first), date(until)
    return [(n // 12, n % 12 + 1) for n in range(12 * a.year + a.month - 1, 12 * b.year + b.month - 1)]


# ---------------------------------------------------------------- one file of the CME catalogue
NEEDED = dict(
    cmes=("activityID", "startTime", "versionId", "linkedEvents"),
    cmes_latest=("activityID", "startTime", "cmeAnalyses"),
    analyses=("associatedCMEID", "link", "versionId", "submissionTime", "time21_5", "speed", "latitude", "longitude",
              "halfAngle", "featureCode", "isMostAccurate"),
    simulations=("simulationID", "modelCompletionTime", "estimatedShockArrivalTime", "isEarthGB", "cmeInputs"),
    shocks=("activityID", "versionId", "location", "eventTime"),
)


def read_list(path, kind):
    """One month of a list of the CME catalogue."""
    try:
        entries = json.loads(Path(path).read_bytes())
    except ValueError:
        raise Damaged(path, "it does not hold complete JSON text") from None
    if not isinstance(entries, list):
        raise Damaged(path, "it does not hold a list")
    for entry in entries:
        lost = [k for k in NEEDED[kind] if k not in entry] if isinstance(entry, dict) else NEEDED[kind]
        if lost:
            raise Damaged(path, f"an entry has no value called {lost[0]}")
    return entries


# ---------------------------------------------------------------- one file of measured values
# Column of the status and columns of the values in the files of the spacecraft ACE, counted from zero. The ions are
# protons of 1060 to 1900 keV, in particles per (cm2 s sr MeV). The field is given in nT and the speed in km/s.
ACE_COLUMNS = dict(epam=(9, dict(ions=14)), swepam=(6, dict(speed=8)), mag=(6, dict(by=8, bz=9, bt=10)))
MEASUREMENTS = dict(epam=12, swepam=60, mag=60)               # number of them in one hour, in the files of one day
# fetch.py writes this line when the source has no file for a month or a day. All its hours are missing then.
NO_FILE = "# the source has no file for this time"


def ace_lines(path, status, columns, lowest):
    """The lines of a file of ACE, each with its day, its clock time such as 1355, and its values.

    A value that is marked as bad or lies below `lowest` is NaN.
    """
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.startswith("20"):
            continue                                          # comments and headings
        try:
            cells = line.split()
            *day, clock = (int(x) for x in cells[:4])
            values = [float(cells[i]) for i in columns]
            good = cells[status] == "0"
        except (ValueError, IndexError):
            raise Damaged(path, f"this line cannot be read: {line.strip()[:60]}") from None
        yield day, clock, [v if good and v >= lowest else NAN for v in values]


def has_no_file(path):
    with open(path, errors="replace") as f:
        return f.readline().strip() == NO_FILE


def read_ace(path, kind, year, month):
    """Hourly values of one month as the forecast centre showed them in real time, by name."""
    status, columns = ACE_COLUMNS[kind]
    n = hours_of_month(year, month)
    values, seen = np.full((n, len(columns)), NAN), np.zeros(n, bool)
    if not has_no_file(path):
        for (y, m, day), clock, row in ace_lines(path, status, columns.values(), 0 if kind == "epam" else -899.9):
            if (y, m) != (year, month):
                continue                                      # two files also hold the first hour of the next month
            i = 24 * (day - 1) + clock // 100
            if not 0 <= i < n:
                raise Damaged(path, f"a line has the impossible time {day} {clock:04d}")
            seen[i], values[i] = True, row
        if not seen.all():
            raise Damaged(path, f"it holds {seen.sum()} of {n} hours")
    return {name: values[:, i] for i, name in enumerate(columns)}


def read_ace_day(path, kind, year, month, day):
    """Hourly means of one day, from the file that holds every measurement of this day.

    An hour counts if a third of its measurements are valid, as in the program that is served. The strength of the field
    is that of the mean vector, as in the files with one value for each hour.
    """
    status, columns = ACE_COLUMNS[kind]
    if kind == "mag":
        columns = dict(bx=7, by=8, bz=9)
    rate = MEASUREMENTS[kind]
    values = np.full((24 * rate, len(columns)), NAN)
    if not has_no_file(path):
        n = 0
        for date_of_line, clock, row in ace_lines(path, status, columns.values(), 0 if kind == "epam" else -899.9):
            if date_of_line != [year, month, day] or rate * (60 * (clock // 100) + clock % 100) != 60 * n:
                raise Damaged(path, "its times do not follow each other")
            values[n] = row
            n += 1
        # Some files at the source end before the day does. The time at which they were made tells how long they must be.
        made = re.search(r"^:Created: +(\d{4} \w{3} \d\d \d{4}) UT", Path(path).read_text(errors="replace"), re.M)
        made = dt.datetime.strptime(made[1], "%Y %b %d %H%M") if made else dt.datetime.max
        whole = min(24, (made - dt.datetime(year, month, day)) // dt.timedelta(hours=1))
        if n < rate * whole:
            raise Damaged(path, f"it holds {n} of {rate * whole} measurements")
    values = values.reshape(24, rate, -1)
    number = np.isfinite(values).sum(1)
    means = np.where(3 * number >= rate, np.nansum(values, 1) / np.maximum(number, 1), NAN)
    hourly = {name: means[:, i] for i, name in enumerate(columns)}
    if kind == "mag":
        hourly["bt"] = np.sqrt(hourly.pop("bx") ** 2 + hourly["by"] ** 2 + hourly["bz"] ** 2)
    return hourly


def read_symh(path, year, month):
    """One-minute values of the index SYM-H in one month, nT."""
    n = 60 * hours_of_month(year, month)
    try:
        table = pd.read_csv(path, header=None, names=["time", "value"], dtype=dict(time=str, value=float))
    except ValueError as e:
        raise Damaged(path, f"it is not a table of times and numbers ({e})") from None
    if len(table) != n:
        raise Damaged(path, f"it holds {len(table)} of {n} minutes")
    first = np.datetime64(f"{year}-{month:02d}-01T00:00", "ms")
    expected = np.char.add(np.datetime_as_string(first + 60000 * np.arange(n)), "Z")
    if (table.time.to_numpy(str) != expected).any():
        raise Damaged(path, "the minutes do not follow each other")
    values = table.value.to_numpy(float)
    values = np.where(np.abs(values) > 9000, NAN, values)
    if np.nanmin(values, initial=0) < -2500 or np.nanmax(values, initial=0) > 500:
        raise Damaged(path, "it holds impossible values")
    return values


# Name: (column counted from zero, number that marks a missing value). Fields and Dst in nT, speed in km/s.
HOURLY = dict(field=(8, 999), dst=(40, 99999))
FIVE_MINUTES = dict(bt=(13, 9999), by=(17, 9999), bz=(18, 9999), speed=(21, 99999))


def read_omni(path, year, steps, columns):
    """One year of a file of the OMNI set that has `steps` lines for every hour."""
    stamp = [0, 1, 2, 3] if steps > 1 else [0, 1, 2]          # year, day, hour, minute
    try:
        a = pd.read_csv(path, sep=r"\s+", header=None, dtype=float, usecols=stamp + [c for c, _ in columns.values()])
    except ValueError as e:
        raise Damaged(path, f"it is not a table of numbers ({e})") from None
    n = 24 * steps * (366 if calendar.isleap(year) else 365)
    if len(a) != n:
        raise Damaged(path, f"it holds {len(a)} of {n} lines")
    minute = 1440 * (a[1] - 1) + 60 * a[2] + (a[3] if steps > 1 else 0)
    if (a[0] != year).any() or (minute != np.arange(n) * 60 // steps).any():
        raise Damaged(path, "its times do not follow each other")
    out = {}
    for name, (column, missing) in columns.items():
        values = np.where(np.abs(a[column]) >= 0.999 * missing, NAN, a[column])
        out[name] = values.astype(np.float32).astype(float)   # single precision, as in the tables of the served fit
    return out


def read_icme(path):
    """The list of Richardson and Cane of the CMEs that were measured near the Earth.

    Returns pairs of times: when the coronagraph saw the CME, and when the disturbance reached the Earth.
    """
    text = Path(path).read_text("latin-1")
    stamp = re.compile(r"(\d{4})/(\d\d)/(\d\d)\s+(\d\d)(\d\d)")

    def time_of(cell):
        found = stamp.match(cell)
        return hours("{}-{}-{}T{}:{}".format(*found.groups())) if found else NAN

    pairs = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S | re.I):
        cells = re.findall(r"<td[^>]*>(.*?)(?=<td|$)", row, re.S | re.I)
        cells = [re.sub(r"<[^>]+>", " ", x).replace("&nbsp;", " ").strip() for x in cells]
        disturbance = time_of(cells[0]) if cells else NAN
        # the time of the CME stands in one of the last three columns
        pairs += [(seen, disturbance) for seen in map(time_of, cells[-3:]) if seen < disturbance]
    if len(pairs) < 100:
        raise Damaged(path, f"it holds only {len(pairs)} CMEs with a time")
    return sorted(pairs)


# ---------------------------------------------------------------- places of the files
MONTHLY = {
    **{kind: f"donki/{kind}/{{0}}-{{1:02d}}.json" for kind in NEEDED},
    **{kind: f"ace/{{0}}{{1:02d}}_ace_{kind}_1h.txt" for kind in ACE_COLUMNS},
    "symh": "symh/symh_{0}{1:02d}.csv",
}
YEARLY = {"omni_hourly": "omni/omni2_{0}.dat", "omni_5min": "omni/omni_5min{0}.asc"}
DAILY = {f"{kind}_day": f"ace_daily/{{0}}{{1:02d}}{{2:02d}}_ace_{kind}_{60 // n}m.txt" for kind, n in MEASUREMENTS.items()}


def file_of(raw, kind, year, month=1, day=1):
    return raw / {**MONTHLY, **YEARLY, **DAILY}[kind].format(year, month, day)


def read(path, kind, year, month=1, day=1):
    """The content of the file `path` of any kind. A damaged file ends in the exception Damaged."""
    if kind in NEEDED:
        return read_list(path, kind)
    if kind in ACE_COLUMNS:
        return read_ace(path, kind, year, month)
    if kind in DAILY:
        return read_ace_day(path, kind.removesuffix("_day"), year, month, day)
    if kind == "symh":
        return dict(symh=read_symh(path, year, month))
    if kind == "omni_hourly":
        return read_omni(path, year, 1, HOURLY)
    return read_omni(path, year, 12, FIVE_MINUTES)


def read_months(raw, kind, first, until):
    return [read(file_of(raw, kind, y, m), kind, y, m) for y, m in months(first, until)]


def read_years(raw, kind, first, last):
    return [read(file_of(raw, kind, y), kind, y) for y in range(first, last + 1)]


def read_days(raw, kind, first, until):
    """The hourly means of the days from `first` to `until`, from the files that hold every measurement."""
    days = [date(t) for t in np.arange(first, until, 24)]
    return [read(file_of(raw, kind, d.year, d.month, d.day), kind, d.year, d.month, d.day) for d in days]


# ---------------------------------------------------------------- series of measured values
class Series:
    """Values with equal steps, `rate` of them in an hour. The first one has the time `first`."""

    def __init__(self, first, rate, values):
        self.first, self.rate, self.values = first, rate, values

    def index(self, t):
        return max(math.ceil((t - self.first) * self.rate - 1e-9), 0)

    def between(self, a, b):
        """The values whose times lie from `a` on and before `b`."""
        return self.values[self.index(a):self.index(b)]


def join(parts, first, rate):
    """One series for each name from the parts of successive months or years."""
    return {name: Series(first, rate, np.concatenate([p[name] for p in parts])) for name in parts[0]}


class Measurements:
    """Solar wind and indices from the first month of the settings to the time `until`.

    With `repaired` the hourly values of ACE are means of whole hours to the end (see LAST_VALUES_FROM in settings.py).
    """

    def __init__(self, raw, until, repaired=False):
        first = hours(FIRST_MONTH)
        year, last = date(first).year, date(until - 1).year
        self.hourly = join(read_years(raw, "omni_hourly", year - 1, last), month_start(year - 1, 1), 1)
        self.five = join(read_years(raw, "omni_5min", year, last), month_start(year, 1), 12)
        self.ace = {}
        change = min(hours(LAST_VALUES_FROM), until) if repaired else until
        for kind in ACE_COLUMNS:
            parts = read_months(raw, kind, first, change) + read_days(raw, f"{kind}_day", change, until)
            self.ace |= join(parts, first, 1)
        self.symh = join(read_months(raw, "symh", first, until), first, 60)["symh"]

    def newest_hours(self, name, t, n):
        """The n newest hourly means of ACE at the time t. An hour is known 0.1 hours after its end."""
        s = self.ace[name]
        end = math.floor(t - 1.1 - s.first) + 1
        return s.values[max(0, end - n):max(0, end)]

    def lowest_symh(self, a, b):
        x = self.symh.between(a, b)
        return np.nanmin(x) if np.isfinite(x).any() else NAN


# ---------------------------------------------------------------- directions
def solar_tilt(t):
    """Heliographic latitude, in degrees, of the point of the Sun that faces the Earth (Meeus, Astronomical Algorithms)."""
    day = t / 24 + 2451544.5
    c = (day - 2451545) / 36525
    anomaly = math.radians(357.52911 + 35999.05029 * c)
    centre = (1.914602 - .004817 * c) * math.sin(anomaly) + (.019993 - .000101 * c) * math.sin(2 * anomaly) \
        + .000289 * math.sin(3 * anomaly)
    sun = 280.46646 + 36000.76983 * c + centre - .00569 - .00478 * math.sin(math.radians(125.04 - 1934.136 * c))
    node = 73.6667 + 1.3958333 * (day - 2396758) / 36525
    return math.degrees(math.asin(math.sin(math.radians(sun - node)) * math.sin(math.radians(7.25))))


def separation(latitude, longitude, t):
    """Angle in degrees between the axis of a cone and the line from the Sun to the Earth."""
    a, b, c = math.radians(latitude), math.radians(solar_tilt(t)), math.radians(longitude)
    cosine = math.sin(a) * math.sin(b) + math.cos(a) * math.cos(b) * math.cos(c)
    return math.degrees(math.acos(max(-1., min(1., cosine))))


# ---------------------------------------------------------------- catalogue of CMEs
class Cone(NamedTuple):
    """Speed, direction and width of a CME, from an analysis of images or from the input of a simulation."""
    known: float              # time from which these values were public
    speed: float              # km/s
    latitude: float           # degrees
    longitude: float          # degrees west of the line from the Sun to the Earth
    half_angle: float         # degrees
    time21: float             # time at 21.5 solar radii
    marked: bool              # marked as the most accurate analysis
    shock_front: bool         # measured at the shock and not at the leading edge
    number: int               # number of the analysis; -1 for the input of a simulation
    version: int
    margin: float             # degrees by which the Earth lies inside the cone


class Run(NamedTuple):
    """One simulation of the solar wind with CMEs."""
    known: float
    arrival: float            # simulated arrival at the Earth; NaN if none is predicted
    glancing: bool


class CME:
    def __init__(self, name, start):
        self.name, self.start = name, start
        self.cones, self.runs = [], []

    def cone(self, t):
        """The cone that a forecaster would have used at the time t.

        Of every analysis the newest version counts. Of these the marked one comes first, then one of the leading
        edge, then the newest. Many analyses of 2010 to 2013 were filed years later. The inputs of the simulation of
        that time stand in for them.
        """
        known = [c for c in self.cones if c.known <= t]
        newest = {}
        for c in known:
            if c.number >= 0 and (c.number not in newest or c.version >= newest[c.number].version):
                newest[c.number] = c
        if newest:
            return max(newest.values(), key=lambda c: (c.marked, not c.shock_front, c.known, c.number))
        return max(known, key=lambda c: c.known, default=None)

    def run(self, t):
        """The newest simulation that was public at the time t."""
        return next((r for r in reversed(self.runs) if r.known <= t), None)


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def cone_of(entry, known, number=-1, version=0):
    """The cone of an analysis or of an input of a simulation. None if a value is missing."""
    speed, latitude, longitude, half_angle = values = [entry[k] for k in ("speed", "latitude", "longitude", "halfAngle")]
    if not all(map(is_number, values)) or not entry["time21_5"] or (number >= 0 and speed <= 0):
        return None
    t = hours(entry["time21_5"])
    return Cone(known, *values, t, bool(entry.get("isMostAccurate")), entry.get("featureCode") == "SH", number, version,
                half_angle - separation(latitude, longitude, t))


def possible(cone):
    """Whether the program that is served accepts these values."""
    return 50 <= cone.speed <= 6000 and abs(cone.latitude) <= 90 and abs(cone.longitude) <= 360 and 2 <= cone.half_angle <= 180


def run_known(text):
    """Time from which a simulation was public: one hour after its end.

    The entries before May 2014 give the time of the US East coast, although they are labelled as UTC.
    """
    t = dt.datetime.fromisoformat(text.replace("Z", ""))
    shift = 0
    if t < dt.datetime(2014, 5, 1):
        def sunday(month, n):
            first = dt.datetime(t.year, month, 1)
            return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))
        shift = 4 if sunday(3, 2) <= t < sunday(11, 1) else 5
    return (t - ORIGIN).total_seconds() / 3600 + shift + 1.


class Catalogue:
    """CMEs, each with all its cones and simulations and the times at which these became public.

    `starts` maps the name of every CME to the time at which it was first seen. `analyses` and `simulations` are lists
    of entries as the catalogue gives them. With `strict` a set of cone values that the served program would refuse is
    left out. `seen` is the time of the answer that holds the entries; they were public then at the latest. `left_out`
    counts the entries that have no number or a time that cannot be read.
    """

    def __init__(self, starts, analyses, simulations, strict=False, seen=math.inf):
        self.cmes = {name: CME(name, start) for name, start in starts.items()}
        self.left_out = 0

        def add_cone(name, cone):
            """Returns whether the CME `name` is known and the cone can be used."""
            good = name in self.cmes and cone is not None and (possible(cone) or not strict)
            if good:
                self.cmes[name].cones.append(cone)
            return good

        for e in analyses:
            try:
                number, known = int(e["link"].split("/")[-2]), min(hours(e["submissionTime"]), seen)
                add_cone(e["associatedCMEID"], cone_of(e, known, number, e["versionId"] or 0))
            except (AttributeError, IndexError, KeyError, ValueError):
                self.left_out += 1
        done = set()
        for e in simulations:
            if e["simulationID"] in done:
                continue
            done.add(e["simulationID"])
            try:
                known, arrival = min(run_known(e["modelCompletionTime"]), seen), e["estimatedShockArrivalTime"]
                run = Run(known, hours(arrival) if arrival else NAN, bool(e["isEarthGB"]))
                cones = [(x.get("CMEID") or x.get("cmeid"), cone_of(x, known)) for x in e["cmeInputs"] or []]
            except (AttributeError, KeyError, ValueError):
                self.left_out += 1
                continue
            for name, cone in cones:
                if add_cone(name, cone):
                    self.cmes[name].runs.append(run)
        for c in self.cmes.values():
            c.cones.sort(key=lambda x: (x.known, x.version))
            c.runs.sort(key=lambda x: x.known)
        self.order = sorted((c.start, c.name) for c in self.cmes.values() if c.cones)

    def under_way(self, t):
        """The CMEs of the last six days that are on file at the time t, each with its cone."""
        first, end = bisect.bisect_left(self.order, (t - 144, "")), bisect.bisect_right(self.order, (t, "~"))
        for _, name in self.order[first:end]:
            cone = self.cmes[name].cone(t)
            if cone:
                yield self.cmes[name], cone


def read_catalogue(raw, until, strict=False):
    """The catalogue from the stored files of all months before `until`. `latest` holds the CMEs as they stand today."""
    entries = {kind: [e for part in read_months(raw, kind, hours(FIRST_MONTH), until) for e in part]
               for kind in ("cmes", "cmes_latest", "analyses", "simulations")}
    starts = {}
    for e in entries["cmes"]:
        starts.setdefault(e["activityID"], hours(e["startTime"]))
    catalogue = Catalogue(starts, entries["analyses"], entries["simulations"], strict)
    if catalogue.left_out:
        print(f"left out: {catalogue.left_out} entries of the CME catalogue without a number or with a time that cannot be read")
    catalogue.latest = entries["cmes_latest"]
    return catalogue
