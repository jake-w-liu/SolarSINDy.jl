"""Tests whose expectations come from hand calculations or from general rules, and not from the programs themselves.

usage: python test_chain.py [--data N]

The tests use a small invented set of raw files. Nothing is downloaded. With --data the program also takes N random windows
of the downloaded data. It replaces every value that was published after the time of issue by a wild one, and it adds wild
entries to the catalogue. No input of a window may change then.
"""
import argparse
import contextlib
import copy
import csv
import http.client
import io
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import fetch
import fit
import model
import next_test
import refit
import rehearsal
import score
import sources
import tables
from model import FORMS, Model, Numbers, read_parameters, write_parameters
from refit import STRONG, situations
from settings import PERIODS, RAW, VERSIONS
from sources import CME, NAN, Catalogue, Cone, Damaged, Measurements, Run, Series, date, hours, read_catalogue, run_known
from tables import Builder

# The invented files hold January to May 2010. The window of most tests is issued on 10 May 2010 at 12:30 UTC.
ISSUE, UNTIL = hours("2010-05-10T12:30"), hours("2010-06-01")
OPENS, CLOSES = ISSUE + 18, ISSUE + 54
NAME = "2010-05-08T00:00:00-CME-001"
USUAL = dict(dst=-10, bt=5, speed=420, bz=1, ions=.1)
# values of the hours 8 to 12 of 10 May 2010; all other hours have the usual value
SPECIAL = dict(
    dst={8: -30, 9: -60, 10: -90, 11: -300},
    bt={8: 6, 9: -999.9, 10: 8, 11: 10, 12: 80},
    speed={8: 400, 9: 500, 10: 600, 11: 700, 12: 2000},
    bz={8: 0, 9: -4, 10: 2, 11: -8, 12: -70},
    ions={8: 1, 9: 1, 10: 10, 11: 100, 12: 1e5},
)
WILD = dict(dst=400, bt=99, speed=3000, bz=-90, ions=1e6)


# ---------------------------------------------------------------- the invented raw files
def row(length, values):
    """One line with `length` cells. `values` gives the content of some columns; all others hold 0."""
    return " ".join(str(values.get(i, 0)) for i in range(length)) + "\n"


def hours_of(first, until):
    return [(h, date(h)) for h in np.arange(hours(first), hours(until))]


def write_omni(folder, value, late):
    folder.mkdir(parents=True)
    for year in (2009, 2010):
        with open(folder / f"omni2_{year}.dat", "w") as f:
            for h, d in hours_of(f"{year}-01-01", f"{year + 1}-01-01"):
                field = 99 if late(h + 45 * 24) else 5 if year == 2009 else 7
                f.write(row(55, {0: year, 1: d.timetuple().tm_yday, 2: d.hour, 8: field, 40: value("dst", h, late(h + 2))}))
    with open(folder / "omni_5min2010.asc", "w") as f:
        for h, d in hours_of("2010-01-01", "2011-01-01"):
            for i in range(12):
                bt, bz, speed = (60, -50, 1500) if late(h + i / 12) else (7, -3, 450)
                f.write(row(22, {0: 2010, 1: d.timetuple().tm_yday, 2: d.hour, 3: 5 * i, 13: bt, 18: bz, 21: speed}))


def write_ace(folder, month, value, late):
    folder.mkdir(exist_ok=True)
    columns = dict(epam=({14: "ions"}, 16), swepam=({8: "speed"}, 10), mag=({9: "bz", 10: "bt"}, 13))
    for kind, (names, length) in columns.items():
        with open(folder / f"2010{month:02d}_ace_{kind}_1h.txt", "w") as f:
            f.write(":Data_list: invented\n# YR MO DA HHMM\n")
            for h, d in hours_of(f"2010-{month:02d}-01", f"2010-{month + 1:02d}-01"):
                values = {i: value(name, h, late(h + 1.1)) for i, name in names.items()}
                f.write(row(length, {0: 2010, 1: f"{month:02d}", 2: f"{d.day:02d}", 3: f"{d.hour:02d}00", **values}))


def write_symh(folder, month, late):
    folder.mkdir(exist_ok=True)
    # the lowest value of the window, one minute before its opening, and the minute of its end
    lowest = {round(60 * t): v for t, v in ((hours("2010-05-12T10:00"), -123), (OPENS - 1 / 60, -400), (CLOSES, -500))}
    with open(folder / f"symh_2010{month:02d}.csv", "w") as f:
        for i in range(round(60 * hours(f"2010-{month:02d}-01")), round(60 * hours(f"2010-{month + 1:02d}-01"))):
            usual = 450 if late(i / 60) and i / 60 < OPENS - 1 else -15
            f.write(f"{date(i / 60 + 1e-7):%Y-%m-%dT%H:%M}:00.000Z,{lowest.get(i, usual)}\n")


def analysis(number, version, filed, speed, half_angle, marked=True):
    return dict(associatedCMEID=NAME, link=f"https://x/DONKI/view/CMEAnalysis/{number}/-1", versionId=version,
                submissionTime=filed, time21_5="2010-05-08T06:00Z", latitude=-3., longitude=10., speed=speed,
                halfAngle=half_angle, featureCode="LE", isMostAccurate=marked)


def simulation(number, ended, arrival):
    cone = dict(CMEID=NAME, time21_5="2010-05-08T06:00Z", latitude=-3., longitude=10., speed=600., halfAngle=40.,
                isMostAccurate=True)
    return dict(simulationID=f"run {number}", modelCompletionTime=ended, estimatedShockArrivalTime=arrival, isEarthGB=False,
                cmeInputs=[cone])


def write_catalogue(folder, wild):
    """One CME. Its second analysis was filed after the time of issue.

    Its second simulation ended at 7:31 US Eastern time, which is 11:31 UTC. It was public one hour later, one minute
    after the time of issue.
    """
    analyses = [analysis(1, 1, "2010-05-08T09:00Z", 600., 40.), analysis(2, 1, "2010-05-12T00:00Z", 1500., 60.)]
    runs = [simulation(1, "2010-05-08T10:00Z", "2010-05-11T01:42Z"), simulation(2, "2010-05-10T07:31Z", "2010-05-11T20:00Z")]
    if wild:
        analyses[1].update(speed=5000., halfAngle=90.)
        analyses.append(analysis(1, 9, "2010-05-11T00:00Z", 5900., 90.))
        runs[1]["estimatedShockArrivalTime"] = "2010-05-20T00:00Z"
    cme = dict(activityID=NAME, versionId=1, startTime="2010-05-08T00:00Z", linkedEvents=None, cmeAnalyses=analyses[:1])
    lists = dict(cmes=[cme], cmes_latest=[cme], analyses=analyses, simulations=runs)
    for kind, entries in lists.items():
        (folder / kind).mkdir(parents=True)
        for month in range(1, 6):
            (folder / kind / f"2010-{month:02d}.json").write_text(json.dumps(entries if month == 5 else []))


def invent(raw, wild_after=math.inf):
    """Writes the raw files. Every value that became public after the time `wild_after` is a wild one."""
    def late(published):
        return published > wild_after

    def value(name, h, is_late):
        if is_late:
            return WILD[name]
        d = date(h)
        if (d.month, d.day) == (5, 10) and d.year == 2010:
            return SPECIAL[name].get(d.hour, USUAL[name])
        if name == "dst" and OPENS - 654.48 - 24 <= h < CLOSES - 654.48 + 24:
            return -40                                        # one rotation of the Sun before the window
        if name == "dst" and hours("2010-02-01") <= h < hours("2010-02-05T04:00"):
            return -60                                        # a storm of one hundred hours
        return USUAL[name]

    write_omni(raw / "omni", value, late)
    for month in range(1, 6):
        write_ace(raw / "ace", month, value, late)
        write_symh(raw / "symh", month, late)
    write_catalogue(raw / "donki", wild_after < math.inf)
    return raw


# ---------------------------------------------------------------- how a test fails
def close(a, b, tolerance=1e-9):
    assert np.allclose(a, b, rtol=0, atol=tolerance, equal_nan=True), f"{a} is not {b}"


def refused(job, *words):
    """The job must end in the exception Damaged, and its message must contain these words."""
    try:
        job()
    except Damaged as e:
        assert all(w in str(e) for w in words), f"the message '{e}' lacks one of {words}"
        return
    raise AssertionError("damaged data were accepted")


# ---------------------------------------------------------------- tests of the tables
def test_window_by_hand(raw):
    """All inputs of one window, calculated by hand from the invented files."""
    w, c = Builder(read_catalogue(raw, UNTIL), Measurements(raw, UNTIL)).window(ISSUE, OPENS, CLOSES)
    close(w["dst"], 60)                       # hours 8, 9 and 10; hour 11 was not known yet
    close(w["field"], 8)                      # the three newest valid values of the hours 8 to 11: 6, 8, 10
    close(w["speed"], 600)                    # hours 9, 10, 11: 500, 600, 700
    close(w["electric"], 600 * 4e-3)          # southward field of the hours 9, 10, 11: 4, 0, 8
    close(w["ions"], 1)                       # logarithms 0, 1, 2
    # 6,731 hours of 2009 and 2,029 hours of 2010, from 26 March 13:00 to 26 March 12:00
    close(w["yearly_field"], (6731 * 5 + 2029 * 7) / 8760, 1e-6)
    close(w["storm_share"], 100 / 4296)       # 100 storm hours in the 179 days that end one day before the issue
    close(w["recurrence"], 40)
    close(w["depth"], 123)                    # neither the minute before the opening nor the minute of the end counts
    close(w["season"], math.cos(4 * math.pi * (132 - 81) / 365.25))      # the middle, 12 May 00:30, lies on day 132
    assert len(c) == 1
    c = dict(zip(tables.OF_CME, c[0]))
    close(c["arrival_speed"], hours("2010-05-08T06:00") + 69.3385, 1e-3)     # exp(4.239) hours at 600 km/s
    close(c["arrival_run"], hours("2010-05-11T01:42"))
    close([c[k] for k in ("speed", "run", "hit", "glancing", "own", "age")], [600, 1, 1, 0, 0, 60.5])
    # The Sun shows the latitude -3.3 degrees to the Earth on 8 May (almanac). The axis lies 0.3 degrees north of the Earth
    # and 10 degrees west of it.
    close(c["margin"], 40 - 10.0, .05)


def test_later_values_do_not_matter(raw):
    """No input changes when every value that became public after the time of issue is a wild one."""
    with tempfile.TemporaryDirectory() as folder:
        other = invent(Path(folder) / "raw", wild_after=ISSUE)
        a, b = (Builder(read_catalogue(r, UNTIL), Measurements(r, UNTIL)).window(ISSUE, OPENS, CLOSES) for r in (raw, other))
    inputs = [k for k in tables.WINDOW if k != "depth"]
    close([a[0][k] for k in inputs], [b[0][k] for k in inputs], 0)
    close(a[1], b[1], 0)


def test_later_entries_are_not_seen(raw):
    c = read_catalogue(raw, UNTIL).cmes[NAME]

    def at(text):
        return hours("2010-05-" + text)

    speeds = [cone and cone.speed for cone in map(c.cone, map(at, ("08T08:59", "08T09:00", "11T23:59", "12T00:00")))]
    assert speeds == [None, 600, 600, 1500]
    # The first run ended at 10:00 US Eastern time. This is 14:00 UTC, and it was public one hour later.
    arrivals = [run and run.arrival for run in map(c.run, map(at, ("08T14:59", "08T15:00", "10T12:30", "10T12:31")))]
    assert arrivals == [None, at("11T01:42"), at("11T01:42"), at("11T20:00")]
    assert run_known("2014-05-02T10:00Z") == hours("2014-05-02T11:00")       # from May 2014 on the times are UTC
    assert run_known("2014-01-02T10:00Z") == hours("2014-01-02T16:00")       # winter time


def test_choice_of_the_cone(raw):
    """A newer version replaces the old one. A marked analysis comes first, then the leading edge, then the newest one."""
    x = CME("x", 0.)
    entries = (1, 1, 1, True, False), (2, 1, 2, False, False), (3, 2, 1, True, False), (4, 3, 1, True, True), (5, 4, 1, False, False)
    for known, number, version, marked, shock in entries:
        x.cones.append(Cone(known, 100. * number + version, 0., 0., 40., 5., marked, shock, number, version, 40.))
    assert [x.cone(t).speed for t in (1, 2, 3, 4, 5)] == [101, 102, 201, 201, 201]


def test_odd_entries_are_left_out(raw):
    """Entries without a number or without a time are counted and do not change a window. The other entries stay."""
    files = {kind: raw / f"donki/{kind}/2010-05.json" for kind in ("analyses", "simulations")}
    texts = {kind: path.read_text() for kind, path in files.items()}
    before = Builder(read_catalogue(raw, UNTIL), Measurements(raw, UNTIL)).window(ISSUE, OPENS, CLOSES)
    analyses, runs = json.loads(texts["analyses"]), json.loads(texts["simulations"])
    analyses += [dict(analyses[0], submissionTime=None), dict(analyses[0], submissionTime="soon"), dict(analyses[0], link=None)]
    runs += [dict(runs[0], simulationID="odd", modelCompletionTime=None), dict(runs[0], simulationID="odd 2", cmeInputs=[None])]
    try:
        files["analyses"].write_text(json.dumps(analyses))
        files["simulations"].write_text(json.dumps(runs))
        catalogue = read_catalogue(raw, UNTIL)
        after = Builder(catalogue, Measurements(raw, UNTIL)).window(ISSUE, OPENS, CLOSES)
    finally:
        for kind, path in files.items():
            path.write_text(texts[kind])
    assert catalogue.left_out == 5
    close(list(before[0].values()), list(after[0].values()), 0)
    close(before[1], after[1], 0)


def test_stand_ins(raw):
    """Without the files of ACE the five-minute values of the OMNI set stand in: 7 nT, 3 nT to the south, 450 km/s."""
    with tempfile.TemporaryDirectory() as folder:
        other = invent(Path(folder) / "raw")
        for kind in ("mag", "swepam", "epam"):
            (other / f"ace/201005_ace_{kind}_1h.txt").write_text(sources.NO_FILE)
        w = Builder(read_catalogue(other, UNTIL), Measurements(other, UNTIL)).state(ISSUE)
    close([w["field"], w["speed"], w["electric"], w["ions"], w["dst"]], [7, 450, 450 * 3e-3, NAN, 60])


def test_cmes_that_count(raw):
    """A window sees the CMEs that are expected from 60 hours before its opening to 48 hours after its end.

    A CME that misses the Earth by more than 40 degrees counts only with a simulated arrival. No CME counts after six days.
    """
    values = dict(near=(ISSUE - 50, -39.), far=(ISSUE - 51, -41.), simulated=(ISSUE - 52, -41.), old=(ISSUE - 145, 30.))
    catalogue = Catalogue({name: start for name, (start, _) in values.items()}, [], [])
    for name, (start, margin) in values.items():
        catalogue.cmes[name].cones = [Cone(start + 1, 600., 0., 0., 20., start + 5, True, False, 1, 1, margin)]
    catalogue.cmes["simulated"].runs = [Run(ISSUE - 40, ISSUE + 20, False)]
    catalogue.order = sorted((start, name) for name, (start, _) in values.items())
    builder = Builder(catalogue, Measurements(raw, UNTIL))
    found = dict(builder.cmes(ISSUE))
    assert list(found) == ["simulated", "near"]
    for arrival, counts in ((OPENS - 60.1, 0), (OPENS - 59.9, 1), (CLOSES + 47.9, 1), (CLOSES + 48.1, 0)):
        moved = [("a CME", [arrival, *found["near"][1:]])]
        assert len(builder.window(ISSUE, OPENS, CLOSES, None, None, moved)[1]) == counts
        assert len(builder.window(ISSUE, OPENS, CLOSES, "a CME", None, moved)[1]) == 1       # the window is made for it


def test_first_forecast_of_a_cme(raw):
    """The first simulation counts, or else the first analysis. An analysis that came after four days does not count."""
    def cone(known, number=1):
        return Cone(known, 600., 0., 0., 30., 102., True, False, number, 1, 30.)

    c = CME("a CME", 100.)
    c.cones = [cone(105.), cone(300., 2)]
    assert tables.first_on_file(c) == 105
    c.cones = [cone(196.5)]
    assert tables.first_on_file(c) == 112
    c.runs = [Run(120., NAN, False), Run(130., 150., False)]
    assert tables.first_on_file(c) == 120


def test_events_across_a_border(raw):
    """An event that begins before 2023 and ends in 2023 is left out, and so is one that begins too early."""
    builder = Builder(read_catalogue(raw, UNTIL), Measurements(raw, UNTIL))
    events = [(name, hours(start), hours(opens), hours(opens) + 48, hours(start) + 2, 12) for name, start, opens in (
        ("early", "2010-03-30", "2010-04-01"), ("good", "2010-05-08", "2010-05-10"), ("across", "2022-12-28", "2022-12-31"))]
    T = tables.event_windows(builder, events, hours("2010-04-01"), hours("2024-01-01"))
    assert T["id"].tolist() == 3 * ["good"]
    close(T["t"], [hours(t) for t in ("2010-05-08T02:00", "2010-05-09T12:00", "2010-05-10")], 1e-9)


def test_events_by_hand(raw):
    """The windows of the one CME, once from its first analysis and once from the drag model."""
    made, _ = tables.build(UNTIL, raw, ("realtime", "catalogue", "daily"))
    T = made["realtime"]
    arrival = hours("2010-05-08T06:00") + 69.3385              # exp(4.239) hours at 600 km/s
    assert T["issue"].tolist() == ["launch", "day before", "opening"]
    close(T["opens"], 3 * [arrival - 12], 1e-3)
    close(T["closes"], 3 * [arrival + 36], 1e-3)
    close(T["t"], [hours("2010-05-08T09:00"), arrival - 24, arrival - 12], 1e-3)
    close(T["depth"], 3 * [400], 0)                            # of the three low minutes only that of 11 May lies inside
    # The same journey in steps of ten seconds: the drag slows the CME down from 600 km/s towards the wind of 400 km/s.
    place, speed, seconds = 21.5 * 695700., 600., 0
    while place < 1.495978707e8:
        speed -= .2e-7 * (speed - 400) * abs(speed - 400) * 10
        place, seconds = place + 10 * speed, seconds + 10
    arrival = hours("2010-05-08T06:00") + seconds / 3600
    close(made["catalogue"]["opens"], 3 * [arrival - 6], .02)
    close(made["catalogue"]["closes"], 3 * [arrival + 30], .02)
    days = made["daily"]
    assert days["issue"][:3].tolist() == ["day 1", "day 2", "day 3"] and (days["closes"] < UNTIL).all()
    close(np.diff(np.floor((days["t"][::3] - hours("2010-04-01")) / 24)), 1, 0)       # one time of issue in every day


def test_windows_without_an_outcome(raw):
    """Windows whose SYM-H is not published yet are kept in the table, but the fit and the scores do not see them."""
    made, _ = tables.build(UNTIL, raw, ("random",))
    T = made["random"]
    T.w["depth"][3:5] = NAN
    folder = tables.TABLES
    with tempfile.TemporaryDirectory() as place:
        try:
            tables.TABLES = Path(place)
            tables.save_tables(made, UNTIL, 0)
            read = fit.load_tables(("random",), UNTIL)["random"]
        finally:
            tables.TABLES = folder
    assert read.n == T.n - 2 and np.isfinite(read["depth"]).all()
    close(read["t"], np.delete(T["t"], [3, 4]), 0)
    results = list(refit.inputs_are_usual(dict(random=T, daily=T), UNTIL))
    assert not results[0][0] and "no SYM-H" in results[0][1]


def test_periods(raw):
    """A later end of the tables adds a period. An earlier one cuts the last period."""
    end = hours(PERIODS[-1][1])
    assert tables.periods_until(end) == [(hours(a), hours(b)) for a, b in PERIODS]
    assert tables.periods_until(end + 744) == tables.periods_until(end) + [(end, end + 744)]
    assert tables.periods_until(hours("2022-06-01")) == [(hours(PERIODS[0][0]), hours("2022-06-01"))]


def test_small_formulas(raw):
    # without an electric field the storm only decays, by the same factor in each of the 48 steps
    close(tables.fading_storm(100., 0., 24., 24.), 100 * (1 - .5 / (2.4 * math.exp(9.74 / 4.69))) ** 48)
    close(tables.fading_storm(100., 0., 0., 24.), 100)
    assert tables.fading_storm(20., 8., 0., 24.) > 60
    # one hour in two steps, with a field of 8 mV/m that fades to 8 exp(-1/12) = 7.36035 mV/m after half an hour
    d = 100.
    for e in (8., 7.36035):
        d += .5 * (4.4 * (e - .49) - d / (2.4 * math.exp(9.74 / (4.69 + e))))
    close(tables.fading_storm(100., 8., 1., 0.), d, 1e-4)
    close(tables.drag_hours(400.), (1.495978707e8 - 21.5 * 695700) / 400 / 3600, 1e-6)       # as fast as the wind
    assert tables.drag_hours(1500.) < tables.drag_hours(800.) < tables.drag_hours(400.)
    # almanac: the tilt is largest in early March and early September, and zero in early June and early December
    tilt = [sources.solar_tilt(hours(d)) for d in ("2010-03-06", "2010-06-06", "2010-09-08", "2010-12-07")]
    close(tilt, [-7.25, 0, 7.25, 0], .2)
    close(sources.separation(0., 90., hours("2010-06-06")), 90, .1)
    close(model.bent(np.array([10., 20., 50.]), (20., 50.)), [10, 20, 20 + 30 * (1 - math.exp(-1))])
    close(sources.month_start(2000, 2), 744)


# ---------------------------------------------------------------- tests of the model
def test_inputs_by_hand(raw):
    """Every input of the model for a window that opens twelve hours after the issue, with two CMEs.

    The measured state fades by exp(-12 / 24) = 0.606531. The logarithm of 2 is 0.693147.
    """
    w = dict(t=0., opens=12., closes=60., depth=80., dst=50., storm_share=.055, yearly_field=11., field=30., speed=520., electric=1.5,
             ions=1.4, season=-.5, recurrence=40., in_progress=50.)
    cme = dict(arrival_speed=(30., 40.), arrival_run=(NAN, 17.7), speed=(1200., 300.), margin=(10., -10.), longitude=(0., 0.),
               half_angle=(40., 40.), run=(0., 1.), hit=(0., 1.), glancing=(0., 1.), start=(-24., -48.), age=(12., 48.), own=(0., 0.))
    T = tables.Windows({k: np.array([v]) for k, v in w.items()}, dict(row=np.array([0, 0]), **{k: np.array(v) for k, v in cme.items()}))
    for version in FORMS:
        M = Model(version)
        d = M.numbers(T, weight=.25)
        # 30 nT is bent to 20 + 30 (1 - exp(-10 / 30)) = 28.504060 nT, which is 4.700812 on the scale of the model.
        expected = dict(yearly_field=.693147, storm_share=.693147, season=-.5, state=.606531, field=4.700812 * .606531,
                        wind_speed=.606531, recurrence=2., electric_field=1.386294 * .606531)
        close(d.other[0], [expected[k] for k in M.other], 1e-5)
        # The ages of 12 and 48 hours give 0.606531 and exp(-2) = 0.135335. The logarithm of 30 nT / 6 nT is 1.609438.
        expected = dict(margin=(.5, -.5), ions=(2., 2.), fresh=(.606531, .135335), fresh_speed=(.420415, -.093807),
                        yearly_field=(.693147, .693147), soon=(.606531, .606531), soon_field=(.976174, .976174))
        close(d.size, np.transpose([expected[k] for k in M.size]), 1e-5)
        close([d.weight[0], d.length[0], d.progress[0], d.depth[0]], [.25, 48 / 36, .693147, 80], 1e-5)
        # first CME, young and without a simulation: -0.17 + 1.88 * 0.5 - 0.97 * 0.5 + 1.14 * 0.693147
        # second CME: -2.28 - 1.17 * 0.5 + 2.18 + 0.34 - 0.92 * 0.693147
        close(d.reach, [1.075188, -.982695], 1e-5)
        # The first CME is expected after 30 hours and the second one after 0.65 (17.7 + 4.3) + 0.35 * 40 = 28.3 hours.
        # The window lasts from 12 to 60 hours. The four exponents are 24, -28, 25.7 and -26.3 over 8.5.
        steps = [1 / (1 + math.exp(-x / 8.5)) for x in (24, -28, 25.7, -26.3)]
        close(d.in_time, [steps[0] - steps[1], steps[2] - steps[3]], 1e-9)


def test_odds_by_hand(raw):
    """The odds of one window with one CME, calculated by hand for simple parameters."""
    M = Model("2.1")
    p, a = np.zeros(M.length), M.at
    p[0], p[a["progress"]], p[a["expected"]] = math.log(30), math.log(25), 1.
    p[a["size"]], p[a["size_shape"]] = math.log(60), math.log(2)
    cme = dict(STRONG, speed=600., margin=0., arrival_speed=18., arrival_run=13.7)
    T = situations(dict(closes=np.array([36.]), field=5., speed=420., recurrence=0., yearly_field=5.5), cme)
    T.w["in_progress"] = np.array([25.])
    # other activity at 60 nT: e = (2^0.6 - 1) / 0.6 = 0.859528, 1 / (1 + exp(-e)) = 0.702562
    # in progress: 60 / (60 + 25) = 0.705882
    # chance to reach the Earth: -2.28 + 2.18 = -0.10, 1 / (1 + exp(0.10)) = 0.475021
    # arrival after 0.65 (13.7 + 4.3) + 0.35 * 18 = 18 hours; the window lasts from 0 to 36 hours
    # chance to arrive in it: 1 / (1 + exp(-12 / 8.5)) - 1 / (1 + exp(28 / 8.5)) = 0.804044 - 0.035774 = 0.768271
    # 60 nT is the median of the size, so that one half is deeper
    # no storm of 60 nT: 0.702562 * 0.705882 * (1 - 0.475021 * 0.768271 * 0.5) = 0.405433
    close(M.odds(p, M.numbers(T), [60.])[0, 0], 1 - .405433, 1e-6)


def test_gradient(raw):
    """The gradient of the loss against central differences, for all versions and random windows."""
    g, n, m = np.random.default_rng(1), 60, 90
    for version in FORMS:
        M = Model(version)
        d = Numbers(depth=np.exp(g.normal(3.5, .8, n)), weight=g.random(n), length=g.uniform(.6, 1.4, n),
                    other=g.normal(size=(n, len(M.other))), progress=g.normal(size=n), row=np.sort(g.integers(0, n, m)),
                    reach=g.normal(size=m), in_time=g.random(m), size=g.normal(size=(m, len(M.size))))
        p = M.start()
        p[M.free] += g.normal(0, .1, len(M.free))
        slope = M.loss(p, d)[1]
        for i in M.free:
            e = np.zeros(M.length)
            e[i] = 1e-5
            close(slope[i], (M.loss(p + e, d)[0] - M.loss(p - e, d)[0]) / 2e-5, 1e-5 * (1 + abs(slope[i])))


def test_likelihood(raw):
    """The loss is the logarithm of the slope of the odds at the observed depth. A depth below 20 nT counts as below 20 nT."""
    M, p, _ = read_parameters(VERSIONS / "model_version2.1.toml")
    T = situations(dict(closes=np.array([24., 24.]), dst=np.array([15., 80.])), STRONG)
    T.w["depth"] = np.array([45., 12.])
    d = M.numbers(T)

    def odds(window, depth):
        return M.odds(p, d, [depth])[window, 0]

    density = (odds(0, 45 - 1e-3) - odds(0, 45 + 1e-3)) / 2e-3 * 45        # for the logarithm of the depth
    penalty = .5 * M.penalty() @ p ** 2
    close(M.loss(p, d)[0] - penalty, -math.log(density) - math.log(1 - odds(1, 20)), 1e-5)


def test_rules_of_the_odds(raw):
    """With any parameters the odds fall with the depth. They never fall with a longer window or with one more CME."""
    g, n, depths = np.random.default_rng(2), 200, np.array([20, 50, 100, 200, 400.])
    values = dict(field=g.uniform(1, 60, n), speed=g.uniform(250, 1200, n), southward=g.uniform(0, 30, n),
                  dst=g.uniform(-30, 300, n), season=g.uniform(-1, 1, n), ions=g.uniform(-2, 4, n))
    for version in 5 * list(FORMS):
        M = Model(version)
        p = M.start()
        p[M.free] += g.normal(0, .3, len(M.free))
        cme = dict(STRONG, speed=g.uniform(300, 3000), margin=g.uniform(-40, 60), arrival_speed=g.uniform(-20, 60))
        odds, longer, one_more = (M.odds(p, M.numbers(T), depths) for T in
                                  (situations(values), situations(dict(values, closes=30.)), situations(values, cme)))
        assert (np.diff(odds, axis=1) <= 1e-15).all() and (odds >= 0).all() and (odds <= 1).all()
        assert (longer >= odds - 1e-12).all(), "a longer window has smaller odds"
        assert (one_more >= odds - 1e-12).all() and (one_more > odds).any(), "one more CME lowers the odds"


def test_list_of_simulations_is_down(raw):
    """An old CME without a simulation has a smaller chance to reach the Earth, unless the list of simulations is down."""
    M, p, _ = read_parameters(VERSIONS / "model_version2.1.toml")
    T = situations(dict(closes=np.array([24.])), dict(STRONG, run=0., hit=0., arrival_run=NAN, age=40.))
    young = situations(dict(closes=np.array([24.])), dict(STRONG, run=0., hit=0., arrival_run=NAN, age=20.))
    usual, waiting = M.numbers(T).reach[0], M.numbers(young).reach[0]
    T.w["no_simulations"] = np.array([True])
    # The margin of 30 degrees counts as 1.5.
    # usual: -2.28 + 1.17 * 1.5 - 0.27 * 1.5 + 0.92 log(2.5); waiting: -0.17 + 1.88 * 1.5 - 0.97 * 1.5 + 1.14 log(2.5)
    close([usual, waiting, M.numbers(T).reach[0]], [-.087013, 2.239571, 2.239571], 1e-5)


def test_parameter_file(raw):
    """A written file gives the same parameters back. A file with a changed frozen number or an unknown input is refused."""
    assert fit.numbers_of(dict(note="text", a=2, part=dict(b=[1, 3.5]))) == {"a[0]": 2., "part.b[0]": 1., "part.b[1]": 3.5}
    given = VERSIONS / "model_version2.1.toml"
    M, p, content = read_parameters(given)
    assert M.version == "2.1" and len(p) == M.length == len(M.names())
    assert [read_parameters(VERSIONS / f"model_version{v}.toml")[0].version for v in "12"] == ["1", "2"]
    with tempfile.TemporaryDirectory() as folder:
        path, changed = Path(folder) / "m.toml", p * 1.0123456789
        changed[M.fixed] = 1.
        write_parameters(path, changed, "a note", 6.5, content["range_of_fit"])
        _, back, other = read_parameters(path)
        assert np.array_equal(changed, back) and other["fallback"]["yearly_field"] == 6.5
        assert other["range_of_fit"] == content["range_of_fit"]
        for a, b in (("softness = 8.5", "softness = 8.0"), ("[cme_size]", "[cme_size]\nmoon = 0.1")):
            path.write_text(given.read_text().replace(a, b))
            try:
                read_parameters(path)
            except ValueError:
                continue
            raise AssertionError(f"a file with {b} was accepted")


# ---------------------------------------------------------------- tests of the raw files
def test_damaged_files_are_refused(raw):
    kinds = ("cmes", "analyses", "mag", "symh", "omni_hourly", "omni_5min")
    text = {k: sources.file_of(raw, k, 2010, 3).read_text() for k in kinds}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "file"

        def reader(kind, content):
            path.write_text(content)
            return lambda: sources.read(path, kind, 2010, 3)

        for k in kinds:
            reader(k, text[k])()
        refused(reader("cmes", '[{"activityID": "a"'), "file is damaged", "complete JSON", "fetch.py")
        refused(reader("cmes", '{"message": "limit"}'), "list")
        refused(reader("cmes", '[{"activityID": "a", "startTime": "2010-03-01T00:00Z"}]'), "versionId")
        page = "<html>Service unavailable</html>"
        refused(reader("analyses", page), "complete JSON")
        refused(reader("mag", page), "it holds 0 of 744 hours")
        refused(reader("symh", page), "damaged")
        refused(reader("omni_hourly", page), "damaged")
        whole = dict(mag="744 hours", symh="44640 minutes", omni_hourly="8760 lines", omni_5min="105120 lines")
        for k, words in whole.items():
            refused(reader(k, "".join(text[k].splitlines(True)[:-30])), "it holds", words)
        lines = text["symh"].splitlines(True)
        lines[5], lines[6] = lines[6], lines[5]
        refused(reader("symh", "".join(lines)), "do not follow each other")
        lines[7] = lines[7].split(",")[0] + ",-8000\n"
        refused(reader("symh", "".join(sorted(lines))), "impossible")


def test_files_of_one_day(raw):
    """Hourly means of one-minute and five-minute values, calculated by hand."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "file"

        def read(kind, values, lines=1440, made="2026 Mar 06 0004", swap=False):
            """`values` gives the content of some columns for a minute of the day."""
            step = dict(mag=1, epam=5)[kind]
            text = [row(16, {0: 2026, 1: "03", 2: "05", 3: f"{i // 60:02d}{i % 60:02d}", **values(i // 60, i % 60)})
                    for i in range(0, lines, step)]
            if swap:
                text[7], text[8] = text[8], text[7]
            path.write_text(f":Data_list: invented\n:Created: {made} UT\n" + "".join(text))
            return sources.read(path, kind + "_day", 2026, 3, 5)

        def field(hour, minute):
            if hour == 1:
                return {8: 6 if minute < 30 else -6}          # the field turns round: its mean vector is zero
            if hour in (2, 3):
                return {9: 4, 6: 0 if minute < (20 if hour == 2 else 19) else 9}      # status 9 marks a bad value
            return {9: minute} if hour == 0 else {7: 3, 9: -4}

        x = read("mag", field)
        close(x["bz"][:5], [29.5, 0, 4, NAN, -4])
        close(x["bt"][:5], [29.5, 0, 4, NAN, 5])
        x = read("epam", lambda hour, minute: {14: hour + 1, 9: 0 if minute < (20 if hour == 0 else 15) else 2})
        close(x["ions"][:2], [1, NAN])                        # four and three valid values of twelve
        x = read("mag", field, lines=330, made="2026 Mar 05 0531")
        close(x["bz"][4:7], [-4, -4, NAN])
        refused(lambda: read("mag", field, lines=330, made="2026 Mar 05 2355"), "it holds 330 of 1380 measurements")
        refused(lambda: read("mag", field, swap=True), "do not follow each other")


def test_download(raw):
    """A good file is never replaced by a broken or a much smaller answer. A server that is busy is asked again."""
    def entries(n):
        return json.dumps([dict(activityID=str(i), versionId=1, startTime="2010-03-01T00:00Z", linkedEvents=None)
                           for i in range(n)]).encode()

    with tempfile.TemporaryDirectory() as folder:
        fetch.RAW, fetch.RECEIPTS = Path(folder), Path(folder) / "receipts.csv"
        path = fetch.RAW / "donki/cmes/2010-03.json"

        def get(*answers):
            left = list(answers)

            def ask(url):
                answer = left.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

            check = lambda path: sources.read_list(path, "cmes")
            return fetch.download("https://x/", path, check, pauses=[0] * (len(answers) - 1), ask=ask)

        assert get(entries(10)) == "" and path.read_bytes() == entries(10)
        assert get(entries(9)) == "" and path.read_bytes() == entries(9)
        for answer, words in ((b"<html>", "cannot be used"), (entries(5), "only 5 of the 9"), (b"", "only 0 of the 9"),
                              (OSError("timed out"), "no complete answer"),
                              (http.client.IncompleteRead(b"[{", 900), "no complete answer")):
            problem = get(answer)
            assert words in problem and "the present file stays" in problem and path.read_bytes() == entries(9), problem
        cut = http.client.IncompleteRead(b"[{", 900)
        assert get(OSError("reset"), cut, b"[{", entries(12)) == "" and path.read_bytes() == entries(12)
        assert not list(fetch.RAW.rglob("*.part"))
        with open(fetch.RECEIPTS) as f:
            assert [r[3] for r in csv.reader(f)] == [str(len(entries(n))) for n in (10, 9, 12)]


# ---------------------------------------------------------------- tests of the scores and of the refit
def test_scores(raw):
    """Skill of a perfect forecast, of the reference and of one in between. A regression on two groups gives their shares."""
    storm = np.array([1., 0, 0, 0] * 50)
    blocks, reference = score.Blocks(np.arange(200) * 100.), (.25 - storm) ** 2
    close(score.skill(blocks, 0 * reference, reference), [100, 100, 100])
    close(score.skill(blocks, reference, reference), [0, 0, 0])
    close(score.skill(blocks, (.5 * storm + .125 - storm) ** 2, reference)[0], 75)      # half of every error is left
    group = np.repeat([0., 1.], 5000)[:, None]
    storm = np.r_[np.arange(5000) % 10 == 0, np.arange(5000) % 5 == 0] * 1.
    close(score.logistic_fit(group, storm)(np.array([[0.], [1.]])), [.1, .2], 1e-3)
    # Five forecasts by their odds, with two at the borders of a class. A depth of exactly 100 nT is no storm of 100 nT.
    found = score.what_followed(np.array([.04, .05, .3, .7, .9]), np.array([120., 90., 101., 100., 200.]))
    assert found == [(1, 1), (1, 0), (0, 0), (0, 0), (1, 1), (0, 0), (2, 1)]


def test_turned_field(raw):
    """The three hours of the southward field lie in a listed period. An hour is known 0.1 hours after its end."""
    listed = [("2017-07-31", "2017-09-14")]
    times = [hours(t) for t in ("2017-07-31T01:05", "2017-07-31T01:07", "2017-09-15T03:05", "2017-09-15T03:07")]
    assert tables.turned(times, listed).tolist() == [False, True, True, False]

    # The search of the refit. The field of ACE is that of the OMNI set, which comes 45 minutes later, but it is turned.
    def measured(first, turn):
        """Field of random directions from `first` on. `turn` holds the turn of the field of ACE for every day, in degrees."""
        g, n = np.random.default_rng(3), 24 * len(turn)
        true = g.normal(size=n) + 1j * g.normal(size=n)
        seen = true * np.exp(1j * np.radians(turn)).repeat(24)
        five = np.concatenate([np.full(9, NAN), true.repeat(12), np.full(3, NAN)])
        return SimpleNamespace(ace=dict(bz=Series(first, 1, seen.real), by=Series(first, 1, seen.imag)),
                               five=dict(bz=Series(first, 12, five.real), by=Series(first, 12, five.imag)))

    first, day = hours("2025-12-01"), np.arange(365)
    turn, agreement = refit.direction_of_field(measured(first, 60. * ((day >= 8) & (day < 11))), first, first + 24 * 365)
    close(turn[[3, 9, 15]], [0, 60, 0], 1e-6)
    close(agreement[[3, 9, 15]], [1, 1, 1], 1e-9)
    # A turn by 35 degrees may occur on a single day, but not on the 40 days from 11 March to 19 April. The message names
    # these days and one more on each side.
    for degrees, right in ((0., True), (15., True), (35., False)):
        m = measured(first, degrees * ((day >= 100) & (day < 140)))
        good, text = next(refit.field_has_right_direction(m, first + 24 * 365))
        assert good == right and ("2026-03-10 to 2026-04-20 (turn 35 degrees, agreement 1.00)" in text) == (not right)


def test_unit_of_the_speeds(raw):
    """The refit must notice speeds in miles per second. The CMEs here travel to the Earth with their first speed."""
    def judge(unit):
        catalogue = Catalogue({}, [], [])
        for i in range(40):
            c, speed = CME(str(i), hours("2026-03-01") + i), 400. + 20 * i
            c.cones = [Cone(c.start, speed / unit, 0., 0., 30., c.start, True, False, 1, 1, 30.)]
            c.runs = [Run(c.start, c.start + tables.AU / speed / 3600, False)]
            catalogue.cmes[c.name] = c
        return next(refit.catalogue_is_usual(catalogue, hours("2026-12-01")))[0]

    assert judge(1.) and not judge(1.609)


def test_gaps_of_the_catalogue(raw):
    """Three CMEs with a simulation in every month. Then July 2026 loses all of them, or August has eleven without one."""
    def judge(lost="", busy="", number=11):
        catalogue = Catalogue({}, [], [])
        for y, m in sources.months(hours("2010-06-01"), hours("2026-12-01")):
            month = f"{y}-{m:02d}"
            for i in range(0 if month == lost else number if month == busy else 3):
                c = CME(f"{month}, {i}", hours(f"{month}-01") + 24 * i)
                c.cones = [Cone(c.start, 500., 0., 0., 30., c.start, True, False, 1, 1, 30.)]
                c.runs = [] if month == busy else [Run(c.start, c.start + 60, False)]
                catalogue.cmes[c.name] = c
        return next(refit.catalogue_has_no_gap(catalogue, hours("2026-12-01")))

    assert judge() == (True, "the catalogue has a CME with an analysis in 198 of 198 months")
    good, text = judge(lost="2026-07")
    assert not good and "in 197 of 198 months; it has NONE in 2026-07" in text
    good, text = judge(busy="2026-08")
    assert not good and "NO SIMULATION in 2026-08" in text and judge(busy="2026-08", number=10)[0]


def test_inputs_of_every_year(raw):
    """One year with three times the field, and one year without the ions. Both lie long before the last year."""
    def judge(field=5., ions=-.6):
        opens = np.arange(hours("2010-12-10"), hours("2026-12-01"), 24.)
        year = np.array([date(t).year for t in opens])
        w = {name: np.zeros(len(opens)) for name in tables.WINDOW}
        w |= dict(opens=opens, speed=0 * opens + 420, field=np.where(year == 2015, field, 5.), ions=np.where(year == 2018, ions, -.6))
        T = tables.Windows(w, dict(row=np.arange(0), **{name: np.zeros(0) for name in tables.OF_CME}))
        good, texts = zip(*refit.inputs_are_usual(dict(random=T, daily=T), hours("2026-12-01")))
        return [bool(x) for x in good], texts

    assert judge()[0] == [True] * 4 and judge(field=15.)[0] == [True, False, True, True]
    good, texts = judge(ions=NAN)
    # The years of the check begin on 5 December, and the calendar year 2018 fills 92 % of one of them.
    assert good == [True, True, False, True] and "(ions, 2017-12 to 2018-12;" in texts[2]


def test_date_of_the_refit(raw):
    """A refit that ends before the windows of the weights in use is refused at once, and so is another version."""
    served = VERSIONS / "model_version2.1.toml"                # it comes from the windows before 1 December 2026
    problems = refit.refit(hours("2025-12-01"), served, download=False)
    assert len(problems) == 1 and "windows before 2026-12-01" in problems[0] and "up to 2025-12-01" in problems[0]
    assert "belongs to version 1" in refit.refit(hours("2026-12-01"), VERSIONS / "model_version1.toml", download=False)[0]


# ---------------------------------------------------------------- tests of the next test
def written_record(folder, lines, outlooks=""):
    """A folder of the service with these lines in the record of the catalogue and of the outlooks. The key is the month."""
    folder.mkdir()
    for month, x in lines.items():
        (folder / f"catalogue_{month}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in x))
    (folder / "outlooks_2010-05.csv").write_text(",".join(next_test.HEADER) + "\n" + outlooks)
    return folder


def change(asked, kind, name, entry=None):
    return dict(asked=asked, list=kind, id=name) | ({} if entry is None else dict(entry=entry))


def test_record_of_the_catalogue(raw):
    """An entry counts from the first outlook that saw it until it is changed or withdrawn."""
    first, second = analysis(1, 1, "2010-05-08T09:00Z", 600., 40.), analysis(1, 1, "2010-05-08T09:00Z", 800., 40.)
    run = simulation(1, "2014-06-08T10:00Z", "2010-05-11T01:42Z")            # a time that counts as UTC
    may = [change("2010-05-08T09:30:00", "analyses", "a", first), change("2010-05-08T15:30:00", "simulations", "r", run),
           change("2010-05-09T10:00:00", "analyses", "b", second), change("2010-05-09T10:00:00", "analyses", "a"),
           change("2010-05-09T12:00:00", "analyses", "x", dict(first, speed="fast", link=None))]
    # June begins with an answer for the analyses. The simulations can be read again only at noon, and there are none.
    june = [change("2010-06-01T00:00:00", "analyses", "b", second), dict(asked="2010-06-01T12:00:00", list="simulations", empty=True)]
    with tempfile.TemporaryDirectory() as folder:
        record = next_test.Record(written_record(Path(folder) / "log", {"2010-05": may, "2010-06": june}))

    def known(text):
        c = record.at(hours(text)).cmes.get(NAME)
        cone, simulated = (c.cone(hours(text)), c.run(hours(text))) if c else (None, None)
        return cone and cone.speed, simulated and simulated.arrival

    arrival = hours("2010-05-11T01:42")
    assert known("2010-05-08T09:29") == (None, None) and known("2010-05-08T09:30") == (600, None)
    assert known("2010-05-08T15:30") == (600, arrival) and known("2010-05-09T10:00") == (800, arrival)
    assert record.unreadable == 1 and known("2010-06-01T11:59") == (800, arrival) and known("2010-06-01T12:00") == (800, None)
    assert record.remarks == ["catalogue_2010-05.jsonl: the list of simulations could not be read until 2010-05-08 15:30; its "
                              "entries are unknown", "catalogue_2010-06.jsonl: the list of simulations could not be read until "
                              "2010-06-01 12:00; the entries of the month before are used"]


def test_second_search_of_the_catalogue(raw):
    """The lists for 60 days count while the first answer lacks something, and only with the CMEs of the last nine days."""
    old = "2010-04-20T00:00:00-CME-001"
    entry, other = analysis(1, 1, "2010-05-08T09:00Z", 600., 40.), analysis(1, 1, "2010-05-08T09:00Z", 900., 40.)
    run, late = simulation(1, "2010-05-08T10:00Z", "2010-05-11T01:42Z"), dict(analysis(1, 1, "2010-04-20T09:00Z", 700., 0.), associatedCMEID=old)
    nothing = [dict(asked="2010-05-08T09:30:00", list=kind, empty=True) for kind in next_test.LISTS]
    lines = [*nothing, change("2010-05-08T09:30:00", "analyses_60", "a", entry), change("2010-05-08T09:30:00", "analyses_60", "o", late),
             change("2010-05-08T09:30:00", "simulations_60", "r", run),
             # at 12:00 the first answer holds another analysis of the CME, but no simulation. At 15:00 it holds both.
             change("2010-05-08T12:00:00", "analyses", "b", other), change("2010-05-08T15:00:00", "simulations", "r", run),
             # on 9 May it is empty again, and the second search does not find the CME any more
             change("2010-05-09T12:00:00", "analyses", "b"), change("2010-05-09T12:00:00", "simulations", "r"),
             change("2010-05-09T18:00:00", "analyses_60", "a"), change("2010-05-09T18:00:00", "simulations_60", "r")]
    with tempfile.TemporaryDirectory() as folder:
        record = next_test.Record(written_record(Path(folder) / "log", {"2010-05": lines}))

    def known(text):
        found = record.at(hours(text)).cmes
        assert set(found) <= {NAME}
        c = found.get(NAME)
        return c and (sorted(x.speed for x in c.cones), len(c.runs))

    # The simulation brings the cone from which it started, with 600 km/s.
    assert record.remarks == [] and record.unreadable == 0
    assert known("2010-05-08T09:29") is None and known("2010-05-08T09:30") == ([600., 600.], 1)
    # The CME is half a day old. A missing simulation says nothing yet, and the first answer counts alone.
    assert known("2010-05-08T12:00") == ([900.], 0) and known("2010-05-08T15:00") == ([600., 900.], 1)
    assert known("2010-05-09T12:00") == ([600., 600.], 1) and known("2010-05-09T18:00") is None


def test_choice_of_the_forecasts(raw):
    """The first outlook that lists a CME gives its window. The later forecasts keep this window."""
    late = "2010-05-08T02:00:00-CME-001"                       # this CME is listed for the first time when its window is open
    lines = []
    for i in range(0, 200, 2):
        t = date(hours("2010-05-08T10:00") + i / 2)
        issued = f"{t:%Y-%m-%dT%H:%M:%S}"
        opens, closes = date(hours("2010-05-10T20:15") + i / 100), date(hours("2010-05-12T20:15") + i / 100)
        x = [("day 1", t, date(hours(issued) + 24)), (NAME, opens, closes)] + ([(late, t, closes)] if i > 40 else [])
        lines += [f"{issued},{name},{a:%Y-%m-%dT%H:%M:%S},{b:%Y-%m-%dT%H:%M:%S},0.4,0.2,0.1,0.05,-90,-40,-10,ok,,,,\n"
                  for name, a, b in x if t < closes]
    with tempfile.TemporaryDirectory() as folder:
        log = written_record(Path(folder) / "log", {}, "".join(lines) + "2010-05-12T16:00:00,day")
        outlooks, unreadable = next_test.read_outlooks(log)
    assert unreadable == 1
    chosen = next_test.forecasts(outlooks, hours("2010-05-01"), UNTIL)
    events = [f for f in chosen if f.kind == "realtime"]
    window = hours("2010-05-10T20:15"), hours("2010-05-12T20:15")
    assert {(f.name, f.opens, f.closes) for f in events} == {(NAME, *window)}
    issued = {f.issue: f"{date(f.outlook.issued):%d %H:%M}" for f in events}
    assert issued == {"launch": "08 10:00", "day before": "10 08:00", "opening": "10 20:00"}
    days = [f for f in chosen if f.kind == "daily"]
    assert [f"{date(f.outlook.issued):%d %H:%M}" for f in days] == ["08 10:00", "09 00:00", "10 00:00", "11 00:00", "12 00:00"]
    assert [f.odds for f in events] == [[.4, .2, .1, .05], [], []]


def test_window_from_the_record(raw):
    """A window from the record has the same inputs as one from the raw files."""
    lines = [change("2010-05-08T09:30:00", "analyses", "a", analysis(1, 1, "2010-05-08T09:00Z", 600., 40.)),
             change("2010-05-08T15:30:00", "simulations", "r", simulation(1, "2010-05-08T10:00Z", "2010-05-11T01:42Z"))]
    with tempfile.TemporaryDirectory() as folder:
        record = next_test.Record(written_record(Path(folder) / "log", {"2010-05": lines}))
    m = Measurements(raw, UNTIL)
    chosen = [next_test.Forecast("realtime", NAME, "opening", next_test.Outlook(ISSUE, "ok", {}), OPENS, CLOSES, [])]
    T = next_test.windows_of(chosen, record, m, {})
    w, c = Builder(read_catalogue(raw, UNTIL), m).window(ISSUE, OPENS, CLOSES, NAME)
    close([T[k][0] for k in tables.WINDOW], [w[k] for k in tables.WINDOW], 0)
    close([T.c[k][0] for k in tables.OF_CME], c[0], 0)
    assert not T["no_simulations"][0]


def test_state_from_the_record(raw):
    """The recorded state counts, with Dst as a depth and 500 km/s times 4 nT = 2 mV/m. Only the two slow values may come from
    the archives. The second outlook has no field and no ions, and the third one has no record."""
    text = (",".join(next_test.STATES) + "\n"
            "2010-05-09T18:00:00,0f78c5bc38,-35.5,9.25,500,4,0.75,,\n"
            "2010-05-09T18:30:00,0f78c5bc38,-36,,510,,,5.25,0.04\n"
            "2010-05-09T19:00:00,0f78c5bc38,-36,9\n"
            "yesterday,0f78c5bc38,-36,9,500,4,0.75,5.5,0.04\n")
    with tempfile.TemporaryDirectory() as folder:
        log = written_record(Path(folder) / "log", {"2010-05": []})
        assert next_test.read_states(log) == ({}, 0)
        (log / "outlook_states_2010-05.csv").write_text(text)
        (states, unreadable), record = next_test.read_states(log), next_test.Record(log)
        (log / "outlook_states_2010-06.csv").write_text(text.replace("southward", "bz"))
        stopped = False
        try:
            next_test.read_states(log)
        except SystemExit:
            stopped = True
    assert unreadable == 2 and len(states) == 2 and stopped
    m, t = Measurements(raw, UNTIL), [hours(f"2010-05-09T{x}") for x in ("18:00", "18:30", "19:00")]
    chosen = [next_test.Forecast("daily", "2010-05-09", "day 1", next_test.Outlook(x, "ok", {}), x, x + 24, []) for x in t]
    T, archive = next_test.windows_of(chosen, record, m, states), [Builder(None, m).state(x) for x in t]
    slow = [archive[0][k] for k in ("yearly_field", "storm_share")]
    found = [[T[k][i] for k in ("dst", "field", "speed", "electric", "ions", "yearly_field", "storm_share")] for i in range(3)]
    close(found[0], [35.5, 9.25, 500, 2, .75, *slow], 1e-12)
    close(found[1], [36, NAN, 510, NAN, NAN, 5.25, .04], 1e-12)
    close(found[2], [archive[2][k] for k in ("dst", "field", "speed", "electric", "ions", "yearly_field", "storm_share")], 0)
    assert abs(archive[0]["field"] - 9.25) > .1                # the archives hold another field


def test_rehearsal(raw):
    """The record of a rehearsal gives the odds that it announced, and it gives the three forecasts of the CME."""
    places, m = rehearsal.RAW, Measurements(raw, UNTIL)
    try:
        rehearsal.RAW = raw
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log"
            assert rehearsal.write_record(log, hours("2010-05-01"), UNTIL, 3., m) == 31 * 8
            (outlooks, unreadable), record = next_test.read_outlooks(log), next_test.Record(log)
            states, lost = next_test.read_states(log)
    finally:
        rehearsal.RAW = places
    chosen = next_test.forecasts(outlooks, hours("2010-05-01"), UNTIL)
    T = next_test.windows_of(chosen, record, m, states)
    assert lost == 0 and sorted(states) == [o.issued for o in outlooks]
    # Both lists are empty when the month begins, and the record says so.
    assert unreadable == record.unreadable == 0 and record.remarks == []
    own = np.flatnonzero(T["id"] == NAME)
    assert T["issue"][own].tolist() == ["launch", "day before", "opening"]
    assert T.n == 3 + 30 + 29 + 28                             # first, second and third days that end before 1 June
    # The analysis was filed at 9:00, when an outlook was issued. The window opens on 10 May at 15:20.
    assert [f"{date(t):%d %H:%M}" for t in T["t"][own]] == ["08 09:00", "10 03:00", "10 15:00"]
    M, p, _ = read_parameters(VERSIONS / "model_version2.1.toml")
    odds, announced = M.odds(p, M.numbers(T), next_test.LOGGED), [i for i, f in enumerate(chosen) if f.odds]
    close(odds[announced], [chosen[i].odds for i in announced], 5.1e-5)                # four digits are written


def test_missing_simulations_are_noticed(raw):
    """One CME that points to the Earth is 25 hours old, or five that do not; and when the last run came in."""
    def down(number, margin, age, last_run):
        catalogue = Catalogue({}, [], [])
        for i in range(number + 1):                            # the last one is ten days old and only brings a run
            c = CME(str(i), -240. if i == number else -age)
            c.cones = [Cone(c.start + 1, 500., 0., 0., 40., c.start + 5, True, False, 1, 1, margin)]
            c.runs = [Run(last_run, NAN, False)] if i == number else []
            catalogue.cmes[c.name] = c
        return next_test.simulations_down(catalogue, 0.)

    assert down(1, 5., 25., -26.) and not down(1, 5., 25., -24.) and not down(1, 5., 23., -26.) and not down(1, -5., 25., -26.)
    assert down(5, -5., 25., -97.) and not down(5, -5., 25., -95.) and not down(4, -5., 25., -97.)


# ---------------------------------------------------------------- the downloaded data
def wild_series(s, t):
    """The series with wild values from the time t on."""
    values, first = s.values.copy(), s.index(t)
    values[first:] = np.resize((-3000., 9000., 9000., -3000., 9000.), len(values[first:]))
    return Series(s.first, s.rate, values)


def with_wild_future(catalogue, m, t):
    """The catalogue and the measurements with a wild value for everything that was published after the time t."""
    m = copy.copy(m)
    m.hourly = dict(dst=wild_series(m.hourly["dst"], t - 2 + 1e-6), field=wild_series(m.hourly["field"], t - 45 * 24))
    m.five = {name: wild_series(s, t) for name, s in m.five.items()}
    m.ace = {name: wild_series(s, t - 1.1 + 1e-6) for name, s in m.ace.items()}
    m.symh = wild_series(m.symh, t)
    other = copy.copy(catalogue)
    other.cmes = dict(catalogue.cmes)

    def crazy(known):
        return Cone(known, 5900., 0., 0., 90., t - 30, True, False, 10 ** 6, 99, 90.)

    for c in catalogue.cmes.values():
        if t - 150 < c.start < t + 100:
            e = CME(c.name, c.start)
            e.cones = [x if x.known <= t else crazy(x.known) for x in c.cones] + [crazy(t + .01)]
            e.runs = [r if r.known <= t else Run(r.known, t + 30, False) for r in c.runs] + [Run(t + .01, t + 30, False)]
            other.cmes[c.name] = e
    return other, m


def test_downloaded_data(number):
    """No input of a random window changes when everything that was published later is replaced."""
    first, until, g = hours("2010-04-01"), hours(PERIODS[-1][1]), np.random.default_rng(7)
    catalogue, m = read_catalogue(RAW, until), Measurements(RAW, until)
    inputs, cmes, replaced, years = [k for k in tables.WINDOW if k != "depth"], 0, 0, set()
    for t in first + g.random(number) * (until - first - 120):
        opens = t + g.choice([0, 18, 42, 66])
        closes = opens + g.choice([24, 36, 48])
        a = Builder(catalogue, m).window(t, opens, closes)
        b = Builder(*with_wild_future(catalogue, m, t)).window(t, opens, closes)
        close([a[0][k] for k in inputs], [b[0][k] for k in inputs], 0)
        assert len(a[1]) == len(b[1])
        close(a[1], b[1], 0)
        cmes += len(a[1])
        years.add(date(t).year)
        # Where hours of ACE are missing, five-minute values of the OMNI set stand in. They were published weeks later.
        early = copy.copy(m)
        early.five = {name: wild_series(s, t - 24) for name, s in m.five.items()}
        now = Builder(catalogue, early).state(t)
        replaced += not np.allclose([now[k] for k in inputs if k in now], [a[0][k] for k in inputs if k in now], equal_nan=True)
    print(f"  {number} windows of {min(years)} to {max(years)} with {cmes} CMEs: no input changed.\n  In {replaced} of them "
          "values of the OMNI set stand in for missing hours of ACE. They were measured before the issue but published weeks later.")


# ---------------------------------------------------------------- all tests
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=int, default=0, metavar="N")
    options, begun, failed = parser.parse_args(), time.time(), 0
    places = fetch.RAW, fetch.RECEIPTS
    with tempfile.TemporaryDirectory() as folder:
        raw = invent(Path(folder) / "raw")
        jobs = [(job, raw) for name, job in globals().items() if name.startswith("test_")]
        jobs.pop()                                            # the last one needs the downloaded data
        if options.data:
            jobs.append((test_downloaded_data, options.data))
        for job, argument in jobs:
            name, said = job.__name__[5:].replace("_", " "), io.StringIO()
            try:
                with contextlib.redirect_stdout(said):        # the programs print a lot that does not matter here
                    job(argument)
                print("passed:", name, flush=True)
            except Exception as e:
                failed += 1
                line = [x.lineno for x in traceback.extract_tb(e.__traceback__) if x.filename == __file__][-1]
                print("FAILED:", name, f"(line {line}, {type(e).__name__}: {e})", flush=True)
            if job is test_downloaded_data:
                print(said.getvalue(), end="")
            fetch.RAW, fetch.RECEIPTS = places
    print(f"{failed} tests failed" if failed else f"all {len(jobs)} tests passed", f"after {time.time() - begun:.0f} s")
    sys.exit(int(failed > 0))


if __name__ == "__main__":
    main()
