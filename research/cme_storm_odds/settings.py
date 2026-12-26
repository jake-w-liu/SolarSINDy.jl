"""Folders, public sources, periods and frozen numbers. Every other program of this folder reads them here.

The environment variable STORM_ODDS_HOME names the folder that holds the downloads, the tables and the results.
Without it the programs use the folder storm_odds_data below the present folder.
"""
import os
from pathlib import Path

HOME = Path(os.environ.get("STORM_ODDS_HOME", "storm_odds_data")).absolute()
RAW = HOME / "raw"
TABLES = HOME / "tables"
REPAIRED_TABLES = HOME / "tables_repaired"      # made without the known errors of the data, see below
RESULTS = HOME / "results"
HERE = Path(__file__).absolute().parent
VERSIONS = HERE / "versions"      # the parameter files that are compared; they are never changed

# ---------------------------------------------------------------- public sources
USER_AGENT = "space-weather-client/1.0"      # every request names this program and nothing about its user
DONKI = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/"
EVERY_VERSION = "&mostAccurateOnly=false&completeEntryOnly=false&version=ALL"
ACE = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/monthly/{first:%Y%m}_ace_"
ACE_DAY = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily/{first:%Y%m%d}_ace_"
SPDF = "https://spdf.gsfc.nasa.gov/pub/data/omni/"
# In the addresses {first} and {last} stand for the first and the last day of a month, and {next} for the first day
# of the next month. The files of the OMNI set hold one year each. In the files of one day {first} is this day.
SOURCES = {
    # CME catalogue of NASA/CCMC: all versions of the CMEs, their newest version, the analyses of the images of the
    # coronagraphs, the simulations, and the shocks at the spacecraft (these only for constants.py)
    "cmes": DONKI + "CME?startDate={first}&endDate={last}" + EVERY_VERSION,
    "cmes_latest": DONKI + "CME?startDate={first}&endDate={last}",
    "analyses": DONKI + "CMEAnalysis?startDate={first}&endDate={last}" + EVERY_VERSION,
    "simulations": DONKI + "WSAEnlilSimulations?startDate={first}&endDate={last}",
    "shocks": DONKI + "IPS?startDate={first}&endDate={last}&catalog=ALL&version=ALL",
    # hourly means of the spacecraft ACE as they were shown in real time: ions, solar wind, magnetic field
    "epam": ACE + "epam_1h.txt",
    "swepam": ACE + "swepam_1h.txt",
    "mag": ACE + "mag_1h.txt",
    # the same instruments with every measurement, in one file for each day; only for the repaired tables
    "epam_day": ACE_DAY + "epam_5m.txt",
    "swepam_day": ACE_DAY + "swepam_1m.txt",
    "mag_day": ACE_DAY + "mag_1m.txt",
    # the index SYM-H of every minute
    "symh": "https://cdaweb.gsfc.nasa.gov/hapi/data?id=OMNI_HRO_1MIN&time.min={first}T00:00:00Z"
            "&time.max={next}T00:00:00Z&parameters=SYM_H&format=csv",
    # hourly and five-minute values of the OMNI set
    "omni_hourly": SPDF + "low_res_omni/omni2_{first:%Y}.dat",
    "omni_5min": SPDF + "high_res_omni/omni_5min{first:%Y}.asc",
}
# List of the CMEs that were measured near the Earth, by Richardson and Cane; only for constants.py.
ICME_TABLE = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"

# ---------------------------------------------------------------- periods
FIRST_MONTH = "2010-01-01"      # first month of the files; the first forecast is issued two months later
# Windows at random times are built period by period, each with the same start of its random numbers. The served
# parameters come from these three periods. The third one begins before the end of the second one, because it was
# added later; times of issue that would count twice are left out. A later end adds one more period, from the end of
# the last one to the new date.
PERIODS = [("2010-03-01", "2023-01-01"), ("2023-01-01", "2026-07-15"), ("2026-06-30", "2026-12-01")]
# The form, the inputs and the settings of the model were chosen on the windows before this date.
CHOICES_END = "2023-01-01"

# ---------------------------------------------------------------- known errors of the data
# The data of the served fit contain three errors that were found after it. README.md describes them and their effect.
# tables.py, fit.py and score.py repeat the served fit and keep the errors. With the option --repaired they remove them,
# and refit.py always removes them.
#
# 1. In some sets of cone values a number such as 999 degrees stands for a missing value. The repaired tables leave these
#    sets out, as the program that is served does.
# 2. From this month on the hourly files of ACE hold the mean of the last minutes of an hour and not that of the whole hour.
#    The repaired tables take the means from the files with every measurement.
LAST_VALUES_FROM = "2026-03-01"
# 3. In these periods, given by their first and last day, the direction of the real-time magnetic field of ACE was wrong.
#    It was turned about the line from the Sun to the Earth. The repaired tables leave out all windows that were issued
#    then. refit.py looks for new periods of this kind and stops until they are entered here.
TURNED_FIELD = [
    ("2011-11-07", "2011-11-10"),
    ("2012-01-22", "2012-01-30"),
    ("2012-02-07", "2012-02-13"),
    ("2012-05-11", "2012-05-14"),
    ("2012-05-21", "2012-05-30"),
    ("2013-05-08", "2013-05-14"),
    ("2014-08-14", "2014-08-19"),
    ("2015-04-24", "2015-04-25"),
    ("2015-10-01", "2015-10-01"),
    ("2015-10-15", "2015-11-04"),
    ("2016-06-01", "2016-06-15"),
    ("2016-08-11", "2016-08-25"),
    ("2017-06-05", "2017-06-07"),
    ("2017-07-03", "2017-07-05"),
    ("2017-07-31", "2017-09-14"),
    ("2025-02-15", "2025-02-21"),
    ("2026-08-10", "2026-08-10"),
]

# ---------------------------------------------------------------- frozen numbers
# The following numbers were fitted once, on the CMEs before 2023, and are frozen since then. The program constants.py
# repeats this work.
#
# Arrival. The hours from 21.5 solar radii to the Earth are exp(log_transit_600) * (speed / 600)^transit_exponent. This
# time is averaged with the simulated arrival plus simulation_shift hours. The storm of a CME follows its arrival. A window
# therefore catches half of the storms of a CME that was expected opening_shift hours before it opens, or end_shift hours
# before it ends. The chance changes from nearly 0 to nearly 1 around these two times; softness is the scale of the change.
ARRIVAL = dict(log_transit_600=4.239, transit_exponent=-0.314, simulation_weight=0.65, simulation_shift=4.3,
               softness=8.5, opening_shift=10.0, end_shift=6.0)
# Reach. Weights of the logarithm of the odds that a CME disturbs the Earth. Their meaning stands in the parameter files.
REACH = dict(standard=(-2.28, 1.17, -0.27, 2.18, 0.82, 0.34, 0.92), waiting=(-0.17, 1.88, -0.97, 1.14), waiting_hours=24.0)
# Spread. Hours from the expected arrival to the shock: median and the ranges that hold 68 and 90 percent of the events.
SPREAD = dict(
    with_simulation=dict(events=259, centre=-1.5, range68=(-12.6, 13.6), range90=(-23.6, 26.7)),
    without_simulation=dict(events=49, centre=9.1, range68=(-17.9, 26.9), range90=(-26.5, 49.3)),
)
