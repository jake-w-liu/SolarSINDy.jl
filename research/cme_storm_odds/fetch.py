"""Downloads the public files that the tables need.

usage: python fetch.py [--from DATE] [--until DATE] [--constants] [--daily]

Both dates are the first day of a month; without them the program takes the time from 2010-01-01 to 2026-12-01. It can be
stopped and started again at any time. A file that is there is asked for again only if it was downloaded less than sixty
days after the end of its month (or year), because the sources still change then, and if this was more than a day ago.

A new answer must be readable by the same reader that the tables use. It must also hold at least nine tenths of what the
present file holds. Otherwise the present file stays. The time of every download is written to receipts.csv, together with
the address, the size and the SHA-256 of the answer. --constants adds the two lists that only constants.py needs. --daily
adds the files of single days that the repaired tables need from March 2026 on; refit.py asks for them by itself.
"""
import argparse
import calendar
import csv
import datetime as dt
import hashlib
import http.client
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from settings import FIRST_MONTH, ICME_TABLE, LAST_VALUES_FROM, PERIODS, RAW, SOURCES, USER_AGENT
from sources import DAILY, NO_FILE, YEARLY, Damaged, date, file_of, hours, months, read, read_icme
from tables import end_date

CONNECTIONS = 2
PAUSES = (5, 15, 45, 120)              # seconds before the second and every further attempt
SETTLED = dt.timedelta(days=60)
MOST_FAILURES = 6                      # then the source is down or refuses, and the program asks no more
RECEIPTS = RAW / "receipts.csv"
LOCK = threading.Lock()


class File(NamedTuple):
    path: Path
    url: str
    check: Callable                    # reads a file of this kind, or ends in the exception Damaged
    end: dt.datetime                   # end of the time that the file covers


def now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)


def amount(content):
    """Number of entries of a list, or number of valid values."""
    if isinstance(content, list):
        return len(content)
    return sum(int(np.isfinite(values).sum()) for values in content.values())


def ask(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=240) as answer:
        return answer.read()


def replace(path, body, check):
    """Puts `body` in the place of the file `path` if `check` can read it. Returns the reason why not, or nothing."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    try:
        new = amount(check(part))
    except Damaged as e:
        part.unlink()
        return f"the answer cannot be used: {e.reason}"
    try:
        old = amount(check(path)) if path.exists() else 0
    except Damaged:
        old = 0
    if new < .9 * old:
        part.unlink()
        return f"the answer holds only {new} of the {old} values of the present file"
    os.replace(part, path)
    return ""


def download(url, path, check, pauses=PAUSES, ask=ask):
    """Asks for `url` until the answer can be stored as `path`. Returns a sentence about a problem, or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    problem = ""
    for pause in (0, *pauses):
        time.sleep(pause)
        try:
            body = ask(url)
        except urllib.error.HTTPError as e:
            problem = f"the server answers with status {e.code}"
            if e.code == 404 and "_ace_" in path.name:
                body = (NO_FILE + "\n").encode()              # no data of this instrument
            elif e.code in (401, 403, 404):
                break                                         # the server refuses, or it has no such file
            else:
                continue
        except (OSError, http.client.HTTPException) as e:     # the second one means an answer that ends too early
            problem = f"no complete answer ({e})"
            continue
        if path.suffix == ".json" and not body.strip():
            body = b"[]"                                      # the catalogue sends an empty text when it has no entries
        problem = replace(path, body, check)
        if not problem:
            name, digest = path.relative_to(RAW).as_posix(), hashlib.sha256(body).hexdigest()
            row = [f"{now():%Y-%m-%dT%H:%M:%SZ}", name, url, len(body), digest]
            with LOCK, open(RECEIPTS, "a", newline="") as f:
                csv.writer(f).writerow(row)
            time.sleep(.3)
            return ""
    return problem + ("; the present file stays" if path.exists() else "")


def wanted(first, until, kinds):
    """All files for the time from `first` to `until`."""
    for kind in kinds:
        if kind in YEARLY:
            # the hourly values are needed from the year before on, for the mean field of a year
            years = range(date(first).year - (kind == "omni_hourly"), date(until - 1).year + 1)
            parts = [(dt.date(y, 1, 1), dt.date(y, 12, 31)) for y in years]
        elif kind in DAILY:
            days = [date(t).date() for t in np.arange(max(first, hours(LAST_VALUES_FROM)), until, 24)]
            parts = [(day, day) for day in days]
        else:
            parts = [(dt.date(y, m, 1), dt.date(y, m, calendar.monthrange(y, m)[1])) for y, m in months(first, until)]
        for a, b in parts:
            after = b + dt.timedelta(days=1)
            place = kind, a.year, a.month, a.day
            yield File(path=file_of(RAW, *place), url=SOURCES[kind].format(first=a, last=b, next=after),
                       check=lambda path, place=place: read(path, *place), end=dt.datetime.combine(after, dt.time()))


def times_of_download():
    """The newest time of download of every file, from the receipts."""
    if not RECEIPTS.exists():
        return {}
    with open(RECEIPTS, newline="") as f:
        return {row[1]: dt.datetime.fromisoformat(row[0].rstrip("Z")) for row in csv.reader(f) if len(row) == 5}


def due(file, received):
    """Whether a file is missing, or was downloaded before its content had settled and more than a day ago."""
    if not file.path.exists():
        return True
    t = received.get(file.path.relative_to(RAW).as_posix())
    if t is None:
        t = dt.datetime.fromtimestamp(file.path.stat().st_mtime, dt.timezone.utc).replace(tzinfo=None)
    return t < file.end + SETTLED and now() - t > dt.timedelta(days=1)


def fetch(first, until, constants=False, daily=False):
    """Downloads everything that is due. Returns the sentences about the files that failed."""
    if until > hours(f"{now():%Y-%m}-01"):
        raise SystemExit("fetch.py stops: this period is not over yet")
    RAW.mkdir(parents=True, exist_ok=True)
    received, begun, done, failed = times_of_download(), time.time(), 0, []
    kinds = [kind for kind in SOURCES if (constants or kind != "shocks") and (daily or kind not in DAILY)]
    files = list(wanted(first, until, kinds))
    if constants:
        files.append(File(RAW / "icme/icmetable2.htm", ICME_TABLE, read_icme, dt.datetime(2023, 1, 1)))
    jobs = [file for file in files if due(file, received)]
    print(f"{len(files)} files belong to this period, {len(jobs)} of them are asked for", flush=True)

    def work(file):
        nonlocal done
        if len(failed) >= MOST_FAILURES:
            return
        problem = download(file.url, file.path, file.check)
        with LOCK:
            done += 1
            if problem:
                failed.append(f"{file.path.relative_to(RAW).as_posix()}: {problem}")
                print("  " + failed[-1], flush=True)
            if done % 100 == 0:
                print(f"  {done} of {len(jobs)} after {(time.time() - begun) / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(CONNECTIONS) as pool:
        list(pool.map(work, jobs))
    if len(failed) >= MOST_FAILURES:
        print("  too many files failed; the others were not asked for")
    print(f"finished after {(time.time() - begun) / 60:.1f} min; files that failed: {len(failed)}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="first", type=end_date, default=hours(FIRST_MONTH))
    parser.add_argument("--until", type=end_date, default=hours(PERIODS[-1][1]))
    parser.add_argument("--constants", action="store_true", help="also download the lists for constants.py")
    parser.add_argument("--daily", action="store_true", help="also download the files for the repaired tables")
    options = parser.parse_args()
    sys.exit(1 if fetch(options.first, options.until, options.constants, options.daily) else 0)


if __name__ == "__main__":
    main()
