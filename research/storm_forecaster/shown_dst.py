"""Hourly Dst as users saw it in real time.

  shown_dst.py KYOTO_FILE LEVEL_FOLDER OUT

The page of the World Data Center in Kyoto shows preliminary values of the last days. They follow the same storms as the values that are
computed later, but they are counted from another zero level, which has its own daily course. All hours that are shown together have the
same level. It does not change at the beginning of a month: during the first days the level of the month before goes on, and about a week
later all shown values move to a new one. LEVEL_FOLDER holds, for each month and each hour of the day,

  ql_offset.csv   the shown minus the later value [nT] after this change (from archived pages and from the quiet days of the four Dst stations),
  ql_jump.csv     the change of the zero level of the later values from the month before, which the shown values do not have.

Two series are written, hourly from 1995-01-01 to 2026-12-31, as Float64. A value stays as it was last shown, seven days after its hour.
  shown_late.f64    for issues from day 9 of a month on: the hours of the month at its own level, those of day 1 at the earlier one
  shown_early.f64   for issues on days 1 to 8: the hours of these days at the earlier level
Hours of months without a known level are NaN; the archive is used there. KYOTO_FILE holds lines "2004-01-01T00:29:30Z,-31,10".
"""
import sys
import numpy as np

LAST_EARLY_DAY = 8
FIRST, LAST = np.datetime64('1995-01-01T00'), np.datetime64('2026-12-31T23')

def later_values(path):
    """the values that were computed later, for every hour"""
    out = np.full(int((LAST - FIRST).astype(int)) + 1, np.nan)
    for line in open(path):
        time, value = line.split(',')[:2]
        if time[:2] == '20' and abs(float(value)) < 2000: out[(np.datetime64(time[:13]) - FIRST).astype(int)] = float(value)
    return out

def levels(path):
    """{month: 24 values}"""
    rows = [line.strip().split(',') for line in open(path)][1:]
    return {np.datetime64(r[0], 'M'): np.array(r[1:25], float) for r in rows if len(r) >= 25 and np.isfinite(np.array([x or 'nan' for x in r[1:25]], float)).all()}

def shown(values, offset, jump):
    """the versions (late, early) of all hours before the choice by day"""
    time = FIRST + np.arange(len(values)); month = time.astype('datetime64[M]'); hour = (time - time.astype('datetime64[D]')).astype(int); late, early = np.full(len(values), np.nan), np.full(len(values), np.nan)
    for m in np.unique(month):
        if m not in offset: continue
        on = month == m; before = m - np.timedelta64(1, 'M'); late[on] = values[on] + offset[m][hour[on]]
        early[on] = values[on] + (offset[before] + jump[m])[hour[on]] if before in offset and m in jump else late[on]
    return np.round(late), np.round(early), (time.astype('datetime64[D]') - month.astype('datetime64[D]')).astype(int) + 1

def main(kyoto, folder, out):
    late, early, day = shown(later_values(kyoto), levels(f'{folder}/ql_offset.csv'), levels(f'{folder}/ql_jump.csv'))
    np.where(day == 1, early, late).astype('<f8').tofile(f'{out}/shown_late.f64'); np.where(day <= LAST_EARLY_DAY, early, late).astype('<f8').tofile(f'{out}/shown_early.f64')
    print(f'{np.isfinite(late).sum()} hours with a known level; early minus late version: rms {np.sqrt(np.nanmean((early - late)**2)):.2f} nT')

if __name__ == '__main__': main(*sys.argv[1:])
