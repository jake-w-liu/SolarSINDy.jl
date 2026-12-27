"""Scores the forecasts made between the full hours, and those made with lost data, against references that have the same data.

  score_lost.py FIRST_YEAR LAST_YEAR RUN [RUN ...]        VIEW=0 archive, VIEW=1 wind as received

Rows are grouped by the minutes since the full hour, or by the kind of loss and the age of the newest data. References: the newest measured level, and the equations of
O'Brien and McPherron and of Burton et al. started from it, with the wind that is known.
"""
import sys
import numpy as np
from score import collect, Weeks, mark, VIEW

NAMES = {1: 'wind late', 2: 'plasma lost', 3: 'wind lost', 4: 'minute index lost', 5: 'hourly Dst late', 6: 'Dst and index late', 7: 'no storm index'}
def groups(d):
    after = d['minute'] % 60; on = d['kind'] == 0; yield 'between the full hours', on
    for a, b in ((5, 10), (15, 25), (30, 40), (45, 55)): yield f'{a} to {b} min after the hour', on & (after >= a) & (after <= b)
    for k, name in NAMES.items():
        on = d['kind'] == k; yield name, on
        if k in (1, 2):
            age = d['field_age' if k == 1 else 'plasma_age']/12
            for a, b in ((0, 1.5), (1.5, 3.5), (3.5, 8), (8, 16), (16, 30), (30, 200)): yield f'{name} {a}-{b} h', on & (age > a) & (age <= b)
        if k == 5:
            # Received rows can have a fresh *estimate* while quick-look Dst is many days late.
            delay = np.where(d['view'] == 1, (d['minute'] - d['arrived']) / 60, d['dst_age']//12)
            for a in np.unique(delay[on]):
                yield f'{name} {a:g} h', on & (delay == a)
        if k == 6:                                        # hours since the newest value of the index or the end of the last known hour of Dst; the wind has stopped as well or not
            silent = np.minimum(d['index_age'], d['dst_age'])/12; stopped = np.minimum(d['field_age'], d['plasma_age']) > 1
            for text, which in (('all data', stopped), ('storm level', ~stopped)):
                for a, b in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24)): yield f'{text} silent {a}-{b} h', on & which & (silent > a) & (silent <= b)

def main(first, last, runs):
    d = collect(runs, (first, last), other=True); w = Weeks(d['t']); H = (1, 2, 3, 4, 6, 7); bad = []; print('other rows;', ('archive', 'wind as received')[VIEW], len(d['t']), 'rows')
    low_coverage = []
    for name, g in groups(d):
        for cell, m in (('all', g), ('start <= -50', g & (d['level'] <= -50)), ('observed <= -100', None)):
            line = []
            for h in H:
                y = d['y'][:, h-1]; ok = np.isfinite(y) & np.isfinite(d['last']) & np.isfinite(d['ref'][:, :, h-1]).all(1) & ((g & (y <= -100)) if m is None else m)
                n = int(ok.sum())
                if n < 30: continue
                r = lambda f: np.sqrt(np.mean((f - y)[ok]**2)); R = {'last level': d['last'], "O'Brien": d['ref'][:, 0, h-1], "O'Brien pred.": d['ref'][:, 1, h-1], 'Burton': d['ref'][:, 2, h-1], 'Burton pred.': d['ref'][:, 3, h-1]}
                best = min(R, key=lambda k: r(R[k])); new = d['new'][:, h-1]; iv = w.rms_diff(np.where(ok, new - y, 0), np.where(ok, R[best] - y, 0), ok); q = np.clip(d['q'][:, h-1], -2000., 100.)
                covered = int(np.count_nonzero(ok & (y >= q[:, 1]) & (y <= q[:, 5])))
                # Compare exact counts. For example, 196/231 rounds to 85% but falls short.
                # The groups between hours have no simulated loss and are assessed separately.
                if n >= 200 and np.all(d['kind'][ok] != 0) and 100 * covered < 85 * n:
                    low_coverage.append((name, cell, h, covered, n))
                if r(new) > r(R[best]): bad.append((name, cell, h))
                line.append(f'{h}h n={n} {r(new):.2f}{mark(iv)}/{r(d["core"][:, h-1]):.2f}/{r(R[best]):.2f} ({best}) {100*covered/n:.2f}% ({covered}/{n})')
            if line: print(f'{name:28s} {cell:17s} ' + ' | '.join(line))
    print('new above the best reference:', bad)
    print('loss cells below 85% with at least 200 targets:', low_coverage)

if __name__ == '__main__': main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
