"""Scores the training years of a run on many more storms than the development years hold.   score_training.py RUN        (VIEW=0|1)

Trees exclude the row's calendar group, as does the second-equation slope. The equation, wind spread
and quantile calibration share all training years. These are training diagnostics, not independent forecasts.
The present method has no stored forecasts here. References: the published storm equations with the same wind, travel time
and start value, and the last known level. Intervals are 95 % intervals from a bootstrap of whole weeks.
"""
import os, sys
import numpy as np
from train import read_split, require_assessment
from score import masks, archive_dst, ROOT, TABLE, VIEW, PastErrors, Weeks, arr, below, crps, mark, quantiles, shown_minus_archive, warnings
NAMES = ("O'Brien", "O'Brien, predicted wind", 'Burton', 'Burton, predicted wind'); HOURS = range(1, 8)

def collect(run):
    f = ROOT + f'runs/{run}/'
    require_assessment(read_split(f)['train'][1] + 7)
    z = np.load(f + 'range_training.npz')
    if not masks(f)[0][z['rows']].all():
        raise ValueError('training diagnostics contain a row outside the training mask')
    issue = np.array(arr(TABLE + 'issues.i64', np.int64)); view = np.array(arr(TABLE + 'views.i8', np.int8)); at = np.where(view[z['rows']] == VIEW)[0]; at = at[np.argsort(issue[z['rows'][at]])]; r = z['rows'][at]
    v = np.clip(np.array(arr(f + 'final.f32', np.float32, 8)[r], float), -2000, 100); v[:, 7] = np.minimum(v[:, 7], v[:, :7].min(1)); q = z['q'][at].astype(float); t = issue[r]//60 - 1; assert len(np.unique(t)) == len(t)
    d = dict(t=t, y=np.array(arr(TABLE + 'targets.f32', np.float32, 7)[r], float), new=v, q=q, prob=z['probabilities'], tail=float(z['tail']), level=np.array(arr(f + 'level.f32', np.float32)[r], float), last=np.array(arr(f + 'persistence.f32', np.float32)[r], float), size=np.array(arr(TABLE + 'wind_size.f32', np.float32)[r], float))
    R = np.array(arr(f + 'references.f32', np.float32).reshape(-1, 4, 7)[r], float); return d, {**{n: {h: R[:, j, h-1] for h in HOURS} for j, n in enumerate(NAMES)}, 'last level': {h: d['last'] for h in HOURS}}

def main(run):
    d, grid = collect(run); t = d['t']; now = archive_dst(t) + (shown_minus_archive(t) if VIEW == 1 else 0); w = Weeks(t, 2000); i5, i95 = np.argmin(abs(d['prob'] - .05)), np.argmin(abs(d['prob'] - .95)); start = d['last']
    print(('archive', 'received')[VIEW], 'view,', len(t), 'hours of the training years', np.datetime64('1995-01-01T00') + np.timedelta64(int(t[0]), 'h'), 'to', np.datetime64('1995-01-01T00') + np.timedelta64(int(t[-1]), 'h'))
    cells = {'all hours': np.ones(len(t), bool), **{f'start <= {x}': start <= x for x in (-50, -100, -150, -200)}, **{f'V*B >= {x} mV/m': d['size'] >= x for x in (5, 10, 15)}}
    for h in HOURS:
        y = d['y'][:, h-1]; ok = np.isfinite(y) & np.all([np.isfinite(g[h]) for g in grid.values()], 0); q = d['q'][:, h-1]; inside = (y >= q[:, i5]) & (y <= q[:, i95]); print(f'\n=== {h} h, {ok.sum()} hours')
        for name, m in cells.items():
            m = m & ok; r = lambda p: np.sqrt(np.mean((p[m] - y[m])**2))
            if m.sum() < 50: continue
            iv = {k: w.rms_diff(np.nan_to_num(d['new'][:, h-1] - y), np.nan_to_num(g[h] - y), m) for k, g in grid.items()}; low, high = np.mean(y[m] < q[m, i5]), np.mean(y[m] > q[m, i95])
            print(f'  {name:16s} n={m.sum():6d} new {r(d["new"][:, h-1]):6.2f} bias {np.mean(d["new"][m, h-1] - y[m]):5.1f} | ' + ' | '.join(f'{k} {r(g[h]):.2f}{mark(iv[k])}' for k, g in grid.items()) + f' | range holds {100*np.mean(inside[m]):.1f}%, below it {100*low:.1f}%, above it {100*high:.1f}%')
        ref = PastErrors(grid["O'Brien, predicted wind"][h][ok], start[ok], y[ok]).values(grid["O'Brien, predicted wind"][h][ok], start[ok]); a, b = crps(quantiles(q[ok], d['prob'], d['tail']), y[ok]), crps(ref, y[ok]); full = np.zeros(len(t)); full2 = full.copy(); full[ok], full2[ok] = a, b
        print(f"  ranked probability score new {a.mean():.3f}, O'Brien with its errors of the same years {b.mean():.3f}{mark(w.mean_diff(full, full2, ok))}")
        for lim in (-50., -100., -200.):
            ev = y[ok] <= lim; p = below(q[ok], d['prob'], d['tail'], lim); b1, b2 = (p - ev)**2, ((ref <= lim).mean(1) - ev)**2; full[ok], full2[ok] = b1, b2; k = np.digitize(p, [.02, .1, .3, .5, .7, .9])
            if ev.sum() >= 20: print(f"  odds of {lim:.0f} nT ({ev.sum()} hours): Brier x1000 new {1e3*b1.mean():.3f}, O'Brien {1e3*b2.mean():.3f}{mark(w.mean_diff(full, full2, ok))}; stated -> happened: " + ' '.join(f'{p[k == j].mean():.2f}->{ev[k == j].mean():.2f}({(k == j).sum()})' for j in range(7) if (k == j).sum() >= 20))
    warnings(d, grid, now, (-50., -100., -200.))

if __name__ == '__main__': main(sys.argv[1])
