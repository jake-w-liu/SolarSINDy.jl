"""Scores the forecasts of storms that a run has never seen, in both views: every hour from three days before to three days after each
hour that was left out because of its Dst (`leave_out`) or because of its wind (`leave_out_wind`).   score_unseen.py RUN

Conditions marked with (o) use the outcome. Selecting by it rewards forecasts that are too deep; the same holds, for a run without deep
storms, for every condition on these storms that is not deeper than its limit. They are reported and do not decide.

References: the published storm equations with the same wind, travel time and start value, and the last known level. Intervals are 95 %
intervals from a bootstrap of whole storms; a star marks an interval below zero (new is better), an exclamation mark one above zero.
"""
import os, sys
import numpy as np
os.environ.setdefault('BOOT', '2000')
from train import read_split, require_assessment, has_holdout
from score import masks, ROOT, TABLE, arr, below, crps, quantiles, PastErrors
STEPS = range(1, 8)

def rows(run, view):
    f = ROOT + f'runs/{run}/'
    s = read_split(f)
    require_assessment(s['train'][1] + 7)
    if not has_holdout(s):
        raise ValueError('a held-out storms split is required')
    issue = np.array(arr(TABLE + 'issues.i64', np.int64)); kind = np.array(arr(TABLE + 'kinds.i8', np.int8)); vw = np.array(arr(TABLE + 'views.i8', np.int8)); z = np.load(f + 'range.npz')
    if not np.array_equal(np.flatnonzero(masks(f)[1]), z['rows']):
        raise ValueError('ranges contain the wrong held-out rows')
    at = np.where((kind[z['rows']] == 0) & (issue[z['rows']] % 60 == 0) & (vw[z['rows']] == view))[0]; r = z['rows'][at]; m = np.array(arr(f + 'final.f32', np.float32, 8)[r], float); v = np.clip(m, -2000, 100); v[:, 7] = np.minimum(v[:, 7], v[:, :7].min(1))
    d = dict(t=issue[r]//60 - 1, y=np.array(arr(TABLE + 'targets.f32', np.float32, 7)[r], float), new=v, core=np.array(arr(f + 'base.f32', np.float32, 8)[r, :7], float), q=z['q'][at].astype(float), level=np.array(arr(f + 'level.f32', np.float32)[r], float), ref=np.array(arr(f + 'references.f32', np.float32).reshape(-1, 4, 7)[r], float))
    d['last'] = np.array(arr(f + 'persistence.f32', np.float32)[r], float)
    d['size'] = np.array(arr(TABLE + 'wind_size.f32', np.float32)[r], float); d['prob'], d['tail'], d['limit'], d['wind'] = z['probabilities'], float(z['tail']), s.get('leave_out'), s.get('leave_out_wind'); o = np.argsort(d['t']); d = {k: (x[o] if isinstance(x, np.ndarray) and len(x) == len(o) and k != 'prob' else x) for k, x in d.items()}
    d['storm'] = np.concatenate([[0], np.cumsum(np.diff(d['t']) > 24)]); d['others'] = past(run, view, r); return d

def past(run, view, left_out):
    """errors of O'Brien's equation in all hours that are not left out, for its ranges and odds"""
    f = ROOT + f'runs/{run}/'
    issue = np.array(arr(TABLE + 'issues.i64', np.int64))
    on = masks(f)[0] & (np.array(arr(TABLE + 'kinds.i8', np.int8)) == 0) & (np.array(arr(TABLE + 'views.i8', np.int8)) == view) & (issue % 60 == 0)
    if on[left_out].any():
        raise ValueError('held-out hours leaked into the reference calibration')
    R = np.array(arr(f + 'references.f32', np.float32).reshape(-1, 4, 7)[on, 1], float); L = np.array(arr(f + 'level.f32', np.float32)[on], float); Y = np.array(arr(TABLE + 'targets.f32', np.float32, 7)[on], float); return {h: PastErrors(R[:, h-1], L, Y[:, h-1]) for h in STEPS}

def main(run):
    for view, name in enumerate(('archive', 'as received')):
        d = rows(run, view); n = d['storm'].max() + 1; g = np.random.default_rng(1); W = np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(2000)]); lim = d['limit'] or -100.; low = [np.nanmin(d['y'][d['storm'] == k], initial=0) for k in range(n)]; strong = f'{n} storms at or below {lim:.0f} nT' if d['wind'] is None else f'{n} periods with V*B of {d["wind"]:g} mV/m or more'
        print(f'\n===== {name}: {strong} that the model has never seen, {len(d["t"])} hours; lowest values', ' '.join(f'{x:.0f}' for x in (low if n <= 60 else np.sort(low)[:60])))
        for h in STEPS:
            y = d['y'][:, h-1]; P = {'new': d['new'][:, h-1], 'equation': d['core'][:, h-1], "O'Brien": d['ref'][:, 1, h-1], "O'Brien relaxing": d['ref'][:, 0, h-1], 'Burton': d['ref'][:, 3, h-1], 'Burton relaxing': d['ref'][:, 2, h-1], 'last level': d['last']}; ok = np.isfinite(y) & np.all([np.isfinite(p) for p in P.values()], 0)
            q = d['q'][:, h-1]; i5, i95 = np.argmin(abs(d['prob'] - .05)), np.argmin(abs(d['prob'] - .95)); print(f'--- {h} h')
            for label, m in ([('all hours', ok)] + [(f'start <= {x}', ok & (d['level'] <= x)) for x in (-50, -100, -150, -200)] + [(f'V*B >= {x:g} mV/m', ok & (d['size'] >= x)) for x in ((8, 15, 25) if d['wind'] is None else (d['wind'], 1.5*d['wind'], 2.5*d['wind']))]
                             + [('start <= -50 and V*B >= 8', ok & (d['level'] <= -50) & (d['size'] >= 8)), (f'observed <= {lim:.0f} (o)', ok & (y <= lim)), ('falls by >= 40 (o)', ok & (y - d['level'] <= -40)), ('start > -50, observed <= -100 (o)', ok & (d['level'] > -50) & (y <= -100))]):
                if m.sum() < 15: continue
                E = {k: p[m] - y[m] for k, p in P.items()}; r = {k: np.sqrt(np.mean(e**2)) for k, e in E.items()}; c = W@np.bincount(d['storm'][m], minlength=n)
                with np.errstate(all='ignore'): B = {k: np.sqrt(W@np.bincount(d['storm'][m], e**2, n)/c) for k, e in E.items()}
                txt = ' '.join(f'{k} {r[k]:.3f}' + ('' if k == 'new' else (lambda iv: '*' if iv[1] < 0 else '!' if iv[0] > 0 else ' ')(np.nanpercentile(B['new'] - B[k], [2.5, 97.5]))) for k in P); iv = np.nanpercentile(B['new'] - B["O'Brien"], [2.5, 97.5]); hold = np.mean((y[m] >= q[m, i5]) & (y[m] <= q[m, i95]))
                print(f"  {label:34s} n={m.sum():5d} {txt} | bias new {E['new'].mean():.1f}, O'Brien {E[chr(79)+chr(39)+'Brien'].mean():.1f}; minus O'Brien [{iv[0]:.1f}, {iv[1]:.1f}]; 90% range holds {100*hold:.0f}%")
            m = ok; Qo = d['others'][h].values(P["O'Brien"][m], d['level'][m]); s1, s2 = crps(quantiles(q[m], d['prob'], d['tail']), y[m]), crps(Qo, y[m]); c = W@np.bincount(d['storm'][m], minlength=n); iv = np.percentile((W@np.bincount(d['storm'][m], s1 - s2, n))/c, [2.5, 97.5]); txt = f"  ranked probability score {s1.mean():.2f}, O'Brien with past errors {s2.mean():.2f} [{iv[0]:.2f}, {iv[1]:.2f}]; Brier x1000"
            for x in (-50., -100., -200., -300.):
                ev = (y[m] <= x).astype(float)
                if ev.sum() >= 10: b1, b2 = (below(q[m], d['prob'], d['tail'], x) - ev)**2, ((Qo <= x).mean(1) - ev)**2; iv = 1e3*np.percentile((W@np.bincount(d['storm'][m], b1 - b2, n))/c, [2.5, 97.5]); txt += f' {x:.0f} nT: {1e3*b1.mean():.1f} against {1e3*b2.mean():.1f} [{iv[0]:.1f}, {iv[1]:.1f}];'
            print(txt)
        # the lowest hour of each storm, forecast 1 to 7 hours before it
        out = {k: [] for k in ('new', 'equation', "O'Brien", 'last level')}
        for h in STEPS:
            e = {k: [] for k in out}
            for k in range(n):
                on = d['storm'] == k; y = np.where(on, d['y'][:, h-1], np.nan)
                if not np.isfinite(y).any(): continue
                i = np.nanargmin(y); e['new'].append(d['new'][i, h-1] - y[i]); e['equation'].append(d['core'][i, h-1] - y[i]); e["O'Brien"].append(d['ref'][i, 1, h-1] - y[i]); e['last level'].append(d['last'][i] - y[i])
            print(f'lowest hour of each storm, {h} h before: mean error ' + ', '.join(f'{k} {np.nanmean(v):.0f} (rms {np.sqrt(np.nanmean(np.square(v))):.0f})' for k, v in e.items()))
if __name__ == '__main__': main(sys.argv[1])
