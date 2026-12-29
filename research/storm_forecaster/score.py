"""Scores finished runs of the storm forecaster against the present method and simple references on identical hours.

  score.py [--check-full-hours] FIRST_YEAR LAST_YEAR RUN [RUN ...]

Each run covers the hours of its own test period; the periods must not overlap. VIEW=0 (default) scores the forecasts made from the
archive, VIEW=1 those made from the wind as it was received in real time, judged on the Dst that users saw. References: the stored
forecasts of the present method (present.pkl, always made from the archive; run A with its published timing and run C with one more
wind hour), and the published storm equations with the wind, the travel time and the start value of the new forecaster
(references.f32). The stored forecasts are moved by the difference between the scored Dst of their start hour and the value from which they
started. In the archive view this concerns only July to December 2025, where the archive has replaced its values since then. In the received
view the stored forecasts have the better wind of the archive, so that this comparison favours them. They are therefore only shown there,
and the references with the same received data decide.

Intervals are 95 % intervals from a bootstrap of whole weeks; a star marks an interval below zero (new is better), an exclamation
mark one above zero. Conditions that are known when the forecast is made and storm conditions decide; conditions chosen by the
outcome are marked with (o) and only reported, because selecting by the outcome rewards forecasts with a fixed tendency.
"""
import argparse, os
from functools import lru_cache
from train import PROB, calendar_year, last_target_hour, require_assessment, split_masks, LEVEL_ERROR_LEARNED
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT = os.environ.get('STORM_HOME', os.getcwd()) + '/'; TABLE = os.environ.get('STORM_TABLE', ROOT + 'table/'); OLD = os.environ.get('STORM_OLD', ROOT + 'present.pkl')
TABLE = os.path.join(TABLE, '')
STEPS = (1, 2, 3, 4, 6, 7); LEVELS = (-50., -100., -200.); BOOT = int(os.environ.get('BOOT', '500')); VIEW = int(os.environ.get('VIEW', '0'))
KNOWN = ('driver_now', 'v_60b', 'p_max180'); ARCHIVE = os.environ.get('STORM_ARCHIVE_STORE', ROOT + 'archive'); SHOWN = os.environ.get('STORM_SHOWN_STORE', ROOT + 'shown')
FORECASTS = ('superlearner_e', 'superlearner_e_lo_nt', 'superlearner_e_hi_nt', 'static_stack', 'direct_gbm', 't1r_analog', 'persistence', 'climatology', 'burton', 'obrien')
arr = lambda f, k, c=None: (lambda a: a if c is None else a.reshape(-1, c))(np.memmap(f, dtype=k, mode='r'))

def archive_dst(t):
    """Only read the hours of the selected period."""
    require_assessment(int(np.max(t)))
    with open(f'{ARCHIVE}/history.bin') as stream:
        index = t - int(stream.read())
    if np.any(index < 0):
        raise ValueError('reference hour precedes archive')
    return arr(f'{ARCHIVE}/10.f64', np.float64)[index]

def shown_minus_archive(t):
    """difference [nT] between the two versions of Dst for the hours t, as shown at their end; zero where the shown value is not known"""
    issue = np.datetime64('1995-01-01T00') + (t + 1).astype('timedelta64[h]'); day = (issue.astype('datetime64[D]') - issue.astype('datetime64[M]').astype('datetime64[D]')).astype(int) + 1
    archive = archive_dst(t); return np.nan_to_num(np.where(day <= 8, arr(f'{SHOWN}/shown_early.f64', np.float64)[t], arr(f'{SHOWN}/shown_late.f64', np.float64)[t]) - archive)

@lru_cache(maxsize=16)
def masks(folder):
    train, test, *_ = split_masks(folder)
    return train, test

def collect(runs, years, view=VIEW, other=False, *, extra_inputs=()):
    """Full hours, or between-hour and lost-data rows. All seven targets must mature by the selected end year."""
    if years[0] > years[1] or view not in (0, 1):
        raise ValueError('invalid assessment years or view')
    last = int((np.datetime64(f'{years[1] + 1}-01-01T00') - np.datetime64('1995-01-01T00')) / np.timedelta64(1, 'h')) - 1
    require_assessment(last)
    issue = np.array(arr(TABLE + 'issues.i64', np.int64))
    kind = np.array(arr(TABLE + 'kinds.i8', np.int8))
    vw = np.array(arr(TABLE + 'views.i8', np.int8))
    arrived = arr(TABLE + 'arrived.i64', np.int64)
    hour = issue//60 - 1
    kindok = ((kind == 0) & (issue % 60 == 0)) != other
    eligible = kindok & (vw == view) & (calendar_year(hour) >= years[0]) & (last_target_hour(issue) <= last)
    parts, probabilities = [], None
    for number, r in enumerate(runs):
        f = ROOT + f'runs/{r}/'
        train, test = masks(f)
        rows = np.flatnonzero(eligible & test)
        if not len(rows):
            raise ValueError(f'{r} has no eligible rows')
        m = np.array(arr(f + 'final.f32', np.float32, 8)[rows], float)
        if not np.isfinite(m).all():
            raise ValueError(f'{r} has missing forecasts on eligible rows')
        v = np.clip(m, -2000, 100)
        v[:, 7] = np.minimum(v[:, 7], v[:, :7].min(1))
        with open(f + 'names.txt') as text:
            names = text.read().splitlines()
        X = arr(f + 'inputs.f32', np.float32, len(names))
        with np.load(f + 'range.npz') as z:
            if not np.array_equal(z['rows'], np.flatnonzero(test)):
                raise ValueError(f'{r} ranges and split select different rows')
            if not np.array_equal(z['probabilities'], PROB):
                raise ValueError('different probability grids in the score')
            probabilities = z['probabilities']
            q = z['q'][np.searchsorted(z['rows'], rows)].astype(float)
            tail = np.full(len(rows), float(z['tail']))
            if not other:
                replay = np.flatnonzero(test & (kind == 0) & (issue % 60 == 0))
                if 'replay_rows' not in z or not np.array_equal(z['replay_rows'], replay):
                    raise ValueError(f'{r} needs full-hour curves from the current range stage')
                positions = np.searchsorted(replay, rows)
                nominal, gap = z['nominal_nt'][positions], z['gap_nt'][positions]
                if (nominal.shape != (len(rows), 7, 7) or gap.shape != (len(rows), 7)
                        or not np.isfinite(nominal).all() or not np.isfinite(gap).all() or np.any(gap <= 0)):
                    raise ValueError(f'{r} has invalid full-hour curves')
        if q.shape != (len(rows), 8, len(PROB)) or not np.isfinite(q).all() or not np.isfinite(tail).all() or np.any(tail < 0) or np.any(np.diff(q, axis=2) <= 0):
            raise ValueError(f'{r} has invalid ranges')
        # Keep all eight distributions. Interpolation and the minimum across
        # quantiles do not commute. Each run retains its own fitted tail.
        p = dict(row=rows, run=np.full(len(rows), number), t=hour[rows], minute=issue[rows], kind=kind[rows],
                 arrived=np.array(arrived[rows]), view=vw[rows], y=np.array(arr(TABLE + 'targets.f32', np.float32, 7)[rows], float),
                 new=v, core=np.array(arr(f + 'base.f32', np.float32, 8)[rows, :7], float), q=q, tail=tail,
                 level=np.array(arr(f + 'level.f32', np.float32)[rows], float),
                 ref=np.array(arr(f + 'references.f32', np.float32).reshape(-1, 4, 7)[rows], float),
                 last=np.array(arr(f + 'persistence.f32', np.float32)[rows], float))
        for n in (*KNOWN, 'field_age', 'plasma_age', 'index_age', 'dst_age', 'level_error', *extra_inputs):
            if n in p:
                raise ValueError(f'duplicate or reserved input name {n}')
            p[n] = np.array(X[rows, names.index(n)], float)
        if not other:
            p.update(nominal_nt=nominal, gap_nt=gap)
        parts.append(p)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(np.unique(d['row'])) != len(d['row']) or (not other and len(np.unique(d['t'])) != len(d['t'])):
        raise ValueError('assessment periods overlap')
    d['prob'] = probabilities
    return d

def corrected_ranges(d, h, view, step=.01):
    """Full-hour replay of the service range controller for target h, in nT.

    At issue I the archive knows Dst through I. The received quick-look hour
    beginning at I+h-1 becomes final after 125 minutes. Width stretches the
    learned quantiles about the median *before* independent start error is added.
    """
    if h not in range(1, 8) or np.any(d['minute'] % 60):
        raise ValueError('a full-hour series and a forecast hour 1 through 7 are required')
    q = d['nominal_nt'][:, h-1]
    gap = d['gap_nt'][:, h-1]
    y = d['y'][:, h-1]
    extra = np.maximum(np.nan_to_num(d['level_error'])**2 - LEVEL_ERROR_LEARNED**2, 0)
    z95 = norm.ppf(.95)
    # The smallest permitted log width is -0.5. Avoid scanning curves whose
    # order and separation therefore cannot change, even at this limit.
    close = np.min(np.diff(q[:, :6], axis=1), axis=1) * np.exp(-.5) <= gap
    minute = d['minute']
    order = np.argsort(minute)
    due = minute + (h - 1)*60 + (125 if view else 60)
    widths = np.empty(len(order))
    lo, hi = np.empty(len(order)), np.empty(len(order))
    j, state = 0, 0.
    for i in order:
        while j < len(order) and due[order[j]] <= minute[i]:
            k = order[j]
            if np.isfinite(y[k]):
                missed = not (lo[k] <= y[k] <= hi[k])
                state = min(.9, max(-.5, state + step*(missed - .10)))
            j += 1
        widths[i] = np.exp(state)
        mid = q[i, 3]
        if close[i]:
            values = mid + widths[i] * (q[i, :6] - mid)
            for k in range(1, 6):
                values[k] = max(values[k], values[k-1] + gap[i])
            low, mid, high = values[1], values[3], values[5]
        else:
            low = mid + widths[i] * (q[i, 1] - mid)
            high = mid + widths[i] * (q[i, 5] - mid)
        if extra[i] > 0:
            scale = np.sqrt(1 + extra[i] * (2*z95 / (high-low))**2)
            low = mid + scale * (low-mid)
            high = mid + scale * (high-mid)
        lo[i] = min(100., max(-2000., low))
        hi[i] = min(100., max(-2000., high))
    return lo, hi, widths

def below(q, prob, tail, x):
    """probability of a value at or below x from quantiles, the same rule as in distribution.jl"""
    s = norm.ppf(prob); q = np.asarray(q, dtype=float); n = q.shape[1]; k = np.clip((q <= np.reshape(x, (-1, 1))).sum(1) - 1, 0, n - 2); i = np.arange(len(q)); z = s[k] + (x - q[i, k])/(q[i, k+1] - q[i, k])*(s[k+1] - s[k])
    # Invert the tail without a division by zero for a Gaussian continuation.
    def f(dist, slope):
        ratio = np.maximum(dist, 0)/slope
        return 2*ratio/(np.sqrt(1 + 4*tail*ratio) + 1)
    lo = x <= q[:, 0]; hi = x >= q[:, -1]; z = np.where(lo, s[0] - f(q[:, 0] - x, (q[:, 1] - q[:, 0])/(s[1] - s[0])), z); z = np.where(hi, s[-1] + f(x - q[:, -1], (q[:, -1] - q[:, -2])/(s[-1] - s[-2])), z); return norm.cdf(z)

PGRID = (np.arange(100) + .5)/100
def quantiles(q, prob, tail, p=PGRID):
    """values at the probabilities p, the inverse of `below`"""
    s = norm.ppf(prob); q = np.asarray(q, dtype=float); z = norm.ppf(p); out = np.empty((len(q), len(p))); a, b = (q[:, 1] - q[:, 0])/(s[1] - s[0]), (q[:, -1] - q[:, -2])/(s[-1] - s[-2])
    for j, x in enumerate(z):
        if x < s[0]: d = s[0] - x; out[:, j] = q[:, 0] - a*d*(1 + tail*d)
        elif x > s[-1]: d = x - s[-1]; out[:, j] = q[:, -1] + b*d*(1 + tail*d)
        else: k = min(np.searchsorted(s, x, 'right') - 1, len(s) - 2); w = (x - s[k])/(s[k+1] - s[k]); out[:, j] = (1 - w)*q[:, k] + w*q[:, k+1]
    return out
def crps(Q, y, p=PGRID): e = y[:, None] - Q; return 2*np.mean(np.where(e >= 0, p*e, (p - 1)*e), 1)
def crps_normal(m, sd, y): z = (y - m)/sd; return sd*(z*(2*norm.cdf(z) - 1) + 2*norm.pdf(z) - 1/np.sqrt(np.pi))

class PastErrors:
    """distribution of a reference from its own errors in the training years, by start level and forecast change"""
    def __init__(self, f, level, y):
        ok = np.isfinite(f) & np.isfinite(y) & np.isfinite(level); self.c = self.classes(f[ok], level[ok]); e = (y - f)[ok]; self.q = {}
        for c in np.unique(self.c): x = e[self.c == c]; self.q[c] = np.quantile(x if len(x) >= 200 else e, PGRID)
        self.all = np.quantile(e, PGRID)
    @staticmethod
    def classes(f, level): return 10*np.digitize(level, [-100, -50, -30, 0]) + np.digitize(f - level, [-30, -10, 0, 10])
    def values(self, f, level): c = self.classes(f, level); out = np.empty((len(f), len(PGRID))); [out.__setitem__(c == k, f[c == k][:, None] + self.q.get(k, self.all)) for k in np.unique(c)]; return out

def past_errors(run, h, view):
    """O'Brien and McPherron's equation with predicted wind, errors of the training hours of the run"""
    f = ROOT + f'runs/{run}/'
    issue = np.array(arr(TABLE + 'issues.i64', np.int64))
    on = masks(f)[0] & (np.array(arr(TABLE + 'kinds.i8', np.int8)) == 0) & (np.array(arr(TABLE + 'views.i8', np.int8)) == view) & (issue % 60 == 0)
    return PastErrors(np.array(arr(f + 'references.f32', np.float32).reshape(-1, 4, 7)[on, 1, h-1], float), np.array(arr(f + 'persistence.f32', np.float32)[on], float), np.array(arr(TABLE + 'targets.f32', np.float32, 7)[on, h-1], float))

def reference_quantiles(runs, run_index, h, view, forecast, level):
    """Apply each run's error history to its own forecasts only."""
    q = np.empty((len(run_index), len(PGRID)))
    for i, run in enumerate(runs):
        on = run_index == i
        if on.any():
            q[on] = past_errors(run, h, view).values(forecast[on], level[on])
    return q

def storms(t, now, lim, apart=12):
    """first hours at or below `lim` after `apart` hours above it; all these hours are times of issue"""
    series = dict(zip(t.tolist(), now)); return [x for x in t.tolist() if series[x] <= lim and all(series.get(x - k, -999.) > lim for k in range(1, apart + 1))]

def announced(score, forecast, event, free, lim):
    """warnings of the new method (highest scores) and of a reference (forecast at or below `lim`) with the same number of false ones; `free`: the times that count"""
    quiet = free & ~event
    theirs = free & (forecast <= lim)
    n = int((theirs & quiet).sum())
    s = np.sort(score[quiet])[::-1]
    own = free & (score > (s[n] if n < len(s) else -np.inf))
    # A strict threshold cannot split ties. Never report equal false alarms
    # unless the realized count equals that of the reference.
    return own, theirs, n, int((own & quiet).sum())

def warnings(d, grid, now, levels=LEVELS[:2], *, window_probability=None):
    """Condition C3. `grid`: forecasts of every reference by forecast hour, `now`: Dst of the last finished hour.
    By forecast hour: hours at or below the level that were announced. Warning time of a storm: the longest forecast hour with a correct warning of its first hour.
    Within seven hours: times of issue followed by such an hour that were announced. Warning time: unbroken series of warnings up to the first hour, at most seven hours.
    Only times of issue with Dst still above the level decide, because a warning comes before the event. The numbers for all times of issue belong to the first form of the condition."""
    t, w, g, lost = d['t'], Weeks(d['t'], 5000, 3), np.random.default_rng(1), []; week = lambda v: np.bincount(w.inv, v, w.n); span = lambda v: np.percentile(w.W@v, [2.5, 97.5])
    for lim in levels:
        chance = [below(d['q'][:, j], d['prob'], d['tail'], lim) if d['q'] is not None else -d['new'][:, j] for j in range(8)]; lowest = np.max(chance, 0); on = storms(t, now, lim); draw = g.integers(0, len(on), (5000, len(on))); means = lambda v: np.percentile(v[draw].mean(1), [2.5, 97.5])
        if window_probability is not None:
            p = np.asarray(window_probability(lim, chance), dtype=float)
            if (p.shape != lowest.shape or not np.isfinite(p).all()
                    or np.any(p < np.max(chance[:7], axis=0)) or np.any(p > 1)):
                raise ValueError('invalid probability of a crossing in the next seven hours')
            lowest = p
        print(f'\nWARNINGS of {lim:.0f} nT, {len(on)} storms')
        if not on:
            print('  no qualifying storms, warning-time comparison unavailable')
            lost.extend((lim,k) for k in grid if VIEW == 0 or k in SAME_DATA)
            continue
        for k, f in grid.items():
            decides = VIEW == 0 or k in SAME_DATA
            for first, free in ((False, now > lim), (True, np.ones(len(t), bool))):
                total = np.zeros(w.n); text = []; fewer = []; worse = []; hits = np.zeros(3, int); ours, theirs = {}, {}; late = 0; unmatched = []
                for h in STEPS:
                    y = d['y'][:, h-1]; ok = free & np.isfinite(y) & np.isfinite(f[h]) & np.isfinite(now); ev = y <= lim; own, al, n, actual = announced(chance[h-1], f[h], ev, ok, lim); more = (own & ev).astype(float) - (al & ev); v = week(more); total += v; iv = span(v)
                    if actual != n:
                        unmatched.append((h, actual, n))
                    ours[h], theirs[h] = set(t[own].tolist()), set(t[al].tolist()); hits += (n, int((own & ev).sum()), int((al & ev).sum())); late += int((al & ~ev & (now <= lim)).sum()); fewer += [h] if more.sum() < 0 else []; worse += [h] if iv[1] < 0 else []; text.append(f'{h} h {int((own & ev).sum())}/{int((al & ev).sum())}')
                lead = lambda a: np.array([max([h for h in STEPS if x - h in a[h]], default=0) for x in on]); a, b = lead(ours), lead(theirs); iv, it = span(total), means(a - b); longer = a.mean() >= b.mean(); met = not unmatched and total.sum() > 0 and (iv[0] > 0 or len(on) < 50) and not worse and longer
                false = f'{hits[0]} false' if not unmatched else f'unmatched false warnings (hour, new, reference) {unmatched}'
                line = f'{k}, by forecast hour: {false}, announced {hits[1]}/{hits[2]} [{iv[0]:+.0f}, {iv[1]:+.0f}] ({", ".join(text)}); fewer at {fewer or "none"}, beyond chance at {worse or "none"}; warning time {a.mean():.2f}/{b.mean():.2f} h [{it[0]:+.2f}, {it[1]:+.2f}], none for {100*np.mean(a == 0):.0f}/{100*np.mean(b == 0):.0f}% of the storms'
                if first: print(f'    first form, all times of issue: {line}; {late} of the false ones at times with the level already reached; {"met" if not unmatched and total.sum() > 0 and longer else "NOT met"}'); continue
                y = d['y']; low = np.min([f[h] for h in STEPS], 0); ok = free & np.isfinite(y).all(1) & np.isfinite(low) & np.isfinite(now); ev = y.min(1) <= lim; own, al, n, actual = announced(lowest, low, ev, ok, lim); ib = span(week((own & ev).astype(float) - (al & ev)))
                def series(m):
                    s = set(t[m].tolist()); out = np.zeros(len(on))
                    for i, x in enumerate(on):
                        while out[i] < 7 and x - out[i] - 1 in s: out[i] += 1
                    return out
                a, b = series(own), series(al); it = means(a - b); met = met and actual == n and not ib[1] < 0 and not it[1] < 0; lost += [(lim, k)] if decides and not met else []
                print(f'  {line}\n    within seven hours: {actual}/{n} false, announced {int((own & ev).sum())}/{int((al & ev).sum())} [{ib[0]:+.0f}, {ib[1]:+.0f}], warning time {a.mean():.2f}/{b.mean():.2f} h [{it[0]:+.2f}, {it[1]:+.2f}], none for {100*np.mean(a == 0):.0f}/{100*np.mean(b == 0):.0f}% of the storms; {"met" if met else "NOT met"}{"" if decides else " (does not decide)"}')
    print('\ndeciding references against which C3 is not met:', lost)
    return lost

def cells(y, d0, yr, k):
    """conditions; the second value tells whether the condition decides"""
    e, v, p = (k[n] for n in KNOWN)
    c = {'all hours': (np.ones(len(y), bool), 1), 'start > -30': (d0 > -30, 1), 'start -30 to -50': ((d0 <= -30) & (d0 > -50), 1), 'start <= -50': (d0 <= -50, 1), 'start <= -100': (d0 <= -100, 1), 'start <= -200': (d0 <= -200, 1), 'start >= 20': (d0 >= 20, 1),
         'driving now >= 2 mV/m': (e >= 2, 1), 'driving now >= 5 mV/m': (e >= 5, 1), 'driving now >= 10 mV/m': (e >= 10, 1), 'start <= -50, driving now < 0.5': ((d0 <= -50) & (e < .5), 1), 'speed >= 600 km/s': (v >= 600, 1), 'pressure of last 3 h >= 10 nPa': (p >= 10**.5, 1),
         'observed <= -50': (y <= -50, 1), 'observed <= -100': (y <= -100, 1), 'observed <= -150': (y <= -150, 1), 'observed <= -200': (y <= -200, 1), 'falls by >= 20': (y - d0 <= -20, 1), 'falls by >= 40': (y - d0 <= -40, 1), 'storm begins (start > -30, observed <= -50)': ((d0 > -30) & (y <= -50), 1),
         '(o) recovers from <= -50': ((d0 <= -50) & (y > d0 + 5), 0), '(o) observed >= 20': (y >= 20, 0), '(o) quiet, start and end > -30': ((d0 > -30) & (y > -30), 0)}
    for u in np.unique(yr): c[f'year {u}'] = (yr == u, 1)
    return c

class Weeks:
    def __init__(self, t, B=BOOT, seed=1):
        u, self.inv = np.unique(t//168, return_inverse=True); g = np.random.default_rng(seed); self.n = len(u); self.W = np.stack([np.bincount(g.integers(0, self.n, self.n), minlength=self.n) for _ in range(B)])
    def sums(self, v, m): return self.W@np.bincount(self.inv[m], v[m], self.n)
    def rms_diff(self, a, b, m):
        n = self.W@np.bincount(self.inv[m], minlength=self.n)
        with np.errstate(all='ignore'): d = np.sqrt(self.sums(a**2, m)/n) - np.sqrt(self.sums(b**2, m)/n)
        return np.nanpercentile(d, [2.5, 97.5])
    def mean_diff(self, a, b, m):
        n = self.W@np.bincount(self.inv[m], minlength=self.n)
        with np.errstate(all='ignore'): d = self.sums(a - b, m)/n
        return np.nanpercentile(d, [2.5, 97.5])
SAME_DATA = ('last level', "O'Brien", "O'Brien, predicted wind", 'Burton', 'Burton, predicted wind')          # references with the same wind and start value as the new forecaster
mark = lambda iv: '*' if iv[1] < 0 else ('!' if iv[0] > 0 else ' ')

def stored(E, m, w, r):
    """text about the best stored forecast, which was made from the archive"""
    k = min((k for k in E if k not in ('new', 'equation') and k not in SAME_DATA), key=lambda k: r(E[k], m)); iv = w.rms_diff(E['new'], E[k], m); return f' | from archive data: {k} {r(E[k], m):.2f} [{iv[0]:.2f}, {iv[1]:.2f}]'

class FullHourCheckError(RuntimeError):
    """An error, warning or interval comparison failed on full hours."""


def main(first, last, runs, *, check=False):
    report(collect(runs, (first, last)), runs, check=check,
           expected_years=range(first, last+1) if check else None)

def validate_predictions(d):
    """All forecasts must exist before selecting pairs on observed targets and references."""
    n = len(d['t'])
    point, q = d['new'], d['q']
    if (not n or point.shape != (n, 8) or q.shape != (n, 8, 7)
            or not np.isfinite(point).all() or not np.isfinite(q).all()
            or not (q[:, :, 1:] > q[:, :, :-1]).all()):
        raise ValueError("expected complete finite predictions and increasing quantiles")


def validate_controls(d):
    """A missing forecast must never remove a hard case from a strict comparison."""
    n = len(d['t'])
    for key, shape in (('last', (n,)), ('level', (n,)), ('core', (n, 7)),
                       ('ref', (n, 4, 7)), ('view', (n,))):
        if key not in d or np.shape(d[key]) != shape or not np.isfinite(d[key]).all():
            raise ValueError(f'expected complete finite comparison input {key}')
    if d['view'][0] not in (0, 1) or np.any(d['view'] != d['view'][0]):
        raise ValueError('expected a single archive or received view')
    if np.shape(d['y']) != (n, 7) or np.isinf(d['y']).any():
        raise ValueError('expected seven observations or missing values per issue')


def paired_years(t, ok, expected_years, h):
    """Check the intersection after all targets and references have been aligned."""
    years = calendar_year(t[ok])
    missing = set(expected_years) - set(years)
    if missing:
        raise ValueError(f'no paired observations for {h} h in {sorted(map(int, missing))}')
    return years


def report(d, runs, *, window_probability=None, check=False, expected_years=None):
    validate_predictions(d)
    if check:
        validate_controls(d)
        if d['view'][0] != VIEW:
            raise ValueError('assessment view differs from the selected references')
    with open(OLD + '.last_hour') as stream:
        require_assessment(int(stream.read()))
    old = pd.read_pickle(OLD); t = d['t']; bad = []; grid = {}; now = archive_dst(t) + (shown_minus_archive(t) if VIEW == 1 else 0)
    old = old[old.t.isin(t)].copy()
    expected_years = set(calendar_year(t)).union(() if expected_years is None else expected_years)
    failed_ranges = []
    failed_odds = []
    for label in ('A', 'C'):
        for h in STEPS:
            present_years = set(calendar_year(old.loc[(old.run == label) & (old.model_step_hours == h), 't'].to_numpy()))
            if not expected_years <= present_years:
                raise ValueError(f'missing baseline {label} for {h} h in {sorted(expected_years - present_years)}')
    begun = old[(old.run == 'A') & (old.model_step_hours == 1)].drop_duplicates('t').set_index('t').persistence.reindex(t).to_numpy(float); moved = np.nan_to_num(now - begun)          # the level of the scored series against the level from which the stored forecasts started
    old[[c for c in old.columns if c in FORECASTS]] = old[[c for c in old.columns if c in FORECASTS]].add(old.t.map(dict(zip(t.tolist(), moved))), axis=0); print(f'stored forecasts moved to the level of the scored Dst in {np.sum(moved != 0)} hours, at most {np.abs(moved).max():.0f} nT')
    print('forecasts from', ('the archive', 'the wind as received')[VIEW])
    for h in STEPS:
        o = {r: old[(old.run == r) & (old.model_step_hours == h)].set_index('t') for r in 'AC'}; o = {r: x[~x.index.duplicated()].reindex(t) for r, x in o.items()}; y = d['y'][:, h-1]; pick = lambda r, c: o[r][c].to_numpy(float)
        P = {'new': d['new'][:, h-1], 'equation': d['core'][:, h-1], 'mixture': pick('A', 'superlearner_e'), 'mixture + 1 h wind': pick('C', 'superlearner_e'), 'fixed comb.': pick('A', 'static_stack'), 'hourly trees': pick('A', 'direct_gbm'), 'hourly trees + 1 h': pick('C', 'direct_gbm'), 'analog': pick('A', 't1r_analog'), 'persistence': pick('A', 'persistence'), 'relaxation': pick('A', 'climatology'), 'Burton hourly': pick('A', 'burton'), "O'Brien hourly": pick('A', 'obrien'),
             'last level': d['last'], "O'Brien": d['ref'][:, 0, h-1], "O'Brien, predicted wind": d['ref'][:, 1, h-1], 'Burton': d['ref'][:, 2, h-1], 'Burton, predicted wind': d['ref'][:, 3, h-1]}
        ok = np.isfinite(y) & np.all([np.isfinite(v) for v in P.values()], 0)
        yr = paired_years(t, ok, expected_years, h)
        start = (d['level'] if VIEW else pick('A', 'persistence'))[ok]
        yy = y[ok]
        w = Weeks(t[ok])
        E = {k: v[ok] - yy for k, v in P.items()}
        r = lambda e, m: np.sqrt(np.mean(e[m]**2))
        C = cells(yy, start, yr, {k: d[k][ok] for k in KNOWN})
        a = C['all hours'][0]
        if check and len(yy) < 50:
            bad.append((h, 'no eligible comparison', len(yy)))
        print(f'\n=== {h} h, {len(yy)} hours: ' + ' | '.join(f'{k} {r(e, a):.3f}' for k, e in E.items()))
        for name, (m, decides) in C.items():
            if m.sum() < 20: continue
            refs = [k for k in E if k not in ('new', 'equation') and (VIEW == 0 or k in SAME_DATA)]
            iv = {k: w.rms_diff(E['new'], E[k], m) for k in {*refs, 'mixture + 1 h wind'}}
            best = min(refs, key=lambda k: r(E[k], m))
            worst = [k for k in refs if not np.isfinite(iv[k]).all() or iv[k][1] >= 0]
            good = r(E['new'], m) <= r(E[best], m)
            flag = 'ok ' if good and (m.sum() < 1000 or not worst) else 'NOT'
            if m.sum() < 50: flag = '(ok)' if good else '(not)'
            if flag == 'NOT' and decides: bad.append((h, name, int(m.sum())))
            print(f'  {flag} {name:44s} n={m.sum():6d} new {r(E["new"], m):6.2f} (bias {E["new"][m].mean():6.1f}) equation {r(E["equation"], m):6.2f} mixture {r(E["mixture"], m):6.2f} +1h {r(E["mixture + 1 h wind"], m):6.2f}{mark(iv["mixture + 1 h wind"])} best ref. {best} {r(E[best], m):.2f} [{iv[best][0]:.2f}, {iv[best][1]:.2f}]' + (f' interval not below zero for {", ".join(worst)}' if worst and m.sum() >= 1000 else '') + ('' if VIEW == 0 else stored(E, m, w, r)))
        for k in P:
            if k not in ('new', 'equation'): grid.setdefault(k, {})[h] = P[k]
        if d['q'] is not None:
            q = d['q'][ok][:, h-1]; lo_all, hi_all, _ = corrected_ranges(d, h, VIEW); lo, hi = lo_all[ok], hi_all[ok]; IS = lambda l, u: (u - l) + 20*np.maximum(l - yy, 0) + 20*np.maximum(yy - u, 0); s1 = IS(lo, hi)
            state_cells = {k: m for k, (m, _) in C.items() if not k.startswith(('observed', 'falls', 'storm begins', '(o)'))}
            cover = (yy >= lo) & (yy <= hi)
            failed = [(k, int(m.sum()), float(cover[m].mean())) for k, m in state_cells.items() if m.sum() >= 200 and cover[m].mean() < .85]
            if not np.isfinite(s1).all() or np.any(hi < lo):
                raise ValueError(f'invalid corrected range for {h} h')
            if failed or not .88 <= cover.mean() <= .92:
                failed_ranges.append((h, 'coverage'))
            print(f'  C5 coverage {100*cover.mean():.2f}%, all-hours 88 to 92%: {.88 <= cover.mean() <= .92}; cells below 85%: {failed}')
            for rn in 'AC':
                l2, u2 = o[rn].superlearner_e_lo_nt.to_numpy(float)[ok], o[rn].superlearner_e_hi_nt.to_numpy(float)[ok]; s2 = IS(l2, u2); fin = np.isfinite(s2)
                if not fin.all() or np.any(u2 < l2):
                    failed_ranges.append((h, f'incomplete or invalid run {rn} intervals'))
                elif not s1.mean() < s2.mean():
                    failed_ranges.append((h, f'interval score against run {rn}'))
                print(f'  90% range with slow correction against run {rn}: ' + ' | '.join(f'{name} n={(m & fin).sum()} holds {100*np.mean(((yy >= lo) & (yy <= hi))[m & fin]):.1f}/{100*np.mean(((yy >= l2) & (yy <= u2))[m & fin]):.1f}% width {np.mean((hi - lo)[m & fin]):.1f}/{np.mean((u2 - l2)[m & fin]):.1f} score {np.mean(s1[m & fin]):.1f}/{np.mean(s2[m & fin]):.1f}{mark(w.mean_diff(s1, np.where(fin, s2, 0), m & fin))}' for name, (m, _) in C.items() if (m & fin).sum() >= 50 and not name.startswith('year')))
            Qo = reference_quantiles(runs, d['run'][ok], h, VIEW, P["O'Brien, predicted wind"][ok], d['last'][ok])
            cn = crps(quantiles(q, d['prob'], d['tail'][ok]), yy); txt = []
            normal = {}
            for rn in 'AC':
                c_, l2, u2 = (o[rn][k].to_numpy(float)[ok] for k in
                              ('superlearner_e', 'superlearner_e_lo_nt', 'superlearner_e_hi_nt'))
                fin = np.isfinite(u2 - l2)
                normal[rn] = c_, np.maximum((u2 - l2)/(2*1.645), .1)
                c2 = np.where(fin, crps_normal(*normal[rn], yy), 0)
                if not fin.all() or not cn.mean() < c2.mean():
                    failed_odds.append((h, 'CRPS', rn))
                txt.append(f'run {rn} {c2[fin].mean():.3f}{mark(w.mean_diff(cn, c2, fin))}')
            co = crps(Qo, yy)
            if not cn.mean() < co.mean():
                failed_odds.append((h, 'CRPS', "O'Brien"))
            st = start <= -50
            storm_text = (f"new {cn[st].mean():.2f}, O'Brien {co[st].mean():.2f}{mark(w.mean_diff(cn, co, st))}"
                          if st.any() else 'no paired starts')
            print(f'  ranked probability score new {cn.mean():.3f}, ' + ', '.join(txt) + f", O'Brien with past errors {co.mean():.3f}{mark(w.mean_diff(cn, co, a))}; start <= -50: {storm_text}")
            for lim in LEVELS:
                ev = (yy <= lim).astype(float)
                if ev.sum() < 20:
                    if lim in LEVELS[:2]:
                        failed_odds.append((h, lim, 'fewer than 20 events'))
                    continue
                p = below(q, d['prob'], d['tail'][ok], lim); b = (p - ev)**2; txt = []
                for rn, (center, sd) in normal.items():
                    p2 = norm.cdf((lim - center)/sd)
                    fin = np.isfinite(p2)
                    b2 = np.where(fin, (p2 - ev)**2, 0)
                    if not fin.all() or not b.mean() < b2.mean():
                        failed_odds.append((h, lim, rn))
                    iv = w.mean_diff(b, b2, fin)
                    txt.append(f'run {rn} {1e3*np.mean(b2[fin]):.3f}{mark(iv)}')
                b2 = ((Qo <= lim).mean(1) - ev)**2
                if not b.mean() < b2.mean():
                    failed_odds.append((h, lim, "O'Brien"))
                txt.append(f"O'Brien with past errors {1e3*b2.mean():.3f}{mark(w.mean_diff(b, b2, a))}")
                bins = np.digitize(p, [.02, .1, .3, .5, .7, .9])
                rel = ' '.join(f'{p[bins == k].mean():.2f}->{ev[bins == k].mean():.2f}({(bins == k).sum()})' for k in range(7) if (bins == k).sum() >= 20)
                print(f'  odds of {lim:.0f} nT: Brier x1000 new {1e3*b.mean():.3f}, ' + ', '.join(txt) + f'; stated -> happened: {rel}')
    lost = warnings(d, grid, now, window_probability=window_probability)
    print('\n\ndeciding conditions in which C2 is not met:', bad)
    if check and (bad or lost or failed_odds or failed_ranges):
        raise FullHourCheckError(f'Full-hour C2 failures {len(bad)}, C3 failures {len(lost)}, '
                                 f'C4 failures {len(failed_odds)} {failed_odds}, '
                                 f'C5 failures {len(failed_ranges)} {failed_ranges}.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=int)
    parser.add_argument('last', type=int)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--check-full-hours', action='store_true', help='require C2 through C5 to pass')
    args = parser.parse_args()
    try:
        main(args.first, args.last, args.runs, check=args.check_full_hours)
    except FullHourCheckError as error:
        raise SystemExit(str(error)) from error
