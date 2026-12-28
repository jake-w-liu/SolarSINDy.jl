"""How much do individual storms, outage weeks and the mixture weight matter?

Run with STORM_HOME set after the ordinary and three exclusion fits. Allow a minute.
These are selection diagnostics. The decisions in score.py and score_lost.py
still use the full samples, including the tiny, overlapping outage cells.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import score
import score_lost
import storm_trial as trial
import train


def errors(d, point, h):
    """Columns are original, trial, persistence and four equation errors in nT."""
    j = h-1
    return np.column_stack([d['new'][:, j], point[:, j], d['last'],
                            d['ref'][:, :, j]]) - d['y'][:, j, None]


def grouped(e, labels, draws=10000):
    """Drop whole groups and bootstrap whole groups, reselecting the best reference."""
    if e.ndim != 2 or len(labels) != len(e) or e.shape[1] < 3 or not np.isfinite(e).all():
        raise ValueError("expected paired finite errors and one group per row")
    keys, i = np.unique(labels, return_inverse=True)
    n = len(keys)
    if n < 2:
        raise ValueError("need two or more groups")
    sums = np.zeros((n, e.shape[1]))
    np.add.at(sums, i, e**2)
    count = np.bincount(i)

    def differences(total, size):
        rms = np.sqrt(np.maximum(total, 0.)/size[:, None])
        return rms[:, 1] - rms[:, 2:].min(axis=1)

    omit = differences(sums.sum(axis=0) - sums, len(e) - count)
    weights = np.random.default_rng(28).multinomial(n, np.full(n, 1/n), size=draws)
    reps = differences(weights @ sums, weights @ count)
    return omit, np.percentile(reps, [2.5, 97.5])


def describe(name, d, point, h, select, by_storm=False):
    e = errors(d, point, h)
    take = select & np.isfinite(e).all(1)
    t = d['t'][take]
    # Keep neighboring storm hours together, as in score_unseen. No refit
    # or recalibration follows a deletion. The blocks remove cases from scoring.
    labels = np.cumsum(np.r_[False, np.diff(t) > 24]) if by_storm else t//168
    omit, interval = grouped(e[take], labels)
    rms = np.sqrt(np.mean(e[take]**2, axis=0))
    print(name, h, len(t), 'original/trial/best', *np.round([*rms[:2], rms[2:].min()], 5),
          'losses after deleting one group', int((omit > 0).sum()), '/', len(omit),
          '95% interval', *np.round(interval, 4))


def matched(t, old, h):
    """Repeat the full-hour pairing independently of the scorer."""
    keep = np.ones(len(t), bool)
    for tag in ('A', 'C'):
        use = ['superlearner_e', 'direct_gbm']
        if tag == 'A':
            use.extend(['static_stack', 'persistence', 't1r_analog', 'climatology', 'burton', 'obrien'])
        a = old[(old.run == tag) & (old.model_step_hours == h)]
        rows = a.drop_duplicates('t').set_index('t').reindex(t)
        keep &= np.isfinite(rows[use].to_numpy(float)).all(1)
    return keep


def sparse(d, point):
    """Overlapping comparisons. Also count distinct issue/lead pairs."""
    bins = [(1, 1), (2, 5), (6, 10), (11, 29)]
    for lo, hi in bins:
        losses, pairs = [], set()
        for h in score.STEPS:
            e = errors(d, point, h)
            keep = (d['kind'] != 0) & np.isfinite(e).all(1)
            for _, g in score_lost.groups(d):
                for cell in (g, g & (d['level'] <= -50), g & (d['y'][:, h-1] <= -100)):
                    rows = np.flatnonzero(keep & cell)
                    if lo <= len(rows) <= hi:
                        mse = np.mean(e[rows]**2, axis=0)
                        losses.append(mse[:2] > mse[2:].min())
                        pairs.update((i, h) for i in rows)
        print('sparse', lo, hi, 'losses original/trial', np.sum(losses, axis=0),
              'cells', len(losses), 'unique pairs', len(pairs))


def stronger_driving(name, d, point, h, paired):
    """Sensitivity to replacing half of the active O'Brien share with Burton."""
    j = h-1
    active = ((d['level_error'] > 0) & (d['driver_now'] >= 2) & (d['level'] > -100)
              & (d['field_age'] <= 2) & (d['plasma_age'] <= 2))
    delta = d['ref'][:, 3, j] - d['ref'][:, 1, j]
    alt = point[:, j] + active*(j/24)*delta
    e = errors(d, point, h)
    keep = paired & np.isfinite(e).all(1)
    for level in (-100, -150):
        take = keep & (d['y'][:, j] <= level)
        if not take.any():
            continue
        rms = np.mean(e[take]**2, axis=0)**.5
        changed = np.mean((alt[take]-d['y'][take, j])**2)**.5
        print(name, h, 'observed <=', level, int(take.sum()),
              'original/trial/alternative/best', *np.round([*rms[:2], changed, rms[2:].min()], 5))


def received():
    d = score.collect(['norm'], (2014, 2019), view=1)
    point, _ = trial.adjusted(d, trial.clock_correction(d, d))
    train.require_assessment(int(Path(score.OLD+'.last_hour').read_text()))
    old = pd.read_pickle(score.OLD)
    for h in (6, 7):
        paired = matched(d['t'], old, h)
        describe('severe, full hour', d, point, h, paired & (d['y'][:, h-1] <= -100), True)
        stronger_driving('hourly', d, point, h, paired)
    other = score.collect(['norm'], (2014, 2019), view=1, other=True)
    point, _ = trial.adjusted(other, trial.clock_correction(d, other))
    between = (other['kind'] == 0) & (other['y'][:, 6] <= -100)
    describe('severe, between', other, point, 7, between, True)
    stronger_driving('between', other, point, 7, other['kind'] == 0)
    no_clock, _ = trial.adjusted(other, np.zeros((len(point), 7)))
    describe('severe, between without clock', other, no_clock, 7, between, True)
    groups = dict(score_lost.groups(other))
    storm = other['level'] <= -50
    describe('late wind', other, point, 1, groups['wind late 16-30 h'])
    describe('no wind', other, point, 1, groups['wind lost'] & storm)
    describe('no minute index', other, point, 6, groups['minute index lost'] & storm)
    sparse(other, point)


def warning_weights():
    d = score.collect(['norm'], (2014, 2019), view=0)
    t, y = d['t'], d['y']
    now = score.archive_dst(t)
    reference = d['ref'][:, 3, np.array(score.STEPS)-1].min(1)
    select = (now > -100) & np.isfinite(y).all(1) & np.isfinite(reference)
    event = y.min(1) <= -100
    onsets = score.storms(t, now, -100)
    chance = [score.below(q, d['prob'], d['tail'], -100.) for q in d['q'].transpose(1, 0, 2)]

    def lead(mask):
        active = set(t[mask])
        return np.array([next((j for j in range(7) if s-1-j not in active), 7) for s in onsets])

    for weight in (0., .25, .5, 2/3, .75, 1.):
        p = trial.window_chance(d, -100., chance, weight)
        ours, theirs, n, actual = score.announced(p, reference, event, select, -100.)
        a, b = lead(ours), lead(theirs)
        # Hold the two cutoffs fixed while deleting an onset from the time comparison.
        diff = a-b
        print('weight', round(weight, 4), 'false', actual, n, 'hits', (ours & event).sum(),
              (theirs & event).sum(), 'hours', a.sum(), b.sum(), 'shorter after deletion',
              int((diff.sum()-diff < 0).sum()), '/', len(diff))


def exclusions():
    # Excluded periods are discontinuous. Do not use a mixed history of
    # training and test residuals to estimate the clock adjustment.
    for fit in ('ext200', 'ext100', 'extw10'):
        for view in (0, 1):
            d = score.collect([fit], (1995, 2019), view=view)
            point, _ = trial.adjusted(d, np.zeros((len(d['t']), 7)))
            for h in range(1, 8):
                e = errors(d, point, h)
                e = e[np.isfinite(e).all(1)]
                rms = np.sqrt(np.mean(e**2, axis=0))
                print(fit, view, h, len(e), 'original/trial/best',
                      *np.round([*rms[:2], rms[2:].min()], 4))


if __name__ == '__main__':
    if train.post2019_allowed():
        raise ValueError("this experiment requires a sealed later assessment")
    received()
    warning_weights()
    exclusions()
