"""Replay 2014–2019 received forecasts with corrections learned from past storms.

Run with VIEW=1 and the private CSV from test/storm_rows.jl. Uses the same
reports as storm_trial.py. Does not write a model or change the service.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import score
import score_lost
import storm_trial
import train
import trial_sensitivity

# Minutes after 1995-01-01. Match the embargo in train.py. Leave time
# for hour seven and the same 125-minute reporting lag as storm_trial.
GAP = train.EMBARGO*60
MATURITY = 6*60 + 125
FIRST = int((np.datetime64('2014-01-01T00')-np.datetime64('1995-01-01T00'))
            / np.timedelta64(1, 'm')) + 60
LAST = (train.FIRST_TEST_HOUR - 7)*60
AGES = ('field', 'plasma', 'index')
ALTERNATIVES = ['original_nt', 'last_nt', 'obrien_pred_nt', 'burton_pred_nt']


def sealed():
    if train.post2019_allowed():
        raise ValueError("the whole-storm experiment requires a sealed later assessment")
    train.require_assessment(train.FIRST_TEST_HOUR-1)


def regime(field, plasma, index):
    """Nearest replay condition, using data ages in minutes only."""
    f, p, i = map(np.asarray, (field, plasma, index))
    if any(a.shape != f.shape or not ((a >= 0) & (a <= 7200)).all() for a in (f, p, i)):
        raise ValueError("invalid data ages")
    return np.select([i == 7200, i > 60, f == 7200, f > 420, p > 420],
                     [4, 5, 2, 1, 3], default=0)


def simplex(gram, rhs):
    """Minimize w' G w - 2 b' w for w >= 0, sum(w) <= 1.

    G is positive definite from the penalty. For each nonempty support
    solve the free problem and, if needed, the sum-one constraint. A
    negative component puts the optimum on a smaller face, also tried.
    The remaining weight belongs to the trial.
    """
    n, k = rhs.shape
    best = np.zeros(n)
    out = np.zeros_like(rhs, dtype=float)
    for size in range(1, k+1):
        for support in combinations(range(k), size):
            a = gram[:, support, :][:, :, support]
            b = rhs[:, support]
            solutions = np.linalg.solve(a, np.stack([b, np.ones_like(b)], axis=-1))
            w, direction = solutions[..., 0], solutions[..., 1]
            extra = np.maximum(w.sum(1)-1, 0.)
            w -= direction*(extra/direction.sum(1))[:, None]
            loss = np.einsum('bi,bij,bj->b', w, a, w) - 2*np.sum(w*b, axis=1)
            take = (loss < best) & (w >= 0).all(1)
            best[take] = loss[take]
            out[take] = 0.
            out[np.ix_(take, support)] = w[take]
    return out


@dataclass
class PastStorms:
    ready: np.ndarray
    weights: np.ndarray  # (completed groups + 1, condition, lead, predictor)

    def lookup(self, minute, arrived, condition):
        if (minute.ndim != 1 or minute.shape != arrived.shape or minute.shape != condition.shape
                or not np.issubdtype(condition.dtype, np.integer)
                or not ((condition >= 0) & (condition < 6)).all()
                or not ((minute >= FIRST) & (minute <= LAST)).all()
                or not np.isfinite(arrived).all() or (arrived > minute).any()):
            raise ValueError("invalid query time, arrival or regime")
        prior = np.searchsorted(self.ready, arrived, side='right')
        return self.weights[prior, condition]


def fit(minute, level, trial, inputs, truth):
    """Each storm contributes one mean squared error per regime and lead.

    The penalty is ten storms with independent 10 nT predictor deviations
    and no evidence of improvement. A cold start thus retains the trial.
    """
    sealed()
    n = len(minute)
    shape = (n, 6, 7)
    if (not n or minute.shape != (n,) or not np.issubdtype(minute.dtype, np.signedinteger)
            or (minute < FIRST).any() or (minute > LAST).any() or (minute % 60).any()
            or (np.diff(minute) <= 0).any() or level.shape != (n, 6)
            or trial.shape != shape or inputs.shape != (*shape, 4) or truth.shape != shape
            or not all(np.isfinite(a).all() for a in (level, trial, inputs, truth))
            or not (truth == truth[:, :1]).all() or (level[:, 0] > -50).any()):
        raise ValueError("expected chronological paired development storms and common outcomes")
    split = np.flatnonzero(np.diff(minute) > GAP) + 1
    ready = minute[np.r_[split, n]-1] + GAP + MATURITY
    gram = np.zeros((len(ready)+1, 6, 7, 4, 4))
    rhs = np.zeros(gram.shape[:-1])
    for i, rows in enumerate(np.split(np.arange(n), split), 1):
        # Select only on the level known under the imposed loss.
        eligible = level[rows] <= -50
        share = eligible / np.maximum(1, eligible.sum(axis=0))
        x = inputs[rows] - trial[rows, :, :, None]
        y = truth[rows] - trial[rows]
        gram[i] = np.einsum('tc,tchj,tchk->chjk', share, x, x)
        rhs[i] = np.einsum('tc,tchj,tch->chj', share, x, y)
    a = gram.cumsum(0).reshape(-1, 4, 4) + (10*10.**2)*np.eye(4)
    b = rhs.cumsum(0).reshape(-1, 4)
    return PastStorms(ready, simplex(a, b).reshape(rhs.shape))


def predict(model, minute, arrived, ages, level, trial, inputs):
    """Forecast seven hours. The caller never passes outcomes or loss labels."""
    n = len(minute)
    if (level.shape != (n,) or trial.shape != (n, 7) or inputs.shape != (n, 7, 4)
            or not all(np.isfinite(a).all() for a in (level, trial, inputs))):
        raise ValueError("invalid storm predictors")
    w = model.lookup(minute, arrived, regime(*ages))
    delta = np.sum(w*(inputs-trial[..., None]), axis=-1)
    return np.clip(trial + np.where(level[:, None] <= -50, delta, 0.), -2000., 100.)


def paired(path):
    """Check the entire rectangular replay and score it without refitting within storms."""
    sealed()
    frame = pd.read_csv(path)
    n = len(frame)//42
    if n != 1131 or len(frame) != n*42:
        raise ValueError("wrong number of paired storm rows")

    def grid(name):
        return frame[name].to_numpy().reshape(n, 6, 7)

    minute = grid('issue_min')[:, 0, 0]
    if (not (grid('issue_min') == minute[:, None, None]).all()
            or not (grid('scenario') == np.arange(1, 7)[:, None]).all()
            or not (grid('lead_h') == np.arange(1, 8)).all()):
        raise ValueError("misaligned storm hours, scenarios or leads")

    def known(key):
        values = grid(key)
        if not (values == values[:, :, :1]).all():
            raise ValueError("inconsistent start values across leads")
        return values[:, :, 0]

    level = known('level_nt')
    ages = [known(k+'_min') for k in AGES]
    condition = regime(*ages)
    if not (condition == np.arange(6)).all():
        raise ValueError("sensor ages do not match the simulated outages")
    trial, truth = grid('trial_nt'), grid('observed_nt')
    inputs = np.stack([grid(k) for k in ALTERNATIVES], axis=-1)
    model = fit(minute, level, trial, inputs, truth)
    print(len(model.ready), 'storm groups from', n, 'common issues')
    references = np.stack([grid(k) for k in (
        'last_nt', 'obrien_nt', 'obrien_pred_nt', 'burton_nt', 'burton_pred_nt')], axis=-1)
    if not np.isfinite(references).all():
        raise ValueError("missing reference")
    for j in range(6):
        arrived = minute - (180 if j == 5 else 0)
        point = predict(model, minute, arrived, [a[:, j] for a in ages],
                        level[:, j], trial[:, j], inputs[:, j])
        all_points = np.concatenate([inputs[:, j, :, :1], trial[:, j, :, None],
                                     point[..., None], references[:, j]], axis=-1)
        rms = np.sqrt(np.mean((all_points - truth[:, j, :, None])**2, axis=0))
        for h, row in enumerate(rms, 1):
            print('paired grid', j+1, h, 'original/trial/blocked/best',
                  *np.round([*row[:3], min(row[3:])], 6))
    return model


def main(path):
    if score.VIEW != 1:
        raise ValueError("use VIEW=1 for this received-input replay")
    model = paired(path)
    runs = ['norm']
    history = score.collect(runs, (2014, 2019))
    for other in (False, True):
        d = score.collect(runs, (2014, 2019), other=True) if other else history
        point, q = storm_trial.adjusted(d, storm_trial.clock_correction(history, d))
        inputs = np.stack([d['new'][:, :7], np.broadcast_to(d['last'][:, None], (len(point), 7)),
                           d['ref'][:, 1], d['ref'][:, 3]], axis=-1)
        point[:, :7] = predict(model, d['minute'], d['arrived'], [d[k+'_age']*5 for k in AGES],
                               d['level'], point[:, :7], inputs)
        point[:, 7] = np.minimum(d['new'][:, 7], point[:, :7].min(1))
        candidate = dict(d, new=point, q=q)
        storm_trial.comparison(d, candidate, other=other)
        if other:
            score_lost.report(candidate)
        else:
            train.require_assessment(int(Path(score.OLD+'.last_hour').read_text()))
            matched = trial_sensitivity.matched(d['t'], pd.read_pickle(score.OLD), 7)
            for limit in (-100, -150):
                trial_sensitivity.describe(f'full hour <= {limit}', d, point, 7,
                                           matched & (d['y'][:, 6] <= limit), True)
            score.report(candidate, runs, window_probability=lambda lim, p:
                         storm_trial.window_chance(candidate, lim, p))


if __name__ == '__main__':
    main(sys.argv[1])
