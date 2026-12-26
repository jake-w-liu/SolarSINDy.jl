"""Ranges of the two equations without the trained trees: the constants of forecaster.jl for the error of a forecast that starts from a present storm
level, in units of storm_size, and for what an old or missing level adds to it. Fitted to the training years of a run, checked on its test years.
fallback_errors.py RUN"""
import os, sys, numpy as np
from train import read_split, require_assessment, load, split_masks, targets, storm_size, opinion_weight, zero_levels
run = os.path.join(os.environ.get('STORM_HOME', os.getcwd()), 'runs', sys.argv[1])
require_assessment(read_split(run)['train'][1] + 7)
names = open(run + '/names.txt').read().split('\n'); X = load('inputs.f32', np.float32, len(names), run); level = np.array(load('level.f32', np.float32, None, run), float); zero = zero_levels(run)
Y = targets(np.array(load('targets.f32', np.float32, 7), float)); train, test, fold, hour, kind, s = split_masks(run)
slope, start, limit, known = map(float, open(run + '/second_opinion.txt').read().split(',')); first = names.index('run_relaxing_1'); P = np.array([.05, .25, .5, .75, .95])
NONE = 24.01                                                             # hours after which no level counts as known

def rows(mask):
    """errors and storm_size of the eight targets, hours since the storm level was known, and how many of them have no wind either"""
    on = np.where(mask & np.isfinite(level) & np.isfinite(Y).all(1))[0]; R = np.array(X[on][:, first:first+7], float) + level[on, None]; R = np.column_stack([R, R.min(1)]); base = R.copy()
    R += opinion_weight(slope, known, (level - zero)[on], limit)*(np.array(load('second.f32', np.float32, 8, run)[on], float) - R)
    size = storm_size((level - zero)[on], base - zero[on, None], np.full_like(R, np.nan)); age = lambda n: np.nan_to_num(np.array(X[:, names.index(n)][on], float)/12, nan=1e3)
    hours = np.minimum(age('index_age'), age('dst_age')); return Y[on] - R, size, hours, np.minimum(hours, age('field_age'))

def added(c, hours, unseen):
    old, time, wind, none = c; return np.where(hours > NONE, none, np.sqrt(old**2*(1 - np.exp(-hours/time)) + (wind*unseen)**2))
def bounds(c, size, hours, unseen):
    own = (Q[4] - Q[0])/(2*1.6448536)*size; f = np.sqrt(1 + (added(c, hours, unseen)[:, None]/own)**2); return [size*(Q[2] + f*(q - Q[2])) for q in Q]
def loss(c, E, *x): return float(np.mean([np.maximum(p*(E - q), (p - 1)*(E - q)).mean() for p, q in zip(P, bounds(c, *x))]))
def fit(c, free, data):
    """moves the constants `free` until the mean quantile loss does not fall any more"""
    best = loss(c, *data)
    for step in (1.5, 1.2, 1.1, 1.05, 1.02):
        moved = True
        while moved:
            moved = False
            for j in free:
                for f in (step, 1/step):
                    d = list(c); d[j] *= f; v = loss(d, *data)
                    if v < best - 1e-7: c, best, moved = d, v, True
    return c

data = rows(train); E, size, hours, unseen = data; pick = lambda m: [x[m] for x in data]
Q = np.round(np.nanquantile((E/size)[hours < .1], P), 2); c = fit([4., 2., 1., 8.], (0, 1, 2), pick((hours >= .1) & (hours <= NONE))); c = np.round(fit(c, (3,), pick(hours > NONE)), 1)
print('EQUATION_ONLY_ERRORS', list(map(float, Q))); print('OLD_LEVEL_NT, OLD_LEVEL_HOURS, UNSEEN_WIND_NT, NO_LEVEL_NT', list(map(float, c)))
for title, (E, size, hours, unseen) in (('training years', data), ('test years', rows(test))):
    low, _, _, _, high = bounds(c, size, hours, unseen); low0, _, _, _, high0 = bounds((0, 1, 0, 0), size, hours, unseen); print(title + ': share of the outcomes inside the 90% range at hours 1, 2, 4, 7 and for the lowest, with (without) the added error')
    for name, m in [('level up to date', hours < .1)] + [(f'level {a} to {b} h old, wind known', (hours >= a) & (hours < b) & (unseen < .3)) for a, b in ((.1, .6), (.6, 2), (2, 8), (8, NONE))] + \
                   [(f'level and wind missing for {a} to {b} h', (hours <= NONE) & (unseen >= a) & (unseen < b)) for a, b in ((.3, 1), (1, 2), (2, 4), (4, 6), (6, NONE))] + [('no level', hours > NONE)]:
        if m.sum() < 60: continue
        held = lambda l, h: ((E[m] >= l[m]) & (E[m] <= h[m])).mean(0)[[0, 1, 3, 6, 7]]
        print(f'{name:40s} {m.sum():7d}  ' + '  '.join(f'{a:.3f} ({b:.3f})' for a, b in zip(held(low, high), held(low0, high0))))
