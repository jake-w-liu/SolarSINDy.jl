"""Which size measures the error of a forecast?   size_of_errors.py RUN...
Fits size^2 = (a + b k)^2 + (c spread_k)^2 + (d (run - level))^2 + (e level-)^2 + (f run-)^2 + (g spread_7)^2 to the errors that the corrected equation makes in the years it was
not trained with (maximum likelihood of a normal distribution), on even training years, and tests it on the odd ones and on the test rows."""
import os, sys, numpy as np
from scipy.optimize import minimize
from train import calendar_year, read_split, require_assessment, load, split_masks, targets, final_value, views, zero_levels
OLD = lambda k, level, run, spread: np.sqrt((2 + .6*min(k + 1, 7))**2 + (.30*(run - level))**2 + (.08*np.minimum(level, 0))**2 + (.08*np.minimum(run, 0))**2)
def terms(k, level, run, spread, last): return np.stack([np.ones_like(level), np.nan_to_num(spread)**2, (run - level)**2, np.minimum(level, 0)**2, np.minimum(run, 0)**2, np.nan_to_num(last)**2])
def loss(s2, e, w): return np.sum(w*(np.log(s2) + e*e/s2))/np.sum(w)/2
for run in sys.argv[1:]:
    f = os.path.join(os.environ.get('STORM_HOME', os.getcwd()), 'runs', run)
    require_assessment(read_split(f)['test'][1])
    base = np.array(load('base.f32', np.float32, 8, f), float); spread = np.array(load('spread.f32', np.float32, 8, f), float); level = np.array(load('level.f32', np.float32, None, f), float); Y = targets(np.array(load('targets.f32', np.float32, 7), float)); value = final_value(np.array(load('final.f32', np.float32, 8, f), float)); zero = zero_levels(f); base -= zero[:, None]; value -= zero[:, None]; level -= zero; Y -= zero[:, None]      # all counted from the zero level
    train, test, fold, hour, kind, s = split_masks(f); year = calendar_year(hour); on = np.isfinite(value).all(1) & np.isfinite(Y).all(1); g = np.random.default_rng(1); vw = views()
    active = (level <= -25) | (value[:, 7] <= -30) | (np.abs(value[:, 7] - level) >= 12); weight = np.where(active, 1, 4.); pick = on & train & (g.random(len(level)) < np.where(active, .5, .125)); a = np.where(pick & (year % 2 == 0))[0]; b = np.where(pick & (year % 2 == 1))[0]; t = np.where(on & test & (kind == 0))[0]
    print(f'{run}: {len(a)} rows for the fit, {len(b)} of other years, {len(t)} test rows')
    E = Y - value; F = [[terms(k, level[i], base[i, k], spread[i, k], spread[i, 6]) for i in (a, b, t)] for k in range(8)]
    # one set of factors for all hours; the constant is a line in the forecast hour (the lowest value counts as hour 7)
    def size2(p, k, T): h = min(k + 1, 7); return (p[0] + p[1]*h)**2*T[0] + p[2]**2*T[1] + p[3]**2*T[2] + p[4]**2*T[3] + p[5]**2*T[4] + p[6]**2*T[5]
    cost = lambda p, j, rows: np.mean([loss(size2(p, k, F[k][j]), E[rows, k], weight[rows]) for k in range(8)])
    def fit(free, start):
        x = np.zeros(7); x[free] = start; f = lambda q: cost(np.array([q[free.index(i)] if i in free else 0. for i in range(7)]), 0, a); o = minimize(f, start, method='Nelder-Mead', options=dict(maxiter=4000, maxfev=4000, fatol=1e-7, xatol=1e-4, adaptive=True)); x[free] = np.abs(o.x); return x
    p = fit([0, 1, 2, 3, 5], [2.8, .33, 1.45, .53, .09]); r = fit([0, 1, 2, 3, 5, 6], [2.8, .33, 1.3, .5, .09, .2]); q = fit([0, 1, 3, 5], [2.1, .67, .75, .13]); old = lambda k, rows: OLD(k, level[rows], base[rows, k], spread[rows, k])**2
    print('  factors constant, per hour, spread, change, level, run, spread_7:'); print('  without the spread  ', np.round(q, 4)); print('  with the spread     ', np.round(p, 4)); print('  also with spread_7  ', np.round(r, 4))
    for name, j, rows in (('fit years', 0, a), ('other years', 1, b), ('test', 2, t)):
        c = [np.min([np.mean([loss(m*old(k, rows), E[rows, k], weight[rows]) for k in range(8)]) for m in (.1, .15, .2, .25, .3, .35, .4, .5, .6, .8, 1)]), cost(q, j, rows), cost(p, j, rows), cost(r, j, rows)]; print(f'  {name:12s} loss: present size {c[0]:.4f} (best factor), refitted {c[1]:.4f}, with the spread {c[2]:.4f}, also with spread_7 {c[3]:.4f}')
    # is the error in units of the size the same everywhere?
    classes = lambda r: (('calm', level[r] > -25), ('-25 to -50', (level[r] <= -25) & (level[r] > -50)), ('-50 to -100', (level[r] <= -50) & (level[r] > -100)), ('<= -100', level[r] <= -100), ('spread_7 >= 15', spread[r, 6] >= 15), ('spread_7 >= 30', spread[r, 6] >= 30))
    for name, j, rows in (('other years', 1, b), ('test', 2, t)):
        for title, m in classes(rows):
            if m.sum() < 100: continue
            show = lambda size2: ' '.join(f'{np.sqrt(np.mean(E[rows[m], k]**2/size2(k)[m])):.2f}' for k in range(8)); print(f'  {name:12s} {title:15s} {m.sum():6d}: rms error/size, present', show(lambda k: old(k, rows)), '| spread', show(lambda k: size2(p, k, F[k][j])), '| and spread_7', show(lambda k: size2(r, k, F[k][j])))
