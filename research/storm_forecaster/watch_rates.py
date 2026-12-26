"""How often alert levels and watches occur, and how often the storm follows.   watch_rates.py FIRST_YEAR LAST_YEAR RUN   (env VIEW)

The level is the class of the lowest value of the forecast (present level or lowest of the seven hours), a watch the class of a low
quantile of the lowest value. Both hold until no forecast of the last hour has reached them, as in the service. Forecasts of the full
hours are used. An episode is an unbroken run of hours; it counts as followed by a storm when the final Dst reaches the
class during the episode or in the seven hours after its last forecast.
"""
import sys
import numpy as np
import score
first, last, run = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
d = score.collect([run], (first, last)); o = np.argsort(d['t']); t = d['t'][o]; y = d['y'][o][:, :7]; new = d['new'][o]; q = d['q'][o]; now = d['level'][o]; prob = d['prob']; tail = d['tail'][o]
years = len(t)/8766.; borders = (-30., -50., -100., -200.); names = ('minor', 'moderate', 'intense', 'extreme')
# An observed crossing is conclusive. Ruling it out requires all seven hours.
complete = np.isfinite(y).all(1)
def rate(values):
    return f'{100*np.mean(values):.1f}% of {len(values)}' if len(values) else 'no known'
keep2 = lambda x: np.where(np.r_[False, np.diff(t) == 1], np.minimum(x, np.r_[np.inf, x[:-1]]), x)
def low(p):
    return np.min([score.quantiles(q[:, j], prob, tail, np.array([p]))[:, 0] for j in range(8)], axis=0)
def runs(on):
    """first and last row of each unbroken episode"""
    b = on & ~np.r_[False, on[:-1] & (np.diff(t) == 1)]; e = on & ~np.r_[on[1:] & (np.diff(t) == 1), False]; return np.where(b)[0], np.where(e)[0]
print(f'{len(t)} forecasts, {years:.1f} years, view {score.VIEW}')
def report(name, value, border, only=None):
    on = keep2(value) <= border
    if only is not None: on &= ~(keep2(only) <= border)
    b, e = runs(on)
    hit = []
    for i, j in zip(b, e):
        crossed = storm[i:j+1].any()
        if crossed or known[i:j+1].all():
            hit.append(crossed)
    print(f'  {name:44s} on {100*on.mean():5.1f}% of the time, {len(b)/years:6.1f} episodes a year, storm followed {rate(hit)} episodes, {rate(storm[on & known])} hours')
    return on
for border, name in zip(borders, names):
    storm = np.any(np.isfinite(y) & (y <= border), axis=1)
    known = complete | storm
    print(f'{name}, {border:.0f} nT: reached within 7 h of {rate(storm[known])} forecasts, {np.sum(~known)} inconclusive')
    point = np.minimum(new[:, 7], now); lv = report('level (lowest value of the forecast)', point, border)
    for p in (.05, .1, .2, .3): report(f'watch only, chance of at least {100*p:.0f}%', np.minimum(low(p), now), border, only=point)
    # storms: first hour at or below the border after 24 h above it; hours before it at which level or watch were on without a break
    obs = np.full(t[-1] - t[0] + 9, np.nan)
    for k in range(7):
        valid = np.isfinite(y[:,k])
        obs[t[valid] - t[0] + 1 + k] = y[valid,k]
    # A missing hour cannot establish that the previous day stayed above the threshold.
    quiet = np.isfinite(obs) & (obs > border)
    start = [i for i in np.where(obs <= border)[0] if i >= 24 and quiet[i-24:i].all()]
    lead = {}
    for label, value in (('level', point), ('watch 5%', np.minimum(low(.05), now)), ('watch 10%', np.minimum(low(.1), now)), ('watch 20%', np.minimum(low(.2), now))):
        on = np.zeros(len(obs), bool); on[t - t[0]] = keep2(value) <= border; has = np.zeros(len(obs), bool); has[t - t[0]] = True; L = []
        for i in start:
            if not has[i-7:i].all(): continue
            n = 0
            while n < 48 and i - 1 - n >= 0 and on[i-1-n]: n += 1
            L.append(n)
        lead[label] = L
    if not lead['level']:
        print('  no storms with a complete preceding day and seven available forecasts')
        continue
    print('  storms:', '; '.join(f'{k}: {np.mean(np.array(v) > 0)*100:.0f}% of {len(v)} announced at least 1 h before, median {np.median(v):.0f} h' for k, v in lead.items()))
