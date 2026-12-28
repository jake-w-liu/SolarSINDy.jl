"""Development experiment on the 2014–2019 ordinary fit. No model files are changed.

Run with the same STORM_HOME, STORM_OLD and VIEW as score.py. The reference
equations use the data available at issue. Only the clock correction uses
observations, from full hours on previous days. Allow about a minute per view.
"""
import argparse
import numpy as np

import score
import score_lost
import train


def quiet_estimate(d):
    """A quiet start based on a station estimate, with a recent index and wind."""
    return ((d['level_error'] > 0) & (d['level'] > -30) & (d['driver_now'] < 2)
            & (d['index_age'] <= 2) & (d['field_age'] <= 2))


def clock_correction(history, query):
    """Mean of previous quiet residuals by issue hour UTC and lead, in nT.

    Use a 90-day window, shrink towards zero by 30 quiet days and clip each
    contribution at 15 nT. Interpolate the two neighbouring UTC hours when
    issuing between hours. Only include outcomes final by the last received
    page, using the same 125-minute delay as score.corrected_ranges.
    """
    t = history['t']
    if (not len(t) or np.any(history['minute'] != 60*(t+1)) or np.any(history['kind'] != 0)
            or np.any(np.diff(t) <= 0) or np.any(query['minute']//60 - 1 != query['t'])
            or np.any(~np.isfinite(query['arrived'])) or np.any(query['arrived'] > query['minute'])
            or np.any(history['view'] != history['view'][0])
            or np.any(query['view'] != history['view'][0])):
        raise ValueError("clock history must be ordered, full-hour and from the same view")
    err = history['y'] - history['new'][:, :7]
    ok = quiet_estimate(history)[:, None] & np.isfinite(err)
    residual = np.where(ok, np.clip(err, -15., 15.), 0.)
    bias = np.zeros((len(query['t']), 7))
    active = quiet_estimate(query)
    fraction = (query['minute'] % 60)/60
    lead = 60*np.arange(7) + (125 if history['view'][0] else 60)
    columns = np.arange(7)
    for hour in range(24):
        prev = t % 24 == hour
        issues = history['minute'][prev]
        sums = np.vstack((np.zeros(7), np.cumsum(residual[prev], axis=0)))
        counts = np.vstack((np.zeros(7), np.cumsum(ok[prev], axis=0)))
        for shift, weight in ((0, 1-fraction), (1, fraction)):
            key = query['t'] + shift
            here = active & (key % 24 == hour) & (weight > 0)
            available = np.searchsorted(issues, query['arrived'][here, None] - lead, side='right')
            start = np.searchsorted(t[prev], key[here] - 90*24)
            end = np.maximum(start[:, None], available)
            bias[here] += (weight[here, None] * (sums[end, columns] - sums[start])
                           / (30 + counts[end, columns] - counts[start]))
    return bias


def adjusted(d, bias):
    """Point and upper-range changes. The inputs exclude the outcome and loss code."""
    base = d['new']
    q = d['q'].copy()
    obrien = d['ref'][:, 1]   # predicted wind, one value per hour
    if (base.ndim != 2 or base.shape[1] != 8 or bias.shape != (len(base), 7)
            or q.shape != (len(base), 8, 7) or obrien.shape != bias.shape
            or not all(np.isfinite(x).all() for x in (base, q, bias, obrien, d['last']))
            or not np.all(np.diff(q, axis=2) > 0)):
        raise ValueError("need finite, aligned point forecasts, references and increasing quantiles")
    f, ix, dst = d['field_age'], d['index_age'], d['dst_age']  # five-minute bins
    # Beyond one forecast window the last index can be more informative than
    # the extrapolated wind. A stale index cannot play that role.
    stale = (f > 7*12) & (ix <= 2) & (d['level_error'] > 0)
    # When the index is estimated or lost, use an independent equation with
    # predicted wind in addition to the main one. Keep the existing deep fit.
    active = (d['driver_now'] >= 2) & (d['level_error'] > 0)
    missing = (ix == 5*288) & (dst <= 24*12) & (d['level'] <= -50)
    fresh = (f <= 2) & (d['plasma_age'] <= 2)
    blend = fresh & (active | missing) & (d['level'] > -100)
    point = base.copy()
    # A quiet start need not remain quiet. Average a persistent clock bias
    # and one that vanishes as the original minimum falls from 0 to -30 nT.
    point[:, :7] += bias * np.clip(1 + base[:, 7:8]/60, .5, 1.)
    point[stale, 0] = (base[stale, 0] + d['last'][stale])/2
    # A predicted recovery depends on the starting level, which is less
    # certain when the minute index is gone. Halve that branch's share.
    recovery = missing[blend, None] & (obrien[blend] >= d['level'][blend, None])
    weights = np.arange(7)/12 * np.where(recovery, .5, 1.)
    point[blend, :7] += weights * (obrien[blend] - base[blend, :7])
    np.clip(point, -2000., 100., out=point)
    point[:, 7] = np.min(point, axis=1)
    # One nT at the upper 95th percentile, tapered to zero at the median.
    # With a quiet median, every probability at or below -30 nT is unchanged.
    silence = np.minimum(ix, dst)
    gap = ((silence > 12) & (silence <= 24*12) & (np.minimum(f, d['plasma_age']) <= 1)
           & (ix < 5*288) & (d['level_error'] > 0) & (q[:, 0, 3] > -30))
    upper = q[gap, 0, 4:]
    offset = upper - q[gap, 0, 3:4]
    q[gap, 0, 4:] = upper + offset/offset[:, 1:2]
    return point, q


def window_chance(d, level, chance, weight=2/3):
    """Redistribute probability inside the -200 to -50 nT band only.

    Translate the learned shape of the minimum so that its median is the
    Burton minimum with predicted wind. Mix its conditional distribution
    with the original one, preserving both boundary probabilities. Enforce
    the lower bound from the individual hours. Never extrapolate this
    adjustment to more extreme events.
    """
    p = np.max(chance, axis=0)
    if not (0 <= weight <= 1) or not np.isfinite(level):
        raise ValueError("invalid mixture weight or storm threshold")
    if level >= -50 or level <= -200 or weight == 0:
        return p

    def cdf(q, x):
        return score.below(q, d['prob'], d['tail'], x)

    def anchor(x):
        return np.maximum.reduce([cdf(d['q'][:, j], x) for j in range(8)])

    location = np.min(d['ref'][:, 3], axis=1)
    if not np.isfinite(location).all():
        raise ValueError("invalid Burton reference")
    translated = d['q'][:, 7] - d['q'][:, 7, 3:4] + location[:, None]
    lo, mid, hi = (cdf(translated, x) for x in (-200., level, -50.))
    left, right = anchor(-200.), anchor(-50.)
    # Keep the old distribution when the conditional mass is numerically zero.
    frac = np.divide(mid-lo, hi-lo, out=np.zeros_like(mid), where=hi > lo)
    alternative = np.where(hi > lo, left + (right-left)*frac, p)
    pooled = np.clip(p + weight*(alternative-p), left, right)
    return np.maximum(np.max(chance[:7], axis=0), pooled)


def comparison(d, trial, *, other):
    """Paired changes, including all between-hour issues and sparse outage cells."""
    y = d['y']
    for h in score.STEPS:
        j = h-1
        ok = (np.isfinite(y[:, j]) & np.isfinite(d['last'])
              & np.isfinite(d['ref'][:, :, j]).all(axis=1))
        for name, mask in [('ordinary', d['kind'] == 0), ('outages', d['kind'] != 0)]:
            keep = mask & ok
            if not keep.any():
                continue
            e = np.column_stack([(a['new'][:, j] - y[:, j])[keep] for a in (d, trial)])
            print('paired RMSE', name, h, len(e), *np.sqrt(np.mean(e**2, axis=0)))
    if other:
        for name, mask in score_lost.groups(d):
            if name.startswith('storm level silent'):
                keep = mask & np.isfinite(y[:, 0]) & np.isfinite(d['last'])
                keep &= np.isfinite(d['ref'][:, :, 0]).all(axis=1)
                if not keep.any():
                    continue
                for method, a in [('current', d), ('trial', trial)]:
                    lo, hi = np.clip(a['q'][keep, 0][:, [1, 5]], -2000., 100.).T
                    obs = y[keep, 0]
                    loss = hi-lo + 20*(np.maximum(lo-obs, 0.) + np.maximum(obs-hi, 0.))
                    print('gap', name, method, int(((lo <= obs) & (obs <= hi)).sum()),
                          len(obs), 'width', (hi-lo).mean(), 'interval score', loss.mean())
        return
    now = score.archive_dst(d['t'])
    if score.VIEW:
        now += score.shown_minus_archive(d['t'])
    for level in (-50., -100., -200., -300.):
        chance = [score.below(d['q'][:, j], d['prob'], d['tail'], level) for j in range(8)]
        old = np.max(chance, axis=0)
        new = window_chance(trial, level, chance)
        valid = np.isfinite(y).all(axis=1) & (now > level)
        event = y.min(axis=1) <= level
        print('window Brier before onset', level, int(valid.sum()),
              *[np.mean((p[valid]-event[valid])**2) for p in (old, new)])


def main(*, check=False):
    if train.post2019_allowed():
        raise ValueError("this experiment requires a sealed later assessment")
    runs = ['norm']
    history = score.collect(runs, (2014, 2019))
    for other in (False, True):
        d = score.collect(runs, (2014, 2019), other=True) if other else history
        point, q = adjusted(d, clock_correction(history, d))
        trial = dict(d, new=point, q=q)
        comparison(d, trial, other=other)
        if other:
            score_lost.report(trial, check=check)
        else:
            score.report(trial, runs, window_probability=lambda lim, p: window_chance(trial, lim, p))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-outages', action='store_true', help='require outage and quarter-hour comparisons to pass')
    try:
        main(check=parser.parse_args().check_outages)
    except score_lost.OutageCheckError as error:
        raise SystemExit(str(error)) from error
