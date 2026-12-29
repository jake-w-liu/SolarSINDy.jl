"""Development experiment on the 2014–2019 ordinary fit. No model files are changed.

Run with the same STORM_HOME, STORM_OLD and VIEW as score.py. The reference
equations use the data available at issue. Only the clock correction uses
observations, from full hours on previous days. Allow about a minute per view.
"""
import argparse
import numpy as np
from scipy.special import ndtri

import score
import score_lost
import train

ADAPTIVE_INPUTS = ('p_15', 'p_30b', 'p_60b', 'offset', 'mean_offset')
NORMAL_SCORES = ndtri(train.PROB)


def trial_inputs(adaptive, plasma_recovery):
    if plasma_recovery:
        return (*ADAPTIVE_INPUTS, 'dst_change_1')
    return ADAPTIVE_INPUTS if adaptive else ()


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


def _adaptive_update(d, point, q):
    """Update private copies using only measurements and forecasts available at issue."""
    n = len(point)
    fields = (*ADAPTIVE_INPUTS, 'driver_now', 'level', 'level_error',
              'field_age', 'plasma_age', 'index_age', 'dst_age')
    if any(np.shape(d[name]) != (n,) for name in fields) or not np.array_equal(d['prob'], train.PROB):
        raise ValueError("expected one measurement per issue and the fitted probability grid")

    # A current minute index can carry an old correction to the Dst scale.
    # After one missed hour shrink its offset toward the preceding six-hour
    # mean. Cap at half beyond six hours and taper over the forecast.
    age = d['dst_age']//12
    late = ((d['level_error'] == 0) & (d['index_age'] <= 2) & (d['index_age'] >= 0)
            & (age >= 1) & np.isfinite(age))
    offset, mean = d['offset'][late], d['mean_offset'][late]
    drift = np.where(np.isfinite(offset) & np.isfinite(mean), mean-offset, 0.)
    shift = drift * np.minimum((age[late]-1)/10, .5)
    hourly = point[late, :7]
    # With a delayed start and a predicted onset, gradually mix in the
    # independent equation, up to half for a prediction at or below -100.
    share = (d['level'][late, None] > -50) * np.clip((-50-hourly)/100, 0., .5)
    hourly += share * (d['ref'][late, 1] - hourly)
    point[late, :7] = hourly + shift[:, None]*(1-np.arange(7)/12)
    # One additional nT of standard deviation per sqrt(missed hour).
    # Add variance on each side independently, keeping the grid ordered.
    middle = q[late, 0, 3:4]
    spread = np.hypot(q[late, 0]-middle, np.sqrt(np.minimum(age[late], 6))[:, None]*NORMAL_SCORES)
    q[late, 0] = middle + shift[:, None] + np.sign(NORMAL_SCORES)*spread

    # The three windows store mean sqrt(nPa), covering 15, 15 and 30 min.
    # Compare the squared weighted mean to the equation's 3 nPa reference.
    roots = np.column_stack([d[k] for k in ADAPTIVE_INPUTS[:3]])
    active = ((d['level'] <= -50) & (d['driver_now'] >= 2)
              & (d['field_age'] >= 0) & (d['field_age'] <= 2)
              & (d['plasma_age'] >= 0) & (d['plasma_age'] <= 2)
              & np.isfinite(roots).all(1) & (roots >= 0).all(1))
    p = (roots[active] @ np.array([.25, .25, .5]))**2
    weight = (p*p-9)/(p*p+9)
    # Near the severe boundary use the lower-side Gaussian scale times
    # the standard density. The change cannot exceed 0.4 times that scale.
    median = q[active, 4:7, 3]
    scale = (median - q[active, 4:7, 1])/NORMAL_SCORES[5]
    with np.errstate(over='ignore', under='ignore'):
        density = np.exp(-.5*((-100-median)/scale)**2)/np.sqrt(2*np.pi)
    point[active, 4:7] -= weight[:, None]*scale*density*(np.arange(1, 4)/3)
    if not np.isfinite(point).all() or not (np.diff(q, axis=2) > 0).all() or not np.isfinite(q).all():
        raise ValueError("invalid adaptive forecast or collapsed quantiles")


def _plasma_recovery(d, point):
    """Attenuate excessive deepening only. All ages are five-minute bins."""
    level, change, sd = d['level'], d['dst_change_1'], d['level_error']
    field, plasma, index = d['field_age'], d['plasma_age'], d['index_age']
    if np.shape(change) != (len(point),) or np.shape(d['core']) != (len(point), 7):
        raise ValueError("expected a trailing Dst change and seven equation forecasts per issue")
    # Compare at the precision of level.f32 and inputs.f32 even when
    # evaluating a higher-precision history outside the stored replay.
    with np.errstate(over='ignore'):
        depth, fall = level.astype(np.float32), change.astype(np.float32)
    active = (np.isfinite(depth) & (depth <= -150) & np.isfinite(fall) & (fall <= -40)
              & np.isfinite(sd) & (sd > 0) & (field >= 0) & (field <= 2)
              & (index >= 0) & (index <= 2) & (plasma > 36) & (plasma <= 5*288))
    core = d['core'][active]
    if not np.isfinite(core).all():
        raise ValueError("nonfinite recovery equation")
    # Bound the variance ratio before squaring. Move at most half the way
    # back to the equation, ramping from three hours to one day of delay.
    variance = np.minimum(sd[active], train.LEVEL_ERROR_LEARNED)**2
    share = variance / (variance + train.LEVEL_ERROR_LEARNED**2)
    share *= np.minimum((plasma[active] - 36) / (288 - 36), 1.)
    hourly = point[active, :7]
    point[active, :7] = hourly + share[:, None]*np.maximum(core - hourly, 0.)


def adjusted(d, bias, *, adaptive=False, plasma_recovery=False):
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
    if adaptive or plasma_recovery:
        _adaptive_update(d, point, q)
        if plasma_recovery:
            _plasma_recovery(d, point)
        np.clip(point, -2000., 100., out=point)
        point[:, 7] = np.min(point, axis=1)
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


def main(*, check=False, adaptive=False, check_full=False, plasma_recovery=False):
    if train.post2019_allowed():
        raise ValueError("this experiment requires a sealed later assessment")
    runs = ['norm']
    extra = trial_inputs(adaptive, plasma_recovery)
    history = score.collect(runs, (2014, 2019), extra_inputs=extra)
    full_failure = None
    for other in (False, True):
        d = score.collect(runs, (2014, 2019), other=True, extra_inputs=extra) if other else history
        point, q = adjusted(d, clock_correction(history, d), adaptive=adaptive,
                            plasma_recovery=plasma_recovery)
        trial = dict(d, new=point, q=q)
        comparison(d, trial, other=other)
        if other:
            try:
                score_lost.report(trial, check=check)
            except score_lost.OutageCheckError as error:
                if full_failure is None:
                    raise
                raise score_lost.OutageCheckError(f'{full_failure}\n{error}') from error
        else:
            try:
                score.report(trial, runs, window_probability=lambda lim, p: window_chance(trial, lim, p),
                             check=check_full, expected_years=range(2014, 2020))
            except score.FullHourCheckError as error:
                # Still report all outages when both checks are requested.
                full_failure = error
    if full_failure is not None:
        raise full_failure


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adaptive', action='store_true', help='test delayed Dst and pressure corrections')
    parser.add_argument('--plasma-recovery', action='store_true',
                        help='add the stale plasma correction to the adaptive trial')
    parser.add_argument('--check-full-hours', action='store_true', help='require C2 through C5 to pass')
    parser.add_argument('--check-outages', action='store_true', help='require outage and quarter-hour comparisons to pass')
    args = parser.parse_args()
    try:
        main(check=args.check_outages, adaptive=args.adaptive, check_full=args.check_full_hours,
             plasma_recovery=args.plasma_recovery)
    except (score.FullHourCheckError, score_lost.OutageCheckError) as error:
        raise SystemExit(str(error)) from error
