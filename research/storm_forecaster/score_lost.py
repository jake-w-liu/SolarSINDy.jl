"""Scores the forecasts made between the full hours, and those made with lost data, against references that have the same data.

  score_lost.py [--check-outages] FIRST_YEAR LAST_YEAR RUN [RUN ...]        VIEW=0 archive, VIEW=1 wind as received

Rows are grouped by the minutes since the full hour, or by the kind of loss and the age of the newest data. References: the newest measured level, and the equations of
O'Brien and McPherron and of Burton et al. started from it, with the wind that is known.
"""
import argparse
import numpy as np
from score import collect, Weeks, mark, STEPS, validate_predictions, validate_controls

QUARTERS = {f'{a} to {b} min after the hour': (a, b)
            for a, b in ((5, 10), (15, 25), (30, 40), (45, 55))}

NAMES = {1: 'wind late', 2: 'plasma lost', 3: 'wind lost', 4: 'minute index lost', 5: 'hourly Dst late', 6: 'Dst and index late', 7: 'no storm index'}
def groups(d):
    after = d['minute'] % 60; on = d['kind'] == 0; yield 'between the full hours', on
    for name, (a, b) in QUARTERS.items():
        yield name, on & (after >= a) & (after <= b)
    for k, name in NAMES.items():
        on = d['kind'] == k; yield name, on
        if k in (1, 2):
            age = d['field_age' if k == 1 else 'plasma_age']/12
            for a, b in ((0, 1.5), (1.5, 3.5), (3.5, 8), (8, 16), (16, 30), (30, 200)): yield f'{name} {a}-{b} h', on & (age > a) & (age <= b)
        if k == 5:
            # Received rows can have a fresh *estimate* while quick-look Dst is many days late.
            delay = np.where(d['view'] == 1, (d['minute'] - d['arrived']) / 60, d['dst_age']//12)
            for a in np.unique(delay[on]):
                yield f'{name} {a:g} h', on & (delay == a)
        if k == 6:                                        # hours since the newest value of the index or the end of the last known hour of Dst; the wind has stopped as well or not
            silent = np.minimum(d['index_age'], d['dst_age'])/12; stopped = np.minimum(d['field_age'], d['plasma_age']) > 1
            for text, which in (('all data', stopped), ('storm level', ~stopped)):
                for a, b in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24)): yield f'{text} silent {a}-{b} h', on & which & (silent > a) & (silent <= b)

class OutageCheckError(ValueError):
    """At least one outage or quarter-hour requirement failed or lacked paired data."""


def main(first, last, runs, *, check=False):
    report(collect(runs, (first, last), other=True), check=check)


def validate_outages(d):
    """Reject metadata that would silently skip rows or split a cell incorrectly."""
    validate_controls(d)
    n = len(d['t'])
    for key in ('kind', 'minute', 'arrived', 'field_age', 'plasma_age', 'index_age', 'dst_age'):
        if (key not in d or np.shape(d[key]) != (n,) or not np.isfinite(d[key]).all()
                or np.any(d[key] != np.floor(d[key]))):
            raise OutageCheckError(f'invalid outage input {key}')
        if key.endswith('_age') and np.any((d[key] < 0) | (d[key] > 5*288)):
            raise OutageCheckError(f'invalid age in five-minute bins for {key}')
    if not np.isin(d['kind'], (0, *NAMES)).all():
        raise OutageCheckError('unknown outage kind')
    # Age bins are open at zero. A row marked as delayed with a current
    # reading would count in the parent group but disappear by age.
    for kind, age in ((1, d['field_age']), (2, d['plasma_age']),
                      (6, np.minimum(d['index_age'], d['dst_age']))):
        if np.any((d['kind'] == kind) & (age == 0)):
            raise OutageCheckError(f'zero age for {NAMES[kind]}')
    if np.any(d['arrived'] > d['minute']):
        raise OutageCheckError('data arrived after the issue')
    if np.any(d['minute'] % 5) or np.any((d['kind'] == 0) & (d['minute'] % 60 == 0)):
        raise OutageCheckError('expected five-minute issues outside the ordinary full-hour sample')


def report(d, *, check=False):
    validate_predictions(d)
    if check:
        validate_outages(d)
    w = Weeks(d['t'])
    bad, low_coverage, small_losses = [], [], []
    small_count = 0
    large_losses = 0
    missing = {(name, h) for name in NAMES.values() for h in STEPS}
    quarter_errors, quarter_coverage, no_pairs = [], [], []
    print('other rows;', ('archive', 'wind as received')[int(d['view'][0])], len(d['t']), 'rows')
    for name, g in groups(d):
        for cell, m in (('all', g), ('start <= -50', g & (d['level'] <= -50)), ('observed <= -100', None)):
            quarter = name in QUARTERS and cell == 'all'
            line = []
            for h in STEPS:
                y = d['y'][:, h-1]
                ref = d['ref'][:, :, h-1]
                ok = np.isfinite(y) & np.isfinite(d['last']) & np.isfinite(ref).all(1)
                ok &= (g & (y <= -100)) if m is None else m
                n = int(ok.sum())
                if not n:
                    if quarter:
                        no_pairs.append((name, h))
                    continue
                loss = np.all(d['kind'][ok] != 0)
                if loss and cell == 'all':
                    missing.discard((name, h))
                new = d['new'][:, h-1]
                refs = {'last level': d['last'], "O'Brien": ref[:, 0], "O'Brien pred.": ref[:, 1],
                        'Burton': ref[:, 2], 'Burton pred.': ref[:, 3]}

                def rmse(f):
                    return np.sqrt(np.mean((f[ok] - y[ok])**2))

                best = min(refs, key=lambda k: rmse(refs[k]))
                candidate, baseline = rmse(new), rmse(refs[best])
                q = np.clip(d['q'][ok, h-1], -2000., 100.)
                covered = int(np.count_nonzero((y[ok] >= q[:, 1]) & (y[ok] <= q[:, 5])))
                # C10 requires strict improvement and has two inclusive coverage limits.
                # C8 permits ties. Its 200-target minimum applies only to coverage.
                if quarter:
                    if candidate >= baseline:
                        quarter_errors.append((name, h))
                    if not 85 * n <= 100 * covered <= 95 * n:
                        quarter_coverage.append((name, h, covered, n))
                if loss and n >= 200 and 100 * covered < 85 * n:
                    low_coverage.append((name, cell, h, covered, n))
                # Retain the original minimum only for the detailed bootstrap table.
                if n < 30:
                    if loss:
                        small_count += 1
                        if candidate > baseline:
                            small_losses.append((name, cell, h, n))
                    continue
                if candidate > baseline:
                    bad.append((name, cell, h))
                    large_losses += int(loss)
                iv = w.rms_diff(np.where(ok, new - y, 0), np.where(ok, refs[best] - y, 0), ok)
                line.append(f'{h}h n={n} {candidate:.2f}{mark(iv)}/{rmse(d["core"][:, h-1]):.2f}/'
                            f'{baseline:.2f} ({best}) {100*covered/n:.2f}% ({covered}/{n})')
            if line: print(f'{name:28s} {cell:17s} ' + ' | '.join(line))
    print('new above the best reference:', bad)
    print('loss cells below 85% with at least 200 targets:', low_coverage)
    print(f'Overlapping loss cells with 1-29 targets, higher RMSE in {len(small_losses)} of {small_count}.')
    print('loss cells above best RMSE with 1-29 targets:', small_losses)
    print('C10 quarter RMSE tied or worse:', quarter_errors)
    print('C10 quarter coverage outside 85-95%:', quarter_coverage)
    print('C10 quarters without paired targets:', no_pairs)
    if check:
        failures = len(small_losses) + large_losses
        if missing:
            print('Outages without paired targets:', sorted(missing))
        if failures or low_coverage or missing or quarter_errors or quarter_coverage or no_pairs:
            raise OutageCheckError(
                f'Outage RMSE losses {failures}, coverage failures {len(low_coverage)}, '
                f'missing comparisons {len(missing)}. Quarter RMSE failures {len(quarter_errors)}, '
                f'coverage failures {len(quarter_coverage)}, missing comparisons {len(no_pairs)}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=int)
    parser.add_argument('last', type=int)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--check-outages', action='store_true', help='exit nonzero on failed or missing comparisons')
    args = parser.parse_args()
    try:
        main(args.first, args.last, args.runs, check=args.check_outages)
    except OutageCheckError as error:
        raise SystemExit(str(error)) from error
