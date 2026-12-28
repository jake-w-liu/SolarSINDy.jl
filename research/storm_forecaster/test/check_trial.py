"""Recompute every development issue and check the scalar Julia method.

Run from a development home with the same variables as storm_trial.py.
The scratch file is removed when the independent Julia comparison exits.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score
import storm_trial as trial
import train


def replay(view):
    history = score.collect(['norm'], (2014, 2019), view=view)
    other = score.collect(['norm'], (2014, 2019), view=view, other=True)
    index = np.argsort(np.r_[history['minute'], other['minute']], kind='stable')
    d = {k: np.concatenate((v, other[k]))[index] for k, v in history.items()
         if k in other and k != 'prob'}
    d['prob'] = history['prob']
    point, q = trial.adjusted(d, trial.clock_correction(history, d))
    chances = [score.below(q[:, j], d['prob'], d['tail'], -100.) for j in range(8)]
    p = trial.window_chance(dict(d, q=q), -100., chances)
    n = len(index)
    if n != (131441, 95335)[view]:
        raise ValueError('unexpected number of ordinary development rows')
    ages = np.column_stack([d[k+'_age'] for k in ('field', 'plasma', 'index', 'dst')])
    rows = np.column_stack([d['minute'], d['kind'], d['level'], d['driver_now'], d['level_error'],
                            ages*5, d['new'], d['last'], d['ref'][:, 1], d['ref'][:, 3],
                            d['q'].reshape(n, 56), d['tail'], d['y'], point, q[:, 0, 5], p, np.arange(n),
                            d['arrived'], d['view']])
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)/'trial.f64'
        rows.astype('=f8', copy=False).tofile(out)
        subprocess.run([os.environ.get('JULIA', 'julia'), '--startup-file=no', '--check-bounds=yes',
                        str(Path(__file__).with_suffix('.jl')), str(out)], check=True)


if __name__ == '__main__':
    if train.post2019_allowed():
        raise ValueError('the verification is confined to the development years')
    for view in (0, 1):
        replay(view)
