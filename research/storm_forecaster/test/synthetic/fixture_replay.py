"""Replay the generated synthetic package and check all seven interval end points."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

root = Path(os.environ['STORM_HOME']).resolve()
if root.name != 'fixture' or os.environ.get('STORM_ALLOW_POST2019'):
    raise RuntimeError('This is an isolated synthetic fixture check')
for env, sub in (('STORM_ARCHIVE_STORE', 'archive'), ('STORM_REALTIME_STORE', 'realtime'),
                 ('STORM_SHOWN_STORE', 'shown'), ('STORM_TABLE', 'table')):
    if Path(os.environ[env]).resolve() != root/sub:
        raise RuntimeError(f'{env} is outside this fixture')
run = root/'runs'/'synthetic'
spec = json.loads((run/'split.json').read_text())
if spec != dict(train=[720,43608],test=[43824,49300]):
    raise RuntimeError('Unexpected synthetic split')
sys.path.insert(0, sys.argv[1])
import train
import score

# Only synthetic data are present in this check. The parent shell keeps its hold.
os.environ.pop('HOLD_SCORES', None)
manifest = (root/'model'/'SHA256SUMS').read_text().splitlines()
names = set()
for item in manifest:
    checksum, name = item.split()
    if Path(name).name != name or hashlib.sha256((root/'model'/name).read_bytes()).hexdigest() != checksum:
        raise ValueError('Invalid model checksum')
    names.add(name)
if names != set('model.txt wind_spread.txt wind.trees pressure.trees corrections.trees range.trees'.split()) or len(manifest) != len(names):
    raise ValueError('Incomplete model manifest')
d = score.collect(['synthetic'], (2000,2000))
np.testing.assert_array_equal(d['t'], np.arange(43824,49301-7))
err = 0.
for h in range(1,8):
    lo, hi, w = score.corrected_ranges(d,h,0,step=0.)
    np.testing.assert_array_equal(w,np.ones_like(w))
    for calculated, expected in ((lo,d['q'][:,h-1,1]), (hi,d['q'][:,h-1,5])):
        expected = np.clip(expected,-2000,100)
        np.testing.assert_allclose(calculated,expected,atol=1e-3,rtol=0)
        err = max(err,np.max(np.abs(calculated-expected)))
    lo, hi, w = score.corrected_ranges(d,h,0)
    np.testing.assert_array_equal(w[:h], np.ones(h))
    if not (np.all((-2000 <= lo) & (lo <= hi) & (hi <= 100)) and np.all((np.exp(-.5) <= w) & (w <= np.exp(.9)))):
        raise ValueError('Output outside the range controller bounds')
    # A new observation can change the width only after the corresponding horizon.
    expected = np.zeros(len(w))
    for j, observed in enumerate(d['y'][:-h,h-1]):
        missed = observed < lo[j] or observed > hi[j]
        expected[j+h] = np.clip(expected[j+h-1] + (.009 if missed else -.001), -.5, .9)
    np.testing.assert_allclose(np.exp(expected),w,rtol=0,atol=1e-11)
print(f'{len(manifest)} packaged checksums, {len(d["t"])} synthetic hours x 7 horizons, maximum fixed-interval difference {err:.7g} nT')
