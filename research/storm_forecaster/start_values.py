"""Station minutes for start_values.jl: one raw file for seven stations and Dst4 from 1 January 2012.

  start_values.py STATE_DATA OUT

STATE_DATA is the data folder of the start-value study: `kmin` holds the definitive minutes of the World Data Center (used for 2012 to
2020), `gin` the minutes as the stations sent them (2021 to 2026), `usgs` the index Dst4 (from December 2022, when its scale changed).
The two kinds of station minutes differ by a constant of up to 40000 nT. The definitive minutes are moved to the level of the others,
so that there is no common jump of all stations at the beginning of 2021, which no user has ever received.
"""
import glob, os, sys
import numpy as np

STATIONS = ('HON', 'SJG', 'GUA', 'TUC', 'KAK', 'GUI', 'HYB'); FIRST, LAST = 2012, 2026
D, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); minute = lambda y, m=1: int((np.datetime64(f'{y}-{m:02d}-01T00:00') - np.datetime64(f'{FIRST}-01-01T00:00'))/np.timedelta64(1, 'm'))
X = np.full((8, minute(LAST + 1)), np.nan, np.float32)
for i, s in enumerate(STATIONS + ('DST4',)):
    share = []
    for y in range(FIRST, LAST + 1):
        files = glob.glob(f'{D}/usgs/USGS_Dst4_var_{y}.npz') if s == 'DST4' else glob.glob(f'{D}/kmin/{s}_{y}.npz') if y <= 2020 else sorted(glob.glob(f'{D}/gin/{s}_*_{y}.npz'), reverse=True)
        a, b = minute(y), minute(y + 1)
        if files and not (s == 'DST4' and y < 2022):
            z = np.load(files[0]); x = z['h'] if 'h' in z.files else z['x'] if s == 'DST4' else z['x'][0]; n = min(len(x), b - a); X[i, a:a + n] = x[:n]
        share.append(f'{np.isfinite(X[i, a:b]).mean():.2f}')
    print(s, ' '.join(share), flush=True)
    if s == 'DST4': continue
    b = minute(2021); k = f'{D}/kmin/{s}_2021.npz'; sent = np.array(X[i, b:b + 44640])
    difference = sent - np.load(k)['h'][:44640] if os.path.exists(k) else np.full(1, np.nan)
    if np.isfinite(difference).sum() < 1440: before = X[i, :b]; difference = sent[:2880] - np.median(before[np.isfinite(before)][-2880:])      # without definitive minutes of January 2021: the last two days before it
    X[i, :b] += np.float32(np.nanmedian(difference)); print(f'   definitive minutes moved by {np.nanmedian(difference):.1f} nT')
X[7, :minute(2022, 12)] = np.nan
X.tofile(out + '/minutes.f32'); open(out + '/minutes.txt', 'w').write(' '.join(STATIONS) + '\n')
