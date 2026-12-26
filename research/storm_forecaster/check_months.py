"""Monthly range coverage with and without causal calibration. check_months.py RUN [VIEW]"""
import sys
import numpy as np
import score as S
from train import calendar_year, read_split

def run(name, view, years=None):
    if years is None:
        period = read_split(S.ROOT + f'runs/{name}/')['test']
        years = tuple(map(int, calendar_year(period)))
    d = S.collect([name], years, view)
    t = d['t']
    print(name, ('archive', 'as received')[view], len(t), 'hours')
    month = (np.datetime64('1995-01-01T00') + t.astype('timedelta64[h]')).astype('datetime64[M]').astype(int)
    for h in S.STEPS:
        y = d['y'][:, h-1]
        ok = np.isfinite(y)
        lev = d['level']
        for step in (0., .002, .005, .01, .02, .04):
            lo, hi, width = S.corrected_ranges(d, h, view, step)
            hold = (lo <= y) & (y <= hi)
            m = np.array([hold[(month == k) & ok].mean() for k in np.unique(month) if ((month == k) & ok).sum() >= 400])
            s = (lev <= -50) & ok
            label = f'step {step}, width x {width.mean():.2f}' if step else 'fixed'
            if not len(m):
                print(f'  {h} h {label}: no month with 400 valid hours')
                continue
            low = f'{100*hold[s].mean():.1f}%' if s.any() else 'no cases'
            print(f'  {h} h {label:32s} all {100*hold[ok].mean():.1f}%, months: 5% {100*np.percentile(m, 5):.1f}, median {100*np.median(m):.1f}, 95% {100*np.percentile(m, 95):.1f}, lowest {100*m.min():.1f}; start <= -50: {low}')

if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
