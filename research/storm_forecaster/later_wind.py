"""How the driving V*Bs and the pressure go on after a strong value: means over the training years 1995-2013 at 1 to 36 h after the newest half hour, against exponential laws.
Every start is a half hour; strong starts of one storm depend on each other, so the numbers of different days are printed as well."""
import os, numpy as np
R = os.environ.get('STORM_ARCHIVE_STORE', os.environ.get('STORM_HOME', os.getcwd()) + '/archive') + '/'; N = 288*365*19
c = lambda k: np.fromfile(R + f'{k}.f64', count=N); bz, v, p = c(3), c(5), c(8); e = v*np.maximum(-bz, 0)*1e-3
def mean_of(x, w):                       # trailing mean over w bins, NaN with fewer than half of the values
    ok = np.isfinite(x); s = np.cumsum(np.where(ok, x, 0)); k = np.cumsum(ok); a = s.copy(); b = k.copy(); a[w:] -= s[:-w]; b[w:] -= k[:-w]; return np.where(b >= w/2, a/np.maximum(b, 1), np.nan)
start = np.arange(288, N - 12*40, 6); H = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 21, 24, 30, 36])
def table(x, now, quiet, classes, laws, name):
    later = mean_of(x, 12); print(f'\n{name}: mean in hour h after the newest half hour; quiet value {quiet}'); print('now        days ' + ' '.join(f'{h:6d}' for h in H))
    for lo, hi in classes:
        s = start[(now[start] >= lo) & (now[start] < hi)]; m = np.array([np.nanmean(later[s + 12*h]) for h in H]); a = np.nanmean(now[s]); print(f'{lo:4g}-{hi:4g} {len(np.unique(s//288)):6d} ' + ' '.join(f'{y:6.2f}' for y in m), f'  now {a:.2f}')
        print('   remaining part ' + ' '.join(f'{(y - quiet)/(a - quiet):6.2f}' for y in m))
    for title, f in laws.items(): print(f'{title:18s}' + ' '.join(f'{f(h - .5):6.2f}' for h in H))
quiet = np.nanmean(e); print('mean driving of all times', round(quiet, 3), ' mean pressure', round(np.nanmean(p), 3), ' median', round(np.nanmedian(p), 3))
table(e, mean_of(e, 6), .35, ((1, 2), (2, 4), (4, 8), (8, 15), (15, 99)), {'exp(-h/6)': lambda h: np.exp(-h/6), '.7exp(-h/4)+.3exp(-h/20)': lambda h: .7*np.exp(-h/4) + .3*np.exp(-h/20), 'exp(-h/10)': lambda h: np.exp(-h/10)}, 'driving [mV/m]')
table(p, mean_of(p, 6), 2., ((3, 5), (5, 8), (8, 15), (15, 99)), {'exp(-h/10)': lambda h: np.exp(-h/10), 'exp(-h/6)': lambda h: np.exp(-h/6)}, 'pressure [nPa]')
