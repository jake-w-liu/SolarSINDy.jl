"""Latitude of ACE above the ecliptic as seen from the Earth, from the monthly files of predicted positions that NOAA publishes (YYYYMM_ace_loc_1h.txt).   ace_latitude.py LOCATION_FOLDER OUT [CHECK.npy]
OUT/latitude.f32 holds one value in degrees for each hour after 2001-08-01 00:00 UTC, in the same time range as the one-minute series of ace_minutes.py. Short gaps are closed by a straight line. In 2017, 2018 and
2019 the files give no positions for three to five months. Longer gaps get a wave with the half-yearly period of the orbit, fitted to the 200 days on both sides.
CHECK.npy may hold positions (x, y, z) for each hour after 1995-01-01 for a comparison."""
import sys, os, glob, numpy as np
ORIGIN, END = np.datetime64("2001-08-01T00"), np.datetime64("2026-12-01T00"); HOURS = int((END - ORIGIN) / np.timedelta64(1, "h")); LONG_GAP, SIDE = 48, 200 * 24
def latitude(x, y, z): return np.degrees(np.arctan2(z, np.hypot(x, y)))
def when(h): return str(ORIGIN + np.timedelta64(int(h), "h"))
def waves(hours, period): return np.c_[np.ones(len(hours)), hours / 1000, np.cos(2 * np.pi * hours / 24 / period), np.sin(2 * np.pi * hours / 24 / period)]
def read_positions(folder):
    L = np.full(HOURS, np.nan)
    for path in sorted(glob.glob(os.path.join(folder, "[12]*_ace_loc_1h.txt"))):
        for line in open(path, errors="replace"):
            f = line.split()
            if len(f) != 9 or not f[0].isdigit(): continue
            try: h = int((np.datetime64("%s-%s-%s" % tuple(f[:3])) - ORIGIN) / np.timedelta64(1, "h")) + int(f[3]) // 100; x, y, z = (float(v) for v in f[6:])
            except ValueError: continue
            if 0 <= h < HOURS and 200 <= x <= 270 and abs(y) < 60 and abs(z) < 40: L[h] = latitude(x, y, z)       # -999.9 stands for a missing value
    return L
def close_gaps(L):
    known = np.flatnonzero(np.isfinite(L)); full = np.interp(np.arange(HOURS), known, L[known]); report = []
    for a, b in zip(known[:-1], known[1:]):
        if b - a <= LONG_GAP: continue
        near = known[(known >= a - SIDE) & (known <= b + SIDE)][::6]; best = None
        for period in np.arange(165.0, 196.0, 1.0):
            q = np.linalg.lstsq(waves(near - a, period), L[near], rcond=None)[0]; rest = ((waves(near - a, period) @ q - L[near]) ** 2).mean()
            if best is None or rest < best[0]: best = rest, period, q
        h = np.arange(a + 1, b); wave = waves(h - a, best[1]) @ best[2]; ends = waves(np.array([0, b - a]), best[1]) @ best[2] - L[[a, b]]           # the wave meets the known values at both ends
        full[h] = wave - ends[0] - (ends[1] - ends[0]) * (h - a) / (b - a); report.append("%d h from %s (period %d days, rms %.2f)" % (b - a - 1, when(a + 1), best[1], np.sqrt(best[0])))
    return full, report
if __name__ == "__main__":
    folder, out = sys.argv[1:3]; L = read_positions(folder); full, report = close_gaps(L); os.makedirs(out, exist_ok=True); full.astype("f4").tofile(os.path.join(out, "latitude.f32"))
    print("hours with a position %.4f; long gaps: %s" % (np.isfinite(L).mean(), "; ".join(report)))
    if len(sys.argv) > 3:
        P = np.load(sys.argv[3])[int((ORIGIN - np.datetime64("1995-01-01T00")) / np.timedelta64(1, "h")):][:HOURS]; T = latitude(*P.T); known = np.isfinite(L[:len(T)])
        for name, k in (("hours of the files", known & np.isfinite(T)), ("closed gaps", ~known & np.isfinite(T))): e = (full[:len(T)] - T)[k]; w = np.argsort(-abs(e))[0]; print("%s against the check: %d hours, mean %+.3f, rms %.3f, largest %.2f degrees at %s" % (name, k.sum(), e.mean(), np.sqrt((e ** 2).mean()), abs(e).max(), when(np.flatnonzero(k)[w])))
