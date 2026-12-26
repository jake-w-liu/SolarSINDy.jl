"""One-minute records of ACE as they were received (NOAA daily text files) as arrays.     ace_minutes.py DAILY_FOLDER OUT [WORKERS]
Element m covers minute m after 2001-08-01 00:00 UTC. OUT gets bx, by, bz, b (nT, GSM), v (km/s), n (cm^-3), t (K) as Float32, field_status and plasma_status as bytes (0 to 8 as in the files, 9 no data)."""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
ORIGIN, END = np.datetime64("2001-08-01"), np.datetime64("2026-12-01"); DAYS = int((END - ORIGIN) / np.timedelta64(1, "D"))
def day(args):
    folder, d = args; s = str(ORIGIN + d).replace("-", ""); F = np.full((4, 1440), np.nan, "f4"); P = np.full((3, 1440), np.nan, "f4"); st = np.full((2, 1440), 9, "u1")
    for k, name, columns, target in ((0, "mag", (7, 8, 9, 10), F), (1, "swepam", (8, 7, 9), P)):
        p = "%s/%s_ace_%s_1m.txt" % (folder, s, name)
        if not os.path.exists(p): continue
        for l in open(p, errors="replace"):
            if not l.strip() or l[0] in ":#": continue
            f = l.split()
            try: m = 60 * (int(f[3]) // 100) + int(f[3]) % 100; status = int(f[6]); x = [float(f[c]) for c in columns]
            except (ValueError, IndexError): continue
            if 0 <= m < 1440 and 0 <= status < 9: st[k, m] = status; target[:, m] = [y if y > -900 else np.nan for y in x]
    return d, F, P, st
if __name__ == "__main__":
    folder, out = sys.argv[1:3]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4; N = 1440 * DAYS; F = np.full((4, N), np.nan, "f4"); P = np.full((3, N), np.nan, "f4"); S = np.full((2, N), 9, "u1")
    with ProcessPoolExecutor(workers) as pool:
        for d, f, p, s in pool.map(day, ((folder, d) for d in range(DAYS)), chunksize=60): i = slice(1440 * d, 1440 * d + 1440); F[:, i] = f; P[:, i] = p; S[:, i] = s
    os.makedirs(out, exist_ok=True)
    for name, x in zip(("bx", "by", "bz", "b"), F): x.tofile("%s/%s.f32" % (out, name))
    for name, x in zip(("v", "n", "t"), P): x.tofile("%s/%s.f32" % (out, name))
    S[0].tofile(out + "/field_status.u8"); S[1].tofile(out + "/plasma_status.u8"); print("days", DAYS, "minutes with a field record %.4f, with a plasma record %.4f" % ((S[0] < 9).mean(), (S[1] < 9).mean())); print("plasma status", dict(zip(*map(lambda x: x.tolist(), np.unique(S[1], return_counts=True)))), "field status", dict(zip(*map(lambda x: x.tolist(), np.unique(S[0], return_counts=True)))))
