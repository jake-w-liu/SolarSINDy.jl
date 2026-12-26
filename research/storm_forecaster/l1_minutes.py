"""One-minute series of DSCOVR and SOLAR1 as they were received in real time, from the operational daily files of the NOAA archive
(https://archive.data.noaa.gov/satellite-spaceweather/, DSCOVR/DSCOVR/{MAG/m1m,FC/f1m} and SWFO/SOLAR-1/{MAG/mag-l3,SWIPS/swips-l3,SWIPS/swips-l2}).

    l1_minutes.py DSCOVR|SOLAR1 FOLDER_WITH_FILES OUT

Element m of every series covers minute m after 2016-07-01 00:00 UTC. OUT gets bx, by, bz, b (nT, GSM), v (km/s), n (cm^-3) and t (K) as Float32 and four
marks as bytes: field_good, plasma_good, plasma_sent and late. Of several files for a day the one that was produced first is used. Minutes that
reached the ground late (`backfill`) are left out and marked as late. A minute is good when the live feed would have given it: for DSCOVR and for the field of SOLAR1 with
`overall_quality` 0 or without a flag, for the plasma of SOLAR1 with the flags 0, 8 and 16 (in October and November 2026 the feed held 98% of
these minutes and few of the others; the files of June and July 2026 have no flags)."""
import sys, glob, gzip, io, re, os
import numpy as np
from scipy.io import netcdf_file

ORIGIN, END = np.datetime64("2016-07-01T00:00"), np.datetime64("2026-12-01T00:00")
MINUTES = int((END - ORIGIN) / np.timedelta64(1, "m"))
SECONDS_1970, SECONDS_1958 = ((ORIGIN - np.datetime64(d)).astype("timedelta64[s]").astype(float) for d in ("1970-01-01T00:00", "1958-01-01T00:00"))
none = lambda a: np.zeros(len(a), bool)

# product: pattern of the names, time of the records in seconds, their values, good, late
def dscovr_field(v): return v["time"] / 1e3 - SECONDS_1970, dict(bx=v["bx_gsm"], by=v["by_gsm"], bz=v["bz_gsm"], b=v["bt"]), v["overall_quality"] == 0, v["backfill_flag"] != 0
def dscovr_plasma(v): return v["time"] / 1e3 - SECONDS_1970, dict(v=v["proton_speed"], n=v["proton_density"], t=v["proton_temperature"]), v["overall_quality"] == 0, v["backfill_flag"] != 0
def solar1_field(v): x = v["b_gsm_min"]; return v["time_min"] / 1e6 - SECONDS_1958, dict(bx=x[:, 0], by=x[:, 1], bz=x[:, 2], b=v["b_gsm_sphr_min"][:, 0]), ~none(x), none(x)
def solar1_plasma(v): return v["time_utc"] / 1e6 - SECONDS_1958, dict(v=v["speed_proton"], n=v["n_proton"], t=v["T_proton"]), np.isin(v["flags"], (0, 8, 16)) if "flags" in v else ~none(v["n_proton"]), v["backfill"] != 0
# Level-2 plasma of SOLAR1, for the days from 16 July to 3 November 2026 on which the one-minute product of the archive is empty. The live feed had these values.
def solar1_plasma2(v): return np.floor(v["initial_packet_time"] / 6e7) * 60 - SECONDS_1958, dict(v=np.where(np.abs(v["proton_v_uncorr_gse"]).max(1) < 3000, np.sqrt((np.asarray(v["proton_v_uncorr_gse"], float) ** 2).sum(1)), -9999), n=v["proton_n_uncorr"], t=v["proton_t_uncorr"]), ~none(v["proton_n_uncorr"]), v["backfill"] != 0
PRODUCTS = {"DSCOVR": (("oe_m1m_dscovr", dscovr_field, "field"), ("oe_f1m_dscovr", dscovr_plasma, "plasma")), "SOLAR1": (("oe_mag-l3_solar1", solar1_field, "field"), ("oe_swips-l2_solar1", solar1_plasma2, "plasma"), ("oe_swips-l3_solar1", solar1_plasma, "plasma"))}

def main(craft, folder, out):
    series = {k: np.full(MINUTES, np.nan, "f4") for k in ("bx", "by", "bz", "b", "v", "n", "t")}; marks = {k: np.zeros(MINUTES, bool) for k in ("field_good", "plasma_good", "plasma_sent", "field_late", "plasma_late")}; days = {}; unreadable = []
    for prefix, read, part in PRODUCTS[craft]:
        files = {}
        for f in glob.glob("%s/%s_s*.nc.gz" % (folder, prefix)): day, made = re.search(r"_s(\d{8})\d*T?\d*Z?_e[0-9TZ]+_p([0-9T]+)", f).groups(); files.setdefault(day, []).append((made, f))
        for day, found in sorted(files.items()):
            try:
                with gzip.open(min(found)[1]) as g: v = {k: np.asarray(x[:]) for k, x in netcdf_file(io.BytesIO(g.read()), "r", mmap=False).variables.items()}
                seconds, values, good, late = read(v)
            except Exception as e: unreadable.append((day, part, repr(e)[:60])); continue
            m = np.round(seconds / 60).astype(int); ok = (m >= 0) & (m < MINUTES); on_time = ok & ~late
            if ok.sum() < 10: continue                                                             # an empty file does not replace anything
            for k, x in values.items(): x = np.where(x > -9000, x, np.nan).astype("f4"); series[k][m[on_time]] = x[on_time]
            marks[part + "_good"][m[on_time]] = good[on_time]; marks[part + "_late"][m[ok & late]] = True; days[part] = days.get(part, 0) + 1
            if part == "plasma": marks["plasma_sent"][m[on_time]] = v["sample_count"][on_time] > 0 if craft == "DSCOVR" else True
    os.makedirs(out, exist_ok=True)
    for k, x in series.items(): x.tofile("%s/%s.f32" % (out, k))
    for k, x in marks.items(): x.astype("u1").tofile("%s/%s.u8" % (out, k))
    print(craft, "days read", days, "unreadable", len(unreadable), unreadable[:4]); year = (ORIGIN + np.arange(MINUTES) * np.timedelta64(1, "m")).astype("datetime64[Y]").astype(int) + 1970
    print("share of the minutes of each year: field good, field late, plasma sent, plasma good, plasma late")
    for y in np.unique(year):
        e = year == y; shares = [np.mean(marks[k][e]) for k in ("field_good", "field_late", "plasma_sent", "plasma_good", "plasma_late")]
        if max(shares) > 0: print(y, " ".join("%.4f" % s for s in shares))

if __name__ == "__main__": main(*sys.argv[1:4])
