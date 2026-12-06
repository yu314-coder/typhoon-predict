"""Rain benchmark of the unseen period (user, 6 Dec 2026: "add the rain benchmark too").  West Pacific box 0-60N, 100-180E, six-hour rain at every lead +6..+120 h.
Issue times: the 00 UTC benchmark issue times of output/fields-unseen-20261206-v1/issue_times.csv whose +120 h is not after the last CMORPH day on the public bucket (30 June 2026).
 rin_<t>.npz   seven 0.25 degree GFS current-weather fields (hour zero) AT the issue time = the fine inputs of the 1.3 rain part (as in live use; no forecast hour)
 grain_<t>.npz GFS FORECAST six-hour rain of that cycle, mean of the 0.5 degree cells - COMPARISON ONLY, never an input
 cm_<end>.npy  TRUTH: NOAA CMORPH CDR hourly 0.25 degree satellite rain summed over the six hours ending at <end>, 240 x 320 from 59.875N, 100.125E (mm; NaN = missing)
usage: fetch_rain_data.py [processes [kind]]"""
import csv, calendar, datetime as dt, sys, io, multiprocessing as mp, collections
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / '.deps')); sys.path.insert(0, str(ROOT / 'research'))
import eccodes as ec
from fetch_gfs_routes_20261120 import get, BASE
OUT = ROOT / 'data/rain_unseen_20261206'; CM = 'https://noaa-cdr-precip-cmorph-pds.s3.amazonaws.com/data/hourly/0.25deg'; LAST = calendar.timegm((2026, 7, 1, 0, 0, 0))
WANT = dict(slp=':PRMSL:mean sea level:anl:', t2m=':TMP:2 m above ground:anl:', d2m=':DPT:2 m above ground:anl:', tcwv=':PWAT:entire atmosphere (considered as a single layer):anl:', u10=':UGRD:10 m above ground:anl:', v10=':VGRD:10 m above ground:anl:', cape=':CAPE:surface:anl:')
RANGE = dict(slp=(85000, 109000), t2m=(200, 330), d2m=(180, 310), tcwv=(0, 100), u10=(-90, 90), v10=(-90, 90), cape=(0, 40000))
def issues():
    T = [calendar.timegm(dt.datetime.fromisoformat(r['init_time_utc']).timetuple()) for r in csv.DictReader(open(ROOT / 'output/fields-unseen-20261206-v1/issue_times.csv')) if r['kind'] == 'forecast']
    return [t for t in T if t + 120 * 3600 <= LAST]
def grib(url, tag, hour, start=None):
    lines = get(url + '.idx').decode().splitlines(); i = next(n for n, l in enumerate(lines) if tag in l + ':'); a = int(lines[i].split(':')[1]); b = int(lines[i + 1].split(':')[1]) - 1
    g = ec.codes_new_from_message(get(url, (a, b))); assert int(ec.codes_get(g, 'endStep')) == hour and (start is None or int(ec.codes_get(g, 'startStep')) == start) and int(ec.codes_get(g, 'Ni')) == 1440
    v = ec.codes_get_values(g).reshape(721, 1440); ec.codes_release(g); return v
def one(job):
    kind, t = job; d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
    try:
        if kind == 'rin':
            f = OUT / f'rin_{t}.npz'
            if f.exists(): return 'have'
            url = f"{BASE}/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.pgrb2.0p25.f000"; o = {}
            for k, tag in WANT.items():
                v = grib(url, tag, 0)[120:361, 400:721].astype('f4'); lo, hi = RANGE[k]; assert np.isfinite(v).all() and lo <= v.min() and v.max() <= hi and v.std() > 1e-3, k; o[k] = v
            tmp = f.with_suffix('.tmp.npz'); np.savez_compressed(tmp, issue_seconds=t, **o); tmp.rename(f)
        elif kind == 'grain':
            f = OUT / f'grain_{t}.npz'
            if f.exists(): return 'have'
            r = np.zeros((20, 120, 160), 'f4')
            for k in range(20):
                L = 6 * (k + 1); v = grib(f"{BASE}/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.pgrb2.0p25.f{L:03d}", f':APCP:surface:{L - 6}-{L} hour acc fcst:', L, L - 6); r[k] = v[120:360, 400:720].reshape(120, 2, 160, 2).mean((1, 3))
            assert np.isfinite(r).all() and r.min() >= 0 and 1 < r.max() < 600; tmp = f.with_suffix('.tmp.npz'); np.savez_compressed(tmp, rain_mm_per_6h=r, issue_seconds=t); tmp.rename(f)
        else:
            import netCDF4
            f = OUT / f'cm_{t}.npy'
            if f.exists(): return 'have'
            s = np.zeros((240, 320), 'f8')
            for h in range(6):
                e = dt.datetime.fromtimestamp(t - 3600 * (6 - h), dt.timezone.utc); raw = get(f"{CM}/{e:%Y/%m/%d}/CMORPH_V1.0_ADJ_0.25deg-HLY_{e:%Y%m%d%H}.nc")
                if raw is None: return 'missing'
                n = netCDF4.Dataset('m', memory=raw); assert int(n['time'][0]) == t - 3600 * (6 - h) and abs(float(n['lat'][240]) - .125) < 1e-4 and abs(float(n['lon'][400]) - 100.125) < 1e-4
                c = np.ma.filled(n['cmorph'][0, 240:480, 400:720].astype('f8'), np.nan); c[(c < 0) | (c > 500)] = np.nan; s += c[::-1]; n.close()
            assert np.isfinite(s).mean() > .5 and np.nanmax(s) > .1, 'empty'   # NOAA servers can return silent zeros: every window over this box has some rain
            tmp = f.with_suffix('.tmp.npy'); np.save(tmp, s.astype('f4')); tmp.rename(f)
        return 'ok'
    except Exception as e: return f'error {kind} {t} ' + repr(e)[:140]
if __name__ == '__main__':
    OUT.mkdir(exist_ok=True); T = issues(); J = [('rin', t) for t in T] + [('cm', e) for e in sorted({t + 21600 * k for t in T for k in range(1, 21)})] + [('grain', t) for t in T]
    J = [j for j in J if len(sys.argv) < 3 or j[0] == sys.argv[2]]   # optional second argument: only this kind (rin | cm | grain), to run several fetchers side by side
    print(len(T), 'issue times', len(J), 'jobs', flush=True); c = collections.Counter()
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as p:
        for n, r in enumerate(p.imap_unordered(one, J), 1):
            c[r.split()[0]] += 1
            if r.startswith('error'): print(r, flush=True)
            if n % 200 == 0: print(n, dict(c), flush=True)
    print('finished', dict(c), flush=True)
