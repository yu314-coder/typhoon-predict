"""TrackFormer 1.1 route for EVERY 2022+ forecast of the all-typhoon benchmark (user, 7 Dec 2026: "1.1 should can produce since it is
based on typhoon, so if there is a typhoon it can").  The earlier benchmark had 1.1 only for the forecasts of the released daily set.
The released 1.1 route code (build_pacific_route) reads: the 2.5-degree West Pacific analyses (500 hPa height, 850/500/200 hPa wind,
sea-level pressure) at the issue time, -12 h and -24 h, the storm position at issue time and its motion over the last 6 h.
Nothing after the issue time is read.  Fields: data/gfs_ext_2026 (NCEP/NCAR reanalysis to 17 Mar 2026, then GFS hour-zero files)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / '.publish/typhoon-predict')); O = ROOT / 'output/benchmark-all-typhoons-20261206-v1'
from trackformer_1_1_route import build_pacific_route
from trackformer_1_1_base_route import weighted_route
z = np.load(ROOT / 'data/gfs_ext_2026/basin_all_int8.npz'); T = z['time'].astype('int64') // 10**9; Q = z['q']; sc, of = z['scale'], z['offset']; glat, glon = z['lat'], z['lon']
SLP = np.load(ROOT / 'data/gfs_ext_2026/basin_slp_atlas_float16.npy', mmap_mode='r'); idx = {int(t): i for i, t in enumerate(T)}
isreal = lambda j: j < len(T) and bool((Q[j] != Q[j - 1]).any())   # after the reanalysis end, a frame nobody fetched is a copy of the one before it
P = O / 'r11-routes-all.json'; out = json.load(open(P)) if P.exists() else {}; skip = {'no field': 0, 'no position': 0}
for s in json.load(open(O / 'storms.json'))['storms']:
    if s['year'] < 2022: continue
    obs = {int(o[0]): o for o in s['obs']}
    for it in s['issues']:
        t = int(it['t']); js = [idx.get(t - h * 3600) for h in (24, 12, 0)]
        if f"{s['sid']}:{t}" in out: continue
        if None in js or not all(isreal(j) for j in js): skip['no field'] += 1; continue
        if t not in obs: skip['no position'] += 1; continue
        la, lo = float(obs[t][1]), float(obs[t][2]) % 360; p = obs.get(t - 21600)
        mo = None if p is None else (((lo - float(p[2]) + 180) % 360 - 180) * 111.2 * np.cos(np.radians(la)), (la - float(p[1])) * 111.2)
        f = Q[js].astype('float32') * sc[None, :, None, None] + of[None, :, None, None]; pr = np.asarray(SLP[js], 'float32')
        mem, w, _ = build_pacific_route(f, pr, glat, glon, la, lo, history_motion_km_per_6h=mo)
        c = np.cumsum(weighted_route(mem, w), axis=0); lat = la + c[:, 1] / 111.2; lon = lo + c[:, 0] / (111.2 * np.maximum(np.cos(np.radians(lat)), .2))
        if not np.isfinite(lat).all(): raise ValueError('nonfinite route')
        out[f"{s['sid']}:{t}"] = [[round(float(a), 3), round(float(b) % 360, 3)] for a, b in zip(lat, lon)]
json.dump(out, open(O / 'r11-routes-all.json', 'w')); print('routes', len(out), skip)
# check against the routes of the released daily benchmark
co = json.load(open(ROOT / 'benchmark_daily_storms_1_2/cohort.json'))['cases']; d = []
for n, c in enumerate(co):
    k = f"{c['storm_id']}:{c['issue_ns'] // 10**9}"
    if c['first_year'] >= 2022 and k in out:
        v = np.load(ROOT / f'benchmark_daily_storms_1_2/cases/{n:05d}.npz')['v11_lat_lon']; a = np.array(out[k])
        d.append(111.2 * np.hypot(a[:, 0] - v[:, 0], ((a[:, 1] - v[:, 1] + 180) % 360 - 180) * np.cos(np.radians(v[:, 0]))))
d = np.array(d); print('same forecasts as the daily benchmark:', len(d), 'mean difference km at +24/+72/+120 h', d[:, [3, 11, 19]].mean(0).round(1), 'median', np.median(d[:, 19]).round(1))
