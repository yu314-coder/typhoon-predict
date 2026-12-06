"""Same-period FIELD benchmark, 2024-present (user, 6 Dec 2026: "all the things that my model gfs deepmind can forecast need to benchmark in the same period like pressure wind").
Issue times: every 00 UTC benchmark issue time with a West Pacific storm from 2024 on (output/fields-unseen-20261206-v1/issue_times.csv, kind=forecast); leads +24/48/72/96/120 h.
Models: TrackFormer 1.3 (released weights; inputs = GFS current-weather files at/before the issue time), NOAA GFS forecast, and - once the Windows run is back - DeepMind WeatherNext
Cyclones Mini '<2024' (one member, ERA5 start; files output/deepmind-windows-results/results/fields).  Comparison lines are never inputs.
Fields: sea-level pressure; height 850/700/500/200; temperature 850/700/500; wind 850/700/500/300/200 (vector); 10 m wind (vector); 2 m temperature.
Grid: upper fields and pressure on the 2.5 degree nodes of 1.3 (GFS, DeepMind and the truths brought there with the release regrid()); ground fields on 1 degree.
Truths, both shown: GFS current-weather analysis (GFS and 1.3 start from it) and ERA5 (DeepMind starts from it; results/truth of the Windows run).
RMSE weighted by cos(latitude) per forecast, then the mean over forecasts; bias = mean error.  Within a (truth, model set) only issue times that have every model and the truth at all five leads.
Output: output/fields-unseen-20261206-v1/scores.json"""
import csv, calendar, datetime as dt, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / 'release_assets/trackformer_1_3_20261205/models/trackformer_1_3')); from inputs import K20, regrid
G = ROOT / 'data/gfs_fields_unseen_20261206'; OUT = ROOT / 'output/fields-unseen-20261206-v1'; DM = ROOT / 'output/deepmind-windows-results/results'; LEADS = (24, 48, 72, 96, 120); LV = (850, 700, 500, 300, 200)
SC = ['slp', 'z850', 'z700', 'z500', 'z200', 't850', 't700', 't500']; UV = [f'{c}{l}' for l in LV for c in 'uv']; FIELDS = SC + UV; KEYS = ['slp', 'w10', 't2m'] + [f'w{l}' for l in LV] + SC[1:]
NAMES = dict(slp='Sea-level pressure (hPa)', t2m='2 m temperature (K)', w10='10 m wind (m/s)', **{f'z{l}': f'{l} hPa height (m)' for l in (850, 700, 500, 200)}, **{f't{l}': f'{l} hPa temperature (K)' for l in (850, 700, 500)}, **{f'w{l}': f'{l} hPa wind (m/s)' for l in LV})
def gfs(p):   # GFS file (1 degree, 90N first, 0E first) -> maps (18,73,144), ground (3,181,360: u10, v10, t2m K)
    z = np.load(p); return np.stack([regrid(z[k][None] / (100 if k == 'slp' else 1))[0] for k in FIELDS]), np.stack([z['u10'], z['v10'], z['t2m']])
def m13(z, i): k = {n: j for j, n in enumerate(K20)}; S = np.roll(z['ground'][i], 40, -1); return np.stack([z['maps'][i][k[n]] for n in FIELDS]), np.stack([S[0], S[1], S[2] + 273.15])
la25 = 90 - 2.5 * np.arange(73); lo25 = (40 + 2.5 * np.arange(144)) % 360; la1 = 90 - np.arange(181.); lo1 = np.arange(360.)
def masks(la, lo): w = np.clip(np.cos(np.radians(la)), 0, None)[:, None] * np.ones(len(lo)); return dict(globe=w, wp=w * ((la >= 0) & (la <= 60))[:, None] * ((lo >= 100) & (lo <= 180))[None], north=w * (la >= 20)[:, None], tropics=w * (np.abs(la) <= 20)[:, None], south=w * (la <= -20)[:, None])
MK = dict(m=masks(la25, lo25), g=masks(la1, lo1)); REG = dict(globe='Whole globe', wp='West Pacific box (0–60°N, 100–180°E)', north='North of 20°N', tropics='Tropics (20°S–20°N)', south='South of 20°S')
def errs(f, t):
    d = f[0] - t[0]; sq = {k: d[i] ** 2 for i, k in enumerate(SC)}; sq.update({f'w{l}': d[8 + 2 * j] ** 2 + d[9 + 2 * j] ** 2 for j, l in enumerate(LV)}); g = f[1] - t[1]; gq = dict(t2m=g[2] ** 2, w10=g[0] ** 2 + g[1] ** 2); bs = dict(slp=(d[0], 'm'), t2m=(g[2], 'g'), z500=(d[3], 'm'), t850=(d[5], 'm'))
    return {r: dict(rmse={**{k: float(np.sqrt((v * MK['m'][r]).sum() / MK['m'][r].sum())) for k, v in sq.items()}, **{k: float(np.sqrt((v * MK['g'][r]).sum() / MK['g'][r].sum())) for k, v in gq.items()}}, bias={k: float((v * MK[w][r]).sum() / MK[w][r].sum()) for k, (v, w) in bs.items()}) for r in REG}
def main():
    rows = [r for r in csv.DictReader(open(OUT / 'issue_times.csv')) if r['kind'] == 'forecast']; per = {}
    for r in rows:
        u = dt.datetime.fromisoformat(r['init_time_utc']); t = calendar.timegm(u.timetuple()); f13 = OUT / 'm13' / f'f_{t}.npz'; fd = DM / 'fields' / f"{r['case_id']}.npz"
        if not (f13.exists() and all((G / f'fc_{t}_{L:03d}.npz').exists() for L in LEADS)): continue
        tg = [G / f'an_{t + 3600 * L}.npz' for L in LEADS]; te = [DM / 'truth' / f'dm_{u + dt.timedelta(hours=L):%Y%m%d_%H%M}.npz' for L in LEADS]; truths = {k: v for k, v in (('gfs', tg), ('era5', te)) if all(p.exists() for p in v)}
        if not truths: continue
        z = np.load(f13); d = np.load(fd) if fd.exists() else None; rec = {}
        for i, L in enumerate(LEADS):
            F = {'1.3': m13(z, i), 'GFS': gfs(G / f'fc_{t}_{L:03d}.npz')}
            if d is not None: F['DeepMind'] = (d['maps25'][i], d['ground1'][i, :3])
            for name, paths in truths.items():
                if name == 'gfs': tr = gfs(paths[i])
                else: q = np.load(paths[i]); tr = (q['maps25'], q['ground1'][:3])
                rec.setdefault(name, {})[L] = {m: errs(f, tr) for m, f in F.items()}
        per[t] = rec
    res = dict(issue_times=len(per), names=NAMES, keys=KEYS, regions=REG, leads=LEADS, tables=[])
    for name in ('gfs', 'era5'):
        for models in (['1.3', 'GFS', 'DeepMind'], ['1.3', 'GFS']):
            ts = [t for t in per if name in per[t] and all(m in per[t][name][24] for m in models)]
            if len(ts) < 10: continue
            f = lambda m, r, kind, k, L: float(np.mean([per[t][name][L][m][r][kind][k] for t in ts]))
            res['tables'].append(dict(truth=name, models=models, n=len(ts), first=min(ts), last=max(ts), rmse={m: {r: {k: [round(f(m, r, 'rmse', k, L), 3) for L in LEADS] for k in KEYS} for r in REG} for m in models}, bias={m: {r: {k: [round(f(m, r, 'bias', k, L), 3) for L in LEADS] for k in ('slp', 't2m', 'z500', 't850')} for r in REG} for m in models}))
    (OUT / 'scores.json').write_text(json.dumps(res, indent=1))
    for tb in res['tables']:
        print(f"\ntruth {tb['truth']}, {tb['models']}: {tb['n']} issue times; mean of +24..+120 h (+24 / +120)")
        for r in ('globe', 'wp'):
            print(' ', REG[r])
            for k in KEYS: print(f"   {NAMES[k]:26s}" + ''.join(f"  {m} {np.mean(tb['rmse'][m][r][k]):6.2f} ({tb['rmse'][m][r][k][0]:.2f}/{tb['rmse'][m][r][k][-1]:.2f})" for m in tb['models']))
if __name__ == '__main__': main()
