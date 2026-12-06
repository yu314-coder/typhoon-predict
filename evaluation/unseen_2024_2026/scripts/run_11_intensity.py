"""TrackFormer 1.1 central pressure and maximum wind for the 2022+ forecasts of the released daily benchmark (user, 6 Dec 2026:
"1.1 should can forecast pressure and wind (if it is a typhoon)").  The earlier benchmark ran only the 1.1 route.  Inputs exactly as in
v62_intensity_temporal_train.py: nine-step observed track window, the 4x17x17 analysis patch at issue time and at -12/-24 h, the agency
wind/pressure/wind radii at issue time.  Nothing after the issue time is read; later best-track values are saved only for scoring."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / '.publish/typhoon-predict'))
from trackformer_1_1_intensity import Trackformer11IntensityEnsemble
M = ROOT / 'release_assets/trackformer_1_1/models/trackformer_1_1'
CAL = ROOT / 'output/benchmark-all-typhoons-20261206-v1/r11-calibration-absolute-paths.json'   # the released calibration with its three relative folder names made absolute
_c = json.load(open(M / 'trackformer_1_1_calibration.json')); _c.update(checkpoint_root=str(M), structure_checkpoint_root=str(M), temporal_checkpoint_root=str(M)); json.dump(_c, open(CAL, 'w'))
ens = Trackformer11IntensityEnsemble(M, CAL, device='cpu')
print('networks', len(ens.models), len(ens.structure_models), len(ens.temporal_models), flush=True)
z = np.load(ROOT / 'track_build/track_windows_v13.npz'); tr = z['track']; mean, std = z['track_mean'], z['track_std']; tg, tm = z['target'], z['target_mask']
ids = z['storm_id'].astype(str); bt = z['base_time']; q = np.load(ROOT / 'track_build/dlm4_int8.npz')['q']
look = {(s, int(t)): i for i, (s, t) in enumerate(zip(ids, bt))}; H6 = 6 * 3600 * 10**9
out = {}; temporal = 0
for c in json.load(open(ROOT / 'benchmark_daily_storms_1_2/cohort.json'))['cases']:
    if c['first_year'] < 2022: continue
    r = c['source_row']; assert ids[r] == c['storm_id'] and int(bt[r]) == c['issue_ns']
    raw = tr[r] * std + mean; last = raw[-1]
    st = np.concatenate([last[6:7], last[8:20]]).astype('float32'); av = np.concatenate([last[26:27], last[28:40]]) > .5; st[~av] = np.nan
    hist = np.zeros((8, 17, 17), 'float32'); have = np.zeros(2, 'float32')
    for k, back in enumerate((2, 4)):
        j = look.get((ids[r], int(bt[r]) - back * H6))
        if j is not None: hist[k * 4:(k + 1) * 4] = np.clip(q[j].astype('float32') / 31.75, -4, 4); have[k] = 1
    cw, cp = float(last[4]), float(last[5]); ok = 0 < cw < 250 and 800 < cp < 1100
    rows, meta = ens.predict(tr[r], np.clip(q[r].astype('float32') / 31.75, -4, 4), cw if ok else np.nan, cp if ok else np.nan,
                             float(raw[-2][4]), float(raw[-2][5]), st, hist, have)
    temporal += bool(meta['temporal_wind_branch'])
    if not out: print(rows[0], flush=True)
    wk = next(k for k in rows[0] if 'vmax' in k or 'wind_kt' in k); pk = next(k for k in rows[0] if 'pressure' in k and 'spread' not in k and 'std' not in k)
    out[f"{c['storm_id']}:{c['issue_ns'] // 10**9}"] = dict(w=[round(float(x[wk]), 2) for x in rows], p=[round(float(x[pk]), 2) for x in rows], w0=cw, p0=cp, told=bool(ok),
        tw=[float(v) if m and 0 < v < 250 else None for v, m in zip(tg[r, :20, 2], tm[r, :20, 2])], tp=[float(v) if m and 800 < v < 1100 else None for v, m in zip(tg[r, :20, 3], tm[r, :20, 3])])
json.dump(out, open(ROOT / 'output/benchmark-all-typhoons-20261206-v1/r11-intensity.json', 'w'))
print('forecasts', len(out), 'temporal wind branch used', temporal, 'keys', wk, pk)
