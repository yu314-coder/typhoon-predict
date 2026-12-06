"""Same-period field benchmark, TrackFormer 1.3 side: the RELEASED 1.3 weights (release_assets/trackformer_1_3_20261205, maps + ground part) run for the 409 issue times (every 00 UTC benchmark issue time of 2024-present)
of output/weathernext-unseen-20261206-v1/cases.csv from NOAA GFS current-weather files (hour zero) at the issue time and -6/-12/-18 h only - as in live use.
Same arithmetic as the release predict.py (its run() loop), but every one of the 20 global map fields is kept and the 0.25 degree temperature step is not run.
Output: output/fields-unseen-20261206-v1/m13/f_<t>.npz  maps (5 leads +24..+120 h, 20 fields, 73 x 144 from 90N, 40E; physical units), ground (5, 3: u10, v10 m/s, t2m degC; 181 x 360 from 40E)
usage: run_13_fields.py   (repeats passes until every issue with inputs on disk is done)"""
import csv, calendar, datetime as dt, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path('/Volumes/D/typhoon_predict'); REL = ROOT / 'release_assets/trackformer_1_3_20261205/models/trackformer_1_3'; sys.path.insert(0, str(REL))
from inputs import K20, prepare
from model import Ground, Weather, map_clock, surface_clock
G = ROOT / 'data/gfs_fields_unseen_20261206'; OUT = ROOT / 'output/fields-unseen-20261206-v1/m13'; OUT.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)
const = dict(np.load(REL / 'constants/constants.npz')); mean, std = const['mean'], const['std']; full = torch.load(REL / 'weights/full-model-1.3.96.pt', map_location='cpu', weights_only=True)
weather = Weather(); weather.load_state_dict(full['maps']); ground = Ground(mean, std); ground.load_state_dict(full['ground']); [m.eval().requires_grad_(False) for m in (weather, ground)]
T = [calendar.timegm(dt.datetime.fromisoformat(r['init_time_utc']).timetuple()) for r in csv.DictReader(open(ROOT / 'output/fields-unseen-20261206-v1/issue_times.csv')) if r['kind'] == 'forecast']
def analyses(t):
    z = [np.load(G / f'an_{t - 21600 * k}.npz') for k in range(4)]; up = np.stack([np.stack([z[k][n] / (100 if n == 'slp' else 1) for n in K20]) for k in range(3)])
    soil = np.where((z[0]['soilw'] >= 0) & (z[0]['soilw'] <= 1), z[0]['soilw'], 0); snow = np.where((z[0]['snow'] >= 0) & (z[0]['snow'] < 9000), z[0]['snow'], 0)   # sea points carry a missing-value code (as in the live reader)
    return dict(upper_1deg=up, ground_1deg=np.stack([np.stack([z[k]['u10'], z[k]['v10'], z[k]['t2m']]) for k in range(4)]), soil_1deg=soil, snow_1deg=snow, fine_t2m_c=np.zeros((4, 241, 321), 'f4'), fine_soil=np.zeros((241, 321), 'f4'), fine_snow=np.zeros((241, 321), 'f4'))
@torch.inference_mode()
def run(t):
    maps, gin, _ = prepare(analyses(t), const, True); states = list(torch.tensor(maps).unsqueeze(1).unbind()); static = torch.tensor(const['static'])[None]; history = torch.tensor(np.concatenate((gin, const['fstatic'])))[None]; lon = 40 + torch.arange(360, dtype=torch.float32); M, S = [], []
    for step in range(1, 21):
        delta, feat = weather(torch.cat((*states, static, map_clock(t + (step - 1) * 21600, 'cpu')), 1)); state = states[0] + delta; states = [state, *states[:2]]
        if step % 4 == 0:
            g = ground(feat, state, history, surface_clock(t, step, lon, 181))[0].numpy(); M.append(state[0].numpy() * std[:, None, None] + mean[:, None, None]); S.append(np.stack([g[0] * 5, g[1] * 5, g[2] * 15 + 10]))
    M, S = np.stack(M).astype('f4'), np.stack(S).astype('f4'); assert np.isfinite(M).all() and np.isfinite(S).all(); return M, S
while True:
    left = [t for t in T if not (OUT / f'f_{t}.npz').exists()]; did = 0
    for t in left:
        if not all((G / f'an_{t - 21600 * k}.npz').exists() for k in range(4)): continue
        try: M, S = run(t)
        except Exception as e: print('failed', t, repr(e)[:200], flush=True); continue
        tmp = OUT / f'f_{t}.tmp.npz'; np.savez_compressed(tmp, maps=M, ground=S, fields=np.array(K20)); tmp.rename(OUT / f'f_{t}.npz'); did += 1
        if did % 20 == 1: print(time.strftime('%H:%M'), len(left) - did, 'left', flush=True)
    if not left or (did == 0 and 'finished' in (ROOT / 'data/gfs_fields_unseen_20261206.fetch.log').read_text()): break
    if did == 0: time.sleep(120)
print('done; missing', len([t for t in T if not (OUT / f"f_{t}.npz").exists()]), flush=True)
