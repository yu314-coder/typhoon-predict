"""Rain benchmark, TrackFormer 1.3 side: the RELEASED rain part (V61 weights of release_assets/trackformer_1_3_20261205) for the issue times of fetch_rain_data.py.
Weather forecast exactly as the release predict.py makes it for the rain part (maps + ground; the same loop as run_13_fields.py, keeping the West Pacific box of every
step in training units), inputs = GFS current-weather files (hour zero) at the issue time and -6/-12/-18 h plus the seven 0.25 degree issue-time fields (rin_<t>.npz).
No forecast of any other model and nothing after the issue time is read.  The rain itself is made by the release's own predict_rain.infer.
Output: output/rain-unseen-20261206-v1/m13/r_<t>.npz  expected_mm (20 x 120 x 160), member0_mm (first sampled map, mean of the 0.5 degree cells), p50 (chance of 50 mm)
usage: run_13_rain.py [cpu|mps]"""
import sys, time, datetime as dt
from pathlib import Path
import numpy as np, torch
ROOT = Path('/Volumes/D/typhoon_predict'); B = ROOT / 'research/benchmark_all_typhoons_20261206'; sys.path.insert(0, str(B))
import run_13_fields_lib as F13
import predict_rain as PR
from fetch_rain_data import issues
DEV = sys.argv[1] if len(sys.argv) > 1 else 'cpu'; RIN = ROOT / 'data/rain_unseen_20261206'; OUT = ROOT / 'output/rain-unseen-20261206-v1/m13'; OUT.mkdir(parents=True, exist_ok=True)
const = F13.const; std, mean = F13.std, F13.mean
@torch.inference_mode()
def weather(t):
    maps, gin, _ = F13.prepare(F13.analyses(t), const, True); states = list(torch.tensor(maps).unsqueeze(1).unbind()); static = torch.tensor(const['static'])[None]; history = torch.tensor(np.concatenate((gin, const['fstatic'])))[None]
    lon = 40 + torch.arange(360, dtype=torch.float32); box = [maps[0, :, 12:37, 24:57]]; grd = []
    for step in range(1, 21):
        delta, feat = F13.weather(torch.cat((*states, static, F13.map_clock(t + (step - 1) * 21600, 'cpu')), 1)); state = states[0] + delta; states = [state, *states[:2]]
        box.append(state[0, :, 12:37, 24:57].numpy()); grd.append(F13.ground(feat, state, history, F13.surface_clock(t, step, lon, 181))[0, :, 30:91, 60:141].numpy())
    box, grd = np.stack(box), np.stack(grd); assert box.shape == (21, 20, 25, 33) and grd.shape == (20, 3, 61, 81) and np.isfinite(box).all() and np.isfinite(grd).all(); return box, grd
T = issues(); print(len(T), 'issue times', DEV, flush=True)
while True:
    left = [t for t in T if not (OUT / f'r_{t}.npz').exists()]; did = 0
    if 'reverse' in sys.argv: left = left[::-1]   # a second copy can work from the other end
    for t in left:
        if not (RIN / f'rin_{t}.npz').exists() or not all((F13.G / f'an_{t - 21600 * k}.npz').exists() for k in range(4)): continue
        if (OUT / f'r_{t}.npz').exists(): continue
        try:
            box, grd = weather(t); z = np.load(RIN / f'rin_{t}.npz'); assert int(z['issue_seconds']) == t
            r = PR.infer(box, grd, dt.datetime.fromtimestamp(t, dt.timezone.utc), {k: z[k].astype('f4') for k in ('slp', 't2m', 'd2m', 'tcwv', 'u10', 'v10', 'cape')}, const, DEV)
            e = r['expected_mm']; m0 = r['members_quarter_degree_mm'][0].reshape(20, 120, 2, 160, 2).mean((2, 4)); assert e.shape == (20, 120, 160) and np.isfinite(e).all() and np.isfinite(m0).all()
        except Exception as ex: print('failed', t, repr(ex)[:300], flush=True); continue
        tmp = OUT / f'r_{t}.{DEV}.tmp.npz'; np.savez_compressed(tmp, expected_mm=e.astype('f4'), member0_mm=m0.astype('f4'), p50=r['heavy50_probability'].astype('f4')); tmp.rename(OUT / f'r_{t}.npz'); did += 1
        if did % 10 == 1: print(time.strftime('%H:%M'), len(left) - did, 'left', flush=True)
    if not left or (did == 0 and 'finished' in (ROOT / 'data/rain_unseen_20261206.fetch.log').read_text()): break
    if did == 0: time.sleep(60)
print('done; missing', len([t for t in T if not (OUT / f"r_{t}.npz").exists()]), flush=True)
