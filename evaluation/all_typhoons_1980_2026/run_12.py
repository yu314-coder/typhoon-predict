"""Released TrackFormer 1.2 (one clean run, CPU) on every case of the all-typhoon benchmark (6 Dec 2026).  Same packet as
research/build_typhoon_routes_released12_20261121.py: nine coarse archive frames, static geography and THE STORM INPUTS 1.2 IS GIVEN (best-track centre,
previous 6 h motion, issue intensity).  The model is loaded once; the forecast loop is the one of predict.forecast.  2000-2021 are 1.2's fitting years and
2022-2023 its validation years - scored but marked.  usage: run_12.py SHARD NSHARDS [DEVICE]  ->  r12-routes.SHARD.json, r12-maps.SHARD.npz"""
import json, sys, os
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(2)
ROOT = Path('/Volumes/D/typhoon_predict'); REL = ROOT / 'release_assets/trackformer_1_2_field_20260929/models/trackformer_1_2_field'; OUT = ROOT / 'output/benchmark-all-typhoons-20261206-v1'
K, N = int(sys.argv[1]), int(sys.argv[2])
sys.path.insert(0, str(ROOT / 'remote_typhoon_predict_repo/models/trackformer_1_2_field')); import predict  # noqa: E402
meta = json.loads((REL / 'manifest.json').read_text()); man = meta['data_contract']; mean = np.array(man['normalization']['mean'], 'f4'); std = np.array(man['normalization']['std'], 'f4')
import hashlib
assert hashlib.sha256((REL / 'weights.pt').read_bytes()).hexdigest() == meta['inference_weights_sha256']
model = predict.CoreForecaster(man).eval(); model.load_state_dict(torch.load(REL / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
A = np.load(ROOT / 'data/v164_reuse/basin_all_int8.npz'); T = A['time']; slp = np.load(ROOT / 'data/v164_reuse/basin_slp_atlas_float16.npy', mmap_mode='r'); G = np.load(ROOT / 'data/v164_reuse/geography.npz'); land = G['land_fraction']; height = G['elevation_m'] / 8000
W = np.load(ROOT / 'data/v164_reuse/track_windows_v13.npz'); look = {(str(s), int(t)): i for i, (s, t) in enumerate(zip(W['storm_id'], W['base_time']))}; inten = W['track'][:, -1, 4:6] * W['track_std'][4:6] + W['track_mean'][4:6]
cy, cx = np.meshgrid(man['global_lat'], man['global_lon'], indexing='ij'); iy = np.rint((90 - cy) * 4).astype(int); ix = np.rint(cx * 4).astype(int) % 1440; gs = np.stack([cy / 90, cx / 180 - 1, land[iy, ix], height[iy, ix]]).astype('f4')
A2 = np.load(ROOT / 'data/gfs_ext_2026/basin_all_int8.npz'); T2 = A2['time']; Q = A['q']; Q2 = A2['q']; SC = A['scale'][None, :, None, None]; OF = A['offset'][None, :, None, None]; slp2 = np.load(ROOT / 'data/gfs_ext_2026/basin_slp_atlas_float16.npy', mmap_mode='r'); n_old = len(T); assert np.array_equal(T2[:n_old], T); SRC2 = np.load(ROOT / 'data/era5_as_2p5_ext/input_source.npy')
# truth for the box map: the ERA5 atlas the 1.3 run is scored on (same analyses for both models)
E5 = np.load(ROOT / 'data/era5_as_2p5_ext/basin_slp_atlas.npy', mmap_mode='r'); TE = np.load(ROOT / 'data/era5_as_2p5_ext/basin_all.npz')['time'] // 10**9; ei = {int(t): i for i, t in enumerate(TE)}
WL = np.cos(np.radians(60 - 2.5 * np.arange(25)))[:, None] * np.ones((1, 33)); WL /= WL.sum(); H = 3600 * 10**9
P = OUT / f'r12-routes.{K}.json'; MP = OUT / f'r12-maps.{K}.npz'; res = {}; maps = {}
for f_ in sorted(OUT.glob('r12-routes.*.json')): res.update(json.loads(f_.read_text()))
for f_ in sorted(OUT.glob('r12-maps.*.npz')): maps.update(dict(np.load(f_))); why = dict(done=0, after_archive=0, outside_box=0, failed=0)
def save(): P.write_text(json.dumps(res, separators=(',', ':'))); np.savez_compressed(MP, **maps)
BATCH = 8; DEV = sys.argv[3] if len(sys.argv) > 3 else 'cpu'; batch = []; mdev = model.to(DEV)
def flush():
    # one batch of cases through the released forecast loop (checked 6 Dec 2026: batch on the Mac GPU equals the single CPU run to 1e-4 degree and 1e-3 hPa)
    global batch
    if not batch: return
    for dev, mod in ((DEV, mdev),) + ((('cpu', None),) if DEV != 'cpu' else ()):
        if mod is None: mod = predict.CoreForecaster(man).eval(); mod.load_state_dict(model.state_dict())
        inputs = {k_: torch.from_numpy(np.stack([np.asarray(b[3][k_], 'f4') for b in batch])).to(dev) for k_ in predict.INPUT_SHAPES}
        with torch.inference_mode():
            running = mod.initial(inputs); outs = []
            for _ in range(20): running, o = mod.step(running); outs.append(o)
        tr = torch.stack([o['center'] for o in outs], 1).cpu().numpy(); pc = torch.stack([o['pressure'] for o in outs], 1).cpu().numpy(); bm = torch.stack([o['global'][:, 0] for o in outs], 1).cpu().numpy() * float(std[0]) + float(mean[0]); tv = torch.stack([o['track_valid'] for o in outs], 1).cpu().numpy().astype(bool).reshape(len(batch), 20)
        if np.isfinite(pc).all() and np.isfinite(bm).all(): break
        print('non-finite on', dev, '- repeating this batch on the CPU', flush=True)
    for b_, (key, t, ns, pk) in enumerate(batch):
        res[key] = [[round(float(tr[b_, k, 0]), 2), round(float(tr[b_, k, 1]) % 360, 2), round(float(pc[b_, k]), 1)] if tv[b_, k] and np.isfinite(tr[b_, k]).all() else None for k in range(20)]; why['done'] += 1
        j = ei.get(t)
        if j is not None and j + 20 < len(E5) and bm.shape[1:] == (20, 25, 33): maps[str(t)] = (np.abs(bm[b_] - np.asarray(E5[j + 1:j + 21], 'f4')) * WL).sum((1, 2)).astype('f4')
        if why['done'] % 400 == 0: save(); print(why, flush=True)
    batch = []
S = json.loads((OUT / 'storms.json').read_text())['storms']
for n_, s in enumerate(S):
    if n_ % N != K: continue
    ob = {o[0]: o for o in s['obs']}
    for e in s['issues']:
        t = e['t']; key = f"{s['sid']}:{t}"; ns = t * 10**9
        if key in res: continue
        ai = int(np.searchsorted(T, ns)); ext = ai >= n_old
        if ext:
            ai = int(np.searchsorted(T2, ns))
            if ai >= len(T2) or T2[ai] != ns or not (SRC2[ai - 8:ai + 1] == 2).all(): why['after_archive'] += 1; continue
        elif T[ai] != ns or ai < 8: why['after_archive'] += 1; continue
        i = look.get((s['sid'], ns)); center = [float(ob[t][1]), float(ob[t][2]) % 360] if i is None else [float(W['base_lat'][i]), float(W['base_lon'][i]) % 360]
        if not (0 <= center[0] <= 60 and 100 <= center[1] <= 180): why['outside_box'] += 1; continue
        old = ob.get(t - 21600); motion = [0., 0.] if old is None else [(center[1] - float(old[2]) % 360) * 111.2 * np.cos(np.deg2rad(center[0])), (center[0] - float(old[1])) * 111.2]
        if i is not None: issue = inten[i]; iv = [bool(np.isfinite(issue[0]) and 0 <= issue[0] < 250), bool(np.isfinite(issue[1]) and 800 < issue[1] < 1100)]
        else: p_ = ob[t][3]; issue = [0., float(p_) if p_ else 0.]; iv = [False, bool(p_ and 800 < p_ < 1100)]
        coarse = np.concatenate([np.array((slp2 if ext else slp)[ai - 8:ai + 1], dtype='f4')[:, None], (Q2 if ext else Q)[ai - 8:ai + 1].astype('f4') * SC + OF], 1); coarse = (coarse - mean[None, :, None, None]) / std[None, :, None, None]
        lat = round(center[0] * 4) / 4 + np.linspace(15, -15, 121, dtype='f4'); lon = round(center[1] * 4) / 4 + np.linspace(-15, 15, 121, dtype='f4'); yy, xx = np.meshgrid(lat, lon, indexing='ij')
        y = np.clip(np.rint((90 - yy) * 4).astype(int), 0, 720); x = np.rint(xx * 4).astype(int) % 1440; rs = np.stack([yy / 90, xx / 180 - 1, land[y, x], height[y, x]]).astype('f4')
        pk = dict(global_history=coarse, regional_history=np.zeros((9, 1, 121, 121), 'f4'), global_static=gs, regional_static=rs, detail_available=np.zeros(1, 'f4'), center=np.array(center, 'f4'), motion=np.array(motion, 'f4'),
                  issue_intensity=np.array([float(issue[k]) if iv[k] else 0. for k in range(2)], 'f4'), issue_mask=np.array(iv, 'f4'))
        ok_ = all(pk[k_].shape == sh and np.isfinite(pk[k_]).all() for k_, sh in predict.INPUT_SHAPES.items())
        if not ok_: why['failed'] += 1; print(key, 'FAILED bad packet', flush=True); continue
        batch.append((key, t, ns, pk))
        if len(batch) == BATCH: flush()
flush()
save(); print('finished', why, len(res), flush=True)
