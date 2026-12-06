"""TrackFormer 1.3.66 = 1.3.60 (route, maps: unchanged, pinned) + a TREND-AWARE pressure step for the central pressure, +6..+120 h.
User, 22 November 2026: "Yes and I mean central pressure is the trend of pressure curve" - the curve must rise and fall like the real one.
Same idea and same inputs as the sealed 1.3.64 step (GFS hour-zero files at issue time and 12 h earlier + the 1.3.60 route), with:
  1. three more readings at every route point, all from the SAME issue-time wind file: 200 hPa outflow (divergence), 850 hPa spin (vorticity),
     and the storm's forward speed along the route; plus "room to deepen" = present pressure minus the lowest pressure the sea temperature allows.
  2. training that scores the SHAPE of the curve: the 24 h and 6 h pressure changes as well as the level, with more weight on large changes
     (weights read from plan.json, fixed before training).
Never an input: any forecast hour of GFS or another model, best-track or agency values, storm ids.
Training stand-ins as in 1.3.64 (best-track pressure with GFS-shaped noise for the present pressure and trend; true route + two noisy copies; ERA5 fields at issue time).
stages:  features | train | tab | dev
"""
import datetime as dt, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); RUN = Path(sys.argv[2]) if len(sys.argv) > 2 else None; L = 20; SEEDS = 5
R64 = ROOT / 'output/trackformer-1.3.64-pressure-change-20261122-v1'; sys.path.insert(0, str(R64 / 'code-v1')); import worker as W4     # sealed 1.3.64 code (sha pinned in plan.json): best_tracks, gfs_noise, gfs_case, fill, cal
SN = np.array([20, 130, 27, .5, 10, 15, 0, 0, 10, 0, 0, 18], 'f4'); SS = np.array([10, 20, 3, .5, 8, 10, 8, 8, 6, 5, 10, 12], 'f4')
def route_features(route, sst_c, land, uv6):
    """route (L,2); sst_c 241x321 deg C (60-0N,100-180E); land bool; uv6 = u850,v850,u500,v500,u200,v200 on 61x81 (1 degree, row 0 = 60N)."""
    S = np.zeros((L, 12), 'f4'); dx = 111200. * np.cos(np.radians(60. - np.arange(61)))[:, None]; dy = 111200.
    div = (np.gradient(uv6[4], axis=1) / dx - np.gradient(uv6[5], axis=0) / dy) * 1e6; vor = (np.gradient(uv6[1], axis=1) / dx + np.gradient(uv6[0], axis=0) / dy) * 1e6
    for l in range(L):
        la, lo = route[l]; y = int(np.clip(round((60 - la) * 4), 0, 240)); x = int(np.clip(round((lo - 100) * 4), 0, 320)); b = sst_c[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]; sea = b[~land[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]]
        wy = int(np.clip(round(60 - la), 4, 56)); wx = int(np.clip(round(lo - 100), 4, 76)); q = uv6[:, wy - 4:wy + 5, wx - 4:wx + 5].mean((1, 2)); a, b_ = (route[l - 1], route[l]) if l else (route[0], route[1])
        sp = math.hypot((b_[0] - a[0]) * 111.2, (b_[1] - a[1]) * 111.2 * math.cos(math.radians(la))) / 6.
        S[l] = (la, lo, sea.mean() if len(sea) else 26., 1. - len(sea) / b.size, math.hypot(q[4] - q[0], q[5] - q[1]), math.hypot(q[4], q[5]), q[2], q[3], l + 1, div[wy - 4:wy + 5, wx - 4:wx + 5].mean(), vor[wy - 3:wy + 4, wx - 3:wx + 4].mean(), min(sp, 80.))
    return S
def pack(lat0, lon0, t, a, trd, has, S):
    import torch
    a = np.asarray(a, 'f4'); S = np.asarray(S, 'f4'); g = np.stack([np.asarray(lat0) / 30., np.asarray(lon0) / 140., *np.array([W4.cal(int(x)) for x in t]).T, (a - 990) / 20., np.asarray(trd) / 10., np.asarray(has)], 1).astype('f4')
    room = (a[:, None] - (1010. - 16. * np.clip(S[..., 2] - 24., 0., 7.2))) / 30. * (S[..., 3] < .5)      # room to deepen over sea; 0 over land
    return torch.tensor(g), torch.tensor(np.concatenate(((S - SN) / SS, room[..., None]), 2).astype('f4'))
def make_net():
    import torch; from torch import nn; from torch.nn import functional as F
    class Net(nn.Module):
        def __init__(s): super().__init__(); s.g = nn.Sequential(nn.Linear(7, 96), nn.GELU(), nn.Linear(96, 96)); s.i = nn.Linear(13 + 96, 96); s.r = nn.GRU(96, 96, batch_first=True); s.o = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1)); s.d = nn.Dropout(.15)
        def forward(s, g, x): z = s.g(g); h, _ = s.r(F.gelu(s.i(torch.cat((x, z[:, None].expand(-1, L, -1)), 2))), s.d(z)[None].contiguous()); return torch.cumsum(s.o(s.d(h))[..., 0], 1) * 5.
    return Net()
def predict(run, lat0, lon0, t, a, trd, has, S):
    import torch; g, x = pack(lat0, lon0, t, a, trd, has, S); out = 0.
    for k in range(SEEDS):
        net = make_net(); net.load_state_dict(torch.load(run / f'training/trend-step-seed{k}.pt')); net.eval()
        with torch.inference_mode(): out = out + net(g, x).numpy() / SEEDS
    return np.asarray(a, 'f4')[:, None] + out
def features():
    plan = json.loads((RUN / 'plan.json').read_text()); T = (np.load(ROOT / 'data/v164_reuse/basin_all_int8.npz')['time'] // 10**9).astype('i8'); idx = {int(t): i for i, t in enumerate(T)}
    Sd = ROOT / 'data/era5_sst_storm_times'; SST = np.load(Sd / 'sst_centi_K_minus_200.int16.npy', mmap_mode='r'); srow = np.full(len(T) + 1, -1, 'i8'); srow[np.load(Sd / 'frames.npy')] = np.arange(len(SST)); W1 = np.load(ROOT / 'data/era5_wind_1deg/uv_centi_ms.int16.npy', mmap_mode='r'); has1 = np.load(ROOT / 'data/era5_wind_1deg/has.npy')
    dev = set(plan['development_storm_ids']); rng = np.random.default_rng(66); B = W4.best_tracks(); out = {k: [] for k in ('S', 'y', 'm', 'p0', 'pm12', 'lat0', 'lon0', 't', 'year')}; n = 0
    for sid, tr in sorted(B.items()):
        if sid in dev: continue
        for t, (la, lo, p) in sorted(tr.items()):
            y = dt.datetime.fromtimestamp(t, dt.timezone.utc).year
            if not (1980 <= y <= 2021) or p is None or not (0 <= la <= 60 and 100 <= lo <= 180) or t not in idx: continue
            i = idx[t]
            if srow[i] < 0 or not has1[i]: continue
            fut = [tr.get(t + 21600 * q) for q in range(1, L + 1)]; m = np.array([f is not None and f[2] is not None for f in fut])
            if m.sum() < 2: continue
            route = np.zeros((L, 2), 'f4'); last = (la, lo)
            for q in range(L):
                if fut[q] is not None: last = fut[q][:2]
                route[q] = last
            raw = np.asarray(SST[srow[i]]); land = raw < -30000; sst_c = raw / 100. + 200. - 273.15; w = np.asarray(W1[i]).astype('f4') / 100.; uv6 = np.stack((w[0, 0], w[1, 0], w[0, 2], w[1, 2], w[0, 4], w[1, 4])); V = [route_features(route, sst_c, land, uv6)]
            for _ in range(2): d = rng.normal(0, 1, 2) * .22; V.append(route_features(route + d[None] * np.arange(1, L + 1)[:, None], sst_c, land, uv6))
            pm = tr.get(t - 43200); out['S'].append(V); out['y'].append([(f[2] - p) if (f is not None and f[2] is not None) else 0. for f in fut]); out['m'].append(m); out['p0'].append(p); out['pm12'].append(pm[2] if pm and pm[2] else np.nan); out['lat0'].append(la); out['lon0'].append(lo); out['t'].append(t); out['year'].append(y); n += 1
            if n % 2000 == 0: print(n, y, flush=True)
    np.savez_compressed(RUN / 'features.npz', **{k: np.array(v, 'f4' if k not in ('t', 'year', 'm') else ('?' if k == 'm' else 'i8')) for k, v in out.items()}); print('items', n, flush=True)
def curve_loss(pred, y, m, cfg):
    """level + shape of the curve.  y, pred = change from the (noisy) present pressure; m = which leads have a label."""
    import torch; from torch.nn import functional as F
    h = lambda e, w: (F.smooth_l1_loss(e, torch.zeros_like(e), reduction='none') * w).sum() / w.sum().clamp(min=1.)
    l = h((y - pred) / 10., m.float())
    for step, key in ((4, 'w24'), (1, 'w6')):
        if cfg[key] <= 0: continue
        do = y[:, step:] - y[:, :-step]; dp = pred[:, step:] - pred[:, :-step]; mm = (m[:, step:] & m[:, :-step]).float(); w = mm * (1. + cfg['amp'] * do.abs().clamp(max=30.) / 10.)
        l = l + cfg[key] * h((do - dp) / 10., w)
        if step == 4: w0 = m[:, 3].float() * (1. + cfg['amp'] * y[:, 3].abs().clamp(max=30.) / 10.); l = l + cfg[key] * h((y[:, 3] - pred[:, 3]) / 10., w0) * .2      # the first 24 h change
    return l
def batch(Z, sel, rng, train):
    import torch
    p0 = Z['p0'][sel]; pm = Z['pm12'][sel]; a = W4.gfs_noise(rng, p0); b = np.where(np.isfinite(pm), W4.gfs_noise(rng, np.nan_to_num(pm, nan=1000.)), a); v = rng.integers(0, 3, len(p0)) if train else np.ones(len(p0), 'i8')
    g, x = pack(Z['lat0'][sel], Z['lon0'][sel], Z['t'][sel], a, np.where(np.isfinite(pm), a - b, 0.), np.isfinite(pm).astype('f4'), Z['S'][sel][np.arange(len(p0)), v]); return g, x, torch.tensor((Z['y'][sel] + (p0 - a)[:, None]).astype('f4')), torch.tensor(Z['m'][sel])
def fit(Z, tr, seed, cfg, EP=40):
    import torch
    torch.manual_seed(100 + seed); rng = np.random.default_rng(100 + seed); net = make_net(); n = int(tr.sum()); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EP * (n // 256 + 1))
    for ep in range(EP):
        g, x, y, m = batch(Z, tr, rng, True); o = torch.randperm(n); net.train()
        for b in range(0, n, 256): j = o[b:b + 256]; l = curve_loss(net(g[j], x[j]), y[j], m[j], cfg); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    return net.eval()
def val_scores(pr, y, m):
    sys.path.insert(0, str(ROOT / 'research')); from score_pressure_trend_20261122 import trend
    r = {f'+{6 * (q + 1)}h': round(float(np.abs(pr - y)[:, q][m[:, q]].mean()), 2) for q in (0, 3, 7, 11, 19)}; r['trend'] = trend(np.where(m, pr, np.nan), np.where(m, y, np.nan)); return r
def train():
    import torch
    Z = np.load(RUN / 'features.npz'); cfg = json.loads((RUN / 'plan.json').read_text())['loss']; tr = Z['year'] <= 2019; va = ~tr; (RUN / 'training').mkdir(exist_ok=True); rec = dict(train_items=int(tr.sum()), validation_items=int(va.sum()), loss=cfg, seeds=[]); P = []
    for k in range(SEEDS):
        net = fit(Z, tr, k, cfg); torch.save(net.state_dict(), RUN / f'training/trend-step-seed{k}.pt'); g, x, y, m = batch(Z, va, np.random.default_rng(7), False)
        with torch.inference_mode(): pr = net(g, x).numpy()
        P.append(pr); y = y.numpy(); m = m.numpy(); rec['seeds'].append(val_scores(pr, y, m)); print(k, rec['seeds'][-1], flush=True)
    rec['validation_2020_21_stand_in_inputs'] = {'mean of five': val_scores(np.mean(P, 0), y, m)}; (RUN / 'training/receipt.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec['validation_2020_21_stand_in_inputs'], indent=1))
def tab():
    sys.path.insert(0, str(ROOT / 'research')); from score_pressure_trend_20261122 import trend
    d = json.load(open(ROOT / 'local website/routes.json')); rows = []; A = []; Tr = []; S = []
    for s_ in d['storms']:
        ob = {o[0]: o[3] for o in s_['obs'] if o[3]}
        for i in s_['issues']:
            key = f"{s_['sid']}:{i['t']}"
            if not i.get('m64') or not i.get('m60') or i['m60'][0] is None: continue
            a, trd, sst_c, land, uv = W4.gfs_case(key, i['t'], i['m60'][0][0], i['m60'][0][1]); route, ok = W4.fill(i['m60']); A.append(a); Tr.append(trd); S.append(route_features(route, sst_c, land, uv))
            f20 = lambda k: [(i[k][l][2] if i.get(k) and l < len(i[k]) and i[k][l] and len(i[k][l]) > 2 and i[k][l][2] else np.nan) for l in range(L)]
            rows.append(dict(key=key, sid=s_['sid'], t=i['t'], s0=i['m60s'], ok=ok, route=i['m60'], tr=[ob.get(i['t'] + 21600 * (l + 1), np.nan) for l in range(L)], m60=f20('m60'), m64=f20('m64'), gfs=f20('gfs'), r12=f20('r12'), wn=f20('wn')))
    P = predict(RUN, [r['s0'][0] for r in rows], [r['s0'][1] for r in rows], [r['t'] for r in rows], A, Tr, np.ones(len(rows)), S); ok = np.array([r['ok'] for r in rows]); P[~ok] = np.nan
    T = np.array([r['tr'] for r in rows], float); F_ = {'1.3.66': P, '1.3.64': np.array([r['m64'] for r in rows], float), '1.3.60': np.array([r['m60'] for r in rows], float), 'released 1.2 (comparison only)': np.array([r['r12'] for r in rows], float), 'GFS forecast (comparison only)': np.array([r['gfs'] for r in rows], float), 'WeatherNext (comparison only)': np.array([r['wn'] for r in rows], float)}
    LL = (0, 1, 3, 7, 11, 15, 19); base = np.isfinite(T) & np.isfinite(P) & np.isfinite(F_['1.3.64']) & np.isfinite(F_['1.3.60']); res = dict(forecasts=len(rows), leads_h=[6 * (l + 1) for l in LL], pairs=[int(base[:, l].sum()) for l in LL], mae_hPa={}, bias_hPa={})
    for k, f in F_.items(): q = base & np.isfinite(f); res['mae_hPa'][k] = [round(float(np.abs(f - T)[:, l][q[:, l]].mean()), 1) if q[:, l].any() else None for l in LL]; res['bias_hPa'][k] = [round(float((f - T)[:, l][q[:, l]].mean()), 1) if q[:, l].any() else None for l in LL]
    names = list(F_); c5 = base & np.isfinite(F_[names[3]]) & np.isfinite(F_[names[4]]); c6 = c5 & np.isfinite(F_[names[5]]); H = np.array([r['sid'] == '2022239N22150' for r in rows])[:, None]
    res['trend_same_points_five_models'] = {k: trend(F_[k], T, c5) for k in names[:5]}; res['trend_same_points_with_WeatherNext'] = {k: trend(F_[k], T, c6) for k in names}
    res['trend_Hinnamnor_five_models'] = {k: trend(F_[k], T, c5 & H) for k in names[:5]}; res['mae_same_points_with_WeatherNext'] = {k: [round(float(np.abs(F_[k] - T)[:, l][c6[:, l]].mean()), 1) if c6[:, l].any() else None for l in LL] for k in names}
    res['sealed_rules'] = plan_rules(res); (RUN / 'real-data-test.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    (RUN / 'm66-routes.json').write_text(json.dumps({r['key']: dict(m66=[([q[0], q[1], round(float(p), 1)] if q is not None and np.isfinite(p) else None) for q, p in zip(r['route'], P[n])], m66s=r['s0']) for n, r in enumerate(rows)}))
def plan_rules(res):
    a = res['mae_hPa']['1.3.66']; b = res['mae_hPa']['1.3.64']; i = {h: n for n, h in enumerate(res['leads_h'])}; t = res['trend_same_points_five_models']; n, o = t['1.3.66'], t['1.3.64']
    r = {f'REJECT +{h}h MAE more than 0.5 hPa above 1.3.64': a[i[h]] > b[i[h]] + .5 for h in (24, 48, 72, 120)}; r['REJECT 24h-change correlation below 1.3.64'] = n['corr'] < o['corr']; r['REJECT deepening capture not above 1.3.64'] = n['deepening_capture_%'] <= o['deepening_capture_%']
    r['TARGET 24h-change correlation 0.62+'] = n['corr'] >= .62; r['TARGET deepening capture 40%+'] = n['deepening_capture_%'] >= 40; r['TARGET whole-curve correlation 0.68+'] = n['whole_curve_corr'] >= .68; r['passed'] = not any(v for k, v in r.items() if k.startswith('REJECT')); return r
def dev():
    D0 = ROOT / 'output/trackformer-1.3.60-start-map-mac-20261121-v2/development-E3'; cases = json.loads((D0 / 'cases.json').read_text()); E = RUN / 'development-E3'; E.mkdir(); (E / 'cases.json').write_text((D0 / 'cases.json').read_text()); import os; n = 0
    for c in cases:
        os.symlink(D0 / c['path'], E / c['path']); f = D0 / ('storm-' + c['path'])
        if not f.exists(): continue
        z = dict(np.load(f)); r = z['own_track_lat_lon']; t = int(c['issue_seconds']); a, trd, sst_c, land, uv = W4.gfs_case(c['id'], t, float(r[0, 0]), float(r[0, 1])); st = z['found_low'][:2] if 'found_low' in z else r[0]
        p = predict(RUN, [float(st[0])], [float(st[1])], [t], [a], [trd], [1.], [route_features(r.astype('f4'), sst_c, land, uv)])[0]; z['own_central_pressure_1360_hpa'] = z['own_central_pressure_hpa'].copy(); z['own_central_pressure_hpa'] = p.astype('f4'); z['gfs_current_minimum_hpa'] = np.float32(a); np.savez(E / ('storm-' + c['path']), **z); n += 1
    print('development storm cases', n)
if __name__ == '__main__': dict(features=features, train=train, tab=tab, dev=dev)[sys.argv[1]]()
