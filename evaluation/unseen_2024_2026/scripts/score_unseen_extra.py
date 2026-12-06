"""More measures on the unseen storms of 2024-present (user, 6 Dec 2026: "like +6hr heading error ... track similarity, see all the compared you can run").
Same forecasts for every model in a set; every measure: per forecast -> mean per storm -> mean over storms.  Models: TrackFormer 1.3, 1.2, 1.1, NOAA GFS, DeepMind.
ROUTE   position error at each lead +6..+120 h; along-track (+ = ahead of the storm) and cross-track (+ = right of the observed motion) bias;
        heading error of each 6 h motion (first step from the observed issue position; steps where the storm moved < 10 km are left out); speed error and bias of 6 h motion;
        path distance = discrete Frechet distance between forecast and observed path (km; shape of the route regardless of timing);
        motion similarity = mean cosine between forecast and observed 6 h motion vectors (1 = same direction every step).
PRESSURE  central pressure error at each lead and bias; curve similarity = correlation of the forecast and observed pressure curve (>= 8 points, observed range >= 5 hPa);
        24 h change error; deepening capture = share of observed falls >= 15 hPa / 24 h for which the forecast fell >= 7.5 hPa.
Output: output/benchmark-all-typhoons-20261206-v1/unseen-extra.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import score_unseen as SU
L = 20; R = 6371.0
def km(a1, o1, a2, o2): a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2)); return R * 2 * np.arcsin(np.sqrt(np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2))
def vec(a1, o1, a2, o2): return np.stack([(o2 - o1) * 111.2 * np.cos(np.radians((a1 + a2) / 2)), (a2 - a1) * 111.2], -1)   # east, north km
def frechet(P, Q):
    n, m = len(P), len(Q); d = km(P[:, None, 0], P[:, None, 1], Q[None, :, 0], Q[None, :, 1]); c = np.zeros((n, m))
    for i in range(n):
        for j in range(m): c[i, j] = max(d[i, j], min(c[i - 1, j] if i else np.inf, c[i, j - 1] if j else np.inf, c[i - 1, j - 1] if i and j else np.inf)) if i or j else d[0, 0]
    return c[-1, -1]
def measures(c, m, common):   # common: leads (bool, L) where every model of the set and the truth have a position
    xy, tr = c['XY'][m], c['TR']; o0 = np.array(c['O0'][:2]); F = np.vstack([o0, xy]); T = np.vstack([o0, tr]); ok = np.concatenate([[True], common]); out = {}
    e = km(xy[:, 0], xy[:, 1], tr[:, 0], tr[:, 1]); out['err'] = np.where(common, e, np.nan)
    mt = vec(T[:-1, 0], T[:-1, 1], T[1:, 0], T[1:, 1]); mf = vec(F[:-1, 0], F[:-1, 1], F[1:, 0], F[1:, 1]); st = ok[:-1] & ok[1:]; sp_t = np.hypot(*mt.T); sp_f = np.hypot(*mf.T); mv = st & (sp_t >= 10)
    with np.errstate(invalid='ignore', divide='ignore'):
        dh = np.degrees(np.arctan2(mf[:, 0] * mt[:, 1] - mf[:, 1] * mt[:, 0], (mf * mt).sum(1))); out['head'] = np.where(mv & (sp_f > 0), np.abs(dh), np.nan); cos = (mf * mt).sum(1) / (sp_f * sp_t); out['cos'] = np.where(mv & (sp_f > 0), cos, np.nan)
        out['speed_abs'] = np.where(st, np.abs(sp_f - sp_t) / 6, np.nan); out['speed_bias'] = np.where(st, (sp_f - sp_t) / 6, np.nan)
        d = vec(tr[:, 0], tr[:, 1], xy[:, 0], xy[:, 1]); u = mt / sp_t[:, None]; al = (d * u).sum(1); cr = d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]; g = common & (sp_t >= 10) & st; out['along'] = np.where(g, al, np.nan); out['cross'] = np.where(g, cr, np.nan)
    out['frechet'] = frechet(xy[common], tr[common]) if common.sum() >= 4 else np.nan
    return out
def pmeasures(c, m, common):
    p, tp = c['PV'][m], c['TP']; out = dict(perr=np.where(common, np.abs(p - tp), np.nan), pbias=np.where(common, p - tp, np.nan)); k = common
    out['sim'] = float(np.corrcoef(p[k], tp[k])[0, 1]) if k.sum() >= 8 and np.ptp(tp[k]) >= 5 and np.ptp(p[k]) > 0 else np.nan
    p0 = c['O0'][2]; P = np.concatenate([[p0], p]); T = np.concatenate([[p0], tp]); kk = np.concatenate([[np.isfinite(p0)], k]); dp, dt_ = P[4:] - P[:-4], T[4:] - T[:-4]; v = kk[4:] & kk[:-4]
    out['d24'] = float(np.mean(np.abs(dp - dt_)[v])) if v.any() else np.nan; ri = v & (dt_ <= -15); out['ri_n'] = int(ri.sum()); out['ri_hit'] = int((dp[ri] <= -7.5).sum()); return out
def storm_mean(vals, sids):   # list of arrays/scalars per case -> equal-storm mean (nan-aware)
    by = {}
    for v, s in zip(vals, sids): by.setdefault(s, []).append(v)
    with np.errstate(invalid='ignore'):
        import warnings; warnings.simplefilter('ignore'); per = np.array([np.nanmean(np.array(v, float), 0) for v in by.values()]); return np.nanmean(per, 0)
cases = [c for c in SU.cases if c['per'] == 1 and c['O0'] is not None and c['year'] >= 2024]; res = dict(period='2024-present', leads=list(range(6, 121, 6)), sets=[])
for models in (['1.3', '1.2', 'GFS', 'DeepMind'], ['1.3', '1.2', '1.1', 'GFS', 'DeepMind'], ['1.3', '1.2', 'GFS'], ['1.3', '1.2', '1.1', 'GFS']):
    rs = dict(models=models, route={}, pressure={}); A = {m: [] for m in models}; sid = []
    for c in cases:
        if not all(m in c['XY'] for m in models): continue
        common = np.isfinite(c['TR'][:, 0]) & np.all([np.isfinite(c['XY'][m][:, 0]) for m in models], 0)
        if common.sum() < 4: continue
        sid.append(c['sid']); [A[m].append(measures(c, m, common)) for m in models]
    rs['route'].update(forecasts=len(sid), storms=len(set(sid)))
    for m in models:
        f = lambda k: storm_mean([a[k] for a in A[m]], sid); e = f('err'); h = f('head'); sp = f('speed_abs')
        rs['route'][m] = dict(err_by_lead=np.round(e, 1).tolist(), err_mean=round(float(np.nanmean(e)), 1), err6=round(float(e[0]), 1), head_by_step=np.round(h, 1).tolist(), head6=round(float(h[0]), 1), head_mean=round(float(np.nanmean(h)), 1),
            speed_abs=round(float(np.nanmean(sp)), 2), speed_bias=round(float(np.nanmean(f('speed_bias'))), 2), along_bias=round(float(np.nanmean(f('along'))), 1), cross_bias=round(float(np.nanmean(f('cross'))), 1), frechet=round(float(storm_mean([a['frechet'] for a in A[m]], sid)), 1), motion_similarity=round(float(np.nanmean(f('cos'))), 3))
    pm = list(models); Pm = {m: [] for m in pm}; sid = []
    for c in cases:
        if not all(m in c['PV'] for m in models) or not all(m in c['XY'] for m in models): continue
        common = np.isfinite(c['TP']) & np.all([np.isfinite(c['PV'][m]) for m in pm], 0)
        if common.sum() < 4: continue
        sid.append(c['sid']); [Pm[m].append(pmeasures(c, m, common)) for m in pm]
    rs['pressure'].update(forecasts=len(sid), storms=len(set(sid)))
    for m in pm:
        f = lambda k: storm_mean([a[k] for a in Pm[m]], sid); e = f('perr'); n = sum(a['ri_n'] for a in Pm[m]); hit = sum(a['ri_hit'] for a in Pm[m])
        rs['pressure'][m] = dict(err_by_lead=np.round(e, 1).tolist(), err_mean=round(float(np.nanmean(e)), 1), err6=round(float(e[0]), 1), bias=round(float(np.nanmean(f('pbias'))), 1), curve_similarity=round(float(storm_mean([a['sim'] for a in Pm[m]], sid)), 2), change24=round(float(storm_mean([a['d24'] for a in Pm[m]], sid)), 1), deepening_cases=n, deepening_capture=round(hit / n, 2) if n else None)
    res['sets'].append(rs); print('\n', models, rs['route']['forecasts'], 'forecasts', rs['route']['storms'], 'storms; pressure', rs['pressure']['forecasts'])
    for m in models: print(f'  {m:9s}', {k: v for k, v in rs['route'][m].items() if 'by_' not in k}, {k: v for k, v in rs['pressure'].get(m, {}).items() if 'by_' not in k})
(SU.O / 'unseen-extra.json').write_text(json.dumps(res, indent=1))
