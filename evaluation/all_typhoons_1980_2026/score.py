"""Scores the all-typhoon benchmark (6 Dec 2026): every Western Pacific storm 1980-2026 that reached tropical-storm strength, one case per storm per day
(00 UTC), leads +6..+120 h.  Models: TrackFormer 1.3 (final), 1.2 (released, one clean run), 1.1 (only the cases of the released daily benchmark), NOAA GFS
(comparison only; stored routes 2015-2020 for a few named storms, all cases from 22 March 2021).
Rules: inside one comparison every model is scored on the SAME cases and the SAME leads (leads where the best track and every model of the comparison
have a point; at least +6..+24 h).  Lead mean -> case -> storm -> equal-weight mean over storms.  95% interval: storms resampled 2,000 times.
Periods carry what each model had seen: 1.3 trained 1980-2019, validated 2020-21; 1.2 fitted 2000-2021, validated 2022-23.
Output: scores.json, storms.csv, storms-table.json in output/benchmark-all-typhoons-20261206-v1.  usage: score.py [partial]"""
import json, sys, collections, csv, numpy as np
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); O = ROOT / 'output/benchmark-all-typhoons-20261206-v1'; R = ROOT / 'output/typhoon-routes-20261120-v1'; L = 20; PART = len(sys.argv) > 1
J = lambda p: json.load(open(p)) if Path(p).exists() else {}
def km(la, lo, LA, LO):
    p1, p2 = np.radians(la), np.radians(LA); a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(LO - lo) / 2) ** 2; return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
S = J(O / 'storms.json')['storms']
r13 = J(O / ('m13-partial.json' if PART else 'm92old-routes.json')); p13 = J(O / 'm92old-with-1374.json')
r12 = {}; m12 = {}
for k in range(4):
    r12.update(J(O / f'r12-routes.{k}.json'))
    if (O / f'r12-maps.{k}.npz').exists(): m12.update({int(a): b for a, b in np.load(O / f'r12-maps.{k}.npz').items()})
gfs = J(R / 'gfs-routes-old.json'); gfs.update(J(R / 'gfs-routes.json')); gfs.update({k: v for k, v in J(O / 'gfs-routes-extra.json').items() if v})
co = J(ROOT / 'benchmark_daily_storms_1_2/cohort.json')['cases']; r11 = {}
for n, c in enumerate(co):
    z = np.load(ROOT / f'benchmark_daily_storms_1_2/cases/{n:05d}.npz'); v = z['v11_local']; bl, bo = c['base_lat'], c['base_lon']
    r11[f"{c['storm_id']}:{c['issue_ns'] // 10**9}"] = [[bl + float(y) / 111.2, bo + float(x) / (111.2 * np.cos(np.radians(bl)))] for x, y in v[:, :2]]
PER = [('1980–1999', 1980, 1999), ('2000–2019', 2000, 2019), ('2020–2021', 2020, 2021), ('2022–2023', 2022, 2023), ('2024–2026', 2024, 2026)]
SEEN = {'1.3': ['training years', 'training years', 'validation years', 'not seen', 'not seen'], '1.2': ['not seen', 'fitting years', 'fitting years', 'validation years', 'not seen'],
        '1.1': ['not certified unseen', '-', '-', '-', 'not seen'], 'GFS': ['-', 'operational forecast', 'operational forecast', 'operational forecast', 'operational forecast']}
def per(y): return next(n for n, (_, a, b) in enumerate(PER) if a <= y <= b)
def arr(route, pres=False):   # 20 x [lat, lon(, hPa)] or None -> (20,2) with nan, (20,) pressure
    xy = np.full((L, 2), np.nan); p = np.full(L, np.nan)
    for l in range(min(L, len(route or []))):
        q = route[l]
        if q is not None and q[0] is not None: xy[l] = q[0], q[1] % 360; p[l] = q[2] if len(q) > 2 and q[2] else np.nan
    return xy, p
cases = []
for s in S:
    ob = {o[0]: o for o in s['obs']}
    for e in s['issues']:
        t = e['t']; key = f"{s['sid']}:{t}"; tr = np.full((L, 2), np.nan); tp = np.full(L, np.nan)
        for l in range(L):
            o = ob.get(t + 21600 * (l + 1))
            if o: tr[l] = o[1], o[2]; tp[l] = o[3] or np.nan
        c = dict(key=key, sid=s['sid'], year=s['year'], per=per(s['year']), ty=s['typhoon'], t=t, w0=max(ob[t][4] or 0, ob[t][6] or 0), E={}, P={})
        for m, src in (('1.3', r13), ('1.2', r12), ('GFS', gfs), ('1.1', r11)):
            v = src.get(key)
            if m == '1.3' and v: v = v['m71']
            if not v: continue
            xy, p = arr(v); c['E'][m] = km(xy[:, 0], xy[:, 1], tr[:, 0], tr[:, 1])
            if m == '1.3': pv = p13.get(key, {}).get('m92old'); p = arr(pv)[1] if pv else np.full(L, np.nan)
            if m != '1.1': c['P'][m] = np.abs(p - tp)
        cases.append(c)
rng = np.random.default_rng(20261206)
def agg(cs, models, feat='E', need=4):
    per_storm = collections.defaultdict(list); n = 0
    for c in cs:
        if not all(m in c[feat] for m in models): continue
        ok = np.all([np.isfinite(c[feat][m]) for m in models], 0)
        if ok.sum() < need or not ok[:need].all(): continue
        n += 1; per_storm[c['sid']].append({m: (float(c[feat][m][ok].mean()), [float(c[feat][m][l]) if ok[l] else np.nan for l in (3, 11, 19)]) for m in models})
    out = dict(cases=n, storms=len(per_storm))
    if not per_storm: return out
    sm = {m: np.array([np.mean([d[m][0] for d in v]) for v in per_storm.values()]) for m in models}
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        sl = {m: np.array([np.nanmean([d[m][1] for d in v], 0) for v in per_storm.values()]) for m in models}
    for m in models: out[m] = dict(mean=round(float(sm[m].mean()), 2), h24=round(float(np.nanmean(sl[m][:, 0])), 2), h72=round(float(np.nanmean(sl[m][:, 1])), 2), h120=round(float(np.nanmean(sl[m][:, 2])), 2))
    out['storms_with_120h'] = int(np.isfinite(sl[models[0]][:, 2]).sum())
    if '1.3' in models and len(per_storm) >= 5:
        idx = rng.integers(0, len(per_storm), (2000, len(per_storm)))
        for m in models:
            if m == '1.3': continue
            d = sm['1.3'] - sm[m]; b = d[idx].mean(1); out[f'1.3_minus_{m}'] = dict(diff=round(float(d.mean()), 2), lo=round(float(np.percentile(b, 2.5)), 2), hi=round(float(np.percentile(b, 97.5)), 2), share_of_storms_13_better=round(float((d < 0).mean()), 3))
    return out
SETS = [['1.3', '1.2'], ['1.3', '1.2', 'GFS'], ['1.3', 'GFS'], ['1.3', '1.2', '1.1'], ['1.3', '1.2', '1.1', 'GFS']]
res = dict(note=__doc__, periods=[]); M = np.load(O / 'maps-13.npz') if (O / 'maps-13.npz').exists() else None
for n, (nm, a, b) in enumerate(PER):
    cs = [c for c in cases if c['per'] == n]; ty = [c for c in cs if c['ty']]
    p = dict(period=nm, seen={m: SEEN[m][n] for m in SEEN}, storms=len({c['sid'] for c in cs}), typhoons=len({c['sid'] for c in ty}), cases=len(cs), have={m: sum(m in c['E'] for c in cs) for m in ('1.3', '1.2', '1.1', 'GFS')}, route={}, route_typhoons_only={}, route_issue_at_storm_strength={}, pressure={})
    for ms in SETS:
        g = agg(cs, ms)
        if g['storms'] >= 20: p['route']['+'.join(ms)] = g
        g = agg(ty, ms)
        if g['storms'] >= 5 and len(ms) <= 3 and '1.1' not in ms: p['route_typhoons_only']['+'.join(ms)] = g
    g = agg([c for c in cs if c['w0'] >= 34], ['1.3', '1.2']); p['route_issue_at_storm_strength']['1.3+1.2'] = g
    for ms in (['1.3', '1.2'], ['1.3', '1.2', 'GFS'], ['1.3', 'GFS']):
        g = agg(cs, ms, 'P')
        if g['storms'] >= 20: p['pressure']['+'.join(ms)] = g
    if M is not None:
        ts = sorted({c['t'] for c in cs}); mt = {int(t): i for i, t in enumerate(M['t'])}; both = [t for t in ts if t in mt and t in m12]
        if both: f = lambda x: dict(mean=round(float(x.mean()), 3), h24=round(float(x[:, 3].mean()), 3), h72=round(float(x[:, 11].mean()), 3), h120=round(float(x[:, 19].mean()), 3)); p['pressure_map'] = dict(issue_times=len(both), **{'1.3': f(np.stack([M['mae'][mt[t]] for t in both])), '1.2': f(np.stack([m12[t] for t in both])), 'no change': f(np.stack([M['nochange'][mt[t]] for t in both]))})
    res['periods'].append(p)
yrs = []
for y in range(1980, 2027):
    cs = [c for c in cases if c['year'] == y]; g = agg(cs, ['1.3', '1.2']); g3 = agg(cs, ['1.3', '1.2', 'GFS']); pp = agg(cs, ['1.3', '1.2'], 'P')
    yrs.append(dict(year=y, storms=len({c['sid'] for c in cs}), cases=len(cs), n=g['cases'], s=g['storms'], m13=g.get('1.3', {}).get('mean'), m12=g.get('1.2', {}).get('mean'), gs=g3['storms'], g13=g3.get('1.3', {}).get('mean'), g12=g3.get('1.2', {}).get('mean'), gfs=g3.get('GFS', {}).get('mean'), p13=pp.get('1.3', {}).get('mean'), p12=pp.get('1.2', {}).get('mean')))
res['by_year'] = yrs
res['total'] = dict(storms=len(S), typhoons=sum(s['typhoon'] for s in S), cases=len(cases), have={m: sum(m in c['E'] for c in cases) for m in ('1.3', '1.2', '1.1', 'GFS')})
rows = []; bys = collections.defaultdict(list)
for c in cases: bys[c['sid']].append(c)
for s in S:
    cs = bys[s['sid']]; hasg = sum('GFS' in c['E'] for c in cs) > 0 and agg(cs, ['1.3', '1.2', 'GFS'])['cases'] > 0; ms = ['1.3', '1.2', 'GFS'] if hasg else ['1.3', '1.2']; g = agg(cs, ms); pp = agg(cs, ms, 'P'); o12 = agg(cs, ['1.2'])
    rows.append(dict(sid=s['sid'], name=s['name'], year=s['year'], typhoon=s['typhoon'], peak_kt=s['peak_kt'], min_hpa=s['pmin'], cases=len(cs), with_13=sum('1.3' in c['E'] for c in cs), scored=g['cases'], compared='+'.join(ms), seen_13=SEEN['1.3'][per(s['year'])], seen_12=SEEN['1.2'][per(s['year'])],
        t13=g.get('1.3', {}).get('mean'), t12=g.get('1.2', {}).get('mean'), tgfs=g.get('GFS', {}).get('mean'), t13_120=g.get('1.3', {}).get('h120'), t12_120=g.get('1.2', {}).get('h120'), p13=pp.get('1.3', {}).get('mean'), p12=pp.get('1.2', {}).get('mean'), pgfs=pp.get('GFS', {}).get('mean'), t12_all_cases=o12.get('1.2', {}).get('mean')))
res['storm_rows'] = len(rows); (O / 'scores.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); (O / 'storms-table.json').write_text(json.dumps(rows, separators=(',', ':'), ensure_ascii=False))
with open(O / 'storms.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows([{k: ('' if v is None or (isinstance(v, float) and v != v) else v) for k, v in r.items()} for r in rows])
for p in res['periods']:
    print(p['period'], p['seen'], 'storms', p['storms'], 'cases', p['cases'], p['have'])
    for k, g in p['route'].items(): print('   route', k, g['cases'], g['storms'], {m: (g[m]['mean'], g[m]['h24'], g[m]['h72'], g[m]['h120']) for m in k.split('+')}, {q: v for q, v in g.items() if q.startswith('1.3_')})
    for k, g in p['pressure'].items(): print('   pres ', k, g['cases'], g['storms'], {m: g[m]['mean'] for m in k.split('+')})
    if 'pressure_map' in p: print('   map', p['pressure_map'])
