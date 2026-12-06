"""Unseen-storm comparison of TrackFormer 1.3, 1.2, 1.1, NOAA GFS and Google DeepMind WeatherNext Cyclones Mini (user, 6 Dec 2026: "create a new tab in the
artifacts for benchmark on both unseen compare to 1.1 1.2 1.3 gfs and deepmind").  My reading of "both unseen": the two periods 1.3 never saw, 2022-23 and 2024-26.
Cases: the all-typhoon benchmark cases (00 UTC daily) plus the other Typhoons-tab issue times that have a stored WeatherNext route (same route files as the tab).
WeatherNext routes exist for 361 forecasts only (local website/routes.json 'wn'; checkpoint '<2024', trained through 2023 - so 2022-23 is NOT unseen for it).
1.1 exists only for the forecasts of the released 270-storm benchmark.  Same rules as score.py: same cases and leads inside a comparison, equal storms.
Output: output/benchmark-all-typhoons-20261206-v1/unseen.json"""
import json, collections, numpy as np
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); O = ROOT / 'output/benchmark-all-typhoons-20261206-v1'; R = ROOT / 'output/typhoon-routes-20261120-v1'; L = 20
J = lambda p: json.load(open(p))
def km(la, lo, LA, LO):
    p1, p2 = np.radians(la), np.radians(LA); a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(LO - lo) / 2) ** 2; return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
S = [s for s in J(O / 'storms.json')['storms'] if s['year'] >= 2022]; have = {s['sid'] for s in S}; TAB = J(ROOT / 'local website/routes.json')['storms']
r13 = {k: v['m71'] for k, v in J(O / 'm92old-routes.json').items()}; p13 = {k: v['m92old'] for k, v in J(O / 'm92old-with-1374.json').items()}; r12 = {}
for k in range(4): r12.update(J(O / f'r12-routes.{k}.json'))
gfs = J(R / 'gfs-routes.json'); gfs.update({k: v for k, v in J(O / 'gfs-routes-extra.json').items() if v}); wn = {}; extra = collections.defaultdict(list)
t13 = J(R / 'm92full-routes-with-pressure.json'); tk = next(iter(next(iter(t13.values())))); t12 = J(R / 'r12-routes.json'); bench = {f"{s['sid']}:{e['t']}" for s in S for e in s['issues']}
for s in TAB:
    if s['basin'] != 'WP' or int(s['year']) < 2022: continue
    for i in s['issues']:
        if not i.get('wn'): continue
        key = f"{s['sid']}:{i['t']}"; wn[key] = i['wn']
        if key not in bench:   # a Typhoons-tab issue time outside the 00 UTC benchmark cases: take every model from the tab's own files
            extra[s['sid']].append(i['t'])
            for dst, src in ((r13, {k: v.get('m71') or v.get(tk) for k, v in t13.items()}), (r12, t12)):
                if key in src and src[key]: dst.setdefault(key, src[key])
            if key in t13: p13.setdefault(key, t13[key].get('m71') or t13[key].get(tk))
for s in TAB:
    if s['sid'] in extra and s['sid'] not in have: S.append(dict(sid=s['sid'], name=s['name'], year=int(s['year']), typhoon=None, obs=s['obs'], issues=[])); have.add(s['sid'])
for s in S: s['issues'] = sorted(s['issues'] + [dict(t=t) for t in extra.get(s['sid'], [])], key=lambda e: e['t'])
import csv as _csv, calendar as _cal, datetime as _dt; local_dm = 0   # DeepMind runs made on this Mac for the benchmark issue times without a stored route (run_deepmind.py / run_deepmind_gpu.py): same checkpoint, tracker and rule (every tracker row of the storm, no probability cut)
for f in sorted((ROOT / 'output/weathernext-unseen-20261206-v1/cases').glob('unseen_*/direct_tracker_ensemble_mean_tracks.csv')):
    t0 = _cal.timegm(_dt.datetime.strptime(f.parent.name, 'unseen_%Y%m%d_%H%M').timetuple()); by = collections.defaultdict(dict)
    for r in _csv.DictReader(open(f)):
        l = (_cal.timegm(_dt.datetime.fromisoformat(r['valid_time']).timetuple()) - t0) // 21600
        if 1 <= l <= L and r['lat'] and r['lon']: by[r['track_id']][l] = [float(r['lat']), float(r['lon']), float(r['minimum_sea_level_pressure_hpa']) if r['minimum_sea_level_pressure_hpa'] else None]
    for sid, v in by.items():
        if f'{sid}:{t0}' in bench and f'{sid}:{t0}' not in wn: wn[f'{sid}:{t0}'] = [v.get(l) for l in range(1, L + 1)]; local_dm += 1
print('DeepMind routes from the local run:', local_dm)
co = J(ROOT / 'benchmark_daily_storms_1_2/cohort.json')['cases']; r11 = {}
for n, c in enumerate(co):
    if c['first_year'] < 2022: continue
    v = np.load(ROOT / f'benchmark_daily_storms_1_2/cases/{n:05d}.npz')['v11_local']; bl, bo = c['base_lat'], c['base_lon']; r11[f"{c['storm_id']}:{c['issue_ns'] // 10**9}"] = [[bl + float(y) / 111.2, bo + float(x) / (111.2 * np.cos(np.radians(bl)))] for x, y in v[:, :2]]
r11.update({k: v for k, v in J(O / 'r11-routes-all.json').items()})   # 1.1 route for every forecast (run_11_route.py, 7 Dec); same code, same routes where both exist
i11 = J(O / 'r11-intensity.json')   # 1.1 central pressure from its own intensity networks (run_11_intensity.py)
for k, v in r11.items():
    if k in i11: r11[k] = [q + [pp] for q, pp in zip(v, i11[k]['p'])]
def arr(route):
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
            if o: tr[l] = o[1], o[2] % 360; tp[l] = (o[3] if len(o) > 3 and o[3] else np.nan)
        c = dict(key=key, sid=s['sid'], name=s['name'], year=s['year'], per=0 if s['year'] <= 2023 else 1, E={}, P={}); o0 = ob.get(t); c.update(XY={}, PV={}, TR=tr, TP=tp, O0=(o0[1], o0[2] % 360, (o0[3] if len(o0) > 3 and o0[3] else np.nan)) if o0 else None)
        for m, src in (('1.3', r13), ('1.2', r12), ('GFS', gfs), ('1.1', r11), ('DeepMind', wn)):
            v = src.get(key)
            if not v: continue
            xy, p = arr(v); c['E'][m] = km(xy[:, 0], xy[:, 1], tr[:, 0], tr[:, 1])
            if m == '1.3': p = arr(p13.get(key))[1]
            c['P'][m] = np.abs(p - tp)
            c['XY'][m] = xy; c['PV'][m] = p
        cases.append(c)
rng = np.random.default_rng(20261206)
def agg(cs, models, feat='E', need=4):
    ps = collections.defaultdict(list); n = 0
    for c in cs:
        if not all(m in c[feat] for m in models): continue
        ok = np.all([np.isfinite(c[feat][m]) for m in models], 0)
        if ok.sum() < need or not ok[:need].all(): continue
        n += 1; ps[c['sid']].append({m: (float(c[feat][m][ok].mean()), [float(c[feat][m][l]) if ok[l] else np.nan for l in (3, 11, 19)]) for m in models})
    out = dict(cases=n, storms=len(ps))
    if not ps: return out
    import warnings; warnings.simplefilter('ignore')
    sm = {m: np.array([np.mean([d[m][0] for d in v]) for v in ps.values()]) for m in models}; sl = {m: np.array([np.nanmean([d[m][1] for d in v], 0) for v in ps.values()]) for m in models}
    for m in models: out[m] = dict(mean=round(float(sm[m].mean()), 2), h24=round(float(np.nanmean(sl[m][:, 0])), 2), h72=round(float(np.nanmean(sl[m][:, 1])), 2), h120=round(float(np.nanmean(sl[m][:, 2])), 2))
    out['storms_with_120h'] = int(np.isfinite(sl[models[0]][:, 2]).sum())
    if len(ps) >= 5:
        idx = rng.integers(0, len(ps), (2000, len(ps)))
        for m in models[1:]:
            d = sm['1.3'] - sm[m]; b = d[idx].mean(1); out[f'1.3_minus_{m}'] = dict(diff=round(float(d.mean()), 1), lo=round(float(np.percentile(b, 2.5)), 1), hi=round(float(np.percentile(b, 97.5)), 1), closer=round(float((d < 0).mean()), 3))
    return out
SETS = [['1.3', '1.2', 'GFS', 'DeepMind'], ['1.3', '1.2', '1.1', 'GFS', 'DeepMind'], ['1.3', '1.2', 'GFS'], ['1.3', '1.2', '1.1', 'GFS'], ['1.3', 'DeepMind']]
res = dict(note=__doc__, periods=[])
for n, nm in enumerate(('2022–2023', '2024–2026')):
    cs = [c for c in cases if c['per'] == n]
    p = dict(period=nm, storms=len({c['sid'] for c in cs}), cases=len(cs), have={m: sum(m in c['E'] for c in cs) for m in ('1.3', '1.2', '1.1', 'GFS', 'DeepMind')}, route={}, pressure={})
    for ms in SETS:
        p['route']['+'.join(ms)] = agg(cs, ms)
        p['pressure']['+'.join(ms)] = agg(cs, ms, 'P')
    rows = []
    for sid in sorted({c['sid'] for c in cs}):
        q = [c for c in cs if c['sid'] == sid]; g = agg(q, SETS[0]); g3 = agg(q, SETS[2])
        rows.append([q[0]['name'], q[0]['year'], len(q), g['cases']] + [g.get(m, {}).get('mean') for m in SETS[0]] + [g3['cases']] + [g3.get(m, {}).get('mean') for m in SETS[2]])
    p['storm_rows'] = rows; res['periods'].append(p)
(O / 'unseen.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
for p in res['periods']:
    print(p['period'], p['storms'], p['cases'], p['have'])
    for k, g in p['route'].items(): print('  route', k, g['cases'], g['storms'], {m: (g[m]['mean'], g[m]['h24'], g[m]['h72'], g[m]['h120']) for m in k.split('+') if m in g}, {q: v for q, v in g.items() if q.startswith('1.3_')})
    for k, g in p['pressure'].items(): print('  pres ', k, g['cases'], g['storms'], {m: g[m]['mean'] for m in k.split('+') if m in g})
