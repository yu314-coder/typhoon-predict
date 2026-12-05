"""All-typhoon benchmark (user, 6 Dec 2026: "make the benchmark bigger by including typhoons from 1980-present all typhoon and each typhoon has its own
cases also mark out different comparison according to the benchmark time coverage").
Storms: every Western Pacific IBTrACS storm of seasons 1980-2026 that reached tropical-storm strength (34 kt, JTWC or Tokyo); typhoon = 64 kt.
Cases: every 00 UTC best-track time of the storm inside 0-60N, 100-180E that has a best-track point 24 h later.
Model: final 1.3 (1.3.104 = 1.3.92 maps + 1.3.89 route heads + 1.3.74 pressure step).  Inference only, nothing trained.
Inputs: analyses at/before issue only - ERA5 (global 2.5 degree store) to 2022, NOAA GFS current-weather files (hour zero) from 2023.
The storm position is NOT given; the model's own low nearest the best-track point (<= 300 km) is picked for scoring.  Pressure step: agency central
pressure at issue and -12 h (best-track value stands in).  1980-2019 are TRAINING years of 1.3 and 2020-21 its validation years - scored but marked.
usage (via scripts/with_project_storage.sh): run_13.py storms | route | pressure"""
import csv, datetime as dt, json, os, sys, types
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); OUT = ROOT / 'output/benchmark-all-typhoons-20261206-v1'; STEP = 21600
os.environ['SUPPLEMENTAL_REPLAY_DIR'] = str(OUT)
def storms():
    st = {}
    with open(ROOT / 'data/ibtracs/ibtracs.WP.list.v04r01.20261120.csv', newline='') as fh:
        rd = csv.reader(fh); h = next(rd); next(rd); c = {k: h.index(k) for k in ('SID', 'SEASON', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'WMO_PRES', 'USA_PRES', 'TOKYO_PRES', 'USA_WIND', 'TOKYO_WIND', 'NATURE')}
        for r in rd:
            if int(r[c['SEASON']]) < 1980: continue
            t = int(dt.datetime.fromisoformat(r[c['ISO_TIME']].replace(' ', 'T') + '+00:00').timestamp())
            if t % STEP: continue
            try: la, lo = float(r[c['LAT']]), float(r[c['LON']])
            except ValueError: continue
            g = lambda k: (float(r[c[k]]) if r[c[k]].strip() else None)
            st.setdefault(r[c['SID']], dict(name=r[c['NAME']].title(), year=int(r[c['SEASON']]), obs=[]))['obs'].append([t, la, lo % 360, g('TOKYO_PRES') or g('WMO_PRES') or g('USA_PRES'), g('USA_WIND'), g('USA_PRES'), g('TOKYO_WIND'), r[c['NATURE']]])
    S = []
    for sid, s in st.items():
        ob = sorted(s['obs']); wm = max([max(o[4] or 0, o[6] or 0) for o in ob]); have = {o[0] for o in ob}
        if wm < 34: continue
        iss = [dict(t=o[0]) for o in ob if o[0] % 86400 == 0 and 0 <= o[1] <= 60 and 100 <= o[2] <= 180 and o[0] + 86400 in have]
        if not iss: continue
        y = s['year']; S.append(dict(sid=sid, name=s['name'], year=y, basin='WP', typhoon=bool(wm >= 64), peak_kt=wm, pmin=min([o[3] for o in ob if o[3]] or [None]), seen='training' if y <= 2019 else 'validation' if y <= 2021 else 'no', obs=ob, issues=iss))
    (OUT / 'storms.json').write_text(json.dumps({'storms': S}, separators=(',', ':'))); print('storms', len(S), 'typhoons', sum(s['typhoon'] for s in S), 'issues', sum(len(s['issues']) for s in S), flush=True)
def route():
    out_rel = OUT.relative_to(ROOT).as_posix()
    hs = ROOT / 'research/global_env_1390_20261127.py'; hc = hs.read_text()
    old = "        if t in bad or not ((CD / f'c_{t}.npz').exists() and (XD / f'x_{t}.npz').exists()): return False"
    new = "        if _E5 and (t - _T0) % 21600 == 0 and 0 <= (t - _T0) // 21600 < len(_H) and _H[(t - _T0) // 21600]: return True\n" + old
    assert hc.count(old) == 1; m = types.ModuleType('global_env_1390_20261127'); m.__file__ = str(hs); exec(compile(hc.replace(old, new, 1), str(hs), 'exec'), m.__dict__); sys.modules[m.__name__] = m
    src = ROOT / 'research/build_typhoon_routes_1371_20261122.py'; code = src.read_text()
    a = "OUT = ROOT / 'output/typhoon-routes-20261120-v1'"; b = "S = json.loads((OUT / 'routes.json').read_text())['storms']"
    c = "torch.from_numpy(data.slp[i]).to(D)[None]).cpu().numpy()"; d = "(OUT / NAME).write_text(json.dumps(res, separators=(',', ':')))"
    e = "        if n_ % 100 == 0: print(n_, len(jobs), flush=True)"
    assert all(code.count(x) == 1 for x in (a, b, c, d, e))
    code = code.replace(a, f"OUT = ROOT / '{out_rel}'; MAPS = {{}}; _WL = np.cos(np.radians(60 - 2.5 * np.arange(25)))[:, None] * np.ones((1, 33)); _WL = _WL / _WL.sum()", 1).replace(b, "S = json.loads((OUT / 'storms.json').read_text())['storms']", 1)
    # box sea-level-pressure map error per lead (cos-latitude weighted MAE, hPa) of the forecast and of a no-change forecast, where the later analyses exist
    code = code.replace(c, c + "\n        if i + 20 < len(data.slp): _tr = np.stack([np.asarray(data.slp[i + 1 + l_], 'f4') for l_ in range(20)]); MAPS[int(data.T[i])] = ((np.abs(bgp - _tr) * _WL).sum((1, 2)), (np.abs(np.asarray(data.slp[i], 'f4')[None] - _tr) * _WL).sum((1, 2)))", 1)
    code = code.replace(d, "np.savez_compressed(OUT / 'maps-13.npz', t=np.array(sorted(MAPS)), mae=np.stack([MAPS[k][0] for k in sorted(MAPS)]).astype('f4'), nochange=np.stack([MAPS[k][1] for k in sorted(MAPS)]).astype('f4')); " + d, 1)
    code = code.replace(e, e + "\n        if n_ % 1000 == 999: (OUT / 'm13-partial.json').write_text(json.dumps(res, separators=(',', ':')))", 1)
    os.environ.update(GLOBAL_ENV_1390=str(ROOT / 'output/trackformer-1.3.92-global-background-continued-mac-20261127-v1/training/global-net.pt'), ERA5_FRAMES='1', MEAN_HEADS_1383='1', FULL_ROUTE='1', ROUTES_NAME='m92old-routes.json')
    sys.path.insert(0, str(ROOT / 'research'))
    sys.argv = [str(src), 'output/trackformer-1.3.71-extended-inference-20261122-v2', 'output/trackformer-1.3.71-intensity-aware-route-mac-20261122-v1/training/epoch-03.pt']
    exec(compile(code, str(src), 'exec'), {'__name__': '__main__', '__file__': str(src)})
def pressure():
    import importlib.util as iu
    sp = iu.spec_from_file_location('sup', ROOT / 'research/build_supplemental_named_storm_replays_20261203.py'); m = iu.module_from_spec(sp); sp.loader.exec_module(m); assert m.OUT == OUT; m.run_1374_pressure()
if __name__ == '__main__': dict(storms=storms, route=route, pressure=pressure)[sys.argv[1]]()
