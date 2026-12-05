"""NOAA GFS comparison routes for the all-typhoon benchmark cases that have none yet (22 March 2021 on, the start of the public archive of this GFS
version).  Same follower as research/fetch_gfs_routes_20261120.py (its one()).  COMPARISON ONLY - never a model input.
Output: output/benchmark-all-typhoons-20261206-v1/gfs-routes-extra.json"""
import json, sys, time, multiprocessing as mp
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / 'research')); import fetch_gfs_routes_20261120 as F
O = ROOT / 'output/benchmark-all-typhoons-20261206-v1'; R = ROOT / 'output/typhoon-routes-20261120-v1'
if __name__ == '__main__':
    have = json.loads((R / 'gfs-routes.json').read_text()); have.update(json.loads((R / 'gfs-routes-old.json').read_text())); P = O / 'gfs-routes-extra.json'; res = json.loads(P.read_text()) if P.exists() else {}; jobs = []
    for s in json.loads((O / 'storms.json').read_text())['storms']:
        ob = {o[0]: o for o in s['obs']}
        for e in s['issues']:
            t = e['t']; key = f"{s['sid']}:{t}"
            if have.get(key) or key in res or t < 1616371200: continue
            jobs.append((key, t, ob[t][1], ob[t][2], [t + 21600 * (k + 1) in ob for k in range(20)]))
    print(len(jobs), 'issues to fetch', flush=True); t0 = time.time()
    with mp.get_context('fork').Pool(8) as pool:
        for n, (key, out) in enumerate(pool.imap_unordered(F.one, jobs), 1):
            res[key] = out or []
            if n % 25 == 0 or n == len(jobs): P.write_text(json.dumps(res)); print(n, len(jobs), f'{time.time() - t0:.0f}s', flush=True)
    P.write_text(json.dumps(res)); print('done', sum(1 for v in res.values() if v), 'routes')
