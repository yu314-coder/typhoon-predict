"""Same-period field benchmark, NOAA GFS side (user, 6 Dec 2026: "all the things that my model gfs deepmind can forecast need to benchmark in the same period").
For the 409 issue times (every 00 UTC benchmark issue time of 2024-present) (00 UTC, 2024-2026) of output/weathernext-unseen-20261206-v1/cases.csv, global 1 degree by .idx byte range from NOAA's public archive:
 an_<t>.npz  GFS current-weather files (hour zero, valid at their own time): at the issue time and -6/-12/-18 h = the INPUTS of TrackFormer 1.3 (as in live use);
             at +24..+120 h after the issue (00 UTC days) = one of the two truths.  No forecast hour is ever a TrackFormer input.
 fc_<t>_<lead>.npz  the GFS FORECAST of that cycle at +24/48/72/96/120 h - COMPARISON ONLY.
Output: data/gfs_fields_unseen_20261206/   usage: fetch_gfs_fields.py [processes]"""
import csv, datetime as dt, sys, calendar, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / '.deps')); sys.path.insert(0, str(ROOT / 'research')); import eccodes as ec
from fetch_gfs_routes_20261120 import get, BASE
OUT = ROOT / 'data/gfs_fields_unseen_20261206'; LV = (850, 700, 500, 300, 200)
MAPS = [(':PRMSL:mean sea level:', 'slp'), (':TMP:0.995 sigma level:', 't995'), (':PWAT:entire atmosphere', 'tcwv')] + [(f':{v}:{l} mb:', f'{n}{l}') for l in LV for v, n in (('UGRD', 'u'), ('VGRD', 'v'), ('HGT', 'z'), ('TMP', 't'))]
GROUND = [(':UGRD:10 m above ground:', 'u10'), (':VGRD:10 m above ground:', 'v10'), (':TMP:2 m above ground:', 't2m')]; SOIL = [(':SOILW:0-0.1 m below ground:', 'soilw'), (':WEASD:surface:', 'snow')]
def read(t, hour, tags):
    d = dt.datetime.fromtimestamp(t, dt.timezone.utc); url = f"{BASE}/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.pgrb2.1p00.f{hour:03d}"; idx = get(url + '.idx')
    if idx is None: return None
    lines = idx.decode().splitlines(); out = {}
    for tag, name in tags:
        i = next(n for n, l in enumerate(lines) if tag in l); a = int(lines[i].split(':')[1]); b = int(lines[i + 1].split(':')[1]) - 1 if i + 1 < len(lines) else ''; g = ec.codes_new_from_message(get(url, (a, b)))
        assert int(ec.codes_get(g, 'Ni')) == 360 and int(ec.codes_get(g, 'endStep')) == hour, (tag, hour); out[name] = ec.codes_get_values(g).reshape(181, 360).astype('f4'); ec.codes_release(g)
    return out
def one(job):
    f, t, hour, tags = job; f = OUT / f
    if f.exists(): return 'have'
    try:
        o = read(t, hour, tags)
        if o is None: return 'missing'
        assert all(np.isfinite(v).all() for v in o.values()) and ('slp' not in o or 95000 < o['slp'].mean() < 103000) and ('t2m' not in o or 180 < o['t2m'].min())
        tmp = f.with_suffix('.tmp.npz'); np.savez_compressed(tmp, **o); tmp.rename(f); return 'ok'
    except Exception as e: return 'error ' + repr(e)[:120]
def jobs():
    T = [calendar.timegm(dt.datetime.fromisoformat(r['init_time_utc']).timetuple()) for r in csv.DictReader(open(ROOT / 'output/fields-unseen-20261206-v1/issue_times.csv')) if r['kind'] == 'forecast']; an = {}
    for t in T:
        an[t] = MAPS + GROUND + SOIL
        for k in (1, 2): an.setdefault(t - 21600 * k, MAPS + GROUND)
        an.setdefault(t - 64800, GROUND)
    for t in T:
        for L in range(24, 121, 24): an.setdefault(t + 3600 * L, MAPS + GROUND) if len(an.get(t + 3600 * L, [])) < len(MAPS + GROUND) else None
    J = [(f'an_{t}.npz', t, 0, tags) for t, tags in sorted(an.items())] + [(f'fc_{t}_{L:03d}.npz', t, L, MAPS + GROUND) for t in T for L in range(24, 121, 24)]; return J
if __name__ == '__main__':
    OUT.mkdir(exist_ok=True); J = jobs(); J = J[::-1] if 'reverse' in sys.argv else J; print(len(J), 'files', flush=True); import collections; c = collections.Counter()
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 12) as p:
        for n, r in enumerate(p.imap_unordered(one, J), 1):
            c[r.split()[0]] += 1
            if r.startswith('error'): print(r, flush=True)
            if n % 100 == 0: print(n, dict(c), flush=True)
    print('finished', dict(c), flush=True)
