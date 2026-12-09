"""Checks that a pressure map and a storm forecast can never disagree unnoticed.  Run: python test_storm_map.py
No weights needed: smooth made-up maps, storms at random positions and depths, on three grid spacings."""
import numpy as np
import storm_map


def case(rng, spacing):
    lat = np.arange(60, -1e-9, -spacing); lon = np.arange(100, 180 + 1e-9, spacing); y, x = np.meshgrid(lat, lon, indexing='ij')
    slp = np.stack([1010 + 6 * np.sin(np.radians(3 * x + 40 * k)) * np.cos(np.radians(4 * y)) for k in range(20)])
    routes = []
    for name in ('A', 'B'):
        la, lo = rng.uniform(8, 40), rng.uniform(110, 170); pts = [[0, la, lo]]; pr = []
        for k in range(20):
            la += rng.uniform(-.2, .9); lo -= rng.uniform(-.3, 1.0); pts.append([6 * (k + 1), float(la), float(lo)]); pr.append(float(rng.uniform(890, 1004)))
        routes.append(dict(name=name, points=pts, pressure_hpa=pr, wind_1min_kt=[round(float(w), 1) for w in storm_map.one_minute_wind_kt(pr)], category=[storm_map.storm_class(p) for p in pr]))
    for k in range(20): slp[k] = storm_map.with_storms(slp[k], lat, lon, [(r['points'][k + 1][1], r['points'][k + 1][2], r['pressure_hpa'][k]) for r in routes])
    return dict(routes=routes), dict(latitude=lat, longitude=lon, slp_hpa_with_storms=slp)


def must_fail(routes, maps, what):
    try: storm_map.check(routes, maps)
    except ValueError: return
    raise AssertionError('not caught: ' + what)


rng = np.random.default_rng(20261210); total = 0
for spacing in (0.25, 0.1, 0.5):
    for _ in range(4):
        routes, maps = case(rng, spacing); report = storm_map.check(routes, maps); total += report['leads_equal']
        assert report['leads_equal'] >= 30, report
        # 1. the map without storm cores (what the videos showed before 10 December 2026) must be refused
        bare = dict(maps, slp_hpa_with_storms=np.full_like(maps['slp_hpa_with_storms'], 1008.0)); must_fail(routes, bare, 'map without storm cores')
        # 2. a pressure curve that was changed after the map was made must be refused
        other = dict(routes=[dict(r, pressure_hpa=[p - 15 for p in r['pressure_hpa']]) for r in routes['routes']]); must_fail(other, maps, 'pressure changed after the map was made')
        # 3. a class that does not follow the pressure must be refused
        wrong = dict(routes=[dict(r, category=['C5'] * 20) for r in routes['routes']]); must_fail(wrong, maps, 'class not from pressure')
assert storm_map.storm_class(1005) == 'TD' and storm_map.storm_class(990) == 'TS' and storm_map.storm_class(900) == 'C5'
assert all(np.diff(storm_map.one_minute_wind_kt(np.arange(880, 1015))) <= 0), 'wind must fall as pressure rises'
print(f'ok: {total} storm leads, map minimum = central pressure on every one; three kinds of disagreement refused')
