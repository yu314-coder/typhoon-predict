"""Pressure map that agrees with the storm forecast.

The weather maps of TrackFormer 1.3 are on a 2.5 degree grid, which cannot hold a typhoon core: a storm of 920 hPa appears as a broad low of about 990 hPa.
The storm step gives the two numbers the map lacks: where the centre is and how deep it is. `with_storm_core` draws those into the map, so the map minimum
is the forecast central pressure at the forecast position. Away from the storm the map is unchanged.

The shape of the storm (how pressure rises with distance from the centre) is not a model output. It is the mean shape of real storms of the same
central pressure on analysed maps (table SHAPE below). Use the map for display, not as a forecast of wind radii.
"""
import numpy as np

A1, B1, P_REF = 2.5214, 0.86, 1020.0   # one-minute wind (kt) from central pressure, least squares on USA best-track records of Western Pacific storms 1980-2019
CLASSES = ('TD', 'TS', 'C1', 'C2', 'C3', 'C4', 'C5'); EDGES = (34, 64, 83, 96, 113, 137)


def one_minute_wind_kt(pressure_hpa):
    return A1 * np.maximum(P_REF - np.asarray(pressure_hpa, dtype=float), 1.0) ** B1


def storm_class(pressure_hpa):
    """TD, TS or C1-C5 from the one-minute wind that goes with this central pressure."""
    return CLASSES[int(np.digitize(float(one_minute_wind_kt(pressure_hpa)), EDGES))]


def distance_km(lat, lon, lat0, lon0):
    a, b = np.radians(lat), np.radians(lat0); h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon0 - lon) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


RADII = np.arange(0.0, 851.0, 50.0)   # km, rings on which the map's own low is measured


# Shape of real storms: share of the central pressure deficit still present at a distance from the centre, mean of 11,950 analysed storm times
# (ERA5 0.25 degree sea-level pressure around Western Pacific best-track positions, 1980-2019), by central pressure. Deeper storms are tighter.
SHAPE_KM = np.array([0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600.0])
SHAPE_HPA = np.array([911.3, 934.0, 950.6, 965.5, 980.8, 994.8])
SHAPE = np.array([[1, .298, .219, .153, .109, .081, .060, .044, .032, .022, .013, 0],
                  [1, .380, .289, .205, .147, .109, .081, .060, .043, .029, .018, 0],
                  [1, .449, .349, .254, .185, .137, .103, .076, .055, .037, .023, 0],
                  [1, .511, .416, .318, .241, .183, .139, .104, .075, .052, .031, 0],
                  [1, .573, .491, .399, .319, .252, .197, .151, .111, .077, .048, 0],
                  [1, .597, .524, .438, .357, .287, .227, .175, .131, .091, .057, 0]])


def storm_shape(r_km, central_pressure_hpa):
    """Share of the central deficit at distance r_km: 1 at the centre, 0 from 600 km. Inside 100 km, where the 0.25 degree maps are too smooth to measure a deep core, a smooth curve joins the centre to the measured value at 100 km."""
    row = np.array([np.interp(float(central_pressure_hpa), SHAPE_HPA, SHAPE[:, k]) for k in range(SHAPE.shape[1])]); r = np.asarray(r_km, dtype=float)
    return np.where(r < 100, row[2] ** ((np.maximum(r, 0) / 100.0) ** 1.5), np.interp(r, SHAPE_KM, row))


def with_storm_core(slp_hpa, lat, lon, storm_lat, storm_lon, central_pressure_hpa):
    """slp_hpa: (ny, nx) map on the 1-D axes lat, lon (use a grid of 0.25 degrees or finer). Returns the map with the storm drawn in.
    The broad shallow low that the coarse map shows at the storm is taken out and a storm of the forecast central pressure with the measured
    shape of real storms (storm_shape) is put in its place, so the isobars close around the forecast centre as they do on an analysed map.
    Nothing changes farther than 850 km from the centre, or anywhere when the map is already as deep as the forecast."""
    slp = np.asarray(slp_hpa, dtype=float); r = distance_km(np.asarray(lat, dtype=float)[:, None], np.asarray(lon, dtype=float)[None, :], storm_lat, storm_lon)
    if not np.isfinite(central_pressure_hpa) or r.min() > 60: return slp.copy()
    pc = float(central_pressure_hpa); ring = np.full(len(RADII), np.nan)
    for k, q in enumerate(RADII):
        sel = np.abs(r - q) < 25
        if sel.any(): ring[k] = slp[sel].mean()
    j = np.unravel_index(r.argmin(), r.shape); ring[0] = slp[j]
    if np.isnan(ring).any(): ring = np.interp(RADII, RADII[~np.isnan(ring)], ring[~np.isnan(ring)])
    outer = float(ring[(RADII >= 500) & (RADII <= 700)].mean())
    if pc >= outer - 1: return slp.copy()
    bowl = np.minimum(ring - outer, 0.0) * np.clip((850.0 - RADII) / 250.0, 0, 1)   # the map's own low at the storm, hPa, zero or negative
    r[j] = 0.0                                                                      # the grid point nearest the centre carries the central pressure itself, whatever the grid spacing
    ground = slp - np.interp(r, RADII, bowl)                                        # the map without its own low at the storm
    if pc >= ground[j] - 1: return slp.copy()
    out = ground - (ground[j] - pc) * storm_shape(r, pc)
    near = r < 150; out[near] = np.maximum(out[near], pc + 0.004 * r[near])         # the forecast centre is the lowest point of its storm
    return out


def with_storms(slp_hpa, lat, lon, storms):
    """storms: list of (latitude, longitude, central pressure). Draws every storm, then settles each centre on its own central pressure
    (two storms closer than 850 km change each other's surroundings by a few tenths of a hPa)."""
    out = np.asarray(slp_hpa, dtype=float).copy(); lat = np.asarray(lat, dtype=float); lon = np.asarray(lon, dtype=float); drawn = []
    for la, lo, p in storms:
        new = with_storm_core(out, lat, lon, la, lo, p)
        if not np.array_equal(new, out): drawn.append((la, lo, p))
        out = new
    for _ in range(3 if len(drawn) > 1 else 0):
        for la, lo, p in drawn:
            r = distance_km(lat[:, None], lon[None, :], la, lo); j = np.unravel_index(r.argmin(), r.shape); r[j] = 0.0
            out = out + (p - out[j]) * np.exp(-(r / 60.0) ** 2); near = r < 150; out[near] = np.maximum(out[near], p + 0.004 * r[near])
    return out


def check(routes, maps):
    """Proof that the storm output and the pressure map tell the same story. routes: the dict written by predict_storm.py; maps: the arrays of its storm map file.
    Returns a report; raises ValueError on any disagreement. Checked for every storm and lead:
    - the map minimum within 150 km of the forecast position equals pressure_hpa (0.05 hPa), unless the forecast pressure is not below the surrounding map (listed as not_drawn);
    - that minimum lies within one grid step of the forecast position;
    - wind_1min_kt and category are exactly the ones that go with pressure_hpa."""
    lat = np.asarray(maps['latitude'], dtype=float); lon = np.asarray(maps['longitude'], dtype=float); slp = np.asarray(maps['slp_hpa_with_storms'], dtype=float)
    step_km = 111.2 * max(abs(lat[1] - lat[0]), abs(lon[1] - lon[0])) * 1.5; problems = []; drawn = 0; not_drawn = []
    for r in routes['routes']:
        if 'pressure_hpa' not in r: continue
        if [storm_class(p) for p in r['pressure_hpa']] != r.get('category'): problems.append(f"{r['name']}: category does not follow pressure_hpa")
        if not np.allclose(one_minute_wind_kt(r['pressure_hpa']), r.get('wind_1min_kt', np.nan), atol=0.06): problems.append(f"{r['name']}: wind_1min_kt does not follow pressure_hpa")
        for i, p in enumerate(r['pressure_hpa']):
            lead, la, lo = r['points'][i + 1]; d = distance_km(lat[:, None], lon[None, :], la, lo); near = d < 150
            if not near.any(): not_drawn.append([r['name'], lead, 'outside the map']); continue
            j = np.unravel_index(np.where(near, slp[i], np.inf).argmin(), slp[i].shape); low = float(slp[i][j])
            if abs(low - p) <= 0.05:
                drawn += 1
                if d[j] > step_km: problems.append(f"{r['name']} +{lead} h: map minimum is {d[j]:.0f} km from the forecast position")
            elif low < p: not_drawn.append([r['name'], lead, f'map already at {low:.1f} hPa, forecast {p:.1f}'])
            else: problems.append(f"{r['name']} +{lead} h: map minimum {low:.1f} hPa, forecast central pressure {p:.1f} hPa")
    if problems: raise ValueError('storm output and pressure map disagree: ' + '; '.join(problems[:8]))
    return dict(rule='map minimum = pressure_hpa at the forecast position, for every storm and lead', leads_checked=drawn + len(not_drawn), leads_equal=drawn, not_drawn=not_drawn)


if __name__ == '__main__':   # python storm_map.py routes.json storm_map.npz
    import json, sys
    with np.load(sys.argv[2]) as z: print(json.dumps(check(json.load(open(sys.argv[1])), {k: z[k] for k in z.files}), indent=1))
