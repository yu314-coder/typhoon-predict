"""Pressure map that agrees with the storm forecast.

The weather maps of TrackFormer 1.3 are on a 2.5 degree grid, which cannot hold a typhoon core: a storm of 920 hPa appears as a broad low of about 990 hPa.
The storm step gives the two numbers the map lacks: where the centre is and how deep it is. `with_storm_core` draws those into the map, so the map minimum
is the forecast central pressure at the forecast position. Away from the storm the map is unchanged.

The shape of the core (how pressure rises with distance from the centre) is not a model output. It is the standard Holland (1980) profile,
p(r) = pc + (p_outer - pc) * exp(-(Rm / r) ** B), with the shape B from Holland (1980) and the size Rm chosen so that the drawn storm holds the same missing air as the broad low the coarse map shows in its place
and the one-minute wind from the wind-pressure relation in `one_minute_wind_kt`. Use the map for display, not as a forecast of wind radii.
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


def _profile(r, rm, b):
    """Share of the central pressure deficit that remains at distance r (Holland 1980): 1 at the centre, 0 far away."""
    return 1.0 - np.exp(-(rm / np.maximum(r, 1e-3)) ** b)


def core_shape(ring_mean_hpa, central_pressure_hpa, storm_lat):
    """ring_mean_hpa: mean map pressure on circles of RADII km around the forecast centre. Returns None when the forecast is not deeper than the map,
    else (outer pressure, the map's own low on RADII, Rm, B). Rm is chosen so that the drawn storm holds the same missing air as the low it replaces."""
    m = np.asarray(ring_mean_hpa, dtype=float); pc = float(central_pressure_hpa)
    if not np.isfinite(pc) or not np.isfinite(m).all(): return None
    outer = float(m[(RADII >= 500) & (RADII <= 700)].mean())
    if pc >= outer - 1: return None
    bowl = np.minimum(m - outer, 0.0) * np.clip((850.0 - RADII) / 250.0, 0, 1)   # hPa, zero or negative
    v = float(one_minute_wind_kt(pc)) * 0.5144
    b = float(np.clip(1.15 * np.e * v * v / ((outer - pc) * 100), 1.0, 1.5))       # Holland (1980), air density 1.15 kg/m3
    rr = np.arange(2.5, 850, 5.0); taper = np.clip((850.0 - rr) / 250.0, 0, 1)
    want = float((-np.interp(rr, RADII, bowl) * rr).sum())                        # missing air of the map's low (hPa km2 / 2 pi / 5)
    lo, hi = 8.0, 150.0
    for _ in range(40):
        rm = (lo + hi) / 2
        if ((outer - pc) * _profile(rr, rm, b) * taper * rr).sum() > want: hi = rm
        else: lo = rm
    return outer, bowl, float(np.clip((lo + hi) / 2, 10.0, 120.0)), b


def with_storm_core(slp_hpa, lat, lon, storm_lat, storm_lon, central_pressure_hpa):
    """slp_hpa: (ny, nx) map on the 1-D axes lat, lon (use a grid of 0.25 degrees or finer). Returns the map with the storm drawn in.
    The broad shallow low that the coarse map shows at the storm is taken out and the same missing air is put back as a storm of the forecast
    central pressure, so the isobars close smoothly around the forecast centre. Nothing changes farther than 850 km from the centre,
    or anywhere when the map is already as deep as the forecast."""
    slp = np.asarray(slp_hpa, dtype=float); r = distance_km(np.asarray(lat, dtype=float)[:, None], np.asarray(lon, dtype=float)[None, :], storm_lat, storm_lon)
    if not np.isfinite(central_pressure_hpa) or r.min() > 60: return slp.copy()
    ring = np.full(len(RADII), np.nan)
    for k, q in enumerate(RADII):
        sel = np.abs(r - q) < 25
        if sel.any(): ring[k] = slp[sel].mean()
    ring[0] = slp[np.unravel_index(r.argmin(), r.shape)]
    if np.isnan(ring).any(): ring = np.interp(RADII, RADII[~np.isnan(ring)], ring[~np.isnan(ring)])
    shape = core_shape(ring, central_pressure_hpa, storm_lat)
    if shape is None: return slp.copy()
    outer, bowl, rm, b = shape
    r[np.unravel_index(r.argmin(), r.shape)] = 0.0   # the grid point nearest the centre carries the central pressure itself, whatever the grid spacing
    taper = np.clip((850.0 - r) / 250.0, 0, 1)
    ground = slp - np.interp(r, RADII, bowl)                                      # the map without its own low at the storm
    centre = float(ground[np.unravel_index(r.argmin(), r.shape)])
    if central_pressure_hpa >= centre - 1: return slp.copy()
    out = ground - (centre - float(central_pressure_hpa)) * _profile(r, rm, b) * taper
    near = r < 150
    out[near] = np.maximum(out[near], float(central_pressure_hpa) + 0.004 * r[near])   # the forecast centre is the lowest point of its storm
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
