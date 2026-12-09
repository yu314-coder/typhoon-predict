"""Pressure map that agrees with the storm forecast.

The weather maps of TrackFormer 1.3 are on a 2.5 degree grid, which cannot hold a typhoon core: a storm of 920 hPa appears as a broad low of about 990 hPa.
The storm step gives the two numbers the map lacks: where the centre is and how deep it is. `with_storm_core` draws those into the map, so the map minimum
is the forecast central pressure at the forecast position. Away from the storm the map is unchanged.

The shape of the core (how pressure rises with distance from the centre) is not a model output. It is the standard Holland (1980) profile,
p(r) = pc + (p_outer - pc) * exp(-(Rm / r) ** B), with the radius of maximum wind Rm and the shape B from published relations (Willoughby and Rahn 2004; Holland 1980)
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


def with_storm_core(slp_hpa, lat, lon, storm_lat, storm_lon, central_pressure_hpa, outer_km=600.0, blend_km=250.0):
    """slp_hpa: (ny, nx) map on the 1-D axes lat, lon (use a grid of 0.25 degrees or finer). Returns the map with the storm core drawn in.
    Nothing changes farther than outer_km + blend_km from the centre, or anywhere when the map is already as deep as the forecast."""
    slp = np.asarray(slp_hpa, dtype=float); r = distance_km(np.asarray(lat, dtype=float)[:, None], np.asarray(lon, dtype=float)[None, :], storm_lat, storm_lon)
    ring = (r > outer_km - 100) & (r < outer_km + 100)
    r[np.unravel_index(r.argmin(), r.shape)] = 0.0   # the grid point nearest the centre carries the central pressure itself, whatever the grid spacing
    if not ring.any() or not np.isfinite(central_pressure_hpa): return slp.copy()
    p_outer = float(slp[ring].mean()); pc = float(central_pressure_hpa)
    if pc >= p_outer - 1: return slp.copy()
    v = float(one_minute_wind_kt(pc)) * 0.5144                                     # m/s
    rm = float(np.clip(46.4 * np.exp(-0.0155 * v + 0.0169 * abs(storm_lat)), 15, 90))   # km, Willoughby and Rahn (2004)
    b = float(np.clip(1.15 * np.e * v * v / ((p_outer - pc) * 100), 1.0, 2.5))     # Holland (1980), air density 1.15 kg/m3
    core = pc + (p_outer - pc) * np.exp(-(rm / np.maximum(r, 1e-3)) ** b)
    weight = np.clip((outer_km + blend_km - r) / blend_km, 0, 1)
    return slp * (1 - weight) + np.minimum(slp, core) * weight
