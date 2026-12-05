"""Turn current-weather analyses (physical units) into the tensors the networks read.

Every array is an analysis valid at or before the issue time (NOAA GFS hour-zero
files in live use). No forecast of any other model is an input.
"""
import numpy as np

# Channel order of the global maps network.
K20 = ('slp', 't995', 't850', 'z500', 'u850', 'v850', 'u500', 'v500', 'u200', 'v200',
       'z850', 'z700', 'z200', 'u700', 'v700', 'u300', 'v300', 't500', 't700', 'tcwv')
UNITS = ('hPa', 'K', 'K', 'm', 'm/s', 'm/s', 'm/s', 'm/s', 'm/s', 'm/s',
         'm', 'm', 'm', 'm/s', 'm/s', 'm/s', 'm/s', 'K', 'K', 'kg/m2')

_yi = np.arange(73) * 2.5
_y0 = np.minimum(np.floor(_yi).astype(int), 179)
_fy = (_yi - _y0).astype('f4')[:, None]
_xi = (40 + np.arange(144) * 2.5) % 360
_x0 = np.floor(_xi).astype(int)
_x1 = (_x0 + 1) % 360
_fx = (_xi - _x0).astype('f4')


def regrid(a):
    """1 degree (181 x 360, 90N first, 0E first) -> 2.5 degree (73 x 144, 40E first), lightly smoothed."""
    p = np.pad(a, ((0, 0), (1, 1), (0, 0)), mode='edge')
    a = .25 * p[:, :-2] + .5 * p[:, 1:-1] + .25 * p[:, 2:]
    a = .25 * np.roll(a, 1, -1) + .5 * a + .25 * np.roll(a, -1, -1)
    a = a[:, _y0] * (1 - _fy) + a[:, _y0 + 1] * _fy
    return a[..., _x0] * (1 - _fx) + a[..., _x1] * _fx


def prepare(an, const, need_ground=True):
    """an: mapping with the keys described in README.md ("Input file"). Returns maps, ground, fine."""
    mean, std = const['mean'], const['std']
    upper = np.asarray(an['upper_1deg'], 'f4')
    if upper.shape != (3, 20, 181, 360) or not np.isfinite(upper).all():
        raise ValueError('upper_1deg must be finite (3, 20, 181, 360): issue, -6 h, -12 h')
    if upper[:, 0].min() < 800 or upper[:, 0].max() > 1150:
        raise ValueError('sea-level pressure must be in hPa')
    maps = np.stack([(regrid(u) - mean[:, None, None]) / std[:, None, None] for u in upper]).astype('f4')
    if not need_ground:
        return maps, None, None
    land = (const['fstatic'][1] > .5).astype('f4')
    ice, ice_soil = const['ice'], const['ice_soil']
    roll = (40 + np.arange(360)) % 360
    g = np.asarray(an['ground_1deg'], 'f4')          # (4, 3, 181, 360): u10, v10, t2m (K) at issue, -6, -12, -18 h
    if g.shape != (4, 3, 181, 360):
        raise ValueError('ground_1deg must be (4, 3, 181, 360)')
    ground = []
    for k in range(4):
        ground.extend((g[k, 0][:, roll] / 5, g[k, 1][:, roll] / 5, (g[k, 2][:, roll] - 283.15) / 15))
        if k == 0:
            soil, snow = np.asarray(an['soil_1deg'], 'f4'), np.asarray(an['snow_1deg'], 'f4')
            ground.extend((np.where(ice, ice_soil, soil)[:, roll] * land,
                           np.tanh(np.where(ice, 10000., snow)[:, roll] * land / 200)))
    ground = np.stack(ground).astype('f4')
    fine = np.concatenate((np.asarray(an['fine_t2m_c'], 'f4'), np.asarray(an['fine_soil'], 'f4')[None],
                           np.asarray(an['fine_snow'], 'f4')[None])).astype('f4')
    for a, shape in ((ground, (14, 181, 360)), (fine, (6, 241, 321))):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'invalid analysis tensor {a.shape}, expected {shape}')
    return maps, ground, fine
