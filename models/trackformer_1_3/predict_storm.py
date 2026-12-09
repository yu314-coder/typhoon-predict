#!/usr/bin/env python3
"""TrackFormer 1.3 typhoon route and central pressure, +6 ... +120 h (West Pacific, 0-60N 100-180E).

    python predict_storm.py example/storm_inputs_champi_20261019T00Z.npz example/fixes_champi_20261019T00Z.json routes.json

The model finds the lows in its own pressure analysis; a "fix" only names one of
them (the nearest low within 300 km). The fix position is never given to the
network. The analysed central pressure at issue time (and optionally 12 h earlier)
starts the separate central-pressure step. No forecast of any other model is used.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
import torch

import predict as weather_run
from inputs import prepare
import storm_map

HERE = Path(__file__).resolve().parent
STEP = 21600
LEADS = list(range(6, 121, 6))
# Field order of route_1deg (1 degree, 90N first, 0E first; sea-level pressure in Pa as in the GFS file).
ROUTE_FIELDS = ('slp', 't995', 't850', 'z500', 'u850', 'v850', 'u500', 'v500', 'u200', 'v200', 'u700', 'v700', 'u300', 'v300')


def sealed_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route_worker():
    # The sealed training script reads its plan at import; only its inference classes are used.
    folder = HERE / 'sealed/route'
    sys.argv = ['worker.py', 'inference', '--output', str(folder)]
    worker = sealed_module(folder / 'code-v1/worker.py', 'sealed_route_worker')
    worker.DEV = torch.device('cpu')
    return worker


def distance(la, lo, lat, lon):
    a = np.sin(np.deg2rad(lat - la) / 2) ** 2
    a += np.cos(np.deg2rad(la)) * np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon - lo) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def wide_grid(field):
    smooth = .25 * np.roll(field, 1, 1) + .5 * field + .25 * np.roll(field, -1, 1)
    z = smooth.copy()
    z[1:-1] = .25 * smooth[:-2] + .5 * smooth[1:-1] + .25 * smooth[2:]
    y, x = np.arange(37) * 2.5, 40 + np.arange(81) * 2.5
    i, j = y.astype(int), x.astype(int)
    fy, fx = (y - i)[:, None], x - j
    return (z[np.ix_(i, j)] * (1 - fy) * (1 - fx) + z[np.ix_(i + 1, j)] * fy * (1 - fx)
            + z[np.ix_(i, j + 1)] * (1 - fy) * fx + z[np.ix_(i + 1, j + 1)] * fy * fx).astype('f4')


def lows(slp):
    """Fixed rule: 5x5 pressure anomaly, 3x3 minima, sub-grid fit, deepest 24."""
    a = slp - uniform_filter(slp, 5, mode='nearest')
    y, x = np.nonzero((a == minimum_filter(a, 3, mode='nearest')) & (a < -.3))
    order = np.argsort(a[y, x], kind='stable')[:24]
    y, x = y[order], x[order]
    inner = (y > 0) & (y < 24) & (x > 0) & (x < 32)
    yi, xi = y.clip(1, 23), x.clip(1, 31)

    def refine(lo, hi):
        curvature = lo - 2 * a[yi, xi] + hi
        return np.where(inner & (curvature > 1e-6), np.clip((lo - hi) / (2 * np.maximum(curvature, 1e-6)), -.5, .5), 0)

    dy = refine(a[yi - 1, xi], a[yi + 1, xi]); dx = refine(a[yi, xi - 1], a[yi, xi + 1])
    return np.stack((60 - 2.5 * (y + dy), 100 + 2.5 * (x + dx), a[y, x]), axis=1).astype('f4')


def track_history(frames):
    current = frames[-1]
    n = len(current)
    last = current.copy()
    length = np.zeros(n, dtype='i4')
    for lag in range(1, 5):
        prev = frames[-1 - lag]
        if not len(prev):
            break
        km = distance(last[:, None, 0], last[:, None, 1], prev[None, :, 0], prev[None, :, 1])
        idx = km.argmin(axis=1)
        ok = (length == lag - 1) & (km[np.arange(n), idx] <= 400)
        last[ok], length[ok] = prev[idx[ok]], lag
    motion = np.stack(((current[:, 1] - last[:, 1]) * np.cos(np.deg2rad(current[:, 0])),
                       current[:, 0] - last[:, 0]), axis=1) * 111.2
    motion = np.where(length[:, None] >= 2, motion / length.clip(1)[:, None], 0).astype('f4')
    return motion, length


def weather_rows(t, worker, geo_static, route, fine):
    """Nine analysis frames (-48 h ... issue) in the layout the sealed route heads were trained on."""
    raw = dict(zip(ROUTE_FIELDS, route[-1]))
    wide = np.stack([np.stack([wide_grid(frame[k]) for k in range(10)]) for frame in route])
    wide[:, 0] /= 100
    if wide[:, 0].min() < 800 or wide[:, 0].max() > 1150:
        raise ValueError('route_1deg sea-level pressure must be in Pa')
    anomalies = [lows(row) for row in wide[-5:, 0, 12:37, 24:57]]
    motion, nback = track_history(anomalies)
    cand = anomalies[-1]
    opts = worker.PLAN
    mean, std = worker.O_MEAN, worker.O_STD
    box = wide[:, [0, 3, 4, 5, 6, 7, 8, 9], 12:37, 24:57].copy()
    # The training archive stored heights in half-metres and winds in cm/s.
    unit = np.array([.5, .01, .01, .01, .01, .01, .01], 'f4')[None, :, None, None]
    box[:, 1:] = np.rint(box[:, 1:] / unit) * unit
    d = object.__new__(worker.Data)  # skip the training-archive loader
    d.T, d.hist = np.arange(t - 8 * STEP, t + 1, STEP), torch.arange(-8, 1)
    d.big = torch.from_numpy((wide[:, 0] - mean[0]) / std[0])
    d.bigT = torch.from_numpy((wide[:, 1] - opts['temperature_mean_K']) / opts['temperature_std_K'])
    um = np.r_[opts['t850_mean_K'], mean[1:]].astype('f4')
    us = np.r_[opts['t850_std_K'], std[1:]].astype('f4')
    d.up = torch.from_numpy(((wide[:, 2:] - um[None, :, None, None]) / us[None, :, None, None]).astype('f2'))
    d.static = torch.tensor(geo_static[:, :37, :81])
    d.Xn = torch.from_numpy((box - mean[None, :, None, None]) / std[None, :, None, None])
    d.frow = torch.zeros(9, dtype=torch.long)
    d.fine = torch.from_numpy(np.rint(fine['slp'] / 10)[None])
    d.w10row = np.zeros(9, int)
    d.w10 = np.rint(np.stack((fine['u10'], fine['v10'])) * 100)[None]
    winds = np.stack([[raw[f'{uv}{lev}'][30:91, 100:181] for lev in (850, 700, 500, 300, 200)] for uv in 'uv'])
    d.wind, d.whas = {8: np.rint(winds * 100)}, np.ones(9, bool)
    for n, ext, ky, kx in ((41, 5, 'fy', 'fx'), (21, 10, 'wy', 'wx')):
        coord = torch.linspace(-ext, ext, n)
        y, x = torch.meshgrid(coord, coord, indexing='ij')
        setattr(d, ky, y[None, None]); setattr(d, kx, x[None, None])
    lat, lon = (60 - np.arange(241) * .25)[:, None], (100 + np.arange(321) * .25)[None, :]
    pressure = fine['slp'] / 100
    d.hint = torch.zeros(9, len(cand))
    for k, (la, lo, _) in enumerate(cand):
        km = np.hypot((lat - la) * 111.2, (lon - lo) * 111.2 * np.cos(np.deg2rad(la)))
        d.hint[8, k] = float(pressure[km <= 200].min())
    return d, cand, motion, nback


@torch.inference_mode()
def route_heads(worker, weights, data, cand, motion, back, box):
    conf = worker.PLAN
    a, b = weights['heads_a_1371'], weights['heads_b']
    env = worker.Environment(conf['width']).eval()
    env.load_state_dict(a['environment'])
    issue = torch.tensor([8])
    x, clock = data.inputs(issue)
    features = env(x, True)[1]
    state = torch.from_numpy(box[:, [0, 3, 4, 5, 6, 7, 8, 9]])
    delta = (state[1:] - state[:1]).flatten(0, 1)[None]
    starts = torch.from_numpy(cand)[None]
    args = (features, delta, data.Xn[issue], data.patch_source(issue), starts,
            torch.tensor(motion)[None], torch.tensor(back, dtype=torch.float32)[None], clock,
            data.fine_patches(issue, starts))
    outputs = []
    for checkpoint in (a, b):
        head = worker.Heads(conf['storm_heads'], conf['width'], conf['core_width'], worker.O_MEAN, worker.O_STD).eval()
        head.load_state_dict(checkpoint['cores'], assign=True)
        outputs.append(head(*args))
    off, depth, score, correction, alive = [(p + q)[0] / 2 for p, q in zip(*outputs, strict=True)]
    if not all(torch.isfinite(v).all() for v in (off, depth, score, correction, alive)):
        raise ValueError('non-finite storm-head output')
    return off.numpy(), correction.numpy(), score.sigmoid().numpy(), alive.sigmoid().numpy()


@torch.inference_mode()
def central_pressure(weights, route, start, stamp, p0, p_minus12, environment):
    model = sealed_module(HERE / 'sealed/pressure_worker.py', 'sealed_pressure_features')
    features = model.route_features(np.round(route, 2), *environment)
    la, lo = np.round(start, 2)
    trend, has = ((p0 - p_minus12), 1.) if p_minus12 is not None else (0., 0.)
    args = model.pack([la], [lo], [stamp], [p0], [trend], [has], [features])
    net = model.make_net().eval()
    changes = []
    for key in sorted(weights):
        net.load_state_dict(weights[key])
        changes.append(net(*args)[0].numpy())
    return (np.mean(changes, axis=0) + p0).tolist()


def infer(stamp, box, an, fixes, const):
    worker = route_worker()
    weights = torch.load(HERE / 'weights/trackformer-1.3.pt', map_location='cpu', weights_only=True)
    fine = dict(slp=an['fine_slp_pa'].astype('f4'), u10=an['fine_u10'].astype('f4'), v10=an['fine_v10'].astype('f4'))
    d, cand, motion, nback = weather_rows(stamp, worker, const['static'], an['route_1deg'].astype('f4'), fine)
    result = dict(issue_seconds=stamp, lead_hours=LEADS, detected_lows=[[float(a), float(b)] for a, b, _ in cand], routes=[])
    if not len(cand):
        return result
    off, corr, prob, alive = route_heads(worker, weights['route_heads_1389'], d, cand, motion, nback, box)
    environment = None
    if 'sst_c' in an and 'steering_uv' in an:
        environment = (an['sst_c'].astype('f4'), const['fine_land_fraction'] > .5, an['steering_uv'].astype('f4'))
    taken = {}
    for fix in fixes:
        km = distance(fix['latitude'], fix['longitude'], cand[:, 0], cand[:, 1])
        k = int(km.argmin())
        if km[k] > 300:
            result['routes'].append(dict(storm=fix['storm_id'], error='no model low within 300 km of the fix'))
            continue
        if k in taken:
            result['routes'].append(dict(storm=fix['storm_id'], error=f'low already assigned to {taken[k]}'))
            continue
        taken[k] = fix['storm_id']
        la, lo = cand[k, :2]
        lon_scale = 111.2 * max(float(np.cos(np.deg2rad(la))), .2)
        start = [float(la + corr[k, 1] / 111.2), float(lo + corr[k, 0] / lon_scale)]
        track = np.stack((la + off[k, :, 1] / 111.2, lo + off[k, :, 0] / lon_scale), axis=1)
        row = dict(storm=fix['storm_id'], name=fix.get('name') or fix['storm_id'], association_km=float(km[k]),
                   storm_probability=float(prob[k]), existence_probability=alive[k].tolist(),
                   points=[[0, *start], *[[h, float(y), float(x)] for h, (y, x) in zip(LEADS, track)]])
        if environment is not None and fix.get('pressure_hpa') is not None:
            row['pressure_hpa'] = central_pressure(weights['pressure_step_1374'], track, start, stamp, float(fix['pressure_hpa']),
                                                   fix.get('pressure_hpa_12h_ago'), environment)
            # Intensity ready to use: one-minute wind and class (TD, TS, C1-C5) that go with each central pressure.
            row['wind_1min_kt'] = [round(float(w), 1) for w in storm_map.one_minute_wind_kt(row['pressure_hpa'])]
            row['category'] = [storm_map.storm_class(p) for p in row['pressure_hpa']]
        result['routes'].append(row)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('storm_inputs')
    ap.add_argument('fixes')
    ap.add_argument('output')
    ap.add_argument('--forecast', help='forecast.npz of predict.py for the same issue time (otherwise the maps are run here)')
    ap.add_argument('--save-forecast', help='also write the maps forecast made here')
    ap.add_argument('--storm-map', help='where to write the pressure maps with every storm drawn in (whole globe 0.5 degrees and Western Pacific 0.25 degrees; default: OUTPUT with the ending .storm_map.npz)')
    ap.add_argument('--no-storm-map', action='store_true', help='do not write the storm map')
    args = ap.parse_args()
    out = Path(args.output).resolve()
    extra = Path(args.save_forecast).resolve() if args.save_forecast else None
    fixes = json.loads(Path(args.fixes).read_text())
    torch.set_num_threads(4)
    const = weather_run.constants()
    with np.load(args.storm_inputs, allow_pickle=False) as z:
        an = {k: z[k] for k in z.files}
    stamp = int(an['issue_seconds'])
    if args.forecast:
        with np.load(args.forecast, allow_pickle=False) as z:
            if int(z['issue_seconds']) != stamp:
                raise SystemExit('forecast and storm inputs have different issue times')
            box = z['box']; world = z['slp_hpa']
    else:
        maps, _, _ = prepare(an, const, False)
        fields = weather_run.run(stamp, maps, None, None, const, 'cpu')
        box = fields['box']; world = fields['slp_hpa']
        if extra:
            np.savez_compressed(extra, **weather_run.coordinates(stamp), **fields)
    result = infer(stamp, box, an, fixes, const)
    # The pressure map that goes with the routes is written with them and checked against them: the 2.5 degree map alone shows storms far too shallow,
    # and a map and a pressure curve that disagree must never leave this script.
    if not args.no_storm_map:
        from scipy.ndimage import zoom
        target = Path(args.storm_map).resolve() if args.storm_map else out.with_suffix('.storm_map.npz')
        slp = np.stack([zoom(a, 10, order=3, grid_mode=False) for a in box[1:, 0] * const['std'][0] + const['mean'][0]])
        lat = np.linspace(60, 0, slp.shape[1]); lon = np.linspace(100, 180, slp.shape[2])
        for i in range(len(LEADS)):
            slp[i] = storm_map.with_storms(slp[i], lat, lon, [(r['points'][i + 1][1], r['points'][i + 1][2], r['pressure_hpa'][i]) for r in result['routes'] if 'pressure_hpa' in r])
        # The whole globe at 0.5 degrees with the same storms drawn in (the 2.5 degree global map of predict.py, first longitude 40E, brought to 0E and refined).
        from scipy.ndimage import map_coordinates
        glat = np.arange(90, -90.01, -0.5); glon = np.arange(0, 360, 0.5); rows = np.repeat(((90 - glat) / 2.5)[:, None], len(glon), 1); cols = np.repeat((((glon - 40) % 360) / 2.5)[None, :] + 4, len(glat), 0)
        globe = np.stack([map_coordinates(np.pad(a, ((0, 0), (4, 4)), mode='wrap'), (rows, cols), order=3, mode='nearest') for a in np.asarray(world, dtype='f8')])
        for i in range(len(LEADS)):
            globe[i] = storm_map.with_storms(globe[i], glat, glon, [(r['points'][i + 1][1], r['points'][i + 1][2], r['pressure_hpa'][i]) for r in result['routes'] if 'pressure_hpa' in r])
        maps = dict(issue_seconds=np.int64(stamp), lead_hours=np.array(LEADS), latitude=lat.astype('f4'), longitude=lon.astype('f4'), slp_hpa_with_storms=slp.astype('f4'),
                    latitude_global=glat.astype('f4'), longitude_global=glon.astype('f4'), slp_hpa_with_storms_global=globe.astype('f4'))
        result['storm_map'] = dict(file=target.name, field='slp_hpa_with_storms_global', field_western_pacific='slp_hpa_with_storms',
                                   check=storm_map.check(result, dict(latitude=glat, longitude=glon, slp_hpa_with_storms=globe)), check_western_pacific=storm_map.check(result, maps),
                                   note='Draw pressure maps from this file: slp_hpa_with_storms_global (whole globe, 0.5 degrees) or slp_hpa_with_storms (Western Pacific, 0.25 degrees). slp_hpa of predict.py is the 2.5 degree map without storms: a typhoon shows there tens of hPa too shallow.')
        np.savez_compressed(target, **maps)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    for r in result['routes']:
        if 'points' in r:
            last = r['points'][-1]
            tail = f", pressure +24/+72/+120 h {r['pressure_hpa'][3]:.0f}/{r['pressure_hpa'][11]:.0f}/{r['pressure_hpa'][19]:.0f} hPa" if 'pressure_hpa' in r else ''
            print(f"{r['name']}: start {r['points'][0][1]:.2f}N {r['points'][0][2]:.2f}E -> +120 h {last[1]:.2f}N {last[2]:.2f}E{tail}")
        else:
            print(f"{r['storm']}: {r['error']}")


if __name__ == '__main__':
    main()
