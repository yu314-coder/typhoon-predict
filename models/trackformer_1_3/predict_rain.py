#!/usr/bin/env python3
"""Rain part of TrackFormer 1.3, on a TrackFormer 1.3 weather forecast: 6-hour rain to +120 h, West Pacific box (0-60N, 100-180E).

    python predict_rain.py forecast.npz example/rain_inputs_20261205T00Z.npz rain.npz [--device cpu|mps|cuda]

forecast.npz comes from predict.py (full run, not --maps-only). The rain inputs are
seven issue-time 0.25 degree analysis fields (see README.md).
"""
import argparse
import ast
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LAT = 59.75 - .5 * np.arange(120, dtype='f4')
LON = 100.25 + .5 * np.arange(160, dtype='f4')
MEMBER_LAT = 59.875 - .25 * np.arange(240, dtype='f4')
MEMBER_LON = 100.125 + .25 * np.arange(320, dtype='f4')
LEADS = np.arange(6, 121, 6, dtype='i4')
THRESHOLDS = np.array([1., 5., 10., 25.], dtype='f4')
SEED, BATCH_LEADS, MEMBERS = 20261120, 2, 8


def sealed_definitions(path, names, context):
    """Load only the named definitions of a sealed training script (they run research setup at import)."""
    tree = ast.parse(path.read_text(), str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in names:
            selected.append(node)
    tree.body = selected
    exec(compile(tree, str(path), 'exec'), context)
    if not names <= context.keys():
        raise ValueError(f'Missing definitions from {path}: {names - context.keys()}')


def fine_features(fields, cells, const):
    u, v = fields['u10'], fields['v10']
    t = fields['t2m'] - 273.15
    d = fields['d2m'] - 273.15
    dx = (27800 * np.cos(np.radians(60 - .25 * np.arange(241))).clip(.05))[:, None].astype('f4')
    convergence = -(np.gradient(u, axis=1) / dx + np.gradient(-v, axis=0) / 27800) * 1e5
    weather = np.stack([
        (fields['slp'] / 100 - 1010) / 10, t / 15, d / 15, (t - d) / 10,
        fields['tcwv'] / 30 - 1, u / 8, v / 8, convergence / 3, np.sqrt(fields['cape']) / 30,
    ])
    land = cells(const['fine_land_fraction'])
    height = cells(const['fine_elevation_m']) / 2000
    # No recent observed rain is given: both amounts and their availability mask are zero.
    missing_recent = np.zeros((3, 240, 320), 'f4')
    return np.concatenate((cells(weather), land[None], height[None], missing_recent))


@torch.inference_mode()
def infer(box, ground, issue, fields, const, device):
    checkpoint = torch.load(HERE / 'weights/trackformer-1.3-rain.pt', map_location='cpu', weights_only=True)
    common = dict(np=np, torch=torch, nn=nn, F=F)
    trunk = dict(common)
    sealed_definitions(HERE / 'sealed/rain_trunk_worker.py', {'V58', 'RainHead', 'Blk', 'Fine', 'NIN', 'NOUT', 'NFINE'}, trunk)
    static = torch.as_tensor(const['rain_static'], device=device)
    base = float(const['rain_base'])
    lat, lon = np.meshgrid(LAT, LON, indexing='ij')
    rain = SimpleNamespace(LA=torch.as_tensor(lat, device=device), LO=torch.as_tensor(lon, device=device),
                           static=static, month=np.array([issue.month]))
    data = SimpleNamespace(T=np.array([int(issue.timestamp())]))
    context = dict(common, R=SimpleNamespace(Blk=trunk['Blk']), D=device, rain=rain, data=data,
                   ROWK={0: 0}, BOX=box[None].astype('f2'), GRD=ground[None].astype('f2'),
                   m92=const['mean'], s92=const['std'], MAP=checkpoint['field_map'])
    sealed_definitions(HERE / 'sealed/rain_worker.py', {'NX', 'InX', 'MJ', 'MA', 'MB', 'gla', 'glo', 'DX', 'DY',
                                                           'DX1', 'DY1', 'div', 'lows', 'up', 'parent_inputs'}, context)
    model = trunk['V58'](base)
    model.trunk.i = context['InX'](model.trunk.i)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    fine = torch.as_tensor(fine_features(fields, trunk['Fine'].cells, const)[None], device=device)
    lead_features = context['parent_inputs'](data, rain, None, None, np.array([0]), np.arange(20)[None])
    if lead_features.shape != (20, 45, 120, 160) or fine.shape != (1, 14, 240, 320):
        raise ValueError('rain input shape mismatch')
    gen = torch.Generator().manual_seed(SEED)
    expected, probabilities, draws = [], [], []
    for x in lead_features.split(BATCH_LEADS):
        logits, members = model(x, fine, MEMBERS, gen)
        expected.append((F.softplus(logits[:, 6]) * 5).cpu().numpy())
        probabilities.append(torch.sigmoid(logits[:, :6]).cpu().numpy())
        draws.append(members.cpu().numpy())
    p = np.concatenate(probabilities)
    return dict(expected_mm=np.concatenate(expected), members_quarter_degree_mm=np.concatenate(draws, axis=1),
                heavy50_probability=p[:, 0], heavy100_probability=p[:, 1], mean_exceedance_probability=p[:, 2:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('forecast')
    ap.add_argument('rain_inputs')
    ap.add_argument('output')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    torch.set_num_threads(4)
    with np.load(HERE / 'constants/constants.npz') as z:
        const = {k: z[k] for k in z.files}
    with np.load(args.forecast, allow_pickle=False) as z:
        if 'ground' not in z.files:
            raise SystemExit('forecast.npz has no ground part: run predict.py without --maps-only')
        seconds, box, ground = int(z['issue_seconds']), z['box'], z['ground']
    with np.load(args.rain_inputs, allow_pickle=False) as z:
        if int(z['issue_seconds']) != seconds:
            raise SystemExit('rain inputs and forecast have different issue times')
        fields = {k: z[k].astype('f4') for k in ('slp', 't2m', 'd2m', 'tcwv', 'u10', 'v10', 'cape')}
    issue = dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
    result = infer(box, ground, issue, fields, const, args.device)
    valid = seconds + LEADS.astype('i8') * 3600
    np.savez_compressed(args.output, **result, issue_seconds=seconds, lead_hours=LEADS, valid_seconds=valid,
                        interval_start_seconds=valid - 21600, threshold_mm=THRESHOLDS, latitude=LAT, longitude=LON,
                        member_latitude=MEMBER_LAT, member_longitude=MEMBER_LON)
    print(f'wrote {args.output}: expected rain max {result["expected_mm"].max():.1f} mm / 6 h')


if __name__ == '__main__':
    main()
