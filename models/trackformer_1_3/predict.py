#!/usr/bin/env python3
"""TrackFormer 1.3 weather forecast: +6 ... +120 h from current-weather analyses.

    python predict.py example/analyses_20261205T00Z.npz forecast.npz [--device cpu|mps|cuda] [--maps-only]

Writes global pressure / temperature / wind maps (2.5 degree), global 10 m wind and
2 m temperature (1 degree) and 2 m temperature on the 0.25 degree West Pacific box.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from inputs import K20, prepare
from model import FineTemperature, Ground, Weather, fine_temperature, map_clock, surface_clock

HERE = Path(__file__).resolve().parent
LEADS = np.arange(6, 121, 6, dtype='i4')
STEP = 21600
GRIDS = {  # north, west, spacing, rows, columns, cyclic
    'global': (90, 40, 2.5, 73, 144, True), 'ground': (90, 40, 1, 181, 360, True),
    'fine': (60, 100, .25, 241, 321, False), 'box': (60, 100, 2.5, 25, 33, False),
    'ground_box': (60, 100, 1, 61, 81, False),
}


def constants():
    with np.load(HERE / 'constants/constants.npz') as z:
        return {k: z[k] for k in z.files}


def coordinates(issue):
    coords = dict(issue_seconds=np.int64(issue), lead_hours=LEADS, valid_seconds=issue + LEADS.astype('i8') * 3600)
    for name, (north, west, spacing, rows, cols, cyclic) in GRIDS.items():
        coords[f'latitude_{name}'] = north - spacing * np.arange(rows, dtype='f4')
        lon = west + spacing * np.arange(cols, dtype='f4')
        coords[f'longitude_{name}'] = lon % 360 if cyclic else lon
    return coords


@torch.inference_mode()
def run(issue, maps, ground_in, fine_in, const, device):
    mean, std = const['mean'], const['std']
    full = torch.load(HERE / 'weights/trackformer-1.3.pt', map_location='cpu', weights_only=True)
    weather = Weather()
    weather.load_state_dict(full['maps'])
    weather.to(device).eval().requires_grad_(False)
    surface = ground_in is not None
    if surface:
        fine = torch.load(HERE / 'weights/trackformer-1.3-fine-temperature.pt', map_location='cpu', weights_only=True)
        ground, fine_net = Ground(mean, std), FineTemperature()
        ground.load_state_dict(full['ground'])
        fine_net.load_state_dict(fine['net'])
        for m in (ground, fine_net):
            m.to(device).eval().requires_grad_(False)
    del full

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    def array(t):
        return t.detach().cpu().numpy()

    states = list(tensor(maps).unsqueeze(1).unbind())  # issue, -6 h, -12 h
    static = tensor(const['static'])[None]
    keys = ['slp_hpa', 't995_c', 'u850_ms', 'v850_ms', 'box']
    if surface:
        keys += ['t2m_c', 'u10_ms', 'v10_ms', 'fine_t2m_c', 'ground']
        history = tensor(np.concatenate((ground_in, const['fstatic'])))[None]
        fine_history = tensor(fine_in)[None]
        lapse, terrain = tensor(const['fine_lapse'])[None, None], tensor(const['fine_terrain'])[None]
        globe_lon = 40 + torch.arange(360, dtype=torch.float32, device=device)
        fine_lon = 100 + .25 * torch.arange(321, dtype=torch.float32, device=device)
    out = {k: [] for k in keys}
    out['box'].append(maps[0, :, 12:37, 24:57])
    for step in range(1, 21):
        clock = map_clock(issue + (step - 1) * STEP, device)
        delta, features = weather(torch.cat((*states, static, clock), 1))
        state = states[0] + delta
        states = [state, *states[:2]]
        pressure = state[:, :1] * float(std[0]) + float(mean[0])
        out['box'].append(array(state[0, :, 12:37, 24:57]))
        out['slp_hpa'].append(array(pressure[0, 0]))
        for key, index in (('t995_c', 1), ('u850_ms', 4), ('v850_ms', 5)):
            physical = array(state[0, index]) * std[index] + mean[index]
            out[key].append(physical - 273.15 if index == 1 else physical)
        if surface:
            normalized = ground(features, state, history, surface_clock(issue, step, globe_lon, 181))
            temp = normalized[:, 2:3] * 15 + 10
            ft = fine_temperature(fine_net, temp[..., 30:91, 60:141], pressure[..., 12:37, 24:57], fine_history,
                                  lapse, terrain, surface_clock(issue, step, fine_lon, 241, fine=True))
            out['ground'].append(array(normalized[0, :, 30:91, 60:141]))
            out['fine_t2m_c'].append(array(ft[0, 0]))
            out['t2m_c'].append(array(temp[0, 0]))
            for key, i in (('u10_ms', 0), ('v10_ms', 1)):
                out[key].append(array(normalized[0, i]) * 5)
    out = {k: np.stack(v) for k, v in out.items()}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('non-finite forecast')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('analyses')
    ap.add_argument('output')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--maps-only', action='store_true', help='skip ground wind and temperature (no ground inputs needed)')
    args = ap.parse_args()
    torch.set_num_threads(4)
    const = constants()
    with np.load(args.analyses, allow_pickle=False) as z:
        an = {k: z[k] for k in z.files}
    issue = int(an['issue_seconds'])
    if issue % STEP:
        raise ValueError('issue time must be 00, 06, 12 or 18 UTC')
    surface = not args.maps_only and 'ground_1deg' in an
    maps, ground, fine = prepare(an, const, surface)
    fields = run(issue, maps, ground, fine, const, args.device)
    np.savez_compressed(args.output, **coordinates(issue), channels_box=np.array(K20), **fields)
    print(f'wrote {args.output}: ' + ', '.join(f'{k}{list(v.shape)}' for k, v in fields.items()))
    print('note: slp_hpa is the 2.5 degree map. It cannot hold a typhoon core, so storms show tens of hPa too shallow; for storms use the routes and the storm map of predict_storm.py.')


if __name__ == '__main__':
    main()
