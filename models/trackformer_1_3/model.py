"""Inference-only modules for the TrackFormer 1.3 maps, ground and fine-temperature networks.

Parameter names follow the checkpoint workers. The workers themselves start training
at import time and open training/verification data, so they are not runtime imports.
"""
from datetime import datetime, timezone
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def resize(x, shape):
    return F.interpolate(x, size=shape, mode='bilinear', align_corners=True)


def global_upsample(x):
    # Include the first column again so that interpolation crosses the 40E seam.
    return resize(torch.cat((x, x[..., :1]), -1), (181, 361))[..., :-1]


class GlobeConv(nn.Conv2d):
    def __init__(self, cin, cout, dilation=1):
        super().__init__(cin, cout, 3, dilation=dilation)

    def forward(self, x):
        d = self.dilation[0]
        x = F.pad(x, (d, d, 0, 0), mode='circular')
        return super().forward(F.pad(x, (0, 0, d, d), mode='replicate'))


class GlobeBlock(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.a = GlobeConv(width, width, dilation)
        self.b = GlobeConv(width, width)
        self.n = nn.GroupNorm(8, width)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(self.n(x)))))


class Weather(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = GlobeConv(68, 160)
        self.blocks = nn.Sequential(*(GlobeBlock(160, d) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 1)))
        self.out = nn.Sequential(nn.GroupNorm(8, 160), nn.GELU(), nn.Conv2d(160, 20, 1))

    def forward(self, x):
        features = self.blocks(self.inp(x))
        return self.out(features), features


class Ground(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean, self.std = float(mean[1]), float(std[1])
        self.proj = nn.Conv2d(160, 48, 1)
        self.inp = GlobeConv(77, 96)
        self.b1, self.b2 = GlobeBlock(96), GlobeBlock(96)
        self.out = nn.Sequential(nn.GroupNorm(8, 96), nn.GELU(), nn.Conv2d(96, 3, 1))

    def forward(self, features, state, history, clock):
        features = global_upsample(self.proj(features))
        maps = global_upsample(state[:, [0, 1, 2, 4, 5]])
        x = torch.cat((features, maps, history, clock), 1)
        residual = self.out(self.b2(self.b1(self.inp(x))))
        base = (maps[:, 1:2] * self.std + self.mean - 283.15) / 15
        return torch.cat((residual[:, :2], base + residual[:, 2:] / 3), 1)


class FineBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.sk = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.sk(x) + self.n2(self.c2(F.gelu(self.n1(self.c1(x)))))


class FineTemperature(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2 = FineBlock(20, 32), FineBlock(32, 64)
        self.e3, self.e4 = FineBlock(64, 128), FineBlock(128, 128)
        self.d3, self.d2, self.d1 = FineBlock(256, 64), FineBlock(128, 32), FineBlock(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        def skip(deep, shallow):
            up = F.interpolate(deep, size=shallow.shape[-2:], mode='bilinear', align_corners=False)
            return torch.cat((up, shallow), 1)

        a = F.gelu(self.e1(F.pad(x, (0, 7, 0, 7), mode='replicate')))
        b = F.gelu(self.e2(F.avg_pool2d(a, 2)))
        c = F.gelu(self.e3(F.avg_pool2d(b, 2)))
        d = F.gelu(self.e4(F.avg_pool2d(c, 2)))
        c = F.gelu(self.d3(skip(d, c)))
        b = F.gelu(self.d2(skip(c, b)))
        a = F.gelu(self.d1(skip(b, a)))
        return self.out(a)[..., :241, :321] * 3


def fine_terrain(etopo, coarse_elevation):
    from netCDF4 import Dataset

    lat = 60 - .25 * np.arange(241)
    lon = 100 + .25 * np.arange(321)
    with Dataset(etopo) as data:
        z = np.asarray(data['z'][:], dtype='f4')
    rows = np.rint((lat + 89.99166667) / .25).astype(int)
    cols = np.rint((lon - .00833333) / .25).astype(int)
    elevation = np.maximum(z[np.ix_(rows, cols)], 0)
    avg = resize(torch.tensor(np.load(coarse_elevation))[None, None], (241, 321))[0, 0].numpy()
    diff = elevation - avg
    static = np.stack((elevation / 3000, diff / 1000, elevation > 0, np.broadcast_to(lat[:, None] / 60, (241, 321))))
    return (-.0065 * diff).astype('f4'), static.astype('f4')


def map_clock(t, device):
    year = math.tau * ((t % 31556952) / 31556952)
    hour = math.tau * ((t % 86400) / 86400)
    return torch.tensor([math.sin(year), math.cos(year), math.sin(hour), math.cos(hour)],
                        device=device)[None, :, None, None].expand(1, 4, 73, 144)


def surface_clock(issue, step, longitude, rows, *, fine=False):
    # Ground and fine workers use different seasonal and solar-time conventions.
    if fine:
        year = datetime.fromtimestamp(issue, timezone.utc).timetuple().tm_yday / 365.25 * math.tau
        hour = ((issue / 3600 + longitude / 15) % 24) / 24 * math.tau
    else:
        year = math.tau * ((issue % 31556952) / 31556952)
        hour = (issue % 86400 / 3600 + longitude / 15) * (math.tau / 24)
    valid = hour + step * math.pi / 2
    clock = torch.stack((valid.sin(), valid.cos(), hour.sin(), hour.cos(),
                         torch.full_like(hour, math.sin(year)), torch.full_like(hour, math.cos(year)),
                         torch.full_like(hour, step / 20)))
    return clock[None, :, None, :].expand(1, 7, rows, -1)


def fine_temperature(net, temp, pressure, history, lapse, static, clock):
    base = resize(temp, (241, 321)) + lapse
    # The sealed fine worker upsampled pressure from the 1° background. Preserve
    # that intermediate even though the parent pressure originates on 2.5° nodes.
    press = resize(resize(pressure - 1000, (61, 81)), (241, 321))
    t0 = history[:, :1]
    x = torch.cat(((base - 10) / 15, press / 10 - 1, (t0 - 10) / 15, (t0 - base) / 5,
                   (history[:, 1:4] - t0) / 5, history[:, 4:5] * 2,
                   history[:, 5:6].log1p() / 5, static, clock), 1)
    return base + net(x)
