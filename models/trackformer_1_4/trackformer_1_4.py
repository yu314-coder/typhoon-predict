"""TrackFormer 1.4: global weather and tropical-cyclone forecasts to +120 h from current weather only.

One weight file (trackformer-1.4.pt) holds every network and constant. This file holds all code:
network definitions, the input reader for NOAA's public archive, the forecast and the command line.

    python trackformer_1_4.py --latest --output forecast.npz
    python trackformer_1_4.py --issue 2026-09-07T00 --output forecast.npz

Inputs are GFS hour-zero files (the analysed weather at the issue time and up to 24 hours before)
and the storm positions and central pressures that the warning centres report for the issue time.
No forecast hour of GFS or of any other model is read. See README.md for all outputs.
"""
import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, maximum_filter
from torch import nn

HOURS6, DAY, YEAR = 21600, 86400, 31556952
STEPS = 20
WEIGHTS = 'trackformer-1.4.pt'
WEIGHTS_URLS = (
    'https://github.com/yu314-coder/typhoon-predict/releases/download/trackformer-1.4/trackformer-1.4.pt',
    'https://huggingface.co/euler314/trackformer-1.4/resolve/main/trackformer-1.4.pt',
)
WEIGHTS_SHA256 = 'dbc2fb7d67d32123ff6cf7660657bdf497fe676999cf2020a82b2e6d0480d0ac'

# The 20 fields of the 2.5 degree part, in network order.
FIELDS = ('slp', 't995', 't850', 'z500', 'u850', 'v850', 'u500', 'v500', 'u200', 'v200',
          'z850', 'z700', 'z200', 'u700', 'v700', 'u300', 'v300', 't500', 't700', 'tcwv')
FIELD_UNITS = ('hPa', 'K', 'K', 'm') + ('m/s',) * 6 + ('m',) * 3 + ('m/s',) * 4 + ('K', 'K', 'kg/m2')
GUIDE = [0, 4, 5, 6, 7, 8, 9]                    # pressure and the 850/500/200 hPa winds, read by the route part
RAIN_LEVELS_MM = (1., 10., 25., 50.)
RAIN_CLASSES = ('land tropics', 'land outside', 'sea tropics', 'sea outside')


# ----------------------------------------------------------------------------- networks

class GlobeConv(nn.Conv2d):
    """3 x 3 convolution that wraps round the globe in longitude."""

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


class Trunk(nn.Module):
    """2.5 degree part: 20 fields now and 6 h before -> change over the next step."""

    def __init__(self, w=128, wd=320):
        super().__init__()
        self.inp = GlobeConv(48, w)
        self.enc = nn.Sequential(GlobeBlock(w, 1), GlobeBlock(w, 2))
        self.down = GlobeConv(w, wd)
        self.mid = nn.Sequential(*(GlobeBlock(wd, d) for d in (1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 1)))
        self.up = nn.Conv2d(wd, w, 1)
        self.merge = GlobeConv(2 * w, w)
        self.dec = nn.Sequential(GlobeBlock(w, 1), GlobeBlock(w, 2))
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 40, 1))

    def forward(self, x):
        e = self.enc(self.inp(x))
        m = self.mid(self.down(F.avg_pool2d(F.pad(e, (0, 0, 0, 1), mode='replicate'), 2)))
        u = self.up(m)
        u = F.interpolate(torch.cat((u[..., -1:], u, u[..., :1]), -1), scale_factor=2,
                          mode='bilinear', align_corners=False)[..., :73, 2:-2]
        f = self.dec(self.merge(torch.cat((e, u), 1)))
        return self.out(f), f


class Res(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=d, dilation=d)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(F.gelu(self.n2(self.a(F.gelu(self.n1(x))))))


def bilinear(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode='bilinear', align_corners=False)


class Surface(nn.Module):
    """0.5 degree part: pressure, 10 m wind and 2 m temperature, U-shaped at 0.5 / 1 / 2 degrees."""

    def __init__(self, w=64):
        super().__init__()
        self.i = nn.Conv2d(49, w, 3, padding=1)
        self.e1 = nn.Sequential(Res(w), Res(w))
        self.d1 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(Res(2 * w), Res(2 * w))
        self.d2 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
        self.m = nn.Sequential(Res(4 * w), Res(4 * w, 2), Res(4 * w, 4), Res(4 * w))
        self.u2 = nn.Conv2d(4 * w, 2 * w, 1)
        self.f2 = nn.Sequential(nn.Conv2d(4 * w, 2 * w, 3, padding=1), Res(2 * w))
        self.u1 = nn.Conv2d(2 * w, w, 1)
        self.f1 = nn.Sequential(nn.Conv2d(2 * w, w, 3, padding=1), Res(w))
        self.o = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x):
        a = self.e1(self.i(x))
        b = self.e2(self.d1(a))
        c = self.m(self.d2(b))
        b = self.f2(torch.cat((b, bilinear(self.u2(c), b)), 1))
        return self.o(self.f1(torch.cat((a, bilinear(self.u1(b), a)), 1)))


def periodic(x, h, w):
    return F.interpolate(torch.cat((x, x[..., :1]), -1), size=(h, w + 1), mode='bilinear',
                         align_corners=True)[..., :w]


class Feedback(nn.Module):
    """1 degree state that carries detail of the 0.5 degree part back into the 2.5 degree part."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(48, 32, 1)
        self.local = nn.Conv2d(32, 32, 3)
        self.residual = nn.Conv2d(32, 20, 1)
        self.feedback = nn.Conv2d(28, 20, 1, bias=False)

    @staticmethod
    def up(x):
        return periodic(x.roll(16, -1), 181, 360)

    @staticmethod
    def down(x):
        a = F.pad(x, (1, 1, 0, 0), mode='circular')
        a = F.avg_pool2d(F.pad(a, (0, 0, 1, 1), mode='replicate'), 3, 1)
        return periodic(a, 73, 144).roll(-16, -1)

    def forward(self, one, before, now, surface):
        background, memory = self.up(now), one - self.up(before)
        x = F.gelu(self.embed(torch.cat((background, memory, surface), 1)))
        x = F.pad(F.pad(x, (1, 1, 0, 0), mode='circular'), (0, 0, 1, 1), mode='replicate')
        high = .65 * memory + self.residual(F.gelu(self.local(x)))
        return background + high, now + self.feedback(self.down(torch.cat((high, surface), 1)))


class Maps(nn.Module):
    def __init__(self):
        super().__init__()
        self.T, self.proj, self.H, self.native = Trunk(), nn.Conv2d(128, 32, 1), Surface(), Feedback()


class Steering(nn.Module):
    """Second, smaller 2.5 degree weather network; its forecast gives the route part a first guess."""

    def __init__(self):
        super().__init__()
        self.inp = GlobeConv(68, 160)
        self.blocks = nn.Sequential(*(GlobeBlock(160, d) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 1)))
        self.out = nn.Sequential(nn.GroupNorm(8, 160), nn.GELU(), nn.Conv2d(160, 20, 1))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


class Pool3(nn.Module):
    """3 x 3 average pooling that also runs on Apple GPUs."""

    def forward(self, x):
        k = x.shape[-1] // 3
        a = (x.shape[-1] - 3 * k) // 2
        return F.avg_pool2d(x[..., a:a + 3 * k, a:a + 3 * k], k)


def layers(*steps):
    out = []
    for a, b, stride in steps:
        out += [nn.Conv2d(a, b, 3, padding=1, stride=stride), nn.GroupNorm(8, b), nn.GELU()]
    return out + [Pool3(), nn.Flatten()]


class FirstGuess(nn.Module):
    """Storm route every 6 h from the winds, sea temperature and the steering forecast around the storm."""

    def __init__(self, follows):
        super().__init__()

        def encoder(c, w):
            return nn.Sequential(*layers((c, w, 1), (w, w, 2), (w, 2 * w, 1), (2 * w, 2 * w, 2), (2 * w, 3 * w, 1)))
        self.w, self.f = encoder(20, 64), encoder(3, 32)
        self.g = nn.Sequential(nn.Linear(16, 96), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(192 * 9 + 96 * 9 + 96, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 256), nn.GELU())
        self.lead = nn.Parameter(torch.zeros(STEPS, 32))
        self.o = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3))
        self.e = nn.Sequential(*layers((7, 48, 1), (48, 96, 2), (96, 128, 1)), nn.Linear(128 * 9, 128), nn.GELU())
        if follows:                              # the box follows the storm and the network is told where it is
            self.c = nn.Sequential(nn.Linear(2, 16), nn.GELU())
        self.r = nn.GRU(32 + 128 + 16 * follows, 256, batch_first=True)

    def forward(self, wind, sea, numbers, box, centre=None):
        z, n = self.mix(torch.cat((self.w(wind), self.f(sea), self.g(numbers)), 1)), len(wind)
        e = self.e(box.flatten(0, 1)).view(n, 10, 128)
        if centre is not None:
            e = torch.cat((e, self.c(centre / 10.)), 2)
        h, _ = self.r(torch.cat((self.lead[None].expand(n, -1, -1), e.repeat_interleave(2, 1)), 2), z[None].contiguous())
        o = self.o(h) + torch.cat((numbers[:, None, 8:10], torch.zeros_like(numbers[:, None, :1])), 2)
        return torch.cumsum(o[..., :2] * .5, 1)  # degrees poleward and east of the issue position


class RouteU(nn.Module):
    def __init__(self, cin, cout, w):
        super().__init__()
        n = len(w)
        self.i = nn.Conv2d(cin, w[0], 3, padding=1)
        self.e = nn.ModuleList([nn.Sequential(Res(c), Res(c)) for c in w])
        self.d = nn.ModuleList([nn.Conv2d(w[k], w[k + 1], 3, 2, 1) for k in range(n - 1)])
        self.m = nn.Sequential(Res(w[-1], 2), Res(w[-1], 4), Res(w[-1]))
        self.u = nn.ModuleList([nn.Conv2d(w[k + 1] + w[k], w[k], 3, padding=1) for k in range(n - 1)])
        self.f = nn.ModuleList([Res(w[k]) for k in range(n - 1)])
        self.o = nn.Conv2d(w[0], cout, 1)

    def forward(self, x, stop=0):
        x, skip = self.i(x), []
        for k, e in enumerate(self.e):
            x = e(x)
            skip.append(x)
            if k < len(self.d):
                x = self.d[k](x)
        x = self.m(x)
        for k in range(len(self.d) - 1, stop - 1, -1):
            x = self.f[k](self.u[k](torch.cat((bilinear(x, skip[k]), skip[k]), 1)))
        return x


class Route(nn.Module):
    """Follows one storm day by day in a moving window: A = where it goes, B = how its core changes."""

    def __init__(self):
        super().__init__()
        self.A = RouteU(35, 1, (64, 96, 160, 224, 288))
        self.ah = nn.Conv2d(96, 1, 1)
        self.B = RouteU(37, 1, (80, 144, 208))


class Core(nn.Module):
    """Storm-core correction as a profile of 17 rings, 0.375 degrees apart."""

    def __init__(self):
        super().__init__()

        def encoder(c):
            return nn.Sequential(nn.Conv2d(c, 24, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GELU(),
                                 nn.AdaptiveAvgPool2d(3), nn.Flatten())
        self.f, self.a = encoder(1), encoder(2)
        self.s = nn.Sequential(nn.Linear(20, 96), nn.GELU(), nn.Linear(96, 48), nn.GELU())
        self.h = nn.Sequential(nn.Linear(912, 192), nn.GELU(), nn.Dropout(.1), nn.Linear(192, 96),
                               nn.GELU(), nn.Linear(96, 17))

    def forward(self, forecast, analysis, numbers):
        return self.h(torch.cat((self.f(forecast), self.a(analysis), self.s(numbers)), 1))


class GroundRes(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1),
                               nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.f(x)


class Ground(nn.Module):
    """Correction of the 10 m wind (m/s) and 2 m temperature (K) forecast at one lead."""

    def __init__(self, w=64):
        super().__init__()

        def conv(a, b, s=1):
            return nn.Conv2d(a, b, 3, stride=s, padding=1)

        def two(c):
            return nn.Sequential(GroundRes(c), GroundRes(c))
        self.i, self.e1 = conv(4 * 21 + 20, w), GroundRes(w)
        self.d1, self.e2 = conv(w, 2 * w, 2), two(2 * w)
        self.d2, self.e3 = conv(2 * w, 3 * w, 2), two(3 * w)
        self.d3, self.m = conv(3 * w, 4 * w, 2), two(4 * w)
        self.u3, self.g3 = conv(7 * w, 3 * w), GroundRes(3 * w)
        self.u2, self.g2 = conv(5 * w, 2 * w), GroundRes(2 * w)
        self.u1, self.g1 = conv(3 * w, w), GroundRes(w)
        self.o = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 12, 1))

    def forward(self, x, coarse):
        def pad(z):
            return F.pad(F.pad(z, (24, 24, 0, 0), mode='circular'), (0, 0, 3, 4), mode='replicate')

        def join(deep, skip):
            return torch.cat((bilinear(deep, skip), skip), 1)
        up = F.avg_pool2d(pad(to_half(coarse)), 2)
        a = self.e1(self.i(torch.cat((F.pixel_unshuffle(pad(x), 2), up), 1)))
        b = self.e2(self.d1(a))
        d = self.e3(self.d2(b))
        m = self.m(self.d3(d))
        d = self.g3(self.u3(join(m, d)))
        b = self.g2(self.u2(join(d, b)))
        a = self.g1(self.u1(join(b, a)))
        return F.pixel_shuffle(self.o(a), 2)[..., 3:364, 24:744] * 1.5


class RainConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c, self.n = nn.Conv2d(a, b, 3), nn.GroupNorm(8, b)

    def forward(self, x):
        x = F.pad(F.pad(x, (1, 1, 0, 0), mode='circular'), (0, 0, 1, 1), mode='replicate')
        return F.silu(self.n(self.c(x)))


class Rain(nn.Module):
    """Six-hour rain, 60N-60S: expected amount (mm) and chance of >= 1 / 10 / 25 / 50 mm."""

    def __init__(self, w=(48, 96, 160, 224)):
        super().__init__()

        def two(a, b):
            return nn.Sequential(RainConv(a, b), RainConv(b, b))
        self.e = nn.ModuleList([two(35, w[0]), two(w[0], w[1]), two(w[1], w[2]), two(w[2], w[3])])
        self.d = nn.ModuleList([two(w[3] + w[2], w[2]), two(w[2] + w[1], w[1]), two(w[1] + w[0], w[0])])
        self.o = nn.Conv2d(w[0], 5, 1)

    def forward(self, x):
        h = []
        for i, m in enumerate(self.e):
            x = m(x if i == 0 else F.avg_pool2d(x, 2))
            h.append(x)
        for i, m in enumerate(self.d):
            x = m(torch.cat((F.interpolate(x, scale_factor=2, mode='nearest'), h[2 - i]), 1))
        o = self.o(x)
        return F.softplus(o[:, 0]), torch.sigmoid(o[:, 1:])


# ----------------------------------------------------------------------------- grids

LAT = 90 - .5 * np.arange(361)
LON = .5 * np.arange(720)
RAIN_LAT = 59.75 - .5 * np.arange(240)
RAIN_LON = .25 + .5 * np.arange(720)


def to_half(x):
    """(B, C, 73, 144) with columns from 40E -> (B, C, 361, 720) with columns from 0E."""
    x = torch.roll(x, 16, -1)
    return F.interpolate(torch.cat((x, x[..., :1]), -1), size=(361, 721), mode='bilinear',
                         align_corners=True)[..., :720]


def to_coarse(a):
    """1 degree (181 x 360, from 90N, 0E) -> 2.5 degree (73 x 144, from 90N, 40E), lightly smoothed."""
    yi = np.arange(73) * 2.5
    y0 = np.minimum(np.floor(yi).astype(int), 179)
    fy = (yi - y0).astype('f4')[:, None]
    xi = (40 + np.arange(144) * 2.5) % 360
    x0 = np.floor(xi).astype(int)
    fx = (xi - x0).astype('f4')
    p = np.pad(a, ((0, 0), (1, 1), (0, 0)), mode='edge')
    a = .25 * p[:, :-2] + .5 * p[:, 1:-1] + .25 * p[:, 2:]
    a = .25 * np.roll(a, 1, -1) + .5 * a + .25 * np.roll(a, -1, -1)
    a = a[:, y0] * (1 - fy) + a[:, y0 + 1] * fy
    return a[..., x0] * (1 - fx) + a[..., (x0 + 1) % 360] * fx


def row(lat):
    return int(round((90. - lat) * 2.))


def column(lon):
    return int(round((lon % 360.) * 2.)) % 720


def patch(a, i, j, h):
    return np.asarray(a[np.ix_(np.clip(np.arange(i - h, i + h + 1), 0, 360), np.arange(j - h, j + h + 1) % 720)])


def lowest(a, i, j, h):
    """Grid point of the lowest value within h points of (i, j)."""
    c = patch(a, i, j, h)
    q = np.unravel_index(int(c.argmin()), c.shape)
    return int(np.clip(i - h + q[0], 0, 360)), int((j - h + q[1]) % 720)


# ----------------------------------------------------------------------------- model

class TrackFormer14:
    def __init__(self, weights=WEIGHTS, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.device = torch.device(device)
        data = torch.load(weights, map_location='cpu', weights_only=True)
        if data.get('format') != 'trackformer-1.4':
            raise ValueError('not a TrackFormer 1.4 weight file')
        parts = data['networks']

        def build(module, name):
            module.load_state_dict(parts[name])
            return module.to(self.device).eval().requires_grad_(False)
        self.maps, self.route = build(Maps(), 'maps'), build(Route(), 'route')
        self.ground, self.rain = build(Ground(), 'ground'), build(Rain(), 'rain')
        self.steering = build(Steering(), 'steering')
        self.guess_a = [build(FirstGuess(False), f'guess_a{k}') for k in range(2)]
        self.guess_b = [build(FirstGuess(True), f'guess_b{k}') for k in range(3)]
        self.cores = []
        for k in range(3):                       # small, run on the CPU
            core = Core()
            core.load_state_dict(parts[f'core{k}'])
            self.cores.append(core.eval().requires_grad_(False))
        c = {k: v.numpy() for k, v in data['constants'].items()}
        self.settings = json.loads(data['settings'])
        self.mean, self.std = c['mean'].reshape(20, 1, 1), c['std'].reshape(20, 1, 1)
        self.normals, self.fixed_detail, self.rain_tables = c['normals'], c['fixed_detail'].astype('f4'), c['rain_tables']
        self.static = self.tensor(c['static_2p5'])[None]
        lat = np.radians(LAT)[:, None] * np.ones((1, 720))
        elevation, land = c['terrain_0p5']
        self.terrain = self.tensor(np.stack((elevation / 1000., land, np.sin(lat), np.cos(lat))))
        cells = .5 * (c['terrain_0p5'][:, 60:300] + c['terrain_0p5'][:, 61:301])
        cells = .5 * (cells + np.roll(cells, -1, 2))
        lat = np.radians(RAIN_LAT)[:, None] * np.ones((1, 720))
        self.rain_terrain = self.tensor(np.stack((cells[0] / 1000., cells[1], np.sin(lat), np.cos(lat))))
        self.rain_cos = self.tensor(np.cos(lat))
        land, tropics = self.rain_terrain[1].cpu().numpy() >= .5, (np.abs(RAIN_LAT) < 25.)[:, None] & np.ones((1, 720), bool)
        self.rain_masks = (land & tropics, land & ~tropics, ~land & tropics, ~land & ~tropics)
        gy, gx = self.tensor((60. - RAIN_LAT) / 60. - 1.), self.tensor(RAIN_LON / 180. - 1.)
        self.rain_grid = torch.stack(torch.meshgrid(gx, gy, indexing='xy'), -1)[None]
        north = east = np.arange(128)
        self.north2, self.east2 = self.tensor((64 - north) * .5), self.tensor((east - 64) * .5)
        cell = np.arange(64) + .5
        self.north, self.east = self.tensor((64 - cell * 2) / 2.), self.tensor((cell * 2 - 64) / 2.)
        fine_north, fine_east = self.tensor((32 - cell) / 2.), self.tensor((cell - 32) / 2.)
        self.taper = ((12. - torch.hypot(fine_north[:, None], fine_east[None])) / 6.).clamp(0, 1)

    def tensor(self, a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype='f4')).to(self.device)

    # ---- maps: 20 steps of six hours

    def clock(self, t):
        year, hour = 2 * math.pi * ((t % YEAR) / YEAR), 2 * math.pi * ((t % DAY) / DAY)
        return torch.tensor([math.sin(year), math.cos(year), math.sin(hour), math.cos(hour)], dtype=torch.float32,
                            device=self.device)[None, :, None, None].expand(1, 4, 73, 144)

    def sun(self, t):
        hour = 2 * math.pi * ((t % DAY) / DAY) + self.tensor(np.radians(LON))[None, None]
        year = 2 * math.pi * ((t % YEAR) / YEAR)
        parts = (torch.sin(hour), torch.cos(hour), torch.full_like(hour, math.sin(year)), torch.full_like(hour, math.cos(year)))
        return torch.cat(parts).expand(4, 361, 720)[None]

    def run_maps(self, issue, upper, surface):
        """upper: (2, 20, 181, 360) at the issue time and 6 h before; surface: the matching 0.5 degree maps
        (scaled, without sharp cyclone cores). Yields (step, 2.5 degree state, 0.5 degree fields)."""
        net = self.maps
        one = self.tensor((upper[0] - self.mean) / self.std)[None]
        now, before = (self.tensor((to_coarse(u) - self.mean) / self.std)[None] for u in upper)
        fine, fine_before = self.tensor(surface[0])[None], self.tensor(surface[1])[None]
        for k in range(STEPS):
            out, features = net.T(torch.cat((now, before, self.static, self.clock(issue + HOURS6 * k)), 1))
            guide = to_half(torch.cat((out[:, :1] * float(self.std[0, 0, 0]) / 10., net.proj(features)), 1))
            first = fine[:, :1] + guide[:, :1]
            x = torch.cat((fine, fine_before, first, guide[:, 1:], self.terrain[None], self.sun(issue + HOURS6 * (k + 1))), 1)
            x = F.pad(F.pad(x, (64, 64, 0, 0), mode='circular'), (0, 0, 8, 7), mode='replicate')
            new = torch.cat((first, fine[:, 1:]), 1) + net.H(x)[..., 8:369, 64:784]
            a, b = new[:, :, ::2, ::2], fine[:, :, ::2, ::2]
            one, state = net.native(one, now, now + out[:, :20], torch.cat((a, a - b), 1))
            before, now, fine_before, fine = now, state, fine, new
            yield k, now, fine

    # ---- routes and storm cores

    def steering_forecast(self, issue, upper):
        """Pressure and winds of GUIDE every 12 h to +120 h at 2.5 degrees, from the analyses at 0, -6 and -12 h."""
        s = [self.tensor((to_coarse(u) - self.mean) / self.std)[None] for u in upper[::-1]]
        out = []
        for k in range(STEPS):
            s.append(s[-1] + self.steering(torch.cat((s[-1], s[-2], s[-3], self.static, self.clock(issue + HOURS6 * k)), 1)))
            s = s[-3:]
            if k % 2:
                out.append(s[-1][0, GUIDE].cpu().numpy() * self.std[GUIDE] + self.mean[GUIDE])
        a = np.stack(out)
        a[:, 0] = np.rint((a[:, 0] - 1000.) * 10.) / 150.
        a[:, 1:] = np.rint(a[:, 1:] * 100.) / 1500.
        return a.astype('f4')

    @staticmethod
    def steering_box(a, lat, lon, north, east, half):
        south = 1. if lat >= 0 else -1.
        r = int(np.clip(round((90 - (lat + south * north)) / 2.5), 1, 71))
        c = int(round(((lon + east - 40) % 360) / 2.5)) % 144
        a = a[:, np.clip(r + np.arange(-half, half + 1), 0, 72)][:, :, (c + np.arange(-half, half + 1)) % 144]
        if south < 0:
            a = a[:, ::-1].copy()
            a[[2, 4, 6]] *= -1
        return a, ((90 - 2.5 * r - lat) * south, (40 + 2.5 * c - lon + 180) % 360 - 180)

    def first_guess(self, storm, issue, steering, upper, sea):
        """Daily positions +24 .. +120 h, or None when no central pressure is reported."""
        if storm.get('pressure_hpa') is None:
            return None
        lat, lon, p = storm['lat'], storm['lon'] % 360, storm['pressure_hpa']
        south = 1. if lat >= 0 else -1.
        rows = np.clip(int(round(90 - lat)) + np.arange(-30, 31, 2), 0, 180)
        cols = (int(round(lon)) + np.arange(-30, 31, 2)) % 360
        at = [FIELDS.index(f'{v}{level}') for v in 'uv' for level in (850, 700, 500, 300, 200)]
        wind = np.stack([np.rint(upper[n][at][:, rows][:, :, cols] * 100.) for n in (0, 2)])
        if south < 0:
            wind = wind[:, :, ::-1].copy()
            wind[:, 5:] *= -1
        near = np.ix_(np.clip(int(round((90 - lat) * 4)) + np.arange(-20, 21), 0, 720), (int(round(lon * 4)) + np.arange(-20, 21)) % 1440)
        pressure, warm = sea[0][near], sea[1][near]
        water = np.isfinite(warm)
        box = np.stack(((np.rint(pressure * 10.) - 10000.) / 150.,
                        np.where(water, (np.rint((np.nan_to_num(warm) - 200.) * 100.) / 100. - 100.15) / 3., 0.), water))
        if south < 0:
            box = box[:, ::-1].copy()
        move, moves = [], (storm.get('position_6h_before'), storm.get('position_12h_before'))
        for q in moves:
            move += [(lat - q[0]) * south, (lon - q[1] % 360 + 180) % 360 - 180, 1.] if q else [0.] * 3
        before = storm.get('pressure_12h_before_hpa') if moves[1] else None
        season = 2 * math.pi * ((issue + (15778476 if lat < 0 else 0)) % YEAR) / YEAR
        numbers = np.array([[abs(lat) / 30., math.sin(math.radians(lon)), math.cos(math.radians(lon)), math.sin(season), math.cos(season),
                             (p - 990.) / 20., 0. if before is None else (p - before) / 10., float(before is not None),
                             move[0] / .5, move[1] / .5, *move[2:], float(lat < 0), math.cos(math.radians(lat))]], 'f4')
        x = [self.tensor(wind.reshape(1, 20, 31, 31) / 1500.), self.tensor(box[None]), self.tensor(numbers)]
        still = self.tensor(np.stack([self.steering_box(a, lat, lon, 0., 0., 10)[0] for a in steering])[None])
        early = (sum(n(*x, still) for n in self.guess_a) / 2)[0].cpu().numpy()
        moving = [self.steering_box(a, lat, lon, *early[2 * k + 1], 10) for k, a in enumerate(steering)]
        boxes, centres = self.tensor(np.stack([m[0] for m in moving])[None]), self.tensor([[m[1] for m in moving]])
        path = (sum(n(*x, boxes, centres) for n in self.guess_b) / 3)[0].cpu().numpy()[3::4]
        return [(float(lat + south * a), float((lon + b) % 360)) for a, b in path]

    def guide(self, state):
        x = state[:, GUIDE] * self.tensor(self.std[GUIDE])[None] + self.tensor(self.mean[GUIDE])[None]
        x[:, 0] -= 1010.
        return to_half(x / 10.)[0]

    @staticmethod
    def window(lat, lon, h):
        r, c, s = row(lat), int(round(lon / .5)) % 720, 1 if lat >= 0 else -1
        return np.clip(r - s * (h - np.arange(2 * h)), 0, 360), (c + np.arange(-h, h)) % 720, 90 - .5 * r, .5 * c, s

    def cut(self, x, w, wind=False):
        rows, cols = (torch.as_tensor(v.copy(), device=self.device) for v in w[:2])
        o = x[:, rows][:, :, cols]
        if wind and w[4] < 0:                    # southern storms are mirrored
            o = o * torch.tensor([1., 1., -1., 1., -1., 1., -1.], device=self.device)[:, None, None]
        return o

    def run_route(self, storm, guides, analysis, guess):
        """guides: 7 fields at the issue time and +24 .. +120 h; analysis: issue-time pressure, (hPa - 1010) / 10."""
        net, lat, lon = self.route, storm['lat'], storm['lon'] % 360
        south = 1. if lat >= 0 else -1.
        past = []
        for key in ('position_6h_before', 'position_12h_before'):
            q = storm.get(key)
            past += [(lat - q[0]) * south / 3., ((lon - q[1] % 360 + 180) % 360 - 180) / 3., 1. / 3.] if q else [0.] * 3
        h0 = self.window(lat, lon, 32)
        core = (self.taper * (self.tensor(analysis[np.ix_(h0[0], h0[1])]) - self.cut(guides[0][:1], h0)[0]))[None, None]
        moved, route, cores = (0., 0., 0.), [], []
        for k in range(1, 6):
            f0 = self.window(lat, lon, 64)
            g0, g1 = self.cut(guides[k - 1], f0, True)[None], self.cut(guides[k], f0, True)[None]
            ground0 = self.cut(self.terrain, f0)[None]
            numbers = torch.tensor([[k / 5., 1., abs(f0[2]) / 45., moved[0] / 5., moved[1] / 5., moved[2]]
                                    + (past if k == 1 else [0.] * 6)], dtype=torch.float32, device=self.device)
            hint = torch.zeros((1, 4, 128, 128), device=self.device)      # where the first guess puts the storm
            if guess:
                a = min(max(f0[4] * (guess[k - 1][0] - f0[2]), -31.), 31.)
                b = min(max((guess[k - 1][1] - f0[3] + 180) % 360 - 180, -31.), 31.)
                hint[0, 0] = torch.exp(-((self.north2[:, None] - a) ** 2 + (self.east2[None] - b) ** 2) / 4.5)
                hint[0, 1], hint[0, 2], hint[0, 3] = a / 5., b / 5., 1.
            x = torch.cat((g0[:, :1] + F.pad(core, (32, 32, 32, 32)), g0, g1, ground0,
                           numbers[:, :, None, None].expand(-1, -1, 128, 128), hint), 1)
            p = torch.softmax(net.ah(net.A(x, stop=1))[:, 0].flatten(1), 1).view(64, 64)
            dn, de = float((p.sum(1) * self.north).sum()), float((p.sum(0) * self.east).sum())
            lat, lon = float(np.clip(f0[2] + f0[4] * dn, -88, 88)), float((f0[3] + de) % 360)
            h1 = self.window(lat, lon, 32)
            step = torch.tensor([[dn / 5., de / 5.]], dtype=torch.float32, device=self.device)
            y = torch.cat((core, g0[..., 32:96, 32:96], self.cut(guides[k], h1, True)[None], ground0[..., 32:96, 32:96],
                           self.cut(self.terrain, h1)[None],
                           torch.cat((numbers, step), 1)[:, :, None, None].expand(-1, -1, 64, 64)), 1)
            core = self.taper * (core + net.B.o(net.B(y)))
            route.append((lat, lon))
            cores.append((core[0, 0].cpu().numpy() * 10., h1))
            moved = (dn, de, 1.)
        return route, cores

    def core_correction(self, pressure, step, at, storm, issue, past_pressure, wind, temperature):
        """Ring correction (hPa) for a storm expected at `at`; pressure is the forecast map in hPa."""
        lat0, lon0, reported = storm['lat'], storm['lon'] % 360, storm.get('pressure_hpa')
        now = past_pressure[0]
        ci, cj, i0, j0 = row(at[0]), column(at[1]), row(lat0), column(lon0)
        mi, mj = lowest(pressure, ci, cj, 10)
        f = (patch(pressure, mi, mj, 16).astype('f4') - 1010.) / 10.
        ai, aj = lowest(now, i0, j0, 6)
        a = (patch(now, ai, aj, 16).astype('f4') - 1010.) / 10.
        zf, za = float(f[16, 16]), float(a[16, 16])
        lat, dj = 90. - mi * .5, ((mj - cj + 360) % 720) - 360

        def warmth(i, j):
            return float((patch(temperature, i, j, 2).mean() - 273.15 - 27.) / 3.)
        trend = []
        for n, w in ((1, 8), (2, 10), (4, 14)):
            b = past_pressure.get(n)
            if b is None:
                trend += [0., 0.]
            else:
                q = lowest(b, i0, j0, w)
                trend += [(float(b[q]) - 1010.) / 10. - za, 1.]
        season = 2 * math.pi * ((issue % 31557600) / 31557600.)
        numbers = np.array([step / 20., math.sin(math.radians(lat)), math.cos(math.radians(lat)), zf, za,
                            0. if reported is None else (reported - 1010.) / 10. - za, 0. if reported is None else 1.,
                            (mi - ci) / 10., dj / 10., 1. if lat >= 0 else -1.] + trend
                           + [warmth(ai, aj), warmth(mi, mj), math.sin(season), math.cos(season)], 'f4')
        x = torch.from_numpy((f - zf)[None, None])
        y = torch.from_numpy(np.stack((a - za, patch(wind, ai, aj, 16).astype('f4') / 20.))[None])
        rings = sum(n(x, y, torch.from_numpy(numbers)[None]) for n in self.cores)[0].numpy() / 3.
        yy, xx = np.mgrid[-16:17, -16:17].astype('f4')
        radius = np.hypot(yy * .5, xx * .5 * max(math.cos(math.radians(lat)), .2))
        drawn = np.interp(radius, np.arange(17) * .375, rings) * (radius < 6.) * 10.
        rows = np.arange(mi - 16, mi + 17)
        ok = (rows >= 0) & (rows <= 360)
        return rows[ok], np.arange(mj - 16, mj + 17) % 720, drawn[ok].astype('f4')

    # ---- ground step

    def normal(self, t):
        a = 2 * math.pi * ((t % YEAR) / YEAR)
        basis = np.array([1., math.sin(a), math.cos(a), math.sin(2 * a), math.cos(2 * a)], 'f4')
        return np.tensordot(basis, self.normals[(t % DAY) // HOURS6].astype('f4'), 1)

    def run_ground(self, issue, k, fine, state, past):
        """10 m wind (m/s) and 2 m temperature (K) at step k from the network's own fields and the last day's analyses."""
        t, lag = issue + HOURS6 * (k + 1), (4 - (k + 1) % 4) % 4
        s = past[lag]
        analysis = np.stack((s[1], s[2], s[3] - 280., (s[0] - 1010.) / 10.)).astype('f4')
        normal, scale = self.normal(t), np.array([8., 8., 5.], 'f4')[:, None, None]
        forecast = fine[1:4] * np.array([8., 8., 15.], 'f4')[:, None, None]
        hour, year = 2 * math.pi * (t % DAY) / DAY + np.radians(LON).astype('f4'), 2 * math.pi * ((t % YEAR) / YEAR)
        ones = np.ones((361, 720), 'f4')
        clock = np.stack([v * ones for v in (np.sin(hour), np.cos(hour), math.sin(year), math.cos(year), (k + 1) / 20., lag / 4.)])
        x = np.concatenate((fine, (forecast - normal) / scale, (analysis[:3] - normal) / scale, analysis[3:], clock))
        x = torch.cat((self.tensor(x)[None], self.terrain[None]), 1)
        change = self.ground(x, state)[0].cpu().numpy()
        # Keep the forecast wind near the forecast's own lows, so that storm winds are not smoothed away.
        p = fine[0] * 10. + 1010.
        depth = gaussian_filter(p, 10., mode=('nearest', 'wrap')) - p
        depth[np.abs(LAT) > 45] = 0
        keep = maximum_filter(np.clip((depth - 3.) / 2. + .5, 0, 1), size=(11, 11), mode=('nearest', 'wrap'))
        change[:2] *= (1 - gaussian_filter(keep, 2., mode=('nearest', 'wrap'))).astype('f4')
        out = forecast + change
        out[2] += 280.
        return out

    # ---- rain step

    def run_rain(self, issue, k, fine, state, before):
        end = issue + HOURS6 * (k + 1)

        def code(x):                             # the network was trained on inputs stored in these steps
            return torch.clamp(torch.round(x), -127, 127)
        f = fine[0] * torch.tensor([20., 16., 16., 30.], device=self.device)[:, None, None]
        f = .5 * (f[:, 60:300] + f[:, 61:301])
        f = code(.5 * (f + torch.roll(f, -1, 2)))
        c = torch.cat((code(state[0] * 20.) / 20., code((state[0, 19:] - before[0, 19:]) * 40.) / 40.))
        c = torch.roll(c, 16, 2)[:, 12:61]
        u, v, dy = f[1] * .5, f[2] * .5, 55597.
        vp = F.pad(v[None, None], (0, 0, 1, 1), mode='replicate')[0, 0]
        converge = -((torch.roll(u, -1, 1) - torch.roll(u, 1, 1)) / (2. * dy * self.rain_cos) + (vp[:-2] - vp[2:]) / (2. * dy)) * 2e4
        c = F.grid_sample(torch.cat((c, c[..., :1]), 2)[None], self.rain_grid, mode='bilinear', align_corners=True)[0]
        middle = ((end - 10800.) % DAY) / 3600.
        sun = (middle + self.tensor(RAIN_LON) / 15.) * (math.pi / 12.)
        year, full = end % YEAR / YEAR * 2. * math.pi, (1, 240, 720)
        extra = [torch.sin(sun)[None, None].expand(full), torch.cos(sun)[None, None].expand(full)]
        extra += [torch.full(full, v_, device=self.device) for v_ in (math.sin(year), math.cos(year), (k + 1) / 20.)]
        scaled = f / torch.tensor([20., 16., 16., 30.], device=self.device)[:, None, None]
        x = torch.cat((scaled, converge[None].clamp(-5, 5), c, self.rain_terrain, *extra))
        amount, chance = self.rain(x[None])
        amount, chance = amount[0].cpu().numpy(), chance[0].cpu().numpy()
        realistic = np.zeros_like(amount)        # the same rain areas with the spread of amounts that is observed
        for mask, (a, b) in zip(self.rain_masks, self.rain_tables[k // 4]):
            realistic[mask] = np.interp(amount[mask], a, b)
        return amount, chance, realistic

    # ---- whole forecast

    @torch.inference_mode()
    def forecast(self, inputs, storms=()):
        """inputs: see read_inputs(); storms: see read_storms(). Returns a dictionary of arrays and a list of routes."""
        issue, upper = int(inputs['issue']), np.asarray(inputs['upper'], 'f4')
        surface = {n: np.asarray(inputs['surface'][n], 'f4') for n in range(len(inputs['surface']))}
        sea = np.asarray(inputs['sea'], 'f4')
        if upper.shape != (3, 20, 181, 360) or len(surface) < 4 or surface[0].shape != (4, 361, 720) or sea.shape != (2, 721, 1440):
            raise ValueError('inputs must be upper (3, 20, 181, 360), surface (4 or 5, 4, 361, 720) and sea (2, 721, 1440)')
        if not (np.isfinite(upper).all() and all(np.isfinite(s).all() for s in surface.values())):
            raise ValueError('inputs hold missing values')
        if not (850 < upper[:, 0].min() and upper[:, 0].max() < 1130 and 850 < surface[0][0].min()):
            raise ValueError('pressure must be in hPa')
        start = [remove_cores(scale_surface(surface[n]), storms) for n in (0, 1)]
        state0 = self.tensor((to_coarse(upper[0]) - self.mean) / self.std)[None]
        guides, before = [self.guide(state0)], state0
        o = dict(pressure=[], wind=[], temperature=[], rain_expected=[], rain_chance=[], rain_realistic=[], fields=[])
        for k, state, fine in self.run_maps(issue, upper[:2], start):
            if not bool(torch.isfinite(fine).all() and torch.isfinite(state).all()):
                raise FloatingPointError('the forecast is not finite')
            f = fine[0].cpu().numpy()
            detail = np.tensordot(yearly(issue + HOURS6 * (k + 1)), self.fixed_detail[k], 1)
            o['pressure'].append(f[0] * 10. + 1010. - detail)
            ground = self.run_ground(issue, k, f, state, surface)
            o['wind'].append(ground[:2])
            o['temperature'].append(ground[2])
            amount, chance, realistic = self.run_rain(issue, k, fine, state, before)
            o['rain_expected'].append(amount)
            o['rain_chance'].append(chance)
            o['rain_realistic'].append(realistic)
            o['fields'].append(state[0].cpu().numpy() * self.std + self.mean)
            before = state
            if k % 4 == 3:
                g = self.guide(state)
                g[0] = fine[0, 0]
                guides.append(g)
        out = {k: np.stack(v).astype('f4') for k, v in o.items()}
        steering = self.steering_forecast(issue, upper) if storms else None
        guesses = [self.first_guess(s, issue, steering, upper, sea) for s in storms]
        out['pressure_daily'], routes = self.finish_storms(issue, out['pressure'][3::4], guides, surface, storms, guesses)
        return out, routes

    def finish_storms(self, issue, maps, guides, surface, storms, guesses):
        """Routes, and the daily pressure maps with the storm cores placed at the forecast positions."""
        detail = np.stack([np.tensordot(yearly(issue + DAY * (d + 1)), self.fixed_detail[4 * d + 3], 1) for d in range(5)])
        maps = maps + detail                     # the core networks read the map before the fixed detail is removed
        analysis = (surface[0][0] - 1010.) / 10.
        runs = [self.run_route(s, guides, analysis, g) for s, g in zip(storms, guesses)]
        factor, width = self.settings['core_factor'], self.settings['core_smoothing_degrees']
        for _, cores in runs:
            for d, (core, w) in enumerate(cores):
                maps[d][np.ix_(w[0], w[1])] += factor[d] * (gaussian_filter(core, width[d] / .5) if width[d] else core)
        past = {n: surface[n][0] for n in (0, 1, 2, 4) if n in surface}
        speed, change = np.hypot(surface[0][1], surface[0][2]), []
        for storm, (_, cores) in zip(storms, runs):
            for d, (_, w) in enumerate(cores):
                change.append((d, self.core_correction(maps[d], 4 * (d + 1), (w[2], w[3]), storm, issue, past, speed, surface[0][3])))
        for d, (rows, cols, c) in change:
            maps[d][np.ix_(rows, cols)] += self.settings['correction_factor'][d] * c
        maps = (maps - detail).astype('f4')
        routes = []
        for storm, (route, _) in zip(storms, runs):
            points = [dict(hour=0, lat=storm['lat'], lon=storm['lon'] % 360, pressure_hpa=storm.get('pressure_hpa'))]
            for d, (lat, lon) in enumerate(route):
                points.append(dict(hour=24 * (d + 1), lat=round(lat, 2), lon=round(lon, 2),
                                   pressure_hpa=round(float(patch(maps[d], row(lat), column(lon), 5).min()), 1)))
            routes.append(dict(id=storm.get('id'), name=storm.get('name'), points=points))
        return maps, routes


def yearly(t):
    a = 2 * np.pi * t / YEAR
    return np.array([1., np.sin(a), np.cos(a)], 'f4')


def scale_surface(s):
    return np.stack(((s[0] - 1010.) / 10., s[1] / 8., s[2] / 8., (s[3] - 280.) / 15.)).astype('f4')


def remove_cores(a, storms):
    """Takes the sharp part of each cyclone out of a starting map; the network would leave it standing at the start."""
    yy, xx = np.mgrid[-14:15, -14:15].astype('f4')
    a = a.copy()
    for s in storms:
        if abs(s['lat']) > 45:
            continue
        i, j = row(s['lat']), int(round(s['lon'] % 360 * 2))
        r = np.hypot(yy * .5, xx * .5 * max(math.cos(math.radians(s['lat'])), .3))
        w, at = np.exp(-(r / 3.) ** 4), np.ix_(np.arange(i - 14, i + 15), np.arange(j - 14, j + 15) % 720)
        for c in range(3):
            q = a[c][at]
            a[c][at] = q - w * (q - gaussian_filter(q, 4., mode='nearest'))
    return a


# ----------------------------------------------------------------------------- inputs from NOAA's public archive

ARCHIVE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
SURFACE_TAGS = (':PRMSL:mean sea level:', ':UGRD:10 m above ground:', ':VGRD:10 m above ground:', ':TMP:2 m above ground:')
SEA_TAGS = (':PRMSL:mean sea level:', ':TMP:surface:', ':LAND:surface:')
UPPER_TAGS = {'slp': ':PRMSL:mean sea level:', 't995': ':TMP:0.995 sigma level:', 'tcwv': ':PWAT:entire atmosphere'}
for _name in FIELDS:
    if _name not in UPPER_TAGS:
        UPPER_TAGS[_name] = f':{dict(t="TMP", z="HGT", u="UGRD", v="VGRD")[_name[0]]}:{_name[1:]} mb:'


def get(url, span=None):
    request = urllib.request.Request(url, headers={'Range': f'bytes={span[0]}-{span[1]}'} if span else {})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            error = e
        except OSError as e:
            error = e
        time.sleep(2 * (attempt + 1))
    raise error


def cycle_url(t):
    d = datetime.fromtimestamp(t, timezone.utc)
    return f'{ARCHIVE}/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.'


def read_grib(t, resolution, tags, pool):
    """Messages of one hour-zero file. The forecast hour in the file name is fixed to f000."""
    import eccodes
    url = cycle_url(t) + f'pgrb2.{resolution}.f000'
    index = get(url + '.idx')
    if index is None:
        raise FileNotFoundError(f'no GFS hour-zero file for {datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d %H} UTC')
    lines = index.decode().splitlines()

    def span(tag):
        i = next(n for n, line in enumerate(lines) if tag in line)
        return int(lines[i].split(':')[1]), int(lines[i + 1].split(':')[1]) - 1
    out = []
    for raw in pool.map(lambda tag: get(url, span(tag)), tags):
        g = eccodes.codes_new_from_message(raw)
        if int(eccodes.codes_get(g, 'step')) != 0:
            raise ValueError('not an hour-zero field')
        out.append(eccodes.codes_get_values(g).reshape(-1, int(eccodes.codes_get(g, 'Ni'))).astype('f4'))
        eccodes.codes_release(g)
    return out


def read_inputs(issue):
    """upper: the 20 FIELDS at 1 degree at the issue time, 6 h and 12 h before.
    sea: pressure (hPa) and sea-surface temperature (K, NaN over land) at 0.25 degree at the issue time.
    surface: pressure (hPa), 10 m wind u, v (m/s), 2 m temperature (K) at 0.5 degree, 0 / 6 / 12 / 18 / 24 h before."""
    with ThreadPoolExecutor(8) as pool:
        upper = []
        for t in (issue, issue - HOURS6, issue - 2 * HOURS6):
            a = np.stack(read_grib(t, '1p00', [UPPER_TAGS[n] for n in FIELDS], pool))
            a[0] /= 100.
            upper.append(a)
        surface = []
        for n in range(5):
            p, u, v, k = (a[::2, ::2] for a in read_grib(issue - HOURS6 * n, '0p25', SURFACE_TAGS, pool))
            surface.append(np.stack((np.rint((p / 100. - 1000.) * 20.) / 20. + 1000., np.rint(u * 100.) / 100.,
                                     np.rint(v * 100.) / 100., np.rint((k - 200.) * 100.) / 100. + 200.)))
        p, warm, land = read_grib(issue, '0p25', SEA_TAGS, pool)
    sea = np.stack((p / 100., np.where(land < .5, warm, np.nan)))
    return dict(issue=np.int64(issue), upper=np.stack(upper).astype('f4'), surface=np.stack(surface).astype('f4'), sea=sea.astype('f4'))


def read_storms(issue):
    """Storms the warning centres report for the issue time (the 'tcvitals' file NOAA stores with each cycle)."""
    def fixes(t):
        raw, out = get(cycle_url(t) + 'syndata.tcvitals.tm00'), {}
        for line in (raw or b'').decode(errors='replace').splitlines():
            f = line.split()
            if len(f) < 10 or f[3] + f[4] != f'{datetime.fromtimestamp(t, timezone.utc):%Y%m%d%H%M}':
                continue
            lat = int(f[5][:-1]) / 10 * (1 if f[5][-1] == 'N' else -1)
            lon = int(f[6][:-1]) / 10 * (1 if f[6][-1] == 'E' else -1) % 360
            pressure = float(f[9])
            out[f[1]] = dict(id=f[1], name=f[2].title(), lat=lat, lon=lon, pressure_hpa=pressure if 850 < pressure < 1030 else None)
        return out
    now, six, twelve = (fixes(issue - HOURS6 * n) for n in range(3))
    for key, storm in now.items():
        for name, old in (('position_6h_before', six), ('position_12h_before', twelve)):
            storm[name] = [old[key]['lat'], old[key]['lon']] if key in old else None
        storm['pressure_12h_before_hpa'] = twelve[key]['pressure_hpa'] if key in twelve else None
    return [s for s in now.values() if abs(s['lat']) <= 55]


def find_weights(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent / WEIGHTS
    if not path.exists():
        part = path.with_suffix('.part')
        for url in WEIGHTS_URLS:
            print('downloading', url, flush=True)
            try:
                urllib.request.urlretrieve(url, part)
                break
            except OSError as e:
                print('  failed:', e, flush=True)
        else:
            raise SystemExit(f'could not download {WEIGHTS}')
        digest = hashlib.sha256()
        with open(part, 'rb') as f:
            while block := f.read(1 << 22):
                digest.update(block)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise SystemExit(f'{part} is damaged (checksum differs)')
        part.rename(path)
    return path


# ----------------------------------------------------------------------------- command line

def main():
    p = argparse.ArgumentParser(description='TrackFormer 1.4 forecast from current weather only.')
    when = p.add_mutually_exclusive_group(required=True)
    when.add_argument('--latest', action='store_true', help='newest cycle NOAA has published')
    when.add_argument('--issue', help='issue time in UTC, for example 2026-09-07T00 (hour 00, 06, 12 or 18)')
    when.add_argument('--inputs', help='input file saved earlier with --save-inputs')
    p.add_argument('--storms', help='JSON list of storms in place of the reported ones; "none" for no storm')
    p.add_argument('--save-inputs', help='keep the downloaded analyses in this .npz file')
    p.add_argument('--weights', help=f'path of {WEIGHTS} (downloaded next to this script when missing)')
    p.add_argument('--device', choices=('cpu', 'cuda', 'mps'))
    p.add_argument('--output', default='trackformer-1.4-forecast.npz')
    a = p.parse_args()
    storms = None
    if a.inputs:
        with np.load(a.inputs) as z:
            inputs = {k: z[k] for k in ('issue', 'upper', 'surface', 'sea')}
            storms = json.loads(str(z['storms']))
        issue = int(inputs['issue'])
    else:
        if a.latest:
            now = int(time.time()) // HOURS6 * HOURS6
            issue = next((t for t in range(now, now - 2 * DAY, -HOURS6) if get(cycle_url(t) + 'pgrb2.0p25.f000.idx')), None)
            if issue is None:
                raise SystemExit('no recent GFS cycle found')
        else:
            issue = int(datetime.strptime(a.issue, '%Y-%m-%dT%H').replace(tzinfo=timezone.utc).timestamp())
            if issue % HOURS6:
                p.error('the issue hour must be 00, 06, 12 or 18')
        print(f'reading current weather for {datetime.fromtimestamp(issue, timezone.utc):%Y-%m-%d %H} UTC', flush=True)
        inputs = read_inputs(issue)
    if a.storms:
        storms = [] if a.storms == 'none' else json.loads(Path(a.storms).read_text())
    elif storms is None:
        storms = read_storms(issue)
    if a.save_inputs:
        np.savez_compressed(a.save_inputs, **inputs, storms=json.dumps(storms))
    model = TrackFormer14(find_weights(a.weights), a.device)
    began = time.time()
    out, routes = model.forecast(inputs, storms)
    hours = 6 * np.arange(1, STEPS + 1)
    output = Path(a.output)
    np.savez_compressed(output, issue=np.int64(issue), lead_hours=hours, latitude=LAT, longitude=LON, rain_latitude=RAIN_LAT,
                        rain_longitude=RAIN_LON, field_names=FIELDS, field_units=FIELD_UNITS, routes=json.dumps(routes),
                        **{k: v.astype('f4' if k in ('pressure', 'pressure_daily', 'fields') else 'f2') for k, v in out.items()})
    output.with_suffix('.routes.json').write_text(json.dumps(dict(model='TrackFormer 1.4', issue=int(issue), storms=routes), indent=1))
    print(f'forecast finished in {time.time() - began:.0f} s on {model.device}, {len(routes)} storm(s): {output}')


if __name__ == '__main__':
    main()
