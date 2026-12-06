"""TrackFormer weather 1.3.96: the FULL MODEL (30 November 2026, trained on the Mac GPU).  New identity; sealed runs are not touched.
Owner, 30 Nov 2026: "start a new full model with ground wind extend, and temp fix and be a full model to replace old (can be identical in some
parts)" ... "except rain".
One model file, four parts:
  MAPS     the 1.3.92 global stepping network (20 fields, 73 x 144, 6-hour steps to +120 h) - weights IDENTICAL and FROZEN here, because 1.3.95
           showed that training the maps on ground and storm terms costs upper-air wind and route.
  GROUND   TRAINED HERE: at every step the maps network's features are raised to 1 degree (181 x 360) and give 10 m wind (u, v) and 2 m temperature
           over the WHOLE GLOBE (the 1.3.89 wind step works only in the West Pacific).  It also reads the 1 degree wind and temperature at
           0/-6/-12/-18 h, soil water and snow at issue time, land, height and local time.  Start = the ground part of the rejected 1.3.95 run.
           Temperature fix: a CHANGE-SIZE term (the forecast 6 h and 24 h temperature change over land must be as large as the real one).
  ROUTE    the sealed 1.3.89 storm step (mean of two head sets) - identical, copied into the file after training.
  PRESSURE the sealed 1.3.74 central-pressure step - identical, copied into the file after training.
No rain part.
Training: 6,000 updates, batch 2, issues 2000-2019, peak rate 2e-4, seed 13961, FP32; only the ground part learns.
Inputs: past and current analyses only (ERA5 in training; NOAA GFS current-weather files (hour zero) in use).  No other model's forecast, no agency
storm position, nothing after the issue time.  Later analyses are used in the loss and in scoring only.
SEALED GATE (all 933 validation issues 2020-21, written before training): see plan.json beside this file.
Honest limits: one run, one seed; ground truth is ERA5 at 1 degree (a city such as Taipei keeps its ~2 K offset; 10 m wind in mountains and in
storm cores is smoother than real); route and pressure are unchanged, so In-Fa 2026 is not fixed by this model.
usage: worker.py UPDATES [run|resume|quick]"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
ROOT = Path('/Volumes/D/typhoon_predict'); DATA = Path(os.environ.get('TF_DATA', ROOT / 'data')); OUT = Path(os.environ.get('TF_OUT', ROOT / 'output/trackformer-1.3.96-full-model-mac-20261130-v1')) / 'training'; OUT.mkdir(parents=True, exist_ok=True)
UPD = int(sys.argv[1]) if len(sys.argv) > 1 else 6000; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; QUICK = MODE == 'quick'; assert MODE in ('run', 'resume', 'quick')
D = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); W = 160; NC = 20; NR = 73; WARM = 1000 if not QUICK else 1
torch.manual_seed(13961); rng = np.random.default_rng(13961); Bz = np.load(DATA / 'bundle-1395/bundle.npz'); T = Bz['T']; n = len(T); HAS = Bz['has']; mean, std = Bz['mean'].astype('f4'), Bz['std'].astype('f4')
RING = np.load(DATA / 'era5_global_2p5/fields.int16.npy', mmap_mode='r'); assert RING.shape[1:] == (20, 73, 144) and RING.shape[0] >= n
sc = np.array([.1, .01, .01, 1, .01, .01, .01, .01, .01, .01, 1, 1, 1, .01, .01, .01, .01, .01, .01, .01], 'f4'); of = np.array([0, 200, 200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 200, 200, 0], 'f4')
A_ = torch.tensor(sc / std, device=D)[None, :, None, None]; B_ = torch.tensor((of - mean) / std, device=D)[None, :, None, None]; tt = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=D)
def state(i):   # frame numbers (numpy) -> (B,20,73,144) normalised
    o = np.argsort(i); x = np.empty((len(i), NC, NR, 144), '<i2'); x[o] = RING[i[o]]; return torch.from_numpy(x).to(D).float() * A_ + B_
static = tt(Bz['static']); GA = 90 - 2.5 * np.arange(NR)[:, None] * np.ones((1, 144)); wring = tt(np.cos(np.radians(GA)).clip(.05) * np.where(GA < -20, .5, 1.))[None, None]
def clock(i):
    t = T[i]; doy = 2 * math.pi * ((t % 31556952) / 31556952); hr = 2 * math.pi * ((t % 86400) / 86400); return tt(np.stack([np.sin(doy), np.cos(doy), np.sin(hr), np.cos(hr)], 1))
# ---------------- trunk: the 1.3.92 network
class Block(nn.Module):
    def __init__(s, w, d):
        super().__init__(); s.a = nn.Conv2d(w, w, 3, padding=d, dilation=d, padding_mode='replicate'); s.b = nn.Conv2d(w, w, 3, padding=1, padding_mode='replicate'); s.n = nn.GroupNorm(8, w)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(s.n(x)))))
class StepNet(nn.Module):
    def __init__(s):
        super().__init__(); s.inp = nn.Conv2d(3 * NC + 8, W, 3, padding=1, padding_mode='replicate'); s.blocks = nn.Sequential(*[Block(W, d) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 1)]); s.out = nn.Sequential(nn.GroupNorm(8, W), nn.GELU(), nn.Conv2d(W, NC, 1))
    def forward(s, x): h = s.blocks(s.inp(x)); return s.out(h), h
net = StepNet().to(D); net.load_state_dict(torch.load(DATA / 'bundle-1395/start-1392.pt', map_location=D)); net.eval().requires_grad_(False)   # FROZEN: the maps are the 1.3.92 maps
for m in net.modules():   # every 3x3 convolution of the trunk wraps around in longitude and repeats the edge row at the poles (as 1.3.92)
    if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3): m.forward = (lambda x, m=m, d=m.dilation[0]: F.conv2d(F.pad(F.pad(x, (d, d, 0, 0), mode='circular'), (0, 0, d, d), mode='replicate'), m.weight, m.bias, 1, 0, m.dilation))
# ---------------- ground fields at 1 degree (columns from 40E, like the trunk)
ROLL = (40 + np.arange(360)) % 360; F0 = int(Bz['fine_first']); FN = int(Bz['fine_count']); WIND = np.load(DATA / 'era5_wind10m_global_1deg/uv_centi_ms.int16.npy', mmap_mode='r'); SURF = np.load(DATA / 'era5_surface_global_1deg/t2m_soil_snow.int16.npy', mmap_mode='r')
assert WIND.shape == (FN, 2, 181, 360) and SURF.shape == (FN, 3, 181, 360)
def fine(i, land_state=False):   # frames -> (n,3,181,360): u, v in 5 m/s, temperature as (deg C - 10) / 15   [+ soil water 0..1, snow]
    r = np.asarray(i) - F0; assert r.min() >= 0 and r.max() < FN; o = np.argsort(r); w = np.empty((len(r), 2, 181, 360), '<i2'); s = np.empty((len(r), 3, 181, 360), '<i2'); w[o] = WIND[r[o]]; s[o] = SURF[r[o]]
    w = torch.from_numpy(w[..., ROLL]).to(D).float() / 500; s = torch.from_numpy(s[..., ROLL]).to(D).float(); a = torch.cat((w, (s[:, :1] / 100 - 10) / 15), 1)
    return torch.cat((a, s[:, 1:2] / 10000, torch.tanh(s[:, 2:3] / 200)), 1) if land_state else a
fstatic = tt(Bz['fstatic']); LAND = (fstatic[1] > .5).float(); FLAT = 90 - np.arange(181.); wf = tt(np.cos(np.radians(FLAT)).clip(.02))[:, None] * torch.ones(1, 360, device=D); wl = wf * LAND; FLON = tt(40. + np.arange(360))
def up(x): x = torch.cat((x, x[..., :1]), -1); return F.interpolate(x, size=(181, 361), mode='bilinear', align_corners=True)[..., :360]
class CConv(nn.Conv2d):
    def forward(s, x): return F.conv2d(F.pad(F.pad(x, (1, 1, 0, 0), mode='circular'), (0, 0, 1, 1), mode='replicate'), s.weight, s.bias)
class FBlock(nn.Module):
    def __init__(s, w): super().__init__(); s.n = nn.GroupNorm(8, w); s.a = CConv(w, w, 3); s.b = CConv(w, w, 3)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(s.n(x)))))
class Surface(nn.Module):
    def __init__(s):
        super().__init__(); s.proj = nn.Conv2d(W, 48, 1); s.inp = CConv(48 + 5 + 14 + 3 + 7, 96, 3); s.b1 = FBlock(96); s.b2 = FBlock(96); s.out = nn.Sequential(nn.GroupNorm(8, 96), nn.GELU(), nn.Conv2d(96, 3, 1)); nn.init.zeros_(s.out[2].weight); nn.init.zeros_(s.out[2].bias)
    def forward(s, h, st, hist, clk):   # trunk features, new state, issue-time ground history (B,17,181,360), clock (B,7,181,360) -> (B,3,181,360)
        o = s.out(s.b2(s.b1(s.inp(torch.cat((up(s.proj(h)), up(st[:, [0, 1, 2, 4, 5]]), hist, clk), 1))))); base = (up(st[:, 1:2]) * float(std[1]) + float(mean[1]) - 283.15) / 15
        return torch.cat((o[:, :2], base + o[:, 2:] / 3), 1)
def history(i): return torch.cat([fine(i - k, land_state=(k == 0)) for k in range(4)] + [fstatic[None].expand(len(i), -1, -1, -1)], 1)   # 5 + 3 + 3 + 3 + 3 = 17
def fclock(i, lead):   # local solar time at the valid time and at issue, season, lead
    t = tt(T[i].astype('f8') % 86400 / 3600)[:, None]; h0 = (t + FLON[None] / 15) * (2 * math.pi / 24); h = h0 + (lead + 1) * math.pi / 2; c = clock(i)
    a = torch.stack((h.sin(), h.cos(), h0.sin(), h0.cos()), 1)[:, :, None, :].expand(-1, -1, 181, -1); b = torch.cat((c[:, :2], torch.full((len(i), 1), (lead + 1) / 20, device=D)), 1)[:, :, None, None].expand(-1, -1, 181, 360)
    return torch.cat((a, b), 1)
dec = Surface().to(D); _c95 = ROOT / 'output/trackformer-1.3.95-one-model-colab-20261129-v1/training/one-model.pt'; dec.load_state_dict(torch.load(_c95, map_location=D)['surface'])
wch = None
def rms(a, w): return ((a.square() * w).sum((-2, -1)) / w.sum() + 1e-6).sqrt()
def forecast(i, K, pre=0):
    """i numpy frame numbers.  Returns maps (B,K,20,73,144) for leads pre..pre+K-1 (no gradient) and ground fields (B,K,3,181,360)."""
    S = [state(i - 2), state(i - 1), state(i)]; B = len(i); hist = history(i); maps, grounds = [], []
    for k in range(pre + K):
        with torch.no_grad(): d, h = net(torch.cat((S[-1], S[-2], S[-3], static[None].expand(B, -1, -1, -1), clock(i + k)[:, :, None, None].expand(-1, -1, NR, 144)), 1)); new = S[-1] + d
        S = [S[-2], S[-1], new]
        if k >= pre: maps.append(new); grounds.append(dec(h, new, hist, fclock(i, k)))
    return torch.stack(maps, 1), torch.stack(grounds, 1)
pick = (3, 7, 11, 15, 19); BOXR, BOXC = slice(30, 91), slice(60, 141)   # 60N..0, 100E..180E on the 1 degree grid
LANDF = wl; SEAF = wf * (1 - LAND)
def score(val):
    dec.eval(); z = lambda *s: torch.zeros(*s, dtype=torch.float64); wr = z(20, 3); m = 0; tl = z(20); tb = z(20); tp = z(20); wv = z(20); wp = z(20); wvl = z(20); wvs = z(20); ch = z(2, 2); ws = tt(std[4:10])[None, None, :, None, None]; wb = wl[BOXR, BOXC]; c = lambda a: a.cpu().double()
    with torch.inference_mode():
        for b in range(0, len(val), 2):
            i = val[b:b + 2]; B = len(i); p, g = forecast(i, 20); y = torch.stack([state(i + k + 1) for k in range(20)], 1); yg = torch.stack([fine(i + k + 1) for k in range(20)], 1); g0 = fine(i)[:, None]; m += B
            wr += c(((p - y)[:, :, 4:10, 12:37, 24:57] * ws).square().reshape(B, 20, 3, 2, 25, 33).sum(3).mean((3, 4)).sum(0))
            et = ((g - yg)[:, :, 2] * 15).square(); tl += c((et * wl).sum((0, 2, 3)) / wl.sum()); tb += c((et[..., BOXR, BOXC] * wb).sum((0, 2, 3)) / wb.sum()); tp += c(((((g0 - yg)[:, :, 2] * 15).square())[..., BOXR, BOXC] * wb).sum((0, 2, 3)) / wb.sum())
            ew = ((g - yg)[:, :, :2] * 5).square().sum(2); wv += c((ew * wf).sum((0, 2, 3)) / wf.sum()); wvl += c((ew * LANDF).sum((0, 2, 3)) / LANDF.sum()); wvs += c((ew * SEAF).sum((0, 2, 3)) / SEAF.sum()); wp += c((((g0 - yg)[:, :, :2] * 5).square().sum(2) * wf).sum((0, 2, 3)) / wf.sum())
            for q, lag in enumerate((1, 4)): ch[q, 0] += c(((g[:, lag:, 2] - g[:, :-lag, 2])[..., BOXR, BOXC].square() * wb).sum()); ch[q, 1] += c(((yg[:, lag:, 2] - yg[:, :-lag, 2])[..., BOXR, BOXC].square() * wb).sum())
    dec.train(); f = lambda a, nd=2: [round(float(a[l]), nd) for l in pick]; wr = (wr / m).sqrt()
    return dict(leads=[f'+{6 * (l + 1)}h' for l in pick], box_500hPa_wind_rmse_m_per_s=f(wr[:, 1]), land_temperature_rmse_K_box=f((tb / m).sqrt()), land_temperature_rmse_K_box_persistence=f((tp / m).sqrt()), land_temperature_rmse_K_globe=f((tl / m).sqrt()),
                wind10m_vector_rmse_globe=f((wv / m).sqrt()), wind10m_vector_rmse_land=f((wvl / m).sqrt()), wind10m_vector_rmse_sea=f((wvs / m).sqrt()), wind10m_vector_rmse_globe_persistence=f((wp / m).sqrt()),
                temperature_change_size_box_land=dict(six_hour=round(float((ch[0, 0] / ch[0, 1]).sqrt()), 3), day=round(float((ch[1, 0] / ch[1, 1]).sqrt()), 3)), validation_issues=int(m))
tr = Bz['train']; tr = tr[(tr >= F0 + 3) & (tr + 21 < n)]; tr = tr[np.all([HAS[tr + j] for j in range(-3, 22)], 0)]; VALF = Bz['valf']; assert HAS[VALF.min() - 3:VALF.max() + 21].all() and VALF.min() >= F0 + 3
new = list(dec.parameters()); opt = torch.optim.AdamW(new, lr=2e-4, weight_decay=.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=UPD, pct_start=.05)
u0 = 0; run = 0.; CK = OUT / 'state.pt'; log = open(OUT / ('quick.jsonl' if QUICK else 'progress.jsonl'), 'a'); nets = dict(surface=dec)
def save(u): torch.save(dict(update=u, run=run, rng=rng.bit_generator.state, opt=opt.state_dict(), sched=sched.state_dict(), **{k: v.state_dict() for k, v in nets.items()}), str(CK) + '.tmp'); os.replace(str(CK) + '.tmp', CK)
if MODE == 'resume':
    c = torch.load(CK, map_location=D, weights_only=False); [v.load_state_dict(c[k]) for k, v in nets.items()]; opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched']); rng.bit_generator.state = c['rng']; u0 = c['update']; run = c['run']; print('resumed at update', u0, flush=True)
else:
    assert QUICK or not (OUT / 'progress.jsonl').stat().st_size, 'this run folder already has a training log: use resume, or a new run folder'
    r = dict(updates=0, note='frozen 1.3.92 maps; ground part as left by the 1.3.95 run', **score(VALF[::6] if not QUICK else VALF[:2])); log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
    assert QUICK or abs(r['box_500hPa_wind_rmse_m_per_s'][4] - 6.87) < .08, 'maps are not the 1.3.92 maps'
print('device', D, 'parameters', {k: sum(p.numel() for p in v.parameters()) for k, v in nets.items()}, 'train issues', len(tr), 'updates', UPD, flush=True); t0 = time.time()
for u in range(u0, UPD):
    K = 6 if not QUICK else 5; pre = int(rng.choice((0, 0, 2, 4, 6, 8, 10, 12, 14))) if not QUICK else 1; i = np.sort(rng.choice(tr, 2, replace=False))
    _, G_ = forecast(i, K, pre); YG = torch.stack([fine(i + pre + k + 1) for k in range(K)], 1)
    eg = G_ - YG; lg = ((eg[:, :, :2].square().sum(2) * wf).sum() / wf.sum() + (eg[:, :, 2].square() * 9 * (wf + wl)).sum() / (wf + wl).sum()) / (2 * K)          # wind in 5 m/s, temperature in 5 K, land counted twice
    lc = 0.
    for lag in (1, 4):   # size of the 6 h and 24 h temperature change over land
        a = (G_[:, lag:, 2] - G_[:, :-lag, 2]) * 3; b = (YG[:, lag:, 2] - YG[:, :-lag, 2]) * 3; lc = lc + (rms(a, wl) - rms(b, wl)).square().mean() + .5 * ((a - b).square() * wl).sum() / (wl.sum() * a.shape[0] * a.shape[1])
    l = lg + .5 * lc
    if not bool(torch.isfinite(l)): raise FloatingPointError('non-finite loss')
    opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(new, 1.0); opt.step(); sched.step(); run = .98 * run + .02 * float(l.detach()) if u else float(l.detach())
    if (u + 1) % (100 if not QUICK else 1) == 0: print(u + 1, 'loss', round(run, 4), 'ground', round(float(lg), 4), 'change', round(float(lc), 4), f'{time.time() - t0:.0f}s', flush=True)
    if QUICK: continue
    if (u + 1) % 250 == 0: save(u + 1)
    if (u + 1) % 1000 == 0 and u + 1 < UPD: r = dict(updates=u + 1, seconds=round(time.time() - t0), **score(VALF[::6])); log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
if not QUICK:
    save(UPD); r = dict(updates=UPD, seconds=round(time.time() - t0), **score(VALF)); log.write(json.dumps(r) + '\n'); log.flush()
    G8 = json.loads((Path(__file__).parent / 'plan.json').read_text())['gate']; tb_ = r['land_temperature_rmse_K_box']; wv_ = r['wind10m_vector_rmse_globe']; c = r['temperature_change_size_box_land']['day']; J = (0, 2, 4)
    checks = dict(maps_unchanged=abs(r['box_500hPa_wind_rmse_m_per_s'][4] - 6.88) < .02, temperature=all(tb_[j] <= G8['box_land_temperature_max_K'][q] for q, j in enumerate(J)), ground_wind=all(wv_[j] <= G8['global_10m_wind_max_m_per_s'][q] for q, j in enumerate(J)), change=c >= G8['day_change_size_min'])
    ok = bool(all(checks.values()))
    if ok:   # ONE FILE: maps + ground (this run) + the sealed route heads and pressure step, copied unchanged
        full = dict(maps=net.state_dict(), ground=dec.state_dict(), route_heads_1389={k: torch.load(ROOT / v, map_location='cpu', weights_only=False) for k, v in json.loads((Path(__file__).parent / 'plan.json').read_text())['identical_parts']['route_files'].items()}, pressure_step_1374={p.name: torch.load(p, map_location='cpu', weights_only=False) for p in sorted((ROOT / json.loads((Path(__file__).parent / 'plan.json').read_text())['identical_parts']['pressure_folder']).glob('*.pt'))})
        torch.save(full, OUT.parent / 'full-model-1.3.96.pt')
    (OUT.parent / 'verdict.json').write_text(json.dumps(dict(model='1.3.96 full model (1.3.92 maps + new global ground wind and temperature + sealed 1.3.89 route step + sealed 1.3.74 pressure step; no rain)', gate=G8, checks={k: bool(v) for k, v in checks.items()}, passed=ok, final=r, note=__doc__), indent=1))
    print(json.dumps(r)); print('GATE', 'PASSED' if ok else 'FAILED', checks, flush=True)
