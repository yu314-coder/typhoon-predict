"""Rain V58: fine issue-time inputs, recent satellite rain, and sharp 0.25 degree rain MEMBERS.  Research note section 39.
Why: V57's maps are a smooth average - about 2 small rain areas per map against 58 observed - and the 2.5 degree weather input keeps
only half of the rain detail (0.5 degree cells keep 90%).  Random texture restores the look but lowers the scores, so V58 adds information:
  1. FINE INPUTS AT THE ISSUE TIME (0.25 degree ERA5 analyses, valid at the issue time only): sea-level pressure, 2 m temperature and
     dew point, total column water vapour, 10 m wind and its convergence, CAPE (a diagnostic of the analysed profile); fine land and height;
  2. RECENT RAIN OBSERVED BY SATELLITE: the six hours ending at the issue time and the six hours before (CMORPH, an observation, not a
     forecast; user approved 20 November 2026).  Dropped at random for 30% of training starts so the model also works without it
     (live use before a near-real-time source is wired in);
  3. the V57 network (pinned epoch 2) is the starting point: the fine inputs enter through a gate that starts at zero, so training starts
     exactly at V57 epoch 2; its outputs (heavy-rain chances, chances of 1/5/10/25 mm, expected rain on 0.5 degree cells) are kept;
  4. NEW OUTPUT: rain MEMBERS on 0.25 degree cells (240x320).  A small decoder reads the network's features, the fine inputs and random
     noise at three scales and draws one possible rain map per noise draw.  Trained with the fair two-member CRPS on rain and on its
     square root, on 1, 2, 4 and 8 cell averages, against 0.25 degree CMORPH labels: members are rewarded for being as sharp as the
     observation and punished for being wrong, so they are neither blurred nor random.
Inputs: the frozen 1.3.55 parent forecast, the analyses and satellite rain listed above (all valid at or before the issue time),
geography, calendar.  No forecast of any other model, no best-track data.  CMORPH after the issue time is label and score only.
The exact place of a small shower in one member is one possible outcome; the chance maps say how likely rain is.
FP32 MPS.  One run per sealed folder; never resumed.   commands: qualify | seal | run --manifest-sha256 PIN   (all with --output RUN_DIR)
The Rain class, parent_inputs and RainHead below are the V57 code unchanged.
"""
import argparse, datetime, hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
ap = argparse.ArgumentParser(); ap.add_argument('command'); ap.add_argument('--output', required=True); ap.add_argument('--manifest-sha256', default='')
ARGS = ap.parse_args(); OUT = Path(ARGS.output).resolve(); PLAN = json.loads((OUT / 'plan.json').read_text()); ROOT = Path(PLAN['project_root']); PARENT = ROOT / PLAN['parent_run']
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
assert sha(PARENT / 'code-v1/worker.py') == PLAN['parent_worker_sha256']
_argv = sys.argv; sys.argv = ['worker.py', 'run', '--output', str(PARENT)]; sys.path.insert(0, str(PARENT / 'code-v1')); import worker as Wk; sys.argv = _argv  # noqa: E402  the sealed 1.3.55 parent code, pinned
D = Wk.DEV; CUTS = (.05, .1, .15, .2, .3, .5); NOUT = 7; NIN = 33; NFINE = 14
def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def say(event, **v): print(json.dumps(dict(event=event, updated_utc=stamp(), **v), allow_nan=False), flush=True)
def save_json(p, d):
    t = Path(str(p) + '.tmp'); t.write_text(json.dumps(d, indent=1, allow_nan=False)); os.replace(t, p)


class Rain:
    """Labels, splits, static maps."""
    def __init__(self, data):
        assert sha(ROOT / PLAN['labels']) == PLAN['labels_sha256']; Z = np.load(ROOT / PLAN['labels']); n = len(data.T)
        self.mean = torch.from_numpy(Z['mean_mm']); self.h50 = torch.from_numpy(Z['heavy50']); self.h100 = torch.from_numpy(Z['heavy100']); self.ok = torch.from_numpy(Z['valid'])
        row = np.full(n + 21, -1, 'i8')
        for k, t in enumerate(Z['end_seconds']):
            if int(t) in data.idx: row[data.idx[int(t)]] = k
        self.row = row; S = np.load(OUT / 'splits.npz'); assert sha(OUT / 'splits.npz') == PLAN['splits_sha256']; self.train, self.val, self.dev = S['train'], S['validation'], S['development']
        for s in (self.train, self.val, self.dev): assert (row[s[:, None] + np.arange(1, 21)[None]] >= 0).all() and (data.frow[s] >= 0).all()
        tr_rows = np.unique(row[self.train[:, None] + np.arange(1, 21)[None]]); okf = self.ok[tr_rows].float()
        self.cm = (self.mean[tr_rows].float() * okf).sum(0) / okf.sum(0).clamp_min(1); self.cf = (self.h50[tr_rows].float() * okf).sum(0) / okf.sum(0).clamp_min(1); self.base = float((self.h50[tr_rows].float() * okf).sum() / okf.sum())
        G = np.load(ROOT / Wk.PLAN['geography']); la = 59.75 - .5 * np.arange(120); lo = 100.25 + .5 * np.arange(160); gi = [int(np.argmin(abs(G['latitude'] - a))) for a in la]; gj = [int(np.argmin(abs(G['longitude'] - a))) for a in lo]
        LA, LO = np.meshgrid(la, lo, indexing='ij'); land = G['land_fraction'][np.ix_(gi, gj)]
        self.static = torch.tensor(np.stack([land, G['elevation_m'][np.ix_(gi, gj)] / 2000, LA / 60, (LO - 140) / 40, self.cm.numpy() / 5, self.cf.numpy() * 20]), dtype=torch.float32, device=D)
        self.LA = torch.tensor(LA, dtype=torch.float32, device=D); self.LO = torch.tensor(LO, dtype=torch.float32, device=D)
        self.taiwan = torch.tensor((LA >= 21.5) & (LA <= 25.5) & (LO >= 119.5) & (LO <= 122.5) & (land > .5)); self.month = np.array([datetime.datetime.fromtimestamp(int(t), datetime.timezone.utc).month for t in data.T])

    def targets(self, ii, ks):   # ii (B,) numpy frames, ks (B,L) numpy leads 0..19 -> label tensors (B*L,120,160) on the device
        r = torch.from_numpy(self.row[ii[:, None] + ks + 1].reshape(-1)); m = self.mean[r].float().to(D); return m, self.h50[r].to(D), self.h100[r].to(D), self.ok[r].to(D)


@torch.no_grad()
def parent_inputs(data, rain, env, cores, ii, ks):
    """Run the frozen parent for issue frames ii (B,) and build the rain-head input for leads ks (B,L): (B*L,33,120,160)."""
    it = torch.from_numpy(ii).to(D); kt = torch.from_numpy(ks).to(D); B, L = ks.shape; x, cl = data.inputs(it); out, h, wd = env(x, True); PB, WC = Wk.committee(data, it, out, wd); wd = torch.cat((WC, wd[:, 40:]), 1)   # committee pressure and temperature
    off, dep, logit, rec, live = cores(h, out, data.Xn[it], data.patch_source(it), data.cand[it], data.motion[it], data.nback[it], cl, data.fine_patches(it, data.cand[it]))
    iss = torch.cat((data.big[it][:, None], data.bigT[it][:, None], data.up[it.cpu()].to(D).float()), 1)[:, :, 12:37, 24:57]          # (B,10,25,33) issue analysis, normalised
    Fa = torch.cat((iss[:, :, None], iss[:, :, None] + wd.reshape(B, 10, 20, 37, 81)[:, :, :, 12:37, 24:57]), 2).transpose(1, 2)   # (B,21,10,25,33): 0 = issue, k+1 = lead k
    b = torch.arange(B, device=D)[:, None]; f = torch.cat((Fa[b, kt + 1], Fa[b, kt]), 2).flatten(0, 1)                               # (B*L,20,25,33)
    f = F.interpolate(f, size=(120, 160), mode='bilinear', align_corners=True)
    cand = data.cand[it]; lat0, lon0 = cand[..., 0], cand[..., 1]; cos0 = torch.deg2rad(lat0).cos().clamp_min(.2); prob = torch.sigmoid(logit) * data.cvalid[it]
    kk = kt[:, None].expand(-1, cand.shape[1], -1); g = lambda a: a.gather(2, kk)                                                     # (B,K,L)
    lat = lat0[..., None] + g(off[..., 1]) / 111.2; lon = lon0[..., None] + g(off[..., 0]) / (111.2 * cos0[..., None]); w = prob[..., None] * torch.sigmoid(g(live)); dp = g(dep)
    r2 = ((rain.LA - lat[..., None, None]) * 111.2).square() + ((rain.LO - lon[..., None, None]) * 111.2 * torch.deg2rad(lat).cos()[..., None, None]).square()          # (B,K,L,120,160)
    core = (w[..., None, None] * dp[..., None, None] / 20 * torch.exp(-r2 / (2 * 150. ** 2))).sum(1); disc = (w[..., None, None] * torch.exp(-r2 / (2 * 400. ** 2))).sum(1)   # (B,L,120,160)
    mo = rain.month[ii]; m = torch.tensor(np.stack([np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)], 1), dtype=torch.float32, device=D)[:, None].expand(-1, L, -1).reshape(B * L, 2)
    hr = 2 * np.pi * (((data.T[ii][:, None] + 21600 * (ks + 1)) % 86400) / 86400.); hd = torch.tensor(np.stack([np.sin(hr), np.cos(hr)], -1), dtype=torch.float32, device=D).reshape(B * L, 2)   # UTC hour of the end of each rain interval
    return torch.cat((f, core.reshape(B * L, 1, 120, 160), disc.reshape(B * L, 1, 120, 160), rain.static[None].expand(B * L, -1, -1, -1), m[:, :, None, None].expand(-1, -1, 120, 160), hd[:, :, None, None].expand(-1, -1, 120, 160), (kt.reshape(-1).float() / 20)[:, None, None, None].expand(-1, 1, 120, 160)), 1)


class Blk(nn.Module):
    def __init__(s, w): super().__init__(); s.a = nn.Conv2d(w, w, 3, padding=1); s.b = nn.Conv2d(w, w, 3, padding=1); s.n = nn.GroupNorm(8, w)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(s.n(x)))))


class RainHead(nn.Module):
    def __init__(s, base):
        super().__init__(); s.i = nn.Conv2d(NIN, 64, 3, padding=1); s.e1 = nn.Sequential(Blk(64), Blk(64)); s.d1 = nn.Conv2d(64, 96, 3, stride=2, padding=1); s.e2 = nn.Sequential(Blk(96), Blk(96)); s.d2 = nn.Conv2d(96, 160, 3, stride=2, padding=1)
        s.e3 = nn.Sequential(Blk(160), Blk(160), Blk(160)); s.u2 = nn.Conv2d(160 + 96, 96, 3, padding=1); s.u1 = nn.Conv2d(96 + 64, 64, 3, padding=1); s.o = nn.Sequential(Blk(64), nn.Conv2d(64, NOUT, 1))
        with torch.no_grad(): s.o[-1].bias.copy_(torch.tensor([float(np.log(base / (1 - base))), float(np.log(base / 6)), 0., -1.5, -2.5, -4., 0.]))
    def forward(s, x):
        a = s.e1(s.i(x)); b = s.e2(s.d1(a)); c = s.e3(s.d2(b)); b = F.gelu(s.u2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode='bilinear'), b), 1))); a = F.gelu(s.u1(torch.cat((F.interpolate(b, size=a.shape[-2:], mode='bilinear'), a), 1))); return s.o(a)


LW = torch.tensor([20., 20., 1., 1., 2., 4.]); TH = (1., 5., 10., 25.)


class Fine:
    """Fine issue-time analyses, recent satellite rain and the 0.25 degree labels."""
    def __init__(s, data, rain):
        d = ROOT / PLAN['fine_inputs_dir']; fr = np.load(d / 'frames.npy'); n = len(data.T); s.row = np.full(n, -1, 'i8'); s.row[fr] = np.arange(len(fr)); assert json.loads((d / 'receipt.json').read_text())['sha256'] == PLAN['fine_inputs_sha256']
        s.v = {k: np.load(d / f'{k}.int16.npy', mmap_mode='r') for k in ('tcwv', 'u10', 'v10', 'd2m', 'cape')}; assert all(a.shape == (len(fr), 241, 321) for a in s.v.values())
        t = ROOT / PLAN['fine_t2m_dir']; assert json.loads((t / 'receipt.json').read_text())['sha256'] == PLAN['fine_t2m_sha256']; s.t2m = np.load(t / 't2m_centi_degC.int16.npy', mmap_mode='r'); assert s.t2m.shape[1:] == (241, 321) and np.array_equal(np.load(t / 'frames.npy')[:n], np.arange(n))
        for sp in (rain.train, rain.val, rain.dev): assert (s.row[sp] >= 0).all()
        q = ROOT / PLAN['quarter_labels_dir']; assert json.loads((q / 'receipt.json').read_text())['sha256'] == PLAN['quarter_labels_sha256']; s.qm = np.load(q / 'mean_mm.f16.npy', mmap_mode='r'); s.qv = np.load(q / 'valid.npy', mmap_mode='r')
        assert np.array_equal(np.load(q / 'end_seconds.npy'), np.load(ROOT / PLAN['labels'])['end_seconds']) and s.qm.shape[1:] == (240, 320)
        G = np.load(ROOT / Wk.PLAN['geography']); assert G['latitude'][120] == 60. and G['longitude'][400] == 100.; s.geo = torch.tensor(np.stack([s.cells(G['land_fraction'][120:361, 400:721]), s.cells(G['elevation_m'][120:361, 400:721]) / 2000]), dtype=torch.float32, device=D)
        s.dx = (27800. * np.cos(np.radians(60 - .25 * np.arange(241))).clip(.05))[:, None].astype('f4')   # metres per 0.25 degree of longitude

    @staticmethod
    def cells(a): a = np.asarray(a, 'f4'); return (a[..., :-1, :-1] + a[..., 1:, :-1] + a[..., :-1, 1:] + a[..., 1:, 1:]) / 4   # 241x321 nodes -> 240x320 cell centres

    def static(s, data, ii):   # (B,11,240,320): fine analyses at the issue time + fine geography
        r = s.row[ii]; g = lambda k: np.stack([np.asarray(s.v[k][j], 'f4') for j in r]) / 100.; slp = data.fine[data.frow[torch.from_numpy(ii)]].numpy().astype('f4') / 10.; t2 = np.stack([np.asarray(s.t2m[j], 'f4') for j in ii]) / 100.
        u, v, d2, tc, ca = g('u10'), g('v10'), g('d2m'), g('tcwv'), g('cape'); conv = -(np.gradient(u, axis=2) / s.dx + np.gradient(-v, axis=1) / 27800.) * 1e5   # rows run north to south, so d/dy = -d/drow
        f = np.stack([(slp - 1010.) / 10., t2 / 15., d2 / 15., (t2 - d2) / 10., tc / 30. - 1., u / 8., v / 8., conv / 3., ca / 30.], 1); return torch.cat((torch.from_numpy(s.cells(f)).to(D), s.geo[None].expand(len(ii), -1, -1, -1)), 1)

    def recent(s, rain, ii, keep):   # (B,3,240,320): satellite rain of the six hours ending at the issue time and of the six hours before, and how much of it exists
        out = np.zeros((len(ii), 3, 240, 320), 'f4')
        for b, i in enumerate(ii):
            if not keep[b]: continue
            for c, j in enumerate((int(rain.row[i]), int(rain.row[i - 1]))):
                if j >= 0: v = np.asarray(s.qv[j]); out[b, c] = np.sqrt(np.asarray(s.qm[j], 'f4') * v) / 3.; out[b, 2] += .5 * v
        return torch.from_numpy(out).to(D)

    def inputs(s, data, rain, ii, keep):   # (B,14,240,320): one set per start, shared by its leads (the lead is known to the network from its other inputs)
        return torch.cat((s.static(data, ii), s.recent(rain, ii, keep)), 1)

    def targets(s, rain, ii, ks, sel=None):   # 0.25 degree labels (B*L,240,320) mm and validity; sel = which of the B*L maps
        r = rain.row[ii[:, None] + ks + 1].reshape(-1); r = r if sel is None else r[sel]; assert (r >= 0).all(); return torch.from_numpy(np.stack([np.asarray(s.qm[j], 'f4') for j in r])).to(D), torch.from_numpy(np.stack([np.asarray(s.qv[j]) for j in r])).to(D)


class V58(nn.Module):
    def __init__(s, base):
        super().__init__(); s.trunk = RainHead(base); s.fe = nn.Sequential(nn.Conv2d(NFINE, 32, 3, padding=1), nn.GELU(), Blk(32)); s.fd = nn.Conv2d(32, 64, 3, stride=2, padding=1); s.gate = nn.Conv2d(64, 64, 1)
        s.m1 = nn.Conv2d(64 + 12, 64, 3, padding=1); s.mb1 = Blk(64); s.m2 = nn.Conv2d(64 + 32 + 4, 32, 3, padding=1); s.mb2 = Blk(32); s.mo = nn.Conv2d(32, 1, 1)
        with torch.no_grad(): s.gate.weight.zero_(); s.gate.bias.zero_(); s.mo.bias.fill_(-2.)
    def forward(s, x, fine, members=2, gen=None, sel=None):
        """x (B*L,33,120,160) lead inputs; fine (B,14,240,320) one per start; sel = indices of the B*L maps to draw members for (all if None)."""
        t = s.trunk; N = len(x); L = N // len(fine); ff = s.fe(fine); a = t.e1(t.i(x) + s.gate(F.gelu(s.fd(ff))).repeat_interleave(L, 0)); b = t.e2(t.d1(a)); c = t.e3(t.d2(b)); b = F.gelu(t.u2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode='bilinear'), b), 1))); a = F.gelu(t.u1(torch.cat((F.interpolate(b, size=a.shape[-2:], mode='bilinear'), a), 1)))
        o = t.o(a); sel = torch.arange(N, device=x.device) if sel is None else sel; rn = (lambda *sh: torch.randn(*sh, device=x.device)) if gen is None else (lambda *sh: torch.randn(*sh, generator=gen).to(x.device)); mem = []
        for _ in range(members):   # noise at three scales: about 4 degrees, 0.5 degree, 0.25 degree; ten maps at a time (memory)
            out = []
            for q in sel.split(10):
                n = len(q); z = torch.cat((F.interpolate(rn(n, 4, 15, 20), size=(120, 160), mode='bilinear'), rn(n, 8, 120, 160)), 1); h = s.mb1(F.gelu(s.m1(torch.cat((a[q], z), 1))))
                h = s.mb2(F.gelu(s.m2(torch.cat((F.interpolate(h, size=(240, 320), mode='bilinear'), ff[q // L], rn(n, 4, 240, 320)), 1)))); out.append(F.softplus(s.mo(h)[:, 0]) * 5)
            mem.append(torch.cat(out))
        return o, torch.stack(mem)   # o (N,7,120,160) as V57; members (M,len(sel),240,320) in mm per six hours


def loss_fn(o, mean, h50, h100, ok):   # the V57 loss on the 0.5 degree outputs
    m = ok.float(); n = m.sum().clamp_min(1); y = torch.stack([h50.float(), h100.float()] + [(mean >= t).float() for t in TH], 1)
    bce = (F.binary_cross_entropy_with_logits(o[:, :6], y, reduction='none') * m[:, None]).sum((0, 2, 3)) / n
    amt = ((F.softplus(o[:, 6]) - mean / 5).square() * m).sum() / n
    return (bce * LW.to(o.device)).sum() + float(PLAN['amount_weight']) * amt, dict(heavy50=float(bce[0].detach()), heavy100=float(bce[1].detach()), amount=float(amt.detach()))


def member_loss(mem, y, ok):
    """Fair two-member CRPS of the rain members against the 0.25 degree label, on rain / 5 and on its square root, on 1, 2, 4, 8 cell means."""
    assert mem.shape[0] == 2; tot = 0.; okf = ok.float()[:, None]
    for tr in (lambda a: a / 5., lambda a: (a + .01).sqrt()):
        a1, a2, b = tr(mem[0])[:, None], tr(mem[1])[:, None], tr(y)[:, None]
        for sc in (1, 2, 4, 8):
            if sc > 1: p1, p2, pb, w = F.avg_pool2d(a1, sc), F.avg_pool2d(a2, sc), F.avg_pool2d(b, sc), (F.avg_pool2d(okf, sc) > .999).float()
            else: p1, p2, pb, w = a1, a2, b, okf
            tot = tot + ((.5 * ((p1 - pb).abs() + (p2 - pb).abs()) - .5 * (p1 - p2).abs()) * w).sum() / w.sum().clamp_min(1)
    return tot / 8


def build(rain):
    torch.manual_seed(PLAN['seed']); np.random.seed(PLAN['seed'] % 2**31); ck = PARENT / PLAN['parent_checkpoint']; assert sha(ck) == PLAN['parent_checkpoint_sha256']; st = torch.load(ck, map_location='mps', weights_only=False)
    env, cores = Wk.build(); env.eval(); cores.eval(); env.load_state_dict(st['environment']); cores.load_state_dict(st['cores']); assert len(Wk.OLDS) == 2; torch.manual_seed(PLAN['seed']); np.random.seed(PLAN['seed'] % 2**31)
    for p in list(env.parameters()) + list(cores.parameters()): p.requires_grad_(False)
    model = V58(rain.base).to(D); w = ROOT / PLAN['warm_start_checkpoint']; assert sha(w) == PLAN['warm_start_checkpoint_sha256']; model.trunk.load_state_dict(torch.load(w, map_location='mps', weights_only=False)['head'])   # V57 epoch 2
    assert all(p.dtype == torch.float32 and p.device.type == 'mps' for p in model.parameters()); return env, cores, model


def areas(w, small=16):   # number of separate rain areas of at most `small` cells in a boolean map
    from scipy import ndimage as ndi
    lab, n = ndi.label(w, np.ones((3, 3)))
    return int((np.bincount(lab.ravel())[1:] <= small).sum()) if n else 0


@torch.inference_mode()
def evaluate(data, rain, fine, env, cores, model, starts, limit=None, recent=True):
    """All 20 leads of every start.  The V57 statistics on the 0.5 degree outputs (heavy-rain Brier skill, expected-rain error, hit tables,
    reliability, realism), with one MEMBER averaged to 0.5 degree as the third realism row; and for the member on its own 0.25 degree
    grid: error, wet share, success index at 1 / 10 / 25 mm, number of small rain areas (1 mm or more, at most 16 cells) per map."""
    model.eval(); starts = starts[:limit] if limit else starts; z = lambda *s: torch.zeros(*s, dtype=torch.float64); A = z(20, 7); C = z(2, 2, len(CUTS), 3); R = z(5, 2); Q = z(3, 12); edges = [0., .02, .1, .3, .6, 1.01]; cm_n, cf_n, tw_n = rain.cm.numpy().astype('f8'), rain.cf.numpy().astype('f8'), rain.taiwan.numpy()
    ks = np.arange(20)[None]; gen = torch.Generator().manual_seed(20261120); E = np.zeros(16)   # member, 0.25 degree: sq err, cells, wet model, wet obs, (hits, misses, false alarms) x 3, small areas model, small areas obs, maps
    for s in range(0, len(starts), 2):
        ii = starts[s:s + 2]; kk = np.repeat(ks, len(ii), 0); o, mem = model(parent_inputs(data, rain, env, cores, ii, kk), fine.inputs(data, rain, ii, np.full(len(ii), recent)), 1, gen); o = o.float(); mean, h50, h100, ok = rain.targets(ii, kk); qy, qok = fine.targets(rain, ii, kk)
        p = torch.sigmoid(o[:, 0]); p100 = torch.sigmoid(o[:, 1]); r = F.softplus(o[:, 6]) * 5
        P, P1, Rr, Mn, H5, H1, OK, ME, QY, QOK = (t.cpu().numpy() for t in (p, p100, r, mean, h50, h100, ok, mem[0], qy, qok)); del o, mem, p, p100, r, mean, h50, h100, ok, qy, qok; torch.mps.empty_cache()
        M = OK.astype('f8'); Y = H5.astype('f8'); q = lambda v: (v * M).reshape(len(ii), 20, -1).sum((0, 2))
        A += torch.from_numpy(np.stack([q((P - Y) ** 2), q((rain.base - Y) ** 2), q((cf_n - Y) ** 2), q((Rr - Mn) ** 2), q((cm_n - Mn) ** 2), q(Mn.astype('f8') ** 2), q(np.ones_like(Y))], 1))
        for a_, (pp, yy) in enumerate(((P, H5), (P1, H1))):
            for b_, reg in enumerate((OK, OK & tw_n)):
                for c_, cut in enumerate(CUTS): f = pp >= cut; C[a_, b_, c_] += torch.tensor([float((f & yy & reg).sum()), float((~f & yy & reg).sum()), float((f & ~yy & reg).sum())], dtype=torch.float64)
        bins = np.clip(np.digitize(P, edges) - 1, 0, 4); R[:, 0] += torch.from_numpy(np.bincount(bins[OK], minlength=5).astype('f8')); R[:, 1] += torch.from_numpy(np.bincount(bins[OK & H5], minlength=5).astype('f8'))
        for a_, f in enumerate((Mn, Rr, ME.reshape(-1, 120, 2, 160, 2).mean((2, 4)))):   # realism on 0.5 degree cells: observed, expected rain, one member
            f = f.astype('f8'); n_ = np.maximum(M.sum((1, 2)), 1); mu = (f * M).sum((1, 2)) / n_; sd = np.sqrt(((f - mu[:, None, None]) ** 2 * M).sum((1, 2)) / n_); row = [(f * M).sum(), M.sum(), sd.sum(), float(len(sd)), ((f - Mn) ** 2 * M).sum()]
            for t in (10., 25.): fc = f >= t; ob = Mn >= t; row += [float((fc & ob & OK).sum()), float((~fc & ob & OK).sum()), float((fc & ~ob & OK).sum())]
            Q[a_, :11] += torch.tensor(row, dtype=torch.float64)
        e = [float((((ME - QY).astype('f8') ** 2) * QOK).sum()), float(QOK.sum()), float(((ME >= 1) & QOK).sum()), float(((QY >= 1) & QOK).sum())]
        for t in (1., 10., 25.): fc = ME >= t; ob = QY >= t; e += [float((fc & ob & QOK).sum()), float((~fc & ob & QOK).sum()), float((fc & ~ob & QOK).sum())]
        idx = [b * 20 + k for b in range(len(ii)) for k in (3, 11, 19)]; e += [float(sum(areas((ME[j] >= 1) & QOK[j]) for j in idx)), float(sum(areas((QY[j] >= 1) & QOK[j]) for j in idx)), float(len(idx))]; E += np.array(e)
    model.train(); n = A[:, 6].clamp_min(1); f3 = lambda v: [round(float(x), 4) for x in v]; tot = A.sum(0); cs = lambda k: round(float(E[k] / max(E[k:k + 3].sum(), 1)), 4)
    def table(c): return {str(cut): dict(hits=int(c[k, 0]), misses=int(c[k, 1]), false_alarms=int(c[k, 2]), csi=round(float(c[k, 0] / c[k].sum().clamp_min(1)), 4)) for k, cut in enumerate(CUTS)}
    def real(q): return dict(area_mean_mm=round(float(q[0] / q[1].clamp_min(1)), 3), spatial_std_mm=round(float(q[2] / q[3].clamp_min(1)), 3), rmse_mm=round(float((q[4] / q[1].clamp_min(1)).sqrt()), 3), success_index_10mm=round(float(q[5] / q[5:8].sum().clamp_min(1)), 4), success_index_25mm=round(float(q[8] / q[8:11].sum().clamp_min(1)), 4))
    return dict(starts=int(len(starts)), recent_rain_given=bool(recent), realism=dict(observed=real(Q[0]), expected_rain=real(Q[1]), member_on_half_degree=real(Q[2])),
                member_quarter_degree=dict(rmse_mm=round(float(np.sqrt(E[0] / max(E[1], 1))), 3), wet_share_1mm=round(float(E[2] / max(E[1], 1)), 4), observed_wet_share_1mm=round(float(E[3] / max(E[1], 1)), 4), success_index_1mm=cs(4), success_index_10mm=cs(7), success_index_25mm=cs(10), small_rain_areas_per_map=round(float(E[13] / max(E[15], 1)), 1), observed_small_rain_areas_per_map=round(float(E[14] / max(E[15], 1)), 1)),
                heavy50_brier_skill_vs_constant_by_lead=f3(1 - A[:, 0] / A[:, 1]), heavy50_brier_skill_vs_frequency_map_by_lead=f3(1 - A[:, 0] / A[:, 2]), heavy50_brier_skill_all_leads=round(float(1 - tot[0] / tot[1]), 4),
                rain_rmse_mm_by_lead=f3((A[:, 3] / n).sqrt()), rain_rmse_mean_map_mm_by_lead=f3((A[:, 4] / n).sqrt()), rain_rmse_all_leads=round(float((tot[3] / tot[6]).sqrt()), 3), rain_rmse_mean_map_all_leads=round(float((tot[4] / tot[6]).sqrt()), 3), rain_rmse_zero_all_leads=round(float((tot[5] / tot[6]).sqrt()), 3),
                heavy50_whole_box=table(C[0, 0]), heavy50_taiwan_land=table(C[0, 1]), heavy100_whole_box=table(C[1, 0]), heavy100_taiwan_land=table(C[1, 1]),
                reliability_heavy50={f'{edges[e]:.2f}-{edges[e + 1]:.2f}': dict(cells=int(R[e, 0]), observed_rate=round(float(R[e, 1] / R[e, 0].clamp_min(1)), 4)) for e in range(5)})


def train_epoch(data, rain, fine, env, cores, model, opt, sched, order, B, L, tick=None):
    model.train(); run = 0.; n = 0; last = {}
    for b in range(len(order) // B):
        ii = np.sort(order[b * B:(b + 1) * B]); ks = np.stack([np.sort(np.random.choice(20, L, replace=False)) for _ in ii]); keep = np.random.rand(len(ii)) >= float(PLAN['recent_rain_dropout'])
        sel = np.sort(np.random.choice(B * L, int(PLAN['member_maps_per_update']), replace=False))   # members are drawn and scored for a few of the maps of each update (memory)
        o, mem = model(parent_inputs(data, rain, env, cores, ii, ks), fine.inputs(data, rain, ii, keep), 2, sel=torch.from_numpy(sel).to(D)); l1, last = loss_fn(o, *rain.targets(ii, ks)); l2 = member_loss(mem, *fine.targets(rain, ii, ks, sel)); l = l1 + float(PLAN['member_weight']) * l2; last['member_crps'] = float(l2.detach())
        if not bool(torch.isfinite(l)): raise FloatingPointError('non-finite rain loss')
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); run += float(l.detach()); n += 1
        if n % 50 == 0: torch.mps.empty_cache()
        if tick: tick(n, run / n)
    return run / max(n, 1), last


def qualify():
    start = time.monotonic(); data = Wk.Data(); rain = Rain(data); fine = Fine(data, rain); env, cores, model = build(rain); B, L = PLAN['batch_starts'], PLAN['leads_per_start']
    ev0 = evaluate(data, rain, fine, env, cores, model, rain.val, 8)   # before any update: the 0.5 degree outputs must equal V57 epoch 2 (zero gate)
    opt = torch.optim.AdamW(model.parameters(), 2e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.); train_epoch(data, rain, fine, env, cores, model, opt, sch, np.random.permutation(rain.train)[:B * 3], B, L); t = time.monotonic(); l, terms = train_epoch(data, rain, fine, env, cores, model, opt, sch, np.random.permutation(rain.train)[:B * 6], B, L); tu = (time.monotonic() - t) / 6
    t = time.monotonic(); ev = evaluate(data, rain, fine, env, cores, model, rain.val, 8); te = (time.monotonic() - t) / 8; evn = evaluate(data, rain, fine, env, cores, model, rain.val, 4, recent=False); rec = dict(epoch=0, validation=ev, validation_without_recent_rain=evn); rec['seconds'] = 0.; save_json(OUT / 'qualification-epoch-record.json', rec); os.remove(OUT / 'qualification-epoch-record.json')
    (OUT / 'qualification-save-test').mkdir(exist_ok=True); torch.save(dict(model=model.state_dict()), OUT / 'qualification-save-test/x.pt'); os.remove(OUT / 'qualification-save-test/x.pt'); os.rmdir(OUT / 'qualification-save-test')
    save_json(OUT / 'qualification.json', dict(complete=True, disposable_weights_discarded=True, parameters=sum(p.numel() for p in model.parameters()), loss=l, terms=terms, seconds_per_update=tu, seconds_per_evaluated_start=te, train_starts=int(len(rain.train)), validation_starts=int(len(rain.val)), development_starts=int(len(rain.dev)),
              constant_heavy_rate=rain.base, before_any_update_8_validation_starts=dict(rain_rmse=ev0['rain_rmse_all_leads'], heavy50_brier_skill=ev0['heavy50_brier_skill_all_leads'], member=ev0['member_quarter_degree']), evaluation_probe=ev, mps_driver_GB=round(torch.mps.driver_allocated_memory() / 2**30, 2), seconds=time.monotonic() - start, precision='FP32 MPS'))
    say('qualification_complete', seconds=time.monotonic() - start, seconds_per_update=tu, seconds_per_evaluated_start=te)


def seal():
    files = {n: sha(OUT / 'code-v1' / n) for n in ('worker.py',)}; arts = {n: sha(OUT / n) for n in ('plan.json', 'splits.npz', 'qualification.json', 'design-and-validation.txt', 'source-ledger.json')}
    assert not (OUT / 'code-v1/manifest.json').exists(); save_json(OUT / 'code-v1/manifest.json', dict(schema='sealed-rain-v58-fine-members-v1', files=files, artifacts=arts, sealed_utc=stamp())); print(sha(OUT / 'code-v1/manifest.json'))


def run():
    pin = sha(OUT / 'code-v1/manifest.json'); assert pin == ARGS.manifest_sha256, 'manifest pin mismatch'; man = json.loads((OUT / 'code-v1/manifest.json').read_text())
    for n, h in man['files'].items(): assert sha(OUT / 'code-v1' / n) == h, n
    for n, h in man['artifacts'].items(): assert sha(OUT / n) == h, n
    assert not (OUT / 'launch.json').exists(), 'this run was already launched; sealed runs are never resumed'
    save_json(OUT / 'launch.json', dict(pid=os.getpid(), argv=sys.argv, manifest_sha256=pin, initialization='frozen pinned 1.3.55 committee parent; V57 epoch-2 network as the start; new fine-input gate (zero) and member decoder', launched_utc=stamp())); (OUT / 'training').mkdir(exist_ok=True)
    start = time.monotonic(); data = Wk.Data(); rain = Rain(data); fine = Fine(data, rain); env, cores, model = build(rain); B, L, EP = PLAN['batch_starts'], PLAN['leads_per_start'], PLAN['epochs']; per = len(rain.train) // B; updates = 0; history = []
    def status(phase, epoch, **v): save_json(OUT / 'status.json', dict(phase=phase, epoch=epoch, optimizer_updates=updates, total_updates=per * EP, manifest_sha256=pin, seconds=time.monotonic() - start, updated_utc=stamp(), **v))
    say('production_started', pid=os.getpid(), parameters=sum(p.numel() for p in model.parameters()), train_starts=int(len(rain.train)), updates_per_epoch=per)
    opt = torch.optim.AdamW(model.parameters(), PLAN['learning_rate'], weight_decay=PLAN['weight_decay']); sched = torch.optim.lr_scheduler.OneCycleLR(opt, PLAN['learning_rate'] * 2, total_steps=per * EP, pct_start=.05)
    for epoch in range(1, EP + 1):
        base = updates
        def tick(n, mean):
            nonlocal updates; updates = base + n
            if n % 25 == 0: status('production_training', epoch, running_loss=mean); say('TRAIN_progress', epoch=epoch, update=updates, running_loss=mean)
        loss, terms = train_epoch(data, rain, fine, env, cores, model, opt, sched, np.random.permutation(rain.train), B, L, tick); cp = OUT / f'training/epoch-{epoch:02d}.pt'; torch.save(dict(model=model.state_dict(), epoch=epoch, updates=updates, manifest_sha256=pin), cp)
        final = epoch == EP; v = evaluate(data, rain, fine, env, cores, model, rain.val if final else rain.val[::4]); rec = dict(epoch=epoch, train_loss=loss, terms=terms, validation=v, checkpoint_sha256=sha(cp), updates=updates)   # a quarter of the validation starts until the last epoch (time)
        if final:
            cut = max(CUTS, key=lambda c: v['heavy50_whole_box'][str(c)]['csi']); rec['probability_cut_chosen_on_validation'] = cut; rec['validation_without_recent_rain'] = evaluate(data, rain, fine, env, cores, model, rain.val[::2], recent=False); rec['development'] = evaluate(data, rain, fine, env, cores, model, rain.dev)
        rec['seconds'] = time.monotonic() - start; history.append(rec); save_json(OUT / f'training/epoch-{epoch:02d}.receipt.json', rec); status('complete' if final else 'production_training', epoch + (0 if final else 1))
        say('development_complete', epoch=epoch, train_loss=loss, validation_heavy_brier_skill=v['heavy50_brier_skill_all_leads'], rain_rmse=v['rain_rmse_all_leads'], rain_rmse_mean_map=v['rain_rmse_mean_map_all_leads'], member=v['member_quarter_degree'])
    save_json(OUT / 'receipt.json', dict(complete=True, epochs=history, manifest_sha256=pin, precision='FP32 MPS', inputs='parent own forecast; fine analyses and satellite rain at or before the issue time; geography; calendar', completed_utc=stamp()))


if __name__ == '__main__':
    try: dict(qualify=qualify, seal=seal, run=run)[ARGS.command]()
    except Exception as e:
        if ARGS.command == 'run': save_json(OUT / 'failure.json', dict(error=repr(e), traceback=traceback.format_exc(), failed_utc=stamp()))
        raise
