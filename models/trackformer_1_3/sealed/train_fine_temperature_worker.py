"""TrackFormer 1.3.97 - fine temperature for cities on the 1.3.96 full model (plan: plan.json beside this file, written 1 December 2026 before training).
Owner, 1 Dec 2026: "Yes, build it" (a fine-grid temperature step, because on the 1 degree grid of 1.3.96 the cell of a coastal city such as Taipei is
sea and its day-night swing is 1.2 C).
The accepted 1.3.88 fine temperature step (network, inputs, three epochs) with two changes:
  1. the background it corrects is the 1.3.96 forecast: 2 m temperature of the ground part (1 degree) and sea-level pressure of the maps part;
  2. the loss also asks that the forecast 6 h and 24 h temperature CHANGE at each point matches the real one in size and place (the term that
     fixed the flat day-to-day change in 1.3.95/1.3.96).  Each training case therefore holds three leads of one forecast: l, l + 6 h, l + 24 h.
Output: 2 m temperature at 0.25 degree, 0-60N 100-180E, +6...+120 h.  Inputs: that background forecast; fine 2 m temperature at
0/-6/-12/-18 h; top-layer soil water and snow depth at the issue time; terrain, land, latitude; local solar time, day of year, lead.
Training stand-ins are ERA5 fields; live source is the NOAA GFS current-weather file (hour zero).  No forecast of any other model, no storm input.
Honest limits: West Pacific box only (the 0.25 degree archive on disk covers nothing else); one run, one seed; ERA5 at 0.25 degree still smooths a city basin.
commands:  prep RUN (1.3.96 forecasts for every issue, GPU) | test RUN | audit RUN | run RUN"""
import sys, json, time, math, datetime as dt, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); CMD = sys.argv[1]; RUN = Path(sys.argv[2]); RUN = RUN if RUN.is_absolute() else ROOT / RUN; DEV = torch.device('mps')
BG_RUN = ROOT / 'output/trackformer-1.3.71-intensity-aware-route-mac-20261122-v1'; LAND = ROOT / 'data/era5_land_state_issue_times'; T2DIR = ROOT / 'data/era5_fine_t2m_all_times'
EPOCHS, PEAK, BI, BL, WIDTH, SEED = 3, 3e-4, 6, 3, 32, 1397; PLAN = json.loads((Path(__file__).parent / 'plan.json').read_text())
def log(**k): print(json.dumps(k), flush=True)

def prep():
    src = (ROOT / 'research/track1396_full_model_20261130/worker.py').read_text(); argv = sys.argv; sys.argv = ['w', '1', 'quick']; ns = {'__file__': str(ROOT / 'research/track1396_full_model_20261130/worker.py')}; exec(compile(src[:src.index("tr = Bz['train']")], 'w1396', 'exec'), ns); sys.argv = argv
    full = torch.load(ROOT / 'output/trackformer-1.3.96-full-model-mac-20261130-v1/full-model-1.3.96.pt', map_location=ns['D'], weights_only=False); ns['net'].load_state_dict(full['maps']); ns['dec'].load_state_dict(full['ground']); ns['dec'].eval(); del full
    T = ns['T']; HAS = ns['HAS']; F0, FN = ns['F0'], ns['FN']; fr = np.load(LAND / 'frames.npy'); nt2 = len(np.load(T2DIR / 'frames.npy')); n = len(T); Tb = (np.load(ROOT / 'data/v164_reuse/basin_all_int8.npz')['time'] // 10**9).astype('i8'); assert (Tb[:n] == T).all(), 'frame numbering differs'
    ok = np.array([i - 3 >= F0 and i - F0 < FN and i + 21 < min(n, nt2) and bool(HAS[i - 3:i + 22].all()) for i in fr]); bg = np.lib.format.open_memmap(RUN / 'bg.f16.npy', mode='w+', dtype='f2', shape=(len(fr), 2, 20, 61, 81))
    m0, s0 = float(ns['mean'][0]), float(ns['std'][0]); ks = np.nonzero(ok)[0]; t0 = time.time()
    import os
    if os.environ.get('SMOKE_ISSUES'): ks = ks[::max(1, len(ks) // int(os.environ['SMOKE_ISSUES']))]; ok = np.zeros_like(ok); ok[ks] = True   # smoke test only: a thin sample of issues
    with torch.inference_mode():
        for a in range(0, len(ks), 4):
            kk = ks[a:a + 4]; p, g = ns['forecast'](fr[kk].astype(np.int64), 20)   # maps (B,20,20,73,144) normalised, ground (B,20,3,181,360) model units
            tk = g[:, :, 2, 30:91, 60:141] * 15 + 10; sp = F.interpolate(p[:, :, 0, 12:37, 24:57] * s0 + m0, size=(61, 81), mode='bilinear', align_corners=True)
            assert torch.isfinite(tk).all() and torch.isfinite(sp).all(); bg[kk, 0] = tk.cpu().numpy(); bg[kk, 1] = (sp - 1000).cpu().numpy()
            if (a // 4) % 250 == 0: log(event='prep', done=int(a), of=int(len(ks)), minutes=round((time.time() - t0) / 60, 1))
    bg.flush(); np.save(RUN / 'bg.ok.npy', ok); np.save(RUN / 'grid_elevation_m.npy', (ns['Bz']['fstatic'][2, 30:91, 60:141] * 4000).astype('f4'))
    k = ks[len(ks) // 2]; log(event='prep_done', issues=int(ok.sum()), of=int(len(fr)), sample_T_degC=[round(float(v), 2) for v in (bg[k, 0].min(), bg[k, 0].mean(), bg[k, 0].max())], sample_slp_minus_1000=[round(float(v), 1) for v in (bg[k, 1].min(), bg[k, 1].max())])

class Data:
    def __init__(s):
        s.T = (np.load(ROOT / 'data/v164_reuse/basin_all_int8.npz')['time'] // 10**9).astype('i8'); s.t2 = np.load(T2DIR / 't2m_centi_degC.int16.npy', mmap_mode='r'); s.fr = np.load(LAND / 'frames.npy')
        assert np.load(T2DIR / 'done.npy').all() and np.load(LAND / 'soil.done.npy').all() and np.load(LAND / 'snow.done.npy').all() and (LAND / 'receipt.json').exists()
        s.soil = np.load(LAND / 'soil.int16.npy', mmap_mode='r'); s.snow = np.load(LAND / 'snow.int16.npy', mmap_mode='r'); s.bg = np.load(RUN / 'bg.f16.npy', mmap_mode='r'); ok = np.load(RUN / 'bg.ok.npy')
        yr = np.array([dt.datetime.fromtimestamp(int(t), dt.timezone.utc).year for t in s.T[s.fr]]); ks = np.arange(len(s.fr))
        s.train = ks[ok & (yr <= 2019)]; s.val = ks[ok & (yr >= 2020) & (yr <= 2021)][::6]; s.test = ks[ok & (yr >= 2022)]
        import netCDF4
        z = np.asarray(netCDF4.Dataset(ROOT / 'track_build/etopo_global_0p25.nc')['z'][:], 'f4'); la = 60 - .25 * np.arange(241); lo = 100 + .25 * np.arange(321)
        e = np.clip(z[np.ix_(np.round((la + 89.99166667) / .25).astype(int), np.round((lo - .00833333) / .25).astype(int))], 0, None); s.lat, s.lon = la, lo
        es = F.interpolate(torch.tensor(np.load(RUN / 'grid_elevation_m.npy'))[None, None], size=(241, 321), mode='bilinear', align_corners=True)[0, 0].numpy()
        s.elev = e; s.land = (e > 0).astype('f4'); s.lapse = torch.tensor(-.0065 * (e - es), device=DEV)
        s.static = torch.tensor(np.stack([e / 3000, (e - es) / 1000, s.land, np.repeat(la[:, None] / 60, 321, 1)]), dtype=torch.float32, device=DEV)
        s.lon_t = torch.tensor(lo, dtype=torch.float32, device=DEV); s.w = torch.tensor(np.cos(np.radians(la)).clip(.05)[:, None] * np.ones((1, 321)), dtype=torch.float32, device=DEV); s.landt = torch.tensor(s.land, device=DEV)
        s.scramble = False
    def fine(s, f, i):
        a = torch.from_numpy(np.ascontiguousarray(s.t2[f]).astype('f4') / 100.)
        return a + 20 * torch.randn_like(a) if (s.scramble and f > i) else a
    def batch(s, ks, leads):
        """ks: issue rows (B,), leads: (B, L) lead indices 0..19 -> inputs (B*L,19,241,321), baseline (B*L,241,321), target (B*L,241,321)"""
        B, L = leads.shape; X = []; BASE = []; Y = []
        for b, k in enumerate(ks):
            i = int(s.fr[k]); t = int(s.T[i]); f0 = s.fine(i, i).to(DEV); past = torch.stack([s.fine(i - j, i) for j in (1, 2, 3)]).to(DEV)
            bg = torch.from_numpy(np.ascontiguousarray(s.bg[k][:, leads[b]]).astype('f4')).to(DEV); up = F.interpolate(bg, size=(241, 321), mode='bilinear', align_corners=True)
            soil = torch.from_numpy(np.ascontiguousarray(s.soil[k]).astype('f4') / 5000.).to(DEV); snow = torch.log1p(torch.from_numpy(np.ascontiguousarray(s.snow[k]).astype('f4')).to(DEV)) / 5
            doy = dt.datetime.fromtimestamp(t, dt.timezone.utc).timetuple().tm_yday / 365.25 * 2 * math.pi; h0 = (t / 3600 + s.lon_t / 15) % 24 / 24 * 2 * math.pi
            for n, l in enumerate(leads[b]):
                base = up[0, n] + s.lapse; hv = h0 + (int(l) + 1) * 6 / 24 * 2 * math.pi; one = torch.ones(241, 321, device=DEV)
                X.append(torch.cat((torch.stack(((base - 10) / 15, up[1, n] / 10 - 1, (f0 - 10) / 15, (f0 - base) / 5, *((past - f0[None]) / 5), soil, snow)), s.static,
                    torch.stack((torch.sin(hv)[None].expand(241, -1), torch.cos(hv)[None].expand(241, -1), torch.sin(h0)[None].expand(241, -1), torch.cos(h0)[None].expand(241, -1), one * math.sin(doy), one * math.cos(doy), one * (int(l) + 1) / 20)))))
                BASE.append(base); Y.append(s.fine(i + int(l) + 1, i).to(DEV))
        return torch.stack(X), torch.stack(BASE), torch.stack(Y)

class Block(nn.Module):
    def __init__(s, a, b): super().__init__(); s.c1 = nn.Conv2d(a, b, 3, padding=1); s.c2 = nn.Conv2d(b, b, 3, padding=1); s.n1 = nn.GroupNorm(8, b); s.n2 = nn.GroupNorm(8, b); s.sk = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
    def forward(s, x): return s.sk(x) + s.n2(s.c2(F.gelu(s.n1(s.c1(x)))))
class Net(nn.Module):
    def __init__(s, cin=20, w=WIDTH):
        super().__init__(); s.e1 = Block(cin, w); s.e2 = Block(w, 2 * w); s.e3 = Block(2 * w, 4 * w); s.e4 = Block(4 * w, 4 * w); s.d3 = Block(8 * w, 2 * w); s.d2 = Block(4 * w, w); s.d1 = Block(2 * w, w); s.out = nn.Conv2d(w, 1, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        x = F.pad(x, (0, 7, 0, 7), mode='replicate'); a = F.gelu(s.e1(x)); b = F.gelu(s.e2(F.avg_pool2d(a, 2))); c = F.gelu(s.e3(F.avg_pool2d(b, 2))); d = F.gelu(s.e4(F.avg_pool2d(c, 2)))
        u = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode='bilinear', align_corners=False)
        c = F.gelu(s.d3(torch.cat((u(d, c), c), 1))); b = F.gelu(s.d2(torch.cat((u(c, b), b), 1))); a = F.gelu(s.d1(torch.cat((u(b, a), a), 1))); return s.out(a)[:, 0, :241, :321] * 3

def evaluate(d, net, ks, tag):
    """land/sea/afternoon/terrain scores of the model and the baseline on issues ks, all 20 leads."""
    el = torch.tensor(d.elev, device=DEV); land = d.landt > 0; M = {'land': land, 'sea': ~land, 'low land <500 m': land & (el < 500), 'hills 500-1500 m': land & (el >= 500) & (el < 1500), 'high ground >1500 m': land & (el >= 1500)}
    acc = {(m, k): torch.zeros(20, 2, device=DEV) for m in M for k in ('model', 'baseline')}; aft = {k: torch.zeros(2, device=DEV) for k in ('model', 'baseline')}; ch = {k: torch.zeros(2, 2, device=DEV) for k in ('model', 'baseline')}; rg = {k: torch.zeros(2, device=DEV) for k in ('model', 'baseline')}; tp = {k: 0. for k in ('model', 'baseline', 'observed')}; wl_ = d.w * d.landt; hl = {k: 0. for k in ('model', 'baseline', 'observed')}; net.eval()
    with torch.inference_mode():
        for k in ks:
            PP, BB, YY = [], [], []
            for l0 in (0, 10):
                ls = np.arange(l0, l0 + 10)[None]; x, base, y = d.batch([k], ls); p = base + net(x); assert torch.isfinite(p).all(); t = int(d.T[d.fr[k]]); PP.append(p); BB.append(base); YY.append(y)
                for n, l in enumerate(ls[0]):
                    hr = ((t + 21600 * (int(l) + 1)) / 3600 + d.lon_t / 15) % 24; am = (land & ((hr >= 11) & (hr < 17))[None].expand(241, -1))
                    for nm, f in (('model', p[n]), ('baseline', base[n])):
                        e2 = (f - y[n]) ** 2 * d.w
                        for m, mm in M.items(): acc[(m, nm)][l, 0] += e2[mm].sum(); acc[(m, nm)][l, 1] += d.w[mm].sum()
                        aft[nm][0] += e2[am].sum(); aft[nm][1] += d.w[am].sum()
                    for nm, f in (('model', p[n]), ('baseline', base[n]), ('observed', y[n])): hl[nm] += float(f[M['high ground >1500 m']].mean() - f[M['low land <500 m']].mean()) / (20 * len(ks))
            Yc = torch.cat(YY); rng_ = lambda a: a.reshape(5, 4, 241, 321).amax(1) - a.reshape(5, 4, 241, 321).amin(1)   # size of the 6 h / 24 h change and of the day-night range, land
            for nm, f in (('model', torch.cat(PP)), ('baseline', torch.cat(BB)), ('observed', Yc)):
                tp[nm] += float(rng_(f)[:, 140, 86].mean()) / len(ks)   # 25.0N 121.5E, Taipei
                if nm == 'observed': continue
                for q, lag in enumerate((1, 4)): ch[nm][q, 0] += ((f[lag:] - f[:-lag]) ** 2 * wl_).sum(); ch[nm][q, 1] += ((Yc[lag:] - Yc[:-lag]) ** 2 * wl_).sum()
                rg[nm][0] += (rng_(f) ** 2 * wl_).sum(); rg[nm][1] += (rng_(Yc) ** 2 * wl_).sum()
    R = lambda a: [round(float(v), 3) for v in torch.sqrt(a[:, 0] / a[:, 1])]
    res = dict(tag=tag, issues=int(len(ks)), rmse_K_by_lead={m: {k: R(acc[(m, k)]) for k in ('model', 'baseline')} for m in M}, rmse_K_all_leads={m: {k: round(float(torch.sqrt(acc[(m, k)][:, 0].sum() / acc[(m, k)][:, 1].sum())), 3) for k in ('model', 'baseline')} for m in M},
        land_afternoon_rmse_K={k: round(float(torch.sqrt(aft[k][0] / aft[k][1])), 3) for k in aft}, high_ground_minus_low_land_K={k: round(v, 2) for k, v in hl.items()}, land_change_size_share_of_real={k: dict(six_hour=round(float(torch.sqrt(ch[k][0, 0] / ch[k][0, 1])), 3), day=round(float(torch.sqrt(ch[k][1, 0] / ch[k][1, 1])), 3)) for k in ch}, land_day_night_range_share_of_real={k: round(float(torch.sqrt(rg[k][0] / rg[k][1])), 3) for k in rg}, taipei_cell_day_night_range_C={k: round(v, 2) for k, v in tp.items()}); net.train(); return res

def gate(v):
    L = v['rmse_K_by_lead']; a = all(L['land']['model'][l] < L['land']['baseline'][l] for l in (3, 11, 19)); b = v['land_afternoon_rmse_K']['model'] <= .9 * v['land_afternoon_rmse_K']['baseline']; c = all(L['sea']['model'][l] <= L['sea']['baseline'][l] + .05 for l in (3, 11, 19))
    return dict(land_better_at_24_72_120=a, land_afternoon_10pct_better=b, sea_not_worse_by_0p05=c, passed=bool(a and b and c))

def main():
    if CMD == 'prep': return prep()
    torch.manual_seed(SEED); np.random.seed(SEED); d = Data(); net = Net().to(DEV); log(event='ready', train=int(len(d.train)), val=int(len(d.val)), test=int(len(d.test)), parameters=sum(p.numel() for p in net.parameters()))
    if CMD == 'audit':
        ck = sorted((RUN / 'training').glob('epoch-0*.pt'))[-1]; net.load_state_dict(torch.load(ck, map_location='mps')['net']); net.eval(); worst = 0.
        with torch.inference_mode():
            for k in d.val[::40]:
                ls = np.array([[0, 7, 19]]); d.scramble = False; x, b, y = d.batch([k], ls); p0 = b + net(x); d.scramble = True; x, b, y2 = d.batch([k], ls); p1 = b + net(x); worst = max(worst, float((p0 - p1).abs().max())); assert float((y - y2).abs().max()) > 1
        d.scramble = False; r = dict(audit='every fine field after the issue time replaced by noise', checkpoint=ck.name, issues=int(len(d.val[::40])), largest_output_change_K=worst, passed=worst == 0.); (RUN / 'audit.json').write_text(json.dumps(r, indent=1)); return log(**r)
    steps = len(d.train) // BI; total = EPOCHS * steps; opt = torch.optim.AdamW(net.parameters(), lr=PEAK, weight_decay=1e-4); lr = lambda u: PEAK * min(1, (u + 1) / 300) * (.5 * (1 + math.cos(math.pi * u / total)) * .97 + .03)
    def step(u, ks):
        for g in opt.param_groups: g['lr'] = lr(u)
        l0 = np.random.randint(0, 16, len(ks)); x, base, y = d.batch(ks, np.stack([l0, l0 + 1, l0 + 4], 1)); p = base + net(x); r = (p - y) / 3; w = d.w * (1 + d.landt); loss = (F.huber_loss(r, torch.zeros_like(r), reduction='none', delta=1.) * w).sum() / (w.sum() * len(r))
        P3 = p.reshape(len(ks), 3, 241, 321) / 3; Y3 = y.reshape(len(ks), 3, 241, 321) / 3; wl_ = d.w * d.landt; rms = lambda a: ((a ** 2 * wl_).sum((-2, -1)) / wl_.sum() + 1e-6).sqrt()
        for j in (1, 2):   # change over 6 h and over 24 h: right size, right place
            a = P3[:, j] - P3[:, 0]; b = Y3[:, j] - Y3[:, 0]; loss = loss + PLAN['training']['change_weight'] * (((rms(a) - rms(b)) ** 2).mean() + .5 * ((a - b) ** 2 * wl_).sum() / (wl_.sum() * len(ks)))
        assert torch.isfinite(loss), 'non-finite loss'; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); return float(loss)
    if CMD == 'test':
        t0 = time.time(); ls = [step(u, np.random.choice(d.train, BI, replace=False)) for u in range(12)]; log(event='test', seconds_per_update=round((time.time() - t0) / 12, 2), losses=[round(v, 4) for v in ls], updates_per_epoch=steps)
        t0 = time.time(); v = evaluate(d, net, d.val[:4], 'smoke'); return log(event='test_eval', seconds_per_issue=round((time.time() - t0) / 4, 2), land=v['rmse_K_all_leads']['land'], afternoon=v['land_afternoon_rmse_K'], high_minus_low=v['high_ground_minus_low_land_K'])
    assert CMD == 'run' and not (RUN / 'launch.json').exists(), 'this run was already launched; sealed runs are never resumed'
    (RUN / 'training').mkdir(exist_ok=True); (RUN / 'launch.json').write_text(json.dumps(dict(launched_utc=dt.datetime.now(dt.timezone.utc).isoformat(), argv=sys.argv, epochs=EPOCHS, peak_lr=PEAK, issues_per_batch=BI, leads_per_issue=BL, width=WIDTH, seed=SEED, updates=total)))
    try:
        t0 = time.time(); run = 0.; u = 0
        for ep in range(1, EPOCHS + 1):
            order = np.random.permutation(d.train)
            for a in range(steps):
                l = step(u, order[a * BI:(a + 1) * BI]); run = l if u == 0 else .99 * run + .01 * l; u += 1
                if u % 25 == 0: (RUN / 'status.json').write_text(json.dumps(dict(phase='training', epoch=ep, update=u, total_updates=total, running_loss=run, seconds=time.time() - t0, updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())))
            v = evaluate(d, net, d.val, f'validation 2020-2021, epoch {ep}'); v.update(epoch=ep, train_loss=run, seconds=time.time() - t0, gate=gate(v)); torch.save(dict(net=net.state_dict(), epoch=ep), RUN / f'training/epoch-0{ep}.pt'); (RUN / f'training/epoch-0{ep}.receipt.json').write_text(json.dumps(v, indent=1)); log(event='epoch', epoch=ep, land=v['rmse_K_by_lead']['land'], afternoon=v['land_afternoon_rmse_K'], gate=v['gate'])
        (RUN / 'gate.json').write_text(json.dumps(dict(validation=v, gate=v['gate']), indent=1)); ts = evaluate(d, net, d.test[::3], 'test 2022-2023 (every third issue), final epoch'); (RUN / 'test.json').write_text(json.dumps(ts, indent=1))
        (RUN / 'status.json').write_text(json.dumps(dict(phase='complete', gate=v['gate'], updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))); G = PLAN['gate']; L = v['rmse_K_by_lead']; cs = v['land_change_size_share_of_real']['model']['day']; rr = v['land_day_night_range_share_of_real']['model']
        checks = dict(land=all(L['land']['model'][l] <= G['land_max_K'][q] for q, l in enumerate((3, 11, 19))), afternoon=v['land_afternoon_rmse_K']['model'] <= G['land_afternoon_max_K'], sea=v['rmse_K_all_leads']['sea']['model'] <= G['sea_all_leads_max_K'], change=cs >= G['day_change_size_min'], day_night=G['day_night_range_share'][0] <= rr <= G['day_night_range_share'][1], own_baseline=v['gate']['passed'])
        (RUN / 'verdict.json').write_text(json.dumps(dict(model='1.3.97 fine city temperature on the 1.3.96 full model', gate=G, checks={k: bool(x) for k, x in checks.items()}, passed=bool(all(checks.values())), note='the no-cheat audit is a separate command and must also pass', validation=v, test=ts), indent=1))
        log(event='complete', gate=v['gate'], sealed_checks=checks, passed=bool(all(checks.values())), test_land=ts['rmse_K_all_leads']['land'])
    except BaseException as e:
        import traceback; (RUN / 'failure.json').write_text(json.dumps(dict(error=repr(e), trace=traceback.format_exc(), utc=dt.datetime.now(dt.timezone.utc).isoformat()))); raise
main()
