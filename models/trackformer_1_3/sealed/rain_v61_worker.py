"""Rain V61 (full data, 1 December 2026; the V60 pilot design unchanged, all training starts, two epochs): the V58 rain network on the 1.3.96 forecast, with new forecast inputs.  Plan: plan.json beside this file.
The V58 worker (sealed) is loaded as a module; its network, labels, loss, training loop and evaluation are used unchanged.  Two things are replaced:
  parent_inputs  - the 33 lead inputs are rebuilt from the prepared 1.3.96 forecast (prep.py) instead of running the 1.3.55 parent;
  the first layer - twelve new lead inputs enter beside it through a branch whose last layer starts at zero, so training starts exactly at
                   "V58 on the 1.3.96 forecast".
Inputs: the 1.3.96 forecast (analyses at the issue time and earlier), V58's fine issue-time analyses and recent satellite rain, geography, calendar.
No forecast of any other model.  commands: test RUN | run RUN"""
import sys, json, time, importlib.util, datetime, numpy as np, torch
from pathlib import Path
from torch import nn
import torch.nn.functional as F
ROOT = Path('/Volumes/D/typhoon_predict'); CMD = sys.argv[1]; RUN = Path(sys.argv[2]); RUN = RUN if RUN.is_absolute() else ROOT / RUN; PLAN60 = json.loads((Path(__file__).parent / 'plan.json').read_text()); NX = 12
V58 = ROOT / 'output/rain-v58-fine-members-mac-20261120-v1'; _a = sys.argv; sys.argv = ['worker.py', 'run', '--output', str(V58)]; spec = importlib.util.spec_from_file_location('rainworker', V58 / 'code-v1/worker.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R); sys.argv = _a
Wk = R.Wk; D = R.D; data = Wk.Data(); rain = R.Rain(data); fine = R.Fine(data, rain); env, cores, model = R.build(rain); model.load_state_dict(torch.load(V58 / 'training/epoch-02.pt', map_location='mps', weights_only=False)['model'])
FR = np.load(RUN / 'frames.npy'); done = int((RUN / 'prep.done').read_text()); BOX = np.load(RUN / 'box.f16.npy', mmap_mode='r'); GRD = np.load(RUN / 'ground.f16.npy', mmap_mode='r'); ROWK = {int(f): k for k, f in enumerate(FR[:done])}
Bz = np.load(ROOT / 'data/bundle-1395/bundle.npz'); m92, s92 = Bz['mean'].astype('f4'), Bz['std'].astype('f4'); S = np.load(V58 / 'splits.npz'); have = lambda a: np.array([int(i) for i in a if int(i) in ROWK])
VAL, TRN, DEV = have(S['validation']), have(S['train']), have(S['development']); print(json.dumps(dict(prepared=done, validation=len(VAL), train=len(TRN), development=len(DEV))), flush=True)
OLD = R.parent_inputs
# ---- the ten fields V58 reads, in its own scaling: learnt once by matching the issue-time analysis of the two archives (which channel, scale, offset)
def issue55(ii):
    it = torch.from_numpy(ii).to(D); return torch.cat((data.big[it][:, None], data.bigT[it][:, None], data.up[it.cpu()].to(D).float()), 1)[:, :, 12:37, 24:57].cpu().numpy()
smp = VAL[:: max(1, len(VAL) // 60)]; A55 = issue55(smp).astype('f8'); A92 = np.stack([np.asarray(BOX[ROWK[int(i)], 0], 'f4') for i in smp]).astype('f8'); MAP = []
for c in range(10):
    y = A55[:, c].ravel(); best = max(range(20), key=lambda j: abs(np.corrcoef(y, A92[:, j].ravel())[0, 1])); x = A92[:, best].ravel(); a, b = np.polyfit(x, y, 1); MAP.append((best, float(a), float(b), float(np.corrcoef(y, x)[0, 1])))
print('field match (V58 channel -> 1.3.96 field, scale, offset, correlation):', [(j, round(a, 3), round(b, 3), round(r, 3)) for j, a, b, r in MAP], flush=True); assert all(abs(r) > .9 for *_, r in MAP), 'a field could not be matched'
MJ = [j for j, *_ in MAP]; MA = torch.tensor([a for _, a, _, _ in MAP], dtype=torch.float32, device=D)[None, None, :, None, None]; MB = torch.tensor([b for _, _, b, _ in MAP], dtype=torch.float32, device=D)[None, None, :, None, None]
gla = 60 - 2.5 * np.arange(25); glo = 100 + 2.5 * np.arange(33); DX = (111.2e3 * 2.5 * np.cos(np.radians(gla)).clip(.05))[:, None]; DY = 111.2e3 * 2.5; DX1 = (111.2e3 * np.cos(np.radians(60 - np.arange(61.))).clip(.05))[:, None]; DY1 = 111.2e3
def div(u, v, dx, dy): return np.gradient(u, axis=-1) / dx + np.gradient(-v, axis=-2) / dy     # rows run from north to south
def lows(p):   # lows of a forecast pressure map (hPa, 25 x 33): a 5 x 5 minimum at least 1.5 hPa below the mean of its border
    out = []
    for y in range(2, 23):
        for x in range(2, 31):
            w = p[y - 2:y + 3, x - 2:x + 3]; v = p[y, x]
            if v > w.min(): continue
            dep = (w.sum() - w[1:4, 1:4].sum()) / 16 - v
            if dep >= 1.5: out.append((gla[y], glo[x], dep))
    return out
up = lambda a: F.interpolate(a, size=(120, 160), mode='bilinear', align_corners=True)
@torch.no_grad()
def parent_inputs(data_, rain_, env_, cores_, ii, ks):
    B, L = ks.shape; rows = [ROWK[int(i)] for i in ii]; Fa = np.stack([np.asarray(BOX[r], 'f4') for r in rows]); G = np.stack([np.asarray(GRD[r], 'f4') for r in rows]); kt = torch.from_numpy(ks).to(D); b = torch.arange(B, device=D)[:, None]
    Ft = torch.from_numpy(Fa).to(D); F10 = Ft[:, :, MJ] * MA + MB; f = up(torch.cat((F10[b, kt + 1], F10[b, kt]), 2).flatten(0, 1))
    core = torch.zeros(B, L, 120, 160, device=D); disc = torch.zeros_like(core); slp = Fa[:, :, 0] * s92[0] + m92[0]
    for bi in range(B):
        for li in range(L):
            for la, lo, dep in lows(slp[bi, ks[bi, li] + 1]):
                r2 = ((rain.LA - la) * 111.2).square() + ((rain.LO - lo) * 111.2 * float(np.cos(np.radians(la)))).square(); core[bi, li] += float(dep) / 20 * torch.exp(-r2 / (2 * 150. ** 2)); disc[bi, li] += torch.exp(-r2 / (2 * 400. ** 2))
    mo = rain.month[ii]; m = torch.tensor(np.stack([np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)], 1), dtype=torch.float32, device=D)[:, None].expand(-1, L, -1).reshape(B * L, 2)
    hr = 2 * np.pi * (((data.T[ii][:, None] + 21600 * (ks + 1)) % 86400) / 86400.); hd = torch.tensor(np.stack([np.sin(hr), np.cos(hr)], -1), dtype=torch.float32, device=D).reshape(B * L, 2)
    x33 = torch.cat((f, core.reshape(B * L, 1, 120, 160), disc.reshape(B * L, 1, 120, 160), rain.static[None].expand(B * L, -1, -1, -1), m[:, :, None, None].expand(-1, -1, 120, 160), hd[:, :, None, None].expand(-1, -1, 120, 160), (kt.reshape(-1).float() / 20)[:, None, None, None].expand(-1, 1, 120, 160)), 1)
    bb = np.arange(B)[:, None]; N1 = Fa[bb, ks + 1]; N0 = Fa[bb, ks]; u8 = N1[:, :, 4] * s92[4] + m92[4]; v8 = N1[:, :, 5] * s92[5] + m92[5]; g = G[bb, ks]; u10, v10 = g[:, :, 0] * 5, g[:, :, 1] * 5     # (B,L,...) at the lead's valid time
    e25 = np.stack([N1[:, :, 19], N1[:, :, 19] - N0[:, :, 19], N1[:, :, 13], N1[:, :, 14], N1[:, :, 18], N1[:, :, 17], N1[:, :, 11], div(u8, v8, DX, DY) * 1e5], 2).reshape(B * L, 8, 25, 33).astype('f4')
    e61 = np.stack([g[:, :, 0], g[:, :, 1], div(u10, v10, DX1, DY1) * 1e5 / 3, g[:, :, 2]], 2).reshape(B * L, 4, 61, 81).astype('f4')
    return torch.cat((x33, up(torch.from_numpy(e25).to(D)), up(torch.from_numpy(e61).to(D))), 1)
class InX(nn.Module):
    def __init__(s, conv): super().__init__(); s.c = conv; s.x = nn.Sequential(nn.Conv2d(NX, 48, 3, padding=1), nn.GELU(), R.Blk(48), nn.Conv2d(48, 64, 1)); nn.init.zeros_(s.x[-1].weight); nn.init.zeros_(s.x[-1].bias)
    def forward(s, x): return s.c(x[:, :33]) + s.x(x[:, 33:])
def pick(v): m = v['member_quarter_degree']; return dict(starts=v['starts'], rain_rmse=v['rain_rmse_all_leads'], rain_rmse_day1=round(float(np.sqrt(np.mean(np.square(v['rain_rmse_mm_by_lead'][:4])))), 3), mean_map_rmse=v['rain_rmse_mean_map_all_leads'], heavy50_brier_skill=v['heavy50_brier_skill_all_leads'], member_csi_1mm=m['success_index_1mm'], member_csi_10mm=m['success_index_10mm'], small_areas=m['small_rain_areas_per_map'], small_areas_observed=m['observed_small_rain_areas_per_map'], expected_csi_10mm=v['realism']['expected_rain']['success_index_10mm'])
def both(limit):
    R.parent_inputs = OLD; a = R.evaluate(data, rain, fine, env, cores, model, VAL, limit); R.parent_inputs = parent_inputs; b = R.evaluate(data, rain, fine, env, cores, model, VAL, limit); return a, b
if CMD == 'test':   # no training: V58 on its own 1.3.55 forecast against the same V58 weights on the 1.3.96 forecast
    orig = model.trunk.i; a_ = None; R.parent_inputs = OLD; a_ = R.evaluate(data, rain, fine, env, cores, model, VAL, int(sys.argv[3]) if len(sys.argv) > 3 else 80)
    model.trunk.i = InX(orig).to(D); R.parent_inputs = parent_inputs; b_ = R.evaluate(data, rain, fine, env, cores, model, VAL, int(sys.argv[3]) if len(sys.argv) > 3 else 80)
    out = {'V58 on its own 1.3.55 forecast': pick(a_), 'V58 weights on the 1.3.96 forecast (no training)': pick(b_)}; (RUN / 'test-no-training.json').write_text(json.dumps(dict(full={'v58': a_, 'on1396': b_}, summary=out), indent=1)); print(json.dumps(out, indent=1)); sys.exit()
assert CMD == 'run' and not (RUN / 'launch.json').exists(), 'already launched; sealed runs are never resumed'
T = PLAN60['training']; torch.manual_seed(T['seed'] % 2**31); np.random.seed(T['seed'] % 2**31); R.parent_inputs = OLD; base = R.evaluate(data, rain, fine, env, cores, model, VAL); model.trunk.i = InX(model.trunk.i).to(D); R.parent_inputs = parent_inputs
start = R.evaluate(data, rain, fine, env, cores, model, VAL); print(json.dumps(dict(event='before', v58=pick(base), on1396=pick(start))), flush=True); (RUN / 'launch.json').write_text(json.dumps(dict(launched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), train_starts=len(TRN), plan=T)))
(RUN / 'training').mkdir(exist_ok=True); B, L = T['batch_starts'], T['leads_per_start']; per = len(TRN) // B; opt = torch.optim.AdamW(model.parameters(), lr=T['learning_rate'], weight_decay=.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, T['learning_rate'], total_steps=per * T['epochs'], pct_start=.1); t0 = time.time()
_n0 = [0]
def tick(n, run):
    if n % 50 == 0: (RUN / 'status.json').write_text(json.dumps(dict(phase='training', update=n, of=per, running_loss=run, seconds=time.time() - t0, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
for ep in range(T['epochs']):
    loss, terms = R.train_epoch(data, rain, fine, env, cores, model, opt, sched, np.random.permutation(TRN), B, L, tick)
    mid = R.evaluate(data, rain, fine, env, cores, model, VAL[::4]); torch.save(dict(model=model.state_dict(), field_map=MAP), RUN / f'training/epoch-0{ep + 1}.pt'); print(json.dumps(dict(event='epoch', epoch=ep + 1, validation_quarter=pick(mid))), flush=True)
fin = R.evaluate(data, rain, fine, env, cores, model, VAL); a, b = pick(base), pick(fin)
G = PLAN60['gate']; checks = dict(expected_rain_rmse=b['rain_rmse'] <= G['expected_rain_rmse_max'], heavy50_brier_skill=b['heavy50_brier_skill'] >= G['heavy50_brier_skill_min'], member_success_index_1mm=b['member_csi_1mm'] >= G['member_success_index_1mm_min'])
(RUN / 'verdict.json').write_text(json.dumps(dict(model=PLAN60['model'], gate=PLAN60['gate'], checks={k: bool(v) for k, v in checks.items()}, passed=bool(all(checks.values())), v58_on_its_own_forecast=a, v58_weights_on_1396=pick(start), v60_after_training=b, train_loss=loss, terms=terms, seconds=time.time() - t0, full=dict(v58=base, start=start, final=fin)), indent=1))
(RUN / 'status.json').write_text(json.dumps(dict(phase='complete', passed=bool(all(checks.values()))))); print(json.dumps(dict(event='complete', checks=checks, v58=a, v60=b)), flush=True)
