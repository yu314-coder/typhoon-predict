# INFERENCE-ONLY COPY of the sealed 1.3.71 worker (reading edits only: upper-air years to 2026, one more fine-pressure folder, fine-wind and 10 m wind files for later issue times). research/prepare_track1371_extended_inference_20261122.py
"""TrackFormer 1.3.61 v2 (v1 stopped in background epoch 1: memory; v2 reads the fine pressure from disk on demand, otherwise identical).
TrackFormer 1.3.61: 1.3.60 v2 trained on ERA5 fields + a dedicated storm recogniser (user, 21 November 2026: "it did not detect the typhoon
well and know what it is").  Research note section 45.  1.3.60 header follows.

TrackFormer 1.3.60 v2 (v1 was stopped before its first 25 updates: start-map network too large for memory; v2 uses a smaller one).
TrackFormer 1.3.60: 1.3.59 + a start map (where on the 0.25 degree pressure + 10 m wind patch the centre is) and an issue-time
steering wind that fades by +36 h (schedule trained at 20x rate).  Research note section 44.  1.3.59 header follows.

TrackFormer 1.3.59: 1.3.58 WITHOUT the satellite view.  Research note section 43.
User, 20 November 2026: "it shouldn't use the satellite image because it is harder to get so don't use it if the result is bad";
after 1.3.58 epoch 1 (validation route 61.6/143.3/416.9/817.7 km at +6/+24/+72/+120 h, depth MAE 13.35 hPa at +6 h against 12.48 for
1.3.56 at its epoch 1): "not better don't use it".  1.3.58 was stopped by the user in epoch 2.
Kept from 1.3.58: (2) the fine flow view (ERA5 1 degree wind, five levels, issue time) and (3) the fine-wind route step.
Removed: (1) the satellite window, its encoder and its features.  Everything else is 1.3.56.  A live run can take the fine wind from
any analysis at the issue time (e.g. the GFS 0-hour field); no satellite data is needed.  1.3.58 header follows.

TrackFormer 1.3.58: the storm head also SEES each found low in a satellite infrared image.  Research note section 42.
Why: 1.3.56 trails the 1.2 route model only in the first 12 hours (1.2 is handed the storm centre).  Section 41 measured that the
centre is not in the pressure analysis: the 0.25 degree pressure minimum is 46 km from the best-track centre, the head's start 51 km.
Changes (everything else is 1.3.56, incl. the single-time fine pressure view; the rejected 1.3.57 change is not used):
 (1) SATELLITE VIEW.  For each found low a 96x96 window of the 11 micron brightness temperature at the issue time at the image's own
     0.07 degree (NOAA GridSat-B1 climate data record: satellite OBSERVATION), centred on the fine pressure minimum within 2.5 degrees
     of the low, with a pixel-observed mask.  Probe on 1,148 validation lows: centre 46.6 -> 42.6 km, depth of deep storms 18.2 -> 14.1 hPa.
 (2) FINE FLOW VIEW.  ERA5 analysed wind at 1 degree, 850/700/500/300/200 hPa, issue time, +-10 degrees around each low: an encoder
     of the patch, and the mean wind per level in the ring 3-7 degrees from the low (the storm's own circulation left out) and inside 3 degrees.
 (3) ROUTE STEP.  The wind that moves the storm is a learned mix of that fine issue-time ring wind (level weights learned per storm,
     start: equal over five levels) and the background's forecast wind (as 1.3.56): the mix starts at 0.82 fine for the first step and
     0.12 at +120 h and is learned per storm and lead.  Gain, free correction, direct route and route blend as 1.3.56.
No forecast from any other system, no best-track input, nothing after the issue time.  1.3.56 header follows.

TrackFormer 1.3.56: the storm head gets a second, DIRECT route and a free wind gain.  Research note section 40.
Why: on the 17 shared cases 1.3.55 is behind the 1.2 route model only on the route (359 vs 316 km), by 59 km at +6 h, 11-25 km from
+24 to +96 h and 130-170 km at +108..+120 h; fast storms that have turned north are forecast at about 0.62 of their true speed.
The 1.3.53/1.3.55 head moves a storm only step by step: step = a weighted MEAN of the background's 850/500/200 hPa forecast winds
(weights sum to one, so the smoothed, too-weak forecast wind can never be exceeded) + a correction of at most 80 km per 6 h.
Changes to each of the three storm heads (background committee, inputs, labels, splits unchanged):
  1. wind gain: step = gain x blended wind + correction, gain learned per storm and step, 0.5-2.5, starts at 1;
  2. direct route: a second branch predicts the whole 20-lead route at once from the storm's start state, the background features
     10 and 20 degrees poleward / north-west / north-east of it and the box-mean features (the way the 1.2 route model works);
  3. the two routes are blended with a learned weight per lead and storm (starts at 12% direct); the direct route has its own loss.
No forecast from any other system, no best-track input, nothing after the issue time.  1.3.55 header follows.

TrackFormer 1.3.55: a committee background and three averaged storm heads.  Research note section 37.
BACKGROUND (nothing trained): the pressure and temperature forecast is the plain MEAN of three independently trained, pinned networks
that differ in inputs and loss - 1.3.51 epoch 3 (ten wide-area fields), 1.3.46 epoch 4 and 1.3.47 epoch 3 (wide pressure and
temperature, box winds; 1.3.47 amplitude-weighted).  Measured on the 17 shared cases before building: box pressure 1.76/3.14/3.80 hPa
against 1.91/3.14/4.01 for 1.3.53 (the 50 input-noise members of ONE network had given no gain).  Each network gets exactly the
inputs it was trained with, all analyses at or before the issue time.  Qualification checks that the two older members reproduce
their saved forecasts.
STORM HEAD (trained here): three heads of the 1.3.53 design (fine storm view), different initial weights, trained together for
3 epochs on the 1.3.51 member with the along-track speed term prepared for 1.3.54; their outputs are averaged.
Map = committee background - storm probability x existence probability x depth x 100 km core.
No forecast from any other system, no best-track input, nothing after the issue time.  1.3.54 header follows (its background
training and stop rule are NOT used here: background epochs = 0).

TrackFormer 1.3.54: the pressure map north of 20N, and storm speed.  Research note sections 35-36.
BACKGROUND (trained here): the 1.3.51 wide-area network, WARM-STARTED from its pinned epoch-3 weights and trained three more epochs
with one change to the loss: the sea-level-pressure error inside the Western Pacific box north of 20N counts three times
(1.3.53's box error is 4.7 hPa at 20-40N and 7.5 hPa at 40-60N at +120 h against 1.75 hPa in the tropics, and decides the box score).
Lower learning rate (peak 2e-4, cosine to zero).  1.3.51's validation box error was still falling at epoch 3 (1.95/3.59/4.98 hPa).
Sealed rule: if after the SECOND background epoch the validation box pressure is not below the 1.3.51 epoch-3 values at +72 h
(3.585) or at +120 h (4.975), the run stops there (gate-stop.json) and the storm head is not trained.
STORM HEAD (1.3.53 design incl. the fine storm view, fresh, then trained on the new background): two changes - 3 epochs instead of 6
(1.3.53's late-lead route degraded after epoch 2-3), and an added speed term: the error component ALONG the real storm's motion is
penalised separately (81% of the +30..+72 h route error on the 17 shared cases was speed, the forecast 90 km behind on average).
Inputs are unchanged from 1.3.53: analyses at or before the issue time only; no other model's forecast; no best-track input.
1.3.53 header follows.

TrackFormer 1.3.53: a fine-grid view of each found low, on the frozen 1.3.51 wide-area background.
As 1.3.52 v2 (depth given existence, existence probability, own storm table) with one new input to the storm head: for each found
low, a 41x41 patch (+-5 degrees at 0.25 degree) of ERA5 sea-level pressure AT THE ISSUE TIME, centred on the low's coarse-map
position.  ERA5 is a reanalysis (an analysis valid at that time, not a forecast).  A small convolution network reads the patch and
feeds the start correction and the storm's initial state (hence storm probability, depth and existence).  The 2.5 degree maps
cannot resolve a storm core: with the fine patch a probe halved the start error (105 -> 49 km) and raised the correlation of
estimated with true central pressure from 0.36 to 0.68.
The fine pressure was downloaded only for archive times with a storm-labelled low (20,046 of 57,975 training issues), so the storm
head is trained and route-validated on those issues only; non-storm lows at those times are the negatives.  The model is given NO
flag saying whether fine data exists.  Its storm probability is therefore calibrated for times with at least one storm in the
basin (recorded limitation).  No forecast from any other model, no best-track or agency data, nothing after the issue time is an
input.  1.3.52 header follows.

TrackFormer 1.3.52 (v2: v1 crashed at its first scoring pass on 18 November 04:41 UTC - the storm-table writer was handed a GPU tensor
where a number was needed; fixed, and qualification now exercises the saving path.  Model, labels and plan are unchanged.)
TrackFormer 1.3.52: storm intensity given that the storm exists, on the frozen 1.3.51 wide-area background.
The background (pinned 1.3.51 epoch-3 weights) is loaded and NOT trained.  The storm head is the 1.3.49 design with three changes:
(1) the core depth is trained ONLY on leads where the storm is in the best-track record (it is the depth IF the storm exists);
    1.3.44-1.3.51 also trained it toward zero on every lead after a record ended, so cores filled (54% zeros at +48 h, 87% at +120 h);
(2) a separate probability that the storm still exists at each lead, trained on existence labels whose end time is corrected
    (the track archive stops 24 h before a storm's real end; that tail is left unlabelled instead of being called "gone");
(3) the model writes its own storm table - position, central pressure (= its background pressure at the storm position minus the
    depth) and existence probability for each lead - as 1.2 and WeatherNext do.
Map = background - storm probability x existence probability x depth x 100 km core (the expected map).
No forecast from any other model, no best-track or agency data, nothing after the issue time is an input.  1.3.51 header follows.

TrackFormer 1.3.51: wide-area upper-air background + the 1.3.49 storm head.
Background (trained here, fresh): inputs are nine past frames -48..0 h of TEN analysed fields over the whole 90-0N, 40-240E area
(sea-level pressure, near-surface temperature, 850 hPa temperature, 500 hPa height, u and v wind at 850/500/200 hPa; 2.5 degree
NCEP/NCAR reanalysis), plus latitude, longitude, land fraction, elevation, day-of-year and hour.  One pass forecasts all ten fields
over the whole area for all 20 leads.  1.3.46-1.3.50 had winds and height only inside 60-0N, 100-180E; the trough and jet over
China, Siberia and the Arctic were invisible.  Losses: area-weighted squared error per field, pressure amplitude weighting and
spread term as 1.3.47.  The storm head (1.3.49 design, unchanged) reads the Western Pacific part of that forecast.
No forecast from any other model, no best-track or agency data, nothing after the issue time is an input.  1.3.49 header follows.

TrackFormer 1.3.49: storm steps that see the forecast around the storm, on the frozen 1.3.47 background.
As 1.3.48 (learned start correction, wind-steered stepping, depth, probability) with two changes to each 6 h step:
(1) the step reads a +-7.5 degree patch (7x7 points) of the background's OWN forecast maps (all 8 box channels) at that lead, centred
    on the storm's current position - 1.3.45-1.3.48 saw only the point wind and lead-independent features;
(2) the steering wind is a learned blend of the 850, 500 and 200 hPa winds (each averaged over +-5 degrees), instead of a fixed
    850+500 mean; the blend starts at 0.49/0.49/0.02 and can change per storm and lead.
The background is loaded and not trained; the storm-core head is trained from scratch.  1.3.48 header follows.

TrackFormer 1.3.48: storm cores that first correct their own starting position, on the frozen 1.3.47 background.
The background network (pinned 1.3.47 epoch-3 weights: wide + Arctic pressure and temperature, amplitude-weighted) is loaded and NOT trained.
The storm-core head is new and trained from scratch: before stepping, it moves each found low from its coarse-map position to a corrected
start (offset bounded to 200 km, predicted from a +-10 degree patch of the box maps at issue time and pressure 6/12/24 h earlier);
then wind-steered stepping, depth and storm probability exactly as 1.3.45-1.3.47.  No input variation.  1.3.47 header follows.

TrackFormer 1.3.47: 1.3.46 warm-started (pinned 1.3.46 epoch-5 weights: background + storm cores) and trained on with two changes.
(1) Amplitude weighting: the wide-area pressure error is weighted by 1 + |true pressure - area mean| in units of the pressure standard
    deviation, so strong highs and lows count more (1.3.46 forecast the peak of the winter high over China 2.5-5.6 hPa too weak).
(2) Input variation during training only: the past maps are randomly sharpened or smoothed (deviation from the 3x3 mean scaled by
    0.6-1.6, separately for pressure, temperature and the box winds/height) and temperature gets a random offset (sigma 1.5 K), so the
    model depends less on the exact smoothness of one analysis source (1.3.46 gave the Cempaka typhoon a 1% storm probability on
    inputs made from GFS analyses).  Targets are never altered.
Model, inputs, outputs, found lows, labels and splits are unchanged.  1.3.46 header follows.

TrackFormer 1.3.46: 1.3.45 + near-surface temperature and a pressure/temperature forecast over the whole 90-0N, 40-240E area.

Inputs (prediction): nine past frames -48..0 h of sea-level pressure AND near-surface (0.995 sigma) air temperature on 90-0N, 40-240E
(2.5 degree NCEP/NCAR reanalysis); H500 and u/v 850/500/200 hPa inside 60-0N, 100-180E only; latitude, longitude, land fraction,
elevation, day-of-year, hour.  Lows are found in the box's own past pressure maps by a fixed rule (objects.npz).  No supplied storm ID,
centre, motion or intensity; no future field or guidance.  IBTrACS is training labels and scoring only.
Stage 1: background network.  One pass gives (a) all 20 leads x 8 channels of the Western Pacific box (as 1.3.45, used by the storm
cores) and (b) all 20 leads of sea-level pressure and temperature over the WHOLE input area, so the continental high over China/Siberia
and the Arctic are forecast, not only read.  A spread term asks the large-area pressure to keep the true spatial spread (highs flatten
under a plain squared error).
Stage 2: wind-steered storm cores exactly as 1.3.45.
Output maps: box pressure at 0.25 degree = box background - probability x depth cores; large-area pressure and temperature at 2.5 degree.
FP32 MPS, no CPU neural fallback.  One run per sealed folder; never resumed.
commands: qualify | seal | run --manifest-sha256 PIN      (all with --output RUN_DIR)
"""
import argparse, csv, datetime, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np, torch, netCDF4
from torch import nn
from torch.nn import functional as F

ap = argparse.ArgumentParser(); ap.add_argument('command'); ap.add_argument('--output', required=True); ap.add_argument('--manifest-sha256', default='')
ARGS = ap.parse_args(); OUT = Path(ARGS.output); PLAN = json.loads((OUT / 'plan.json').read_text()); ROOT = Path(PLAN['project_root']); DEV = torch.device('mps')
K = PLAN['max_objects']; SIGMA = PLAN['core_sigma_km']; Y0, Y1, X0, X1 = PLAN['domain_rows_cols']; BY, BX = 12 - Y0, 24 - X0; CW = torch.tensor(PLAN['channel_loss_weights'], dtype=torch.float32)


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def say(event, **v): print(json.dumps(dict(event=event, updated_utc=stamp(), **v), allow_nan=False), flush=True)
def save_json(p, d):
    t = Path(str(p) + '.tmp'); t.write_text(json.dumps(d, indent=1, allow_nan=False)); os.replace(t, p)
def km(la, lo, LA, LO):
    p1, p2 = np.radians(la), np.radians(LA); a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(LO - lo) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class Data:
    def __init__(self):
        A = np.load(ROOT / PLAN['archive']); O = np.load(OUT / 'objects.npz'); n = int(O['frames'])          # frames after 2023 are never read
        self.T = (A['time'][:n] // 10**9).astype('i8'); assert sha(OUT / 'objects.npz') == PLAN['objects_sha256']
        self.slp = np.load(ROOT / PLAN['slp_atlas'], mmap_mode='r')[:n].astype('f4')
        X = np.concatenate((self.slp[:, None], A['q'][:n].astype('f4') * A['scale'][None, :, None, None] + A['offset'][None, :, None, None]), 1)
        self.mean = O['mean'].astype('f4'); self.std = O['std'].astype('f4'); self.Xn = torch.from_numpy((X - self.mean[None, :, None, None]) / self.std[None, :, None, None]).to(DEV); del X
        parts = []                                                                              # SLP 90..0N, 40..240E from the NCEP files behind the 1.2 atlas
        for y in range(1980, 1980 + 200):
            f = ROOT / PLAN['global_slp_dir'] / f'slp.{y}.nc'
            if sum(len(p) for p in parts) >= n: break
            with netCDF4.Dataset(f) as d:
                a = np.asarray(d.variables['slp'][:, 0:37, 16:97], dtype='f4'); parts.append(a / 100. if float(a.mean()) > 5000 else a)
        big = np.concatenate(parts)[:n]; assert big.shape == (n, 37, 81) and float(np.abs(big[::997, 12:37, 24:57] - self.slp[::997]).max()) < 1.0
        self.big = torch.from_numpy((big - self.mean[0]) / self.std[0]).to(DEV); del big, parts
        parts = []
        for y in range(1980, 1980 + 200):
            if sum(len(p) for p in parts) >= n: break
            with netCDF4.Dataset(ROOT / PLAN['global_air_dir'] / f'air.sig995.{y}.nc') as d: parts.append(np.asarray(d.variables['air'][:, 0:37, 16:97], dtype='f4'))
        air = np.concatenate(parts)[:n]; assert air.shape == (n, 37, 81) and 180 < float(air[::997].mean()) < 320
        um = np.array([PLAN['t850_mean_K']] + [float(v) for v in self.mean[1:8]], 'f4'); us = np.array([PLAN['t850_std_K']] + [float(v) for v in self.std[1:8]], 'f4'); ups = []
        for j, name in enumerate(('air850', 'hgt500', 'uwnd850', 'vwnd850', 'uwnd500', 'vwnd500', 'uwnd200', 'vwnd200')):   # same order and scaling as the box channels 1..7, with T850 first
            a = np.concatenate([np.load(ROOT / PLAN['upper_air_dir'] / f'{name}.{y}.npy') for y in range(1980, 2027)])[:n]; assert a.shape == (n, 37, 81) and np.isfinite(a).all() and float(np.abs(a).reshape(n, -1).max(1).min()) > 0
            ups.append(torch.from_numpy(((a - um[j]) / us[j]).astype('f2'))); del a
        self.up = torch.stack(ups, 1); del ups; self.um, self.us = um, us       # (n,8,37,81) half precision, kept in main memory (3 GB): with it on the GPU the first qualification used 19 GB and ran 12x slower; each batch is copied over
        self.tmean, self.tstd = float(PLAN['temperature_mean_K']), float(PLAN['temperature_std_K']); self.air_K = air; self.bigT = torch.from_numpy((air - self.tmean) / self.tstd).to(DEV); del parts
        self.lat = A['lat'].astype('f4'); self.lon = A['lon'].astype('f4'); self.idx = {int(t): i for i, t in enumerate(self.T)}
        self.train = O['train']; self.val = O['validation']
        assert sha(OUT / 'p0-hint.npy') == PLAN['p0_hint_sha256']; self.hint = torch.from_numpy(np.load(OUT / 'p0-hint.npy')[:n]).float().to(DEV)   # 1.3.65 (n,K) hPa: see plan 'p0_hint'
        frow = np.full(n, -1, 'i8'); fines = []; base = 0                                   # fine (0.25 degree) ERA5 sea-level pressure at issue times, int16 tenths of hPa, kept in main memory
        for key in ('fine_slp_dir', 'fine_slp_extra_dir', 'fine_slp_routes_dir'):   # inference copy: + issue times after 2023
            d_ = ROOT / PLAN[key]; assert sha(d_ / 'slp_tenths_hpa.int16.npy') == PLAN[key + '_sha256']; a = np.load(d_ / 'slp_tenths_hpa.int16.npy', mmap_mode='r'); fr = np.load(d_ / 'frames.npy'); assert a.shape == (len(fr), 241, 321) and int(fr.max()) < n and (frow[fr] < 0).all()
            frow[fr] = base + np.arange(len(fr)); base += len(fr); fines.append(a)
        class _Fine:   # 1.3.61 v2: the fine pressure stays on disk and rows are read when asked for (v1 held 3.8 GB of it in memory and the machine swapped)
            def __init__(s, parts): s.parts = parts; s.ends = np.cumsum([len(p) for p in parts])
            def __getitem__(s, r):
                r = np.atleast_1d(np.asarray(r)); k = np.searchsorted(s.ends, r, side='right'); st = np.concatenate(([0], s.ends))
                return torch.from_numpy(np.stack([np.array(s.parts[int(a)][int(b - st[a])]) for a, b in zip(k, r)]))
        self.fine = _Fine(fines); self.frow = torch.from_numpy(frow)
        d_ = ROOT / PLAN['fine_wind_dir']; rc_ = json.loads((d_ / 'receipt.json').read_text()); assert rc_['sha256'] == PLAN['fine_wind_sha256'] and sha(d_ / 'has.npy') == rc_['has_sha256']; w0_ = np.load(d_ / 'uv_centi_ms.int16.npy', mmap_mode='r'); h0_ = np.load(d_ / 'has.npy'); e_ = ROOT / PLAN['fine_wind_routes_dir']; assert sha(e_ / 'wind1deg_centi_ms.int16.npy') == PLAN['fine_wind_routes_sha256']; w1_ = np.load(e_ / 'wind1deg_centi_ms.int16.npy', mmap_mode='r'); f1_ = np.load(e_ / 'frames.npy'); r1_ = {int(f): k for k, f in enumerate(f1_)}
        class _Wind:   # extended-inference copy: sealed wind file for the sealed frames, the 2024-2026 issue-time file after
            def __getitem__(s, i): return w1_[r1_[int(i)]] if int(i) in r1_ else w0_[i]
        self.wind = _Wind(); self.whas = np.zeros(n, bool); self.whas[:len(h0_)] = h0_; self.whas[f1_] = True   # 1.3.58: ERA5 1 degree u,v at 850/700/500/300/200 hPa, read from disk
        d_ = ROOT / PLAN['fine_wind10m_dir']; rc_ = json.loads((d_ / 'receipt.json').read_text()); assert rc_['sha256'] == PLAN['fine_wind10m_sha256'] and np.load(d_ / 'done.npy').all(); a10_ = np.load(d_ / 'uv_centi_ms.int16.npy', mmap_mode='r'); f10 = np.load(d_ / 'frames.npy'); e_ = ROOT / PLAN['fine_wind10m_routes_dir']; assert sha(e_ / 'w10_centi_ms.int16.npy') == PLAN['fine_wind10m_routes_sha256']; b10_ = np.load(e_ / 'w10_centi_ms.int16.npy', mmap_mode='r'); g10 = np.load(e_ / 'frames.npy')
        class _W10:   # extended-inference copy: sealed file rows first, then the 2024-2026 issue-time rows
            def __getitem__(s, j): return a10_[j] if j < len(f10) else b10_[j - len(f10)]
        self.w10 = _W10(); self.w10row = np.full(n, -1, 'i8'); self.w10row[f10] = np.arange(len(f10)); self.w10row[g10] = len(f10) + np.arange(len(g10)); assert (self.w10row[frow >= 0] >= 0).all()   # 1.3.60: ERA5 0.25 degree 10 m u,v at the same frames as the fine pressure (no new 'data exists' information), read from disk
        y21, x21 = torch.meshgrid(torch.linspace(-10, 10, 21), torch.linspace(-10, 10, 21), indexing='ij'); self.wy = y21[None, None].to(DEV); self.wx = x21[None, None].to(DEV)
        self.train_all = self.train; self.train = self.train[frow[self.train] >= 0]; self.valf = self.val[frow[self.val] >= 0]      # storm head trains / is route-validated only where the fine pressure exists
        y41, x41 = torch.meshgrid(torch.linspace(-5, 5, 41), torch.linspace(-5, 5, 41), indexing='ij'); self.fy = y41[None, None].to(DEV); self.fx = x41[None, None].to(DEV)
        G = np.load(ROOT / PLAN['geography']); gi = [int(np.argmin(abs(G['latitude'] - a))) for a in self.lat]; gj = [int(np.argmin(abs(G['longitude'] - a))) for a in self.lon]
        LA, LO = np.meshgrid(self.lat, self.lon, indexing='ij'); gl = 90 - 2.5 * np.arange(37); go = 40 + 2.5 * np.arange(81); GA, GO = np.meshgrid(gl, go, indexing='ij')
        bi = [int(np.argmin(abs(G['latitude'] - a))) for a in gl]; bj = [int(np.argmin(abs(G['longitude'] - a))) for a in go]
        self.static = torch.tensor(np.stack([GA / 90, (GO - 140) / 100, G['land_fraction'][np.ix_(bi, bj)], G['elevation_m'][np.ix_(bi, bj)] / 4000]), dtype=torch.float32, device=DEV); self.wbig = torch.tensor(np.cos(np.radians(GA)).clip(.05), dtype=torch.float32, device=DEV)[None, None]
        self.mask = torch.zeros(1, 1, 37, 81, device=DEV); self.mask[:, :, 12:37, 24:57] = 1
        self.emph = torch.ones(1, 1, 37, 81, device=DEV); self.emph[:, :, 12:29, 24:57] = float(PLAN['box_north_pressure_weight'])   # box rows 60..20N
        self.wlat = torch.tensor(np.cos(np.radians(LA)), dtype=torch.float32, device=DEV)[None, None]
        g = lambda k: torch.from_numpy(O[k]).to(DEV)
        self.cand = g('cand').float(); self.cvalid = g('cand_valid'); self.motion = g('motion').float(); self.nback = g('n_back').float(); self.storm = g('storm')
        self.row = g('label_row').long()                                                    # (n,K) index into label arrays, -1 if none
        self.lpos = g('label_offset_km').float(); self.lpm = g('label_offset_mask'); self.ldep = g('label_depth_hpa').float(); self.ldm = g('label_depth_mask')
        R_ = np.load(OUT / 'recentre-labels.npz'); assert sha(OUT / 'recentre-labels.npz') == PLAN['recentre_labels_sha256']; self.loff0 = torch.from_numpy(R_['offset0_km']).to(DEV).float(); self.lo0m = torch.from_numpy(R_['offset0_mask']).to(DEV)
        E_ = np.load(OUT / 'existence-labels.npz'); assert sha(OUT / 'existence-labels.npz') == PLAN['existence_labels_sha256']; self.lalive = torch.from_numpy(E_['exists']).to(DEV); self.lknown = torch.from_numpy(E_['known']).to(DEV)
        self.hist = torch.arange(-8, 1, device=DEV); self.fut = torch.arange(1, 21, device=DEV)

    def clock(self, ii):
        t = self.T[ii.cpu().numpy()]; doy = 2 * math.pi * ((t % 31556952) / 31556952); hr = 2 * math.pi * ((t % 86400) / 86400)
        return torch.tensor(np.stack([np.sin(doy), np.cos(doy), np.sin(hr), np.cos(hr)], 1), dtype=torch.float32, device=DEV)

    def inputs(self, ii):
        cl = self.clock(ii); B = len(ii); h = ii[:, None] + self.hist[None]
        x = torch.cat((self.big[h], self.bigT[h], self.up[h.cpu()].to(DEV).float().transpose(1, 2).flatten(1, 2), self.static[None].expand(B, -1, -1, -1), cl[:, :, None, None].expand(-1, -1, 37, 81)), 1)
        return x, cl                                                                    # 9 + 9 + 72 + 4 + 4 = 98 channels

    def targets_big(self, ii):   # (B,200,37,81), field-major: pressure x20 leads, near-surface temperature x20, then the 8 upper-air fields x20 each; changes from the issue map
        f = ii[:, None] + self.fut[None]; u = (self.up[f.cpu()].to(DEV).float() - self.up[ii.cpu()].to(DEV).float()[:, None]).transpose(1, 2).flatten(1, 2)
        return torch.cat((self.big[f] - self.big[ii][:, None], self.bigT[f] - self.bigT[ii][:, None], u), 1)

    def fine_patches(self, ii, cand):   # (B*K,1,41,41): issue-time fine pressure around each found low, (hPa - 1010) / 10
        r = self.frow[ii.cpu()]; assert bool((r >= 0).all()), 'issue time without fine pressure'; B, Kk = cand.shape[:2]
        f = ((self.fine[r].to(DEV).float() / 10. - 1010.) / 10.)[:, None]; lat0, lon0 = cand[..., 0], cand[..., 1]
        w = torch.from_numpy(np.stack([np.array(self.w10[int(self.w10row[int(i)])]) for i in ii.cpu().numpy()])).to(DEV).float() / 1000.; f = torch.cat((f, w), 1)   # + 10 m u, v in 10 m/s
        g = torch.stack((((lon0[..., None, None] + self.fx) - 100) / 40 - 1, 1 - (lat0[..., None, None] + self.fy) / 30), -1).reshape(B, Kk * 41, 41, 2)
        x = F.grid_sample(f, g, mode='bilinear', padding_mode='border', align_corners=True).reshape(B, 3, Kk, 41, 41).transpose(1, 2).reshape(B * Kk, 3, 41, 41)
        return x[:, :1], self.wind_patches(ii, cand), x[:, 1:], self.hint[ii]   # 1.3.65: + present central pressure estimate of each low (hPa)

    def wind_patches(self, ii, cand):   # issue-time ERA5 1 degree wind around each found low: patch (B*K,10,21,21) in 10 m/s [u x5 levels, v x5], and (B,K,20) m/s: ring 3-7 degrees u x5, v x5, then disc inside 3 degrees u x5, v x5
        B, Kk = cand.shape[:2]; idx = ii.cpu().numpy(); assert bool(self.whas[idx].all()), 'issue time without fine wind'; f = torch.from_numpy(np.stack([np.array(self.wind[int(i)]) for i in idx])).to(DEV).float().reshape(B, 10, 61, 81) / 100.; lat0, lon0 = cand[..., 0], cand[..., 1]
        g = torch.stack((((lon0[..., None, None] + self.wx) - 100) / 40 - 1, 1 - (lat0[..., None, None] + self.wy) / 30), -1).reshape(B, Kk * 21, 21, 2); p = F.grid_sample(f, g, mode='bilinear', padding_mode='border', align_corners=True).reshape(B, 10, Kk, 21, 21).transpose(1, 2)   # (B,K,10,21,21), rows south to north
        d = torch.sqrt(self.wy ** 2 + (self.wx * torch.deg2rad(lat0).cos().clamp_min(.2)[..., None, None]) ** 2); ring = ((d >= 3) & (d <= 7)).float()[:, :, None]; disc = (d < 3).float()[:, :, None]
        vec = torch.cat(((p * ring).sum((3, 4)) / ring.sum((3, 4)), (p * disc).sum((3, 4)) / disc.sum((3, 4))), -1)
        return (p / 10.).reshape(B * Kk, 10, 21, 21), vec


    def patch_source(self, ii):   # box maps the core head may look at around each low: 8 channels at issue time + SLP 24 h earlier
        return torch.cat((self.Xn[ii], self.Xn[ii - 1][:, :1], self.Xn[ii - 2][:, :1], self.Xn[ii - 4][:, :1]), 1)   # 8 channels at issue time + pressure 6, 12, 24 h earlier

    def targets(self, ii):
        return (self.Xn[ii[:, None] + self.fut[None]] - self.Xn[ii][:, None]).flatten(1, 2)                     # (B,160,25,33), lead-major


class Block(nn.Module):
    def __init__(s, w, d):
        super().__init__(); s.a = nn.Conv2d(w, w, 3, padding=d, dilation=d, padding_mode='replicate'); s.b = nn.Conv2d(w, w, 3, padding=1, padding_mode='replicate'); s.n = nn.GroupNorm(8, w)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(s.n(x)))))


class Environment(nn.Module):
    """Dilated residual network on the whole 37x81 area.  It forecasts ten fields x 20 leads there; the storm head is handed the
    Western Pacific part in the layout it has always used (20 leads x [pressure, H500, u850, v850, u500, v500, u200, v200])."""
    def __init__(s, w):
        super().__init__(); s.inp = nn.Conv2d(98, w, 3, padding=1, padding_mode='replicate'); s.blocks = nn.Sequential(*[Block(w, d) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 1)])
        s.wide = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 200, 1)); nn.init.zeros_(s.wide[-1].weight); nn.init.zeros_(s.wide[-1].bias)
    def forward(s, x, wide=False):
        f = s.blocks(s.inp(x)); h = f[:, :, BY:BY + 25, BX:BX + 33]; wd = s.wide(f); B = len(x)
        box = wd.reshape(B, 10, 20, 37, 81)[:, [0, 3, 4, 5, 6, 7, 8, 9]][:, :, :, BY:BY + 25, BX:BX + 33].transpose(1, 2).flatten(1, 2)
        return (box, h, wd) if wide else (box, h)


class EnvOld(nn.Module):
    """The 1.3.46 / 1.3.47 background network, copied unchanged from their sealed code: 90 input channels (9 frames of wide pressure
    and temperature, 63 box wind/height channels placed in the wide grid, box mask, 4 static, 4 calendar); 160 box outputs
    (20 leads x 8 channels) and 40 wide outputs (pressure x20, temperature x20)."""
    def __init__(s, w):
        super().__init__(); s.inp = nn.Conv2d(90, w, 3, padding=1, padding_mode='replicate'); s.blocks = nn.Sequential(*[Block(w, d) for d in (1, 2, 4, 8, 16, 1, 2, 4, 8, 1)])
        s.out = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 160, 1)); s.wide = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 40, 1))
    def forward(s, x, wide=False):
        f = s.blocks(s.inp(x)); h = f[:, :, BY:BY + 25, BX:BX + 33]
        return (s.out(h), h, s.wide(f)) if wide else (s.out(h), h)


OLDS = []   # the two older committee members, filled by build()


@torch.no_grad()
def old_inputs(data, ii):   # exactly Data.inputs of the sealed 1.3.46 / 1.3.47 code
    cl = data.clock(ii); B = len(ii); hh = ii[:, None] + data.hist[None]; r = torch.zeros(B, 63, 37, 81, device=DEV); r[:, :, 12:37, 24:57] = data.Xn[hh][:, :, 1:].flatten(1, 2)
    return torch.cat((data.big[hh], data.bigT[hh], r, data.mask.expand(B, -1, -1, -1), data.static[None].expand(B, -1, -1, -1), cl[:, :, None, None].expand(-1, -1, 37, 81)), 1)


@torch.no_grad()
def committee(data, ii, out, wd):
    """Mean over the members of the box pressure change (B,20,25,33) and of the wide pressure and temperature change (B,40,37,81)."""
    B = len(ii); P = [out.reshape(B, 20, 8, 25, 33)[:, :, 0]]; Wd = [wd[:, :40]]
    if OLDS:
        xo = old_inputs(data, ii)
        for e in OLDS: o, _, w = e(xo, True); P.append(o.reshape(B, 20, 8, 25, 33)[:, :, 0]); Wd.append(w)
    return torch.stack(P).mean(0), torch.stack(Wd).mean(0)


class Heads(nn.Module):
    """Several storm heads with different initial weights; trained side by side, outputs averaged."""
    def __init__(s, n, *a): super().__init__(); s.m = nn.ModuleList([Cores(*a) for _ in range(n)])
    def each(s, *a): return [m(*a) for m in s.m]
    def forward(s, *a): o = s.each(*a); return tuple(torch.stack([x[k] for x in o]).mean(0) for k in range(5))


def at(field, lat, lon):
    """Bilinear sample of a box field (B,C,25,33) at (B,K) positions; positions carry no gradient (stable on MPS)."""
    g = torch.stack(((lon - 100) / 40 - 1, 1 - lat / 30), -1).detach()[:, :, None]
    return F.grid_sample(field, g, mode='bilinear', padding_mode='border', align_corners=True)[..., 0].transpose(1, 2)


class Cores(nn.Module):
    def __init__(s, w, wc, mean, std):
        super().__init__(); s.patch = nn.Sequential(nn.Conv2d(11, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        s.fine = nn.Sequential(nn.Conv2d(2, 32, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(), nn.Linear(64 * 36, 128), nn.GELU())
        s.wenc = nn.Sequential(nn.Conv2d(10, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(), nn.Linear(64 * 36, 128), nn.GELU())   # 1.3.58 fine flow view
        s.flev = nn.Linear(wc, 5); s.fmix = nn.Linear(wc, 1); s.fmix_lead = nn.Parameter(torch.tensor([1.5, .8, .1, -.8, -1.8, -3.] + [-4.] * 14)); nn.init.zeros_(s.flev.weight); nn.init.zeros_(s.flev.bias); nn.init.zeros_(s.fmix.weight); nn.init.zeros_(s.fmix.bias)
        s.cmap = nn.Sequential(nn.Conv2d(5, 24, 5, padding=2), nn.GELU(), nn.Conv2d(24, 32, 3, padding=2, dilation=2), nn.GELU(), nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GELU(), nn.Conv2d(32, 3, 3, padding=1)); s.register_buffer('g41', torch.arange(29.) + 6.)   # v2: central 29x29 cells (+-3.5 degrees), 24-32 channels (v1's 64 channels on 41x41 needed 28 GB)   # 1.3.60 start map
        s.ra = nn.Sequential(nn.Conv2d(5, 32, 5, stride=2, padding=2), nn.GELU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1), nn.GELU())   # 1.3.61 recogniser: is this low a tropical storm?  fine pressure + 10 m wind view
        s.rb = nn.Sequential(nn.Conv2d(10, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU()); s.ro = nn.Sequential(nn.Linear(96 * 2 + 64 * 2 + 10, 256), nn.GELU(), nn.Linear(256, 1))   # ... + five-level 1 degree wind view + the low's scalars
        s.init = nn.Sequential(nn.Linear(w + 64 + 11 + 128 + 128 + 20, wc), nn.GELU(), nn.Linear(wc, wc), nn.GELU()); s.feat = nn.Linear(w, wc); s.small = nn.Linear(13, wc); s.local = nn.Sequential(nn.Conv2d(8, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 48, 3), nn.GELU(), nn.Conv2d(48, 48, 3), nn.GELU()); s.localf = nn.Linear(48, wc); s.blend = nn.Linear(wc, 3); s.lead = nn.Parameter(torch.randn(20, wc) * .02)
        s.rec = nn.Sequential(nn.Linear(64 * 25 + 5 + 128, 256), nn.GELU(), nn.Linear(256, 2)); s.cell = nn.GRUCell(wc, wc); s.pos = nn.Sequential(nn.LayerNorm(wc), nn.Linear(wc, 2)); s.dep = nn.Sequential(nn.LayerNorm(wc), nn.Linear(wc, 1)); s.alive = nn.Sequential(nn.LayerNorm(wc), nn.Linear(wc, 1)); s.cls = nn.Linear(wc, 1)
        s.gain = nn.Linear(wc, 1); s.far = nn.Linear(w, wc); s.direct = nn.Sequential(nn.Linear(wc * 3, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 40)); s.mix = nn.Linear(wc, 20); s.direct_off = None   # 1.3.56
        nn.init.zeros_(s.gain.weight); nn.init.constant_(s.gain.bias, -1.0986); nn.init.zeros_(s.direct[-1].weight); nn.init.zeros_(s.direct[-1].bias); nn.init.zeros_(s.mix.weight); nn.init.constant_(s.mix.bias, -2.)
        nn.init.zeros_(s.pos[-1].weight); nn.init.zeros_(s.pos[-1].bias); nn.init.zeros_(s.blend.weight); nn.init.zeros_(s.cls.weight); nn.init.zeros_(s.cls.bias)
        with torch.no_grad(): s.blend.bias.copy_(torch.tensor([0., 0., -1.2]))   # 1.3.65: the 200 hPa wind starts at 13 percent of the steering (was 2): strong storms are steered by the deep layer
        y7, x7 = torch.meshgrid(torch.linspace(-7.5, 7.5, 7), torch.linspace(-7.5, 7.5, 7), indexing='ij'); s.register_buffer('qy', y7[None, None]); s.register_buffer('qx', x7[None, None])
        yy, xx = torch.meshgrid(torch.linspace(-10, 10, 9), torch.linspace(-10, 10, 9), indexing='ij'); s.register_buffer('py', yy[None, None]); s.register_buffer('px', xx[None, None])
        s.register_buffer('wmean', torch.tensor(mean[2:8], dtype=torch.float32)[None, None, :, None, None]); s.register_buffer('wstd', torch.tensor(std[2:8], dtype=torch.float32)[None, None, :, None, None])

    def steering(s, out, issue):
        """Background's own forecast state at issue time and leads 1..19 (B,20,8,25,33, normalised) and its 850/500/200 hPa winds
        averaged over +-5 degrees (B,20,6,25,33) m/s: u850, v850, u500, v500, u200, v200."""
        fields = torch.cat((issue[:, None], issue[:, None] + out.reshape(-1, 20, 8, 25, 33)[:, :19]), 1); w = (fields[:, :, 2:8] * s.wstd + s.wmean).flatten(0, 1)
        return fields, F.avg_pool2d(F.pad(w, (2, 2, 2, 2), mode='replicate'), 5, 1).reshape(-1, 20, 6, 25, 33)

    def forward(s, h, out, issue, source, cand, motion, nback, clock, fine):
        """h (B,W,25,33) background features; out (B,160,25,33) its forecast; issue (B,8,25,33) issue-time box maps (normalised);
        source (B,9,25,33); cand (B,K,3) lat,lon,anomaly; motion (B,K,2) km/6h.  Returns offsets km (B,K,20,2), depth hPa (B,K,20), logit (B,K)."""
        fine, (wpatch, wvec), w10, hint = fine; B, Kk = cand.shape[:2]; hf = ((hint + (torch.randn_like(hint) * 3. if s.training else 0.)) - 1000.)[..., None] / 25.; lat0, lon0 = cand[..., 0], cand[..., 1]; cos0 = torch.deg2rad(lat0).cos().clamp_min(.2)
        g = torch.stack((((lon0[..., None, None] + s.px) - 100) / 40 - 1, 1 - (lat0[..., None, None] + s.py) / 30), -1).reshape(B, Kk * 9, 9, 2)
        p = F.grid_sample(source, g, mode='bilinear', padding_mode='border', align_corners=True).reshape(B, 11, Kk, 9, 9).transpose(1, 2).reshape(B * Kk, 11, 9, 9)
        pm = s.patch(p); pf = pm.mean((2, 3)).reshape(B, Kk, 64)
        ff = s.fine(torch.cat((fine, (fine - fine.mean((2, 3), keepdim=True)) * 2.), 1))            # (B*K,128): fine pressure and its departure from the patch mean
        frac = torch.stack((lat0 / 60, (lon0 - 140) / 40, cand[..., 2] / 5, (lat0 / 2.5) % 1, (lon0 / 2.5) % 1), -1)
        cm = s.cmap(torch.cat((fine, (fine - fine.mean((2, 3), keepdim=True)) * 2., w10, w10.norm(dim=1, keepdim=True)), 1)[:, :, 6:35, 6:35]); hm = torch.softmax(cm[:, 0].flatten(1), -1).reshape(-1, 29, 29)   # 1.3.60: where on the 0.25 degree patch (pressure + 10 m wind) the centre is
        iy = (hm.sum(2) * s.g41).sum(1); ix = (hm.sum(1) * s.g41).sum(1); sub = (hm[:, None] * torch.tanh(cm[:, 1:]) * 30.).sum((2, 3))
        rec = (torch.stack(((ix * .25 - 5.) * 111.2 * cos0.reshape(-1), (iy * .25 - 5.) * 111.2), -1) + sub).reshape(B, Kk, 2) + torch.tanh(s.rec(torch.cat((pm[:, :, 2:7, 2:7].flatten(1), frac.reshape(B * Kk, 5), ff), 1))).reshape(B, Kk, 2) * 40.          # start, km east/north of the coarse low: map position + small correction
        sc = torch.cat((lat0[..., None] / 60, (lon0[..., None] - 140) / 40, cand[..., 2:3] / 5, nback[..., None] / 4, motion / 100, clock[:, None].expand(-1, Kk, -1)), -1)
        hid = s.init(torch.cat((at(h, lat0, lon0), pf, sc, hf, ff.reshape(B, Kk, 128), s.wenc(wpatch).reshape(B, Kk, 128), wvec / 10.), -1)).reshape(B * Kk, -1); hid0 = hid.reshape(B, Kk, -1)
        za = s.ra(torch.cat((fine, (fine - fine.mean((2, 3), keepdim=True)) * 2., w10, w10.norm(dim=1, keepdim=True)), 1)); zb = s.rb(wpatch)
        logit = (s.ro(torch.cat((za.mean((2, 3)), za.amax((2, 3)), zb.mean((2, 3)), zb.amax((2, 3)), sc.reshape(B * Kk, -1)), 1)) + s.cls(hid)).reshape(B, Kk)   # 1.3.61: storm probability from the dedicated recogniser (the old state-based term starts at zero)
        far = sum(s.far(at(h, (lat0 + a).clamp(0, 60), (lon0 + b).clamp(100, 180))) for a, b in ((10., 0.), (20., 0.), (10., -15.), (10., 15.))) / 4; glob = s.far(h.mean((2, 3)))[:, None].expand(-1, Kk, -1)
        dstep = s.direct(torch.cat((hid0, far, glob), -1)).reshape(B, Kk, 20, 2) * 100.; mixw = torch.sigmoid(s.mix(hid0))[..., None]   # direct route: 6 h displacements km east/north; blend weight (B,K,20,1)
        lw = torch.softmax(s.flev(hid0), -1); fs = torch.stack(((lw * wvec[..., 0:5]).sum(-1), (lw * wvec[..., 5:10]).sum(-1)), -1)   # (B,K,2) m/s: the low's fine steering wind at the issue time, ring 3-7 degrees, learned level weights (start: equal)
        fields, st = s.steering(out, issue); lat = lat0 + rec[..., 1] / 111.2; lon = lon0 + rec[..., 0] / (111.2 * cos0); prev = motion; offs = []; deps = []; lives = []
        for k in range(20):
            w6 = at(st[:, k], lat, lon)                                                      # (B,K,6) level winds at the storm
            gq = torch.stack((((lon[..., None, None] + s.qx) - 100) / 40 - 1, 1 - (lat[..., None, None] + s.qy) / 30), -1).detach().reshape(B, Kk * 7, 7, 2)
            lp = F.grid_sample(fields[:, k], gq, mode='bilinear', padding_mode='border', align_corners=True).reshape(B, 8, Kk, 7, 7).transpose(1, 2).reshape(B * Kk, 8, 7, 7)
            x = s.feat(at(h, lat, lon)) + s.localf(s.local(lp).mean((2, 3))).reshape(B, Kk, -1) + s.small(torch.cat((w6 / 10, prev / 100, lat[..., None] / 60, (lon[..., None] - 140) / 40, cand[..., 2:3] / 5, nback[..., None] / 4, hf), -1)) + s.lead[k]
            hid = s.cell(x.reshape(B * Kk, -1), hid); t = hid.reshape(B, Kk, -1); bl = torch.softmax(s.blend(t), -1)
            wind = torch.stack(((bl * w6[..., 0::2]).sum(-1), (bl * w6[..., 1::2]).sum(-1)), -1)
            wk = torch.sigmoid(s.fmix(t) + s.fmix_lead[k]); wind = (1 - wk) * wind + wk * fs          # 1.3.60: the issue-time steering fades by +36 h (start 0.82, 0.05 at +36 h, 0.02 after), schedule trained at 20x rate; learned per storm and lead
            step = wind * 21.6 * (.5 + 2. * torch.sigmoid(s.gain(t))) + torch.tanh(s.pos(t)) * 80.
            lon = lon + step[..., 0] / (111.2 * torch.deg2rad(lat).cos().clamp_min(.2)).detach(); lat = (lat + step[..., 1] / 111.2).clamp(-10, 75); prev = step
            offs.append(torch.stack(((lon - lon0) * 111.2 * cos0, (lat - lat0) * 111.2), -1)); deps.append(F.softplus(s.dep(t)[..., 0]) * 10.); lives.append(s.alive(t)[..., 0])
        so = torch.stack(offs, 2); s.direct_off = rec[:, :, None] + dstep.cumsum(2); s.step_off = so
        return (1 - mixw) * so + mixw * s.direct_off, torch.stack(deps, 2), logit, rec, torch.stack(lives, 2)


def env_loss(pred, y, wlat):
    e = (pred - y).square().reshape(len(y), 20, 8, 25, 33) * wlat[:, :, None]; return (e.mean((0, 1, 3, 4)) * CW.to(e.device)).sum() / CW.sum() / wlat.mean()


def sharp(x, f):
    """x (B,C,H,W); f (B,1,1,1): scale the deviation from the 3x3 mean (f < 1 smoother, f > 1 sharper)."""
    m = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1); return m + f * (x - m)


def vary(x, tstd):
    """Training-only variation of the input maps: channels 0:9 pressure, 9:18 temperature, 18:81 box winds/height.  Returns x and the box factor."""
    B = len(x); f = lambda: torch.empty(B, 1, 1, 1, device=x.device).uniform_(.6, 1.6); fp, ft, fb = f(), f(), f()
    t = sharp(x[:, 9:18], ft) + torch.randn(B, 1, 1, 1, device=x.device) * (1.5 / tstd)
    return torch.cat((sharp(x[:, :9], fp), t, sharp(x[:, 18:81], fb), x[:, 81:]), 1), (fp, fb)


FIELD_WEIGHT = torch.tensor([1., 1., .5, .5, .5, .5, .5, .5, .5, .5])      # pressure, near-surface T, T850, H500, six winds


def wide_loss(pred, y, w, absolute, emph=None):
    """All ten fields over the whole area (B,200,H,W, field-major): area-weighted squared error per field; the pressure part is
    weighted by the true departure from the area mean (stronger highs and lows count more); pressure spatial-spread match."""
    B = len(y); n = w.sum(); e = ((pred - y).square() * w).reshape(B, 10, 20, *y.shape[-2:])
    a = (absolute - (absolute * w).sum((2, 3), keepdim=True) / n).abs(); pw = ((1 + a) / (1 + a).mean()) if emph is None else ((1 + a) / (1 + a).mean()) * emph / (emph * w).sum() * n; e = torch.cat((e[:, :1] * pw[:, None], e[:, 1:]), 1)
    mse = (e.mean((0, 2, 3, 4)) * FIELD_WEIGHT.to(e.device)).sum() / FIELD_WEIGHT.sum() / w.mean(); p, t = pred[:, :20], y[:, :20]
    sp = (((p - (p * w).sum((2, 3), keepdim=True) / n).square() * w).sum((2, 3)) / n + 1e-4).sqrt(); st = (((t - (t * w).sum((2, 3), keepdim=True) / n).square() * w).sum((2, 3)) / n + 1e-4).sqrt()
    return mse, (sp - st).square().mean()


def route_only_loss(data, ii, off):   # 1.3.56: the position term of core_loss for one route alone
    row = data.row[ii]; has = row >= 0; r = row.clamp_min(0); pm = data.lpm[r] & has[..., None]
    return (F.smooth_l1_loss(off / 100, data.lpos[r] / 100, reduction='none').sum(-1) * pm).sum() / pm.sum().clamp_min(1)


def core_loss(data, ii, off, dep, logit, rec, live):
    valid = data.cvalid[ii]; storm = data.storm[ii] & valid; row = data.row[ii]; has = row >= 0; r = row.clamp_min(0)
    cls = (F.binary_cross_entropy_with_logits(logit, storm.float(), reduction='none') * valid).sum() / valid.sum().clamp_min(1)
    pm = data.lpm[r] & has[..., None]; dm = data.ldm[r] & pm   # depth only where the storm exists
    km_ = data.lknown[r] & has[..., None]; exist = (F.binary_cross_entropy_with_logits(live, data.lalive[r].float(), reduction='none') * km_).sum() / km_.sum().clamp_min(1)
    pos = (F.smooth_l1_loss(off / 100, data.lpos[r] / 100, reduction='none').sum(-1) * pm).sum() / pm.sum().clamp_min(1)
    lp = data.lpos[r]; mv = lp - torch.cat((torch.zeros_like(lp[:, :, :1]), lp[:, :, :-1]), 2); sp = mv.norm(dim=-1); am = pm & torch.cat((pm[:, :, :1], pm[:, :, :-1]), 2) & (sp > 5)   # real 6 h motion (label: loss only)
    along = (F.smooth_l1_loss(((off - lp) * mv).sum(-1) / sp.clamp_min(1) / 100, torch.zeros_like(sp), reduction='none') * am).sum() / am.sum().clamp_min(1)
    depth = (F.smooth_l1_loss(dep / 10, data.ldep[r] / 10, reduction='none') * dm).sum() / dm.sum().clamp_min(1)
    rm = data.lo0m[r] & has; start = (F.smooth_l1_loss(rec / 100, data.loff0[r] / 100, reduction='none').sum(-1) * rm).sum() / rm.sum().clamp_min(1)
    return pos + float(PLAN['along_track_weight']) * along + .5 * depth + float(PLAN['storm_class_weight']) * cls + start + .3 * exist, dict(along_track=float(along.detach()), position=float(pos.detach()), depth=float(depth.detach()), storm_class=float(cls.detach()), start=float(start.detach()), existence=float(exist.detach()))


class Dev:
    """30 reused development cases: ERA5 0.25 degree truth read from the retained 1.3.41 E3 development folder (read-only)."""
    def __init__(self, data):
        self.dir = ROOT / PLAN['development_truth']; self.cases = json.loads((self.dir / 'cases.json').read_text()); self.data = data
        cohort = list(csv.DictReader(open(ROOT / PLAN['track_cohort'])))
        self.ckey = {(r['storm_id'], int(datetime.datetime.fromisoformat(r['issue_time_utc'].replace('Z', '+00:00')).timestamp())): r for r in cohort}; self.wn = ROOT / PLAN['matched_points']

    def up(self, c, lat, lon):
        g = torch.stack(torch.meshgrid(1 - torch.tensor(lat) / 30, (torch.tensor(lon) - 100) / 40 - 1, indexing='ij')[::-1], -1)[None].float().to(DEV)
        return F.grid_sample(c[:, None], g.expand(len(c), -1, -1, -1), mode='bilinear', padding_mode='border', align_corners=True)[:, 0]

    @torch.inference_mode()
    def run(self, env, cores, use_cores, save=None, limit=None):
        d = self.data; acc = {k: np.zeros((20, 2)) for k in ('map', 'environment_only', 'issue_map_held')}; errs = {'map': [], 'environment_only': [], 'core_head': []}; fmin = {}; found = []; probs = []; steps = {'f': [], 'o': []}
        if save: save.mkdir(parents=True, exist_ok=True)
        tacc = np.zeros((20, 4))
        for n, c in enumerate(self.cases[:limit]):
            i = d.idx[int(c['issue_seconds'])]; ii = torch.tensor([i], device=DEV); x, cl = d.inputs(ii); out, h, wd = env(x, True); PB, WC = committee(d, ii, out, wd); wd = torch.cat((WC, wd[:, 40:]), 1)   # committee pressure and temperature
            coarse = PB[0] * float(d.std[0]) + torch.from_numpy(d.slp[i]).to(DEV)[None]
            z = np.load(self.dir / c['path']); lat = z['latitude']; lon = z['longitude']; e = self.up(coarse, lat, lon); f = e.clone()
            LA = torch.tensor(lat, device=DEV)[:, None]; LO = torch.tensor(lon, device=DEV)[None]; cand = d.cand[ii]; prob = None
            if use_cores:
                off, dep, logit, rec, live = cores(h, out, d.Xn[ii], d.patch_source(ii), cand, d.motion[ii], d.nback[ii], cl, d.fine_patches(ii, cand)); alive = torch.sigmoid(live[0]); prob = torch.sigmoid(logit[0]) * d.cvalid[i]
                for k in range(K):
                    if float(prob[k]) <= .02: continue
                    la0, lo0 = float(cand[0, k, 0]), float(cand[0, k, 1]); cla = la0 + off[0, k, :, 1] / 111.2; clo = lo0 + off[0, k, :, 0] / (111.2 * max(math.cos(math.radians(la0)), .2))
                    r2 = ((LA[None] - cla[:, None, None]) * 111.2).square() + ((LO[None] - clo[:, None, None]) * 111.2 * torch.cos(torch.deg2rad(cla))[:, None, None]).square()
                    f = f - prob[k] * (alive[k] * dep[0, k])[:, None, None] * torch.exp(-r2 / (2 * SIGMA ** 2))
            f = f.cpu().numpy().astype('f8'); e = e.cpu().numpy().astype('f8'); held = self.up(torch.from_numpy(d.slp[i]).to(DEV)[None], lat, lon)[0].cpu().numpy()
            w = np.cos(np.radians(lat))[:, None] * np.ones((1, len(lon))); Tt = z['truth'][:, 0].astype('f8'); V = z['truth_valid'][:, 0]
            tk = (wd[0, 20:40] + d.bigT[i][None]) * d.tstd + d.tmean; gt = torch.stack(torch.meshgrid((90 - torch.tensor(lat)) / 45 - 1, (torch.tensor(lon) - 40) / 100 - 1, indexing='ij')[::-1], -1)[None].float().to(DEV)
            tf = F.grid_sample(tk[:, None], gt.expand(20, -1, -1, -1), mode='bilinear', padding_mode='border', align_corners=True)[:, 0].cpu().numpy().astype('f8')
            th = F.grid_sample(torch.from_numpy(d.air_K[i]).to(DEV)[None, None], gt, mode='bilinear', padding_mode='border', align_corners=True)[0, 0].cpu().numpy().astype('f8'); T2 = z['truth'][:, 4].astype('f8'); V2 = z['truth_valid'][:, 4]
            for k in range(20):
                w2 = w * V2[k]; tacc[k] += [((tf[k] - T2[k]) ** 2 * w2).sum(), ((th - T2[k]) ** 2 * w2).sum(), ((tf[k] - T2[k]) * w2).sum(), w2.sum()]
            for k in range(20):
                ww = w * V[k]
                for name, g in (('map', f[k]), ('environment_only', e[k]), ('issue_map_held', held)): acc[name][k] += [((g - Tt[k]) ** 2 * ww).sum(), ww.sum()]
            if save: np.savez_compressed(save / c['path'], temperature_k=tf.astype('f4'), wide_pressure_hpa=((wd[0, :20] + d.big[i][None]) * float(d.std[0]) + float(d.mean[0])).cpu().numpy().astype('f4'), wide_temperature_k=tk.cpu().numpy().astype('f4'), weather=f[:, None].astype('f4'), latitude=lat, longitude=lon, issue_seconds=c['issue_seconds'])
            sid = c['id'].split(':')[0]; key = (sid, int(c['issue_seconds']))
            if key not in self.ckey: continue
            r = self.ckey[key]; st = datetime.datetime.fromtimestamp(key[1], datetime.timezone.utc).strftime('%Y%m%d_%H%M'); obs = {}
            for q in csv.DictReader(open(self.wn / 'case_outputs/same270' / f'{sid}_{st}' / 'track_matches_ibtracs.csv')):
                hh = int(round(float(q['lead_hours'])))
                if q['track_id'] == sid and hh % 6 == 0 and 6 <= hh <= 120 and q['lat_obs'] and q['lat_pred']: obs[hh] = (float(q['lat_obs']), float(q['lon_obs']) % 360)
            la0, lo0 = float(r['base_latitude']), float(r['base_longitude']) % 360; cn = cand[0].cpu().numpy(); dist = km(la0, lo0, cn[:, 0], cn[:, 1]); dist[~d.cvalid[i].cpu().numpy()] = 1e9; j = int(np.argmin(dist))
            found.append(bool(dist[j] <= 300)); LA2, LO2 = np.meshgrid(lat, lon, indexing='ij')
            if prob is not None and dist[j] <= 300:   # the storm head's own route for the low nearest the observed storm
                probs.append(float(prob[j])); cla = (cn[j, 0] + off[0, j, :, 1] / 111.2).cpu().numpy(); clo = (cn[j, 1] + off[0, j, :, 0] / (111.2 * max(math.cos(math.radians(float(cn[j, 0]))), .2))).cpu().numpy()
                for hh in obs: errs['core_head'].append((hh, float(km(obs[hh][0], obs[hh][1], cla[hh // 6 - 1], clo[hh // 6 - 1]))))
                # the model's own storm table: central pressure = its background pressure at the storm position minus the depth (given the storm exists)
                bgp = np.array([e[k][int(np.argmin(abs(lat - cla[k]))), int(np.argmin(abs(lon - clo[k])))] for k in range(20)]); pc = bgp - dep[0, j].cpu().numpy()
                if save: np.savez(save / ('storm-' + c['path']), own_track_lat_lon=np.stack((cla, clo), 1).astype('f4'), own_central_pressure_hpa=pc.astype('f4'), own_track_valid=np.ones(20, bool), own_existence_probability=alive[j].cpu().numpy().astype('f4'), own_storm_probability=np.float32(float(prob[j])), found_low=cn[j])
            for name, fld in (('map', f), ('environment_only', e)):  # followed pressure minimum, same tracker as every other model
                la, lo = la0, lo0; pf = po = (la0, lo0); prev = 0
                for k in range(20):
                    near = km(la, lo, LA2, LO2) <= 450; jj = np.argmin(np.where(near, fld[k], np.inf)); la, lo = float(LA2.flat[jj]), float(LO2.flat[jj]); hh = 6 * (k + 1)
                    if hh in obs:
                        errs[name].append((hh, float(km(obs[hh][0], obs[hh][1], la, lo))))
                        if name == 'map':
                            fmin.setdefault(hh, []).append(float(fld[k].flat[jj]))
                            if hh - prev == 6: steps['f'].append(float(km(pf[0], pf[1], la, lo))); steps['o'].append(float(km(po[0], po[1], obs[hh][0], obs[hh][1])))
                            pf, po, prev = (la, lo), obs[hh], hh
        res = dict(cases=len(self.cases[:limit]), cores_used=bool(use_cores), rmse_hPa={k: [round(float(v), 3) for v in np.sqrt(a[:, 0] / np.maximum(a[:, 1], 1e-9))] for k, a in acc.items()})
        res['temperature_vs_era5_2m_K'] = dict(rmse=[round(float(v), 3) for v in np.sqrt(tacc[:, 0] / tacc[:, 3])], issue_map_held_rmse=[round(float(v), 3) for v in np.sqrt(tacc[:, 1] / tacc[:, 3])], bias=[round(float(v), 3) for v in tacc[:, 2] / tacc[:, 3]])
        for name, ev in errs.items():
            if ev:
                by = {}
                for hh, v in ev: by.setdefault(hh, []).append(v)
                res['track_' + name] = dict(mean_km=float(np.mean([v for _, v in ev])), pairs=len(ev), by_lead={str(hh): round(float(np.mean(v))) for hh, v in sorted(by.items())})
        if fmin: res['followed_min_hPa'] = {str(hh): round(float(np.mean(v)), 1) for hh, v in sorted(fmin.items())}
        if steps['f']: res['speed_ratio'] = float(np.sum(steps['f']) / np.sum(steps['o'])); res['not_moving_share'] = float(np.mean(np.array(steps['f']) < 30))
        if found: res['low_found_within_300km_of_storm'] = float(np.mean(found)); res['storms_scored'] = len(found)
        if probs: res['storm_probability_mean'] = float(np.mean(probs)); res['storm_probability_above_half'] = float(np.mean(np.array(probs) > .5))
        return res


_O = np.load(OUT / 'objects.npz'); O_MEAN = _O['mean'].astype('f4'); O_STD = _O['std'].astype('f4'); del _O


def build():
    torch.manual_seed(PLAN['seed']); np.random.seed(PLAN['seed'] % 2**31)
    env = Environment(PLAN['width']).to(DEV); cores = Heads(PLAN['storm_heads'], PLAN['width'], PLAN['core_width'], O_MEAN, O_STD).to(DEV); OLDS.clear()
    for m in PLAN['committee_members']:
        assert sha(ROOT / m['checkpoint']) == m['sha256']; e = EnvOld(m['width']).to(DEV).eval(); e.load_state_dict(torch.load(ROOT / m['checkpoint'], map_location='mps', weights_only=False)['environment']); e.requires_grad_(False); OLDS.append(e)
    parent = ROOT / PLAN['background_parent']; assert sha(parent) == PLAN['background_parent_sha256']
    env.load_state_dict(torch.load(parent, map_location='mps', weights_only=False)['environment'])
    assert all(p.dtype == torch.float32 and p.device.type == 'mps' for m in (env, cores) for p in m.parameters()); return env, cores


def env_epoch(env, data, opt, sched, order, B, tick=None):
    env.train(); run = 0.; n = 0
    for b in range(len(order) // B):
        ii = torch.from_numpy(order[b * B:(b + 1) * B]).to(DEV); x, _ = data.inputs(ii); tg = data.targets_big(ii); o, _, wd = env(x, True); wm, ws = wide_loss(wd, tg, data.wbig, data.big[ii][:, None] + tg[:, :20], data.emph)
        l = PLAN['wide_loss_weight'] * wm + PLAN['spread_loss_weight'] * ws
        if not bool(torch.isfinite(l)): raise FloatingPointError('non-finite environment loss')
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(env.parameters(), 1.0); opt.step(); sched.step(); run += float(l.detach()); n += 1
        if tick: tick(n, run / n)
    return run / max(n, 1)


def core_epoch(env, cores, data, opt, sched, order, B, tick=None):
    env.eval(); cores.train(); run = 0.; n = 0; last = {}
    for b in range(len(order) // B):
        ii = torch.from_numpy(order[b * B:(b + 1) * B]).to(DEV); x, cl = data.inputs(ii)
        with torch.no_grad(): out, h = env(x)
        ls = [core_loss(data, ii, *o) for o in cores.each(h, out, data.Xn[ii], data.patch_source(ii), data.cand[ii], data.motion[ii], data.nback[ii], cl, data.fine_patches(ii, data.cand[ii]))]; l = sum(x[0] for x in ls) + .5 * sum(route_only_loss(data, ii, m.direct_off) + route_only_loss(data, ii, m.step_off) for m in cores.m); last = ls[0][1]   # every head has its own loss
        if not bool(torch.isfinite(l)): raise FloatingPointError('non-finite core loss')
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(cores.parameters(), 1.0); opt.step(); sched.step(); run += float(l.detach()); n += 1
        if tick: tick(n, run / n)
    return run / max(n, 1), last


def validate(env, data):
    """Validation years: box SLP RMSE (as 1.3.44/45), plus large-area pressure and temperature, the winter high over China
    (Dec-Feb; 25-55N, 100-125E as in the area trial, and 25-55N, 80-125E) and temperature over China (20-55N, 75-135E)."""
    env.eval(); a = torch.zeros(20, device=DEV); p = torch.zeros(20, device=DEV); n = 0; acc = {}
    def add(k, v, m=1): acc[k] = acc.get(k, 0) + v; acc[k + '_n'] = acc.get(k + '_n', 0) + m
    month = np.array([datetime.datetime.fromtimestamp(int(t), datetime.timezone.utc).month for t in data.T]); ss, ts = float(data.std[0]), data.tstd
    with torch.inference_mode():
        for b in range(0, len(data.val), 32):
            ii = torch.from_numpy(data.val[b:b + 32]).to(DEV); y = data.targets(ii).reshape(-1, 20, 8, 25, 33)[:, :, 0]; o, _, wd = env(data.inputs(ii)[0], True); q, WC = committee(data, ii, o, wd); wd = torch.cat((WC, wd[:, 40:]), 1)
            a += ((q - y).square() * data.wlat).mean((2, 3)).sum(0); p += (y.square() * data.wlat).mean((2, 3)).sum(0); n += len(ii); tg = data.targets_big(ii); B = len(ii)
            for name, sl, sc in (('wide_slp', slice(0, 20), ss), ('wide_temperature', slice(20, 40), ts)):
                add(name, ((wd[:, sl] - tg[:, sl]).square() * data.wbig).mean((2, 3)).sum(0) * sc ** 2 / float(data.wbig.mean()), B); add(name + '_held', (tg[:, sl].square() * data.wbig).mean((2, 3)).sum(0) * sc ** 2 / float(data.wbig.mean()), B)
            add('china_temperature', (wd[:, 20:40, 14:29, 14:39] - tg[:, 20:40, 14:29, 14:39]).square().mean((2, 3)).sum(0) * ts ** 2, B); add('china_temperature_held', tg[:, 20:40, 14:29, 14:39].square().mean((2, 3)).sum(0) * ts ** 2, B)
            w_ = torch.from_numpy(np.isin(month[data.val[b:b + 32]], (12, 1, 2))).to(DEV)
            if bool(w_.any()):
                base = data.big[ii][:, None]; fa = (wd[:, :20] + base)[w_] * ss; ta = (tg[:, :20] + base)[w_] * ss; m = int(w_.sum())
                for name, cs in (('winter_china_high_100_125E', slice(24, 35)), ('winter_china_high_80_125E', slice(16, 35))):
                    f2, t2 = fa[:, :, 14:27, cs], ta[:, :, 14:27, cs]; d_ = f2.amax((2, 3)) - t2.amax((2, 3))
                    add(name + '_rmse', (f2 - t2).square().mean((2, 3)).sum(0), m); add(name + '_peak_bias', d_.sum(0), m); add(name + '_peak_abs_error', d_.abs().sum(0), m)
    s = float(data.std[0]) / math.sqrt(float(data.wlat.mean())); extra = {}
    for k, v in acc.items():
        if k.endswith('_n'): continue
        r = v / acc[k + '_n']; r = r if ('bias' in k or 'abs_error' in k) else r.sqrt(); extra[k] = [round(float(x), 3) for x in r.cpu()]
    extra['winter_issues'] = acc.get('winter_china_high_100_125E_rmse_n', 0); validate.extra = extra
    return [round(float(v), 3) for v in (a / n).sqrt().cpu() * s], [round(float(v), 3) for v in (p / n).sqrt().cpu() * s]


def route_validation(env, cores, data, limit=None):
    """On ALL labelled storm lows at validation issues, by lead: storm head's route error (km); core depth error where the storm
    exists (hPa, forecast minus label: mean absolute and mean); accuracy of the still-exists probability on known leads."""
    env.eval(); cores.eval(); z = lambda: torch.zeros(20, device=DEV); e, n, da, db, dn, ok, kn = z(), z(), z(), z(), z(), z(), z(); se = 0.; sn = 0; val = data.valf[:limit] if limit else data.valf
    with torch.inference_mode():
        for b in range(0, len(val), 32):
            ii = torch.from_numpy(val[b:b + 32]).to(DEV); x, cl = data.inputs(ii); out, h = env(x); row = data.row[ii]; has = row >= 0; r = row.clamp_min(0); pm = data.lpm[r] & has[..., None]
            off, dep, _, rec, live = cores(h, out, data.Xn[ii], data.patch_source(ii), data.cand[ii], data.motion[ii], data.nback[ii], cl, data.fine_patches(ii, data.cand[ii])); e += ((off - data.lpos[r]).norm(dim=-1) * pm).sum((0, 1)); n += pm.sum((0, 1))
            rm = data.lo0m[r] & has; se += float(((rec - data.loff0[r]).norm(dim=-1) * rm).sum()); sn += int(rm.sum())
            dm = data.ldm[r] & pm; d_ = dep - data.ldep[r]; da += (d_.abs() * dm).sum((0, 1)); db += (d_ * dm).sum((0, 1)); dn += dm.sum((0, 1))
            k_ = data.lknown[r] & has[..., None]; ok += (((live > 0) == data.lalive[r]) & k_).sum((0, 1)); kn += k_.sum((0, 1))
    f = lambda a, c: [round(float(v), 2) for v in (a / c.clamp_min(1)).cpu()]
    return dict(start_km=round(se / max(sn, 1), 1), start_lows=sn, error_km=[round(float(v), 1) for v in (e / n.clamp_min(1)).cpu()], storm_leads=[int(v) for v in n.cpu()], depth_mae_hPa=f(da, dn), depth_bias_hPa=f(db, dn), existence_accuracy=f(ok, kn))


def qualify():
    start = time.monotonic(); data = Data(); env, cores = build(); dev = Dev(data); B = PLAN['batch']
    o1 = torch.optim.AdamW(env.parameters(), 3e-4); s1 = torch.optim.lr_scheduler.LambdaLR(o1, lambda _: 1.); o2 = torch.optim.AdamW(cores.parameters(), 3e-4); s2 = torch.optim.lr_scheduler.LambdaLR(o2, lambda _: 1.)
    l1 = None; te = None; order = np.random.permutation(data.train)[:B * 6]; repro = []   # background frozen; check that the older members reproduce their saved forecasts
    with torch.inference_mode():
        c0 = dev.cases[0]; i0 = data.idx[int(c0['issue_seconds'])]; ii0 = torch.tensor([i0], device=DEV); xo = old_inputs(data, ii0)
        for m, e in zip(PLAN['committee_members'], OLDS):
            zz = np.load(ROOT / m['saved_development'] / c0['path']); o = e(xo, True)[0]; f = dev.up(o[0].reshape(20, 8, 25, 33)[:, 0] * float(data.std[0]) + torch.from_numpy(data.slp[i0]).to(DEV)[None], zz['latitude'], zz['longitude']).cpu().numpy()
            repro.append(float(np.abs(f - zz['weather'][:, 0]).max())); assert repro[-1] < 0.02, ('committee member does not reproduce its saved forecast', m['checkpoint'], repro[-1])
    t = time.monotonic(); l2, terms = core_epoch(env, cores, data, o2, s2, order, B); tc = (time.monotonic() - t) / 6
    import shutil; r = dev.run(env, cores, True, save=OUT / 'qualification-save-test', limit=3); assert len(list((OUT / 'qualification-save-test').glob('storm-*.npz'))) >= 1, 'storm table not written'; shutil.rmtree(OUT / 'qualification-save-test')   # exercise the saving path too (v1 crashed there)
    rq = route_validation(env, cores, data, 64); full = data.val; data.val = np.concatenate((full[:32], full[len(full) // 2:len(full) // 2 + 32])); vq = validate(env, data); data.val = full   # exercise the validation pass on 64 issues
    save_json(OUT / 'qualification.json', dict(complete=True, committee_member_reproduction_max_abs_hPa=repro, disposable_weights_discarded=True, parameters=dict(environment=sum(p.numel() for p in env.parameters()), cores=sum(p.numel() for p in cores.parameters())),
              environment_loss=l1, core_loss=l2, core_terms=terms, seconds_per_environment_update=te, seconds_per_core_update=tc, train_issues=int(len(data.train)), background_train_issues=int(len(data.train_all)), validation_issues=int(len(data.val)), route_validation_issues=int(len(data.valf)),
              development_probe=r, route_validation_probe=rq, validation_probe=dict(box_slp=vq[0][3::8], wide=validate.extra), mps_driver_GB=round(torch.mps.driver_allocated_memory() / 2**30, 2), seconds=time.monotonic() - start, precision='FP32 MPS'))
    say('qualification_complete', seconds=time.monotonic() - start)


def seal():
    files = {n: sha(OUT / 'code-v1' / n) for n in ('worker.py',)}; arts = {n: sha(OUT / n) for n in ('plan.json', 'objects.npz', 'recentre-labels.npz', 'existence-labels.npz', 'qualification.json', 'design-and-validation.txt', 'source-ledger.json')}
    assert not (OUT / 'code-v1/manifest.json').exists(); save_json(OUT / 'code-v1/manifest.json', dict(schema='sealed-trackformer1355-committee-v1', files=files, artifacts=arts, sealed_utc=stamp())); print(sha(OUT / 'code-v1/manifest.json'))


def run():
    pin = sha(OUT / 'code-v1/manifest.json'); assert pin == ARGS.manifest_sha256, 'manifest pin mismatch'
    man = json.loads((OUT / 'code-v1/manifest.json').read_text())
    for n, h in man['files'].items(): assert sha(OUT / 'code-v1' / n) == h, n
    for n, h in man['artifacts'].items(): assert sha(OUT / n) == h, n
    assert not (OUT / 'launch.json').exists(), 'this run was already launched; sealed runs are never resumed'
    save_json(OUT / 'launch.json', dict(pid=os.getpid(), argv=sys.argv, manifest_sha256=pin, initialization='three pinned frozen backgrounds; three fresh storm heads', launched_utc=stamp())); (OUT / 'training').mkdir(exist_ok=True)
    start = time.monotonic(); data = Data(); env, cores = build(); dev = Dev(data); B = PLAN['batch']; per = len(data.train) // B; perE = len(data.train_all) // B; EE, EC = PLAN['environment_epochs'], PLAN['core_epochs']; updates = 0; history = []
    def status(phase, epoch, **v): save_json(OUT / 'status.json', dict(phase=phase, epoch=epoch, optimizer_updates=updates, total_updates=perE * EE + per * EC, manifest_sha256=pin, seconds=time.monotonic() - start, updated_utc=stamp(), **v))
    say('production_started', pid=os.getpid(), parameters=sum(p.numel() for m in (env, cores) for p in m.parameters()), train_issues=int(len(data.train)), updates_per_epoch=per)
    opt = torch.optim.AdamW(env.parameters(), PLAN['background_peak_learning_rate'], weight_decay=PLAN['weight_decay']); sched = torch.optim.lr_scheduler.OneCycleLR(opt, PLAN['background_peak_learning_rate'], total_steps=perE * max(EE, 1), pct_start=.03, anneal_strategy='cos')
    fl_ = [p for n_, p in cores.named_parameters() if n_.endswith('fmix_lead')]; ot_ = [p for n_, p in cores.named_parameters() if not n_.endswith('fmix_lead')]; assert len(fl_) == PLAN['storm_heads']
    copt = torch.optim.AdamW([dict(params=ot_), dict(params=fl_, lr=PLAN['learning_rate'] * 20, weight_decay=0.)], PLAN['learning_rate'], weight_decay=PLAN['weight_decay']); csched = torch.optim.lr_scheduler.OneCycleLR(copt, [PLAN['learning_rate'] * 2, PLAN['learning_rate'] * 40], total_steps=per * EC, pct_start=.05)
    first = 1
    for epoch in range(first, EE + EC + 1):
        stage = 'environment' if epoch <= EE else 'cores'; order = np.random.permutation(data.train_all if stage == 'environment' else data.train); base = updates
        def tick(n, mean):
            nonlocal updates; updates = base + n
            if n % 25 == 0: status('production_training', epoch, stage=stage, running_loss=mean); say('TRAIN_progress', epoch=epoch, stage=stage, update=updates, running_loss=mean)
        if stage == 'environment': loss = env_epoch(env, data, opt, sched, order, B, tick); terms = {}
        else: loss, terms = core_epoch(env, cores, data, copt, csched, order, B, tick)
        cp = OUT / f'training/epoch-{epoch:02d}.pt'; torch.save(dict(environment=env.state_dict(), cores=cores.state_dict(), epoch=epoch, updates=updates, manifest_sha256=pin), cp)
        v, pers = validate(env, data); final = epoch == EE + EC
        r = dev.run(env, cores, stage == 'cores', save=(OUT / f'development-E{epoch}') if stage == 'cores' else None)
        if stage == 'cores': save_json(OUT / f'development-E{epoch}/cases.json', dev.cases)
        rec = dict(epoch=epoch, stage=stage, train_loss=loss, core_terms=terms, validation_slp_rmse_hPa=v, validation_persistence_hPa=pers, validation_wide=validate.extra, validation_storm_route=route_validation(env, cores, data), development=r, checkpoint_sha256=sha(cp), updates=updates, seconds=time.monotonic() - start)
        history.append(rec); save_json(OUT / f'training/epoch-{epoch:02d}.receipt.json', rec); save_json(OUT / f'development-E{epoch}.json', r)
        status('production_training' if not final else 'complete', epoch + (0 if final else 1), stage=stage)
        if epoch == 2 and stage == 'environment' and not (v[11] < PLAN['gate_validation_72h_hPa'] or v[19] < PLAN['gate_validation_120h_hPa']):   # sealed rule: fail -> stop
            save_json(OUT / 'gate-stop.json', dict(stopped=True, epoch=2, validation_72h=v[11], validation_120h=v[19], limits=[PLAN['gate_validation_72h_hPa'], PLAN['gate_validation_120h_hPa']], stopped_utc=stamp())); status('stopped_at_gate', 2, stage=stage); say('gate_stop', validation_72h=v[11], validation_120h=v[19]); return
        say('development_complete', epoch=epoch, stage=stage, train_loss=loss, rmse_24_72_120=[r['rmse_hPa']['map'][k] for k in (3, 11, 19)], t2m_rmse_24_72_120=[r['temperature_vs_era5_2m_K']['rmse'][k] for k in (3, 11, 19)], track_km=r.get('track_map', {}).get('mean_km'), core_head_km=r.get('track_core_head', {}).get('mean_km'), depth_bias_24_72_120=[rec['validation_storm_route']['depth_bias_hPa'][k] for k in (3, 11, 19)])
    save_json(OUT / 'receipt.json', dict(complete=True, epochs=history, manifest_sha256=pin, initialization='three pinned frozen backgrounds; three fresh storm heads', precision='FP32 MPS', past_weather_only=True,
              no_supplied_storm_inputs=True, completed_utc=stamp()))


if __name__ == '__main__':
    try: dict(qualify=qualify, seal=seal, run=run)[ARGS.command]()
    except Exception as e:
        if ARGS.command == 'run': save_json(OUT / 'failure.json', dict(error=repr(e), traceback=traceback.format_exc(), failed_utc=stamp()))
        raise
