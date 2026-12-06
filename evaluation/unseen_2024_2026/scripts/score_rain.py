"""Rain benchmark of the unseen period, scoring.  Six-hour rain, West Pacific box 0-60N 100-180E on 0.5 degree cells, every lead +6..+120 h.
Truth: NOAA CMORPH CDR satellite rain (cm_<end>.npy, mean of the four 0.25 degree cells; cells with a missing value are left out).
Models: '1.3' = expected rain of the released 1.3 rain part; '1.3 map' = its first sampled map (what one realistic forecast map looks like); 'GFS' = NOAA GFS forecast rain.
Only issue times that have all three and all 20 truth windows.  RMSE and mean are area weighted, per forecast, then averaged; hit scores pool the cells of all forecasts.
Output: output/rain-unseen-20261206-v1/scores.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/Volumes/D/typhoon_predict'); sys.path.insert(0, str(ROOT / 'research/benchmark_all_typhoons_20261206'))
from fetch_rain_data import issues
D = ROOT / 'data/rain_unseen_20261206'; O = ROOT / 'output/rain-unseen-20261206-v1'; TH = [1, 5, 10, 25, 50]; MS = ['1.3', '1.3 map', 'GFS']
w = np.cos(np.radians(59.75 - .5 * np.arange(120)))[:, None] * np.ones((1, 160))
A = {m: dict(se=np.zeros(20), mean=np.zeros(20), hit=np.zeros((5, 20)), fc=np.zeros((5, 20))) for m in MS}; ob = np.zeros((5, 20)); omean = np.zeros(20); used = []
for t in issues():
    fs = [O / f'm13/r_{t}.npz', D / f'grain_{t}.npz'] + [D / f'cm_{t + 21600 * k}.npy' for k in range(1, 21)]
    if not all(f.exists() for f in fs): continue
    z = np.load(fs[0]); F = {'1.3': z['expected_mm'], '1.3 map': z['member0_mm'], 'GFS': np.load(fs[1])['rain_mm_per_6h']}
    with np.errstate(invalid='ignore'): T = np.stack([np.nanmean(np.load(f).reshape(120, 2, 160, 2), axis=(1, 3)) for f in fs[2:]])
    ok = np.isfinite(T); T0 = np.where(ok, T, 0); ww = w[None] * ok; sw = ww.sum((1, 2))
    if (sw == 0).any(): continue
    used.append(t); omean += (T0 * ww).sum((1, 2)) / sw
    for k, th in enumerate(TH): ob[k] += ((T0 >= th) & ok).sum((1, 2))
    for m in MS:
        f = F[m].astype('f8'); A[m]['se'] += np.sqrt(((f - T0) ** 2 * ww).sum((1, 2)) / sw); A[m]['mean'] += (f * ww).sum((1, 2)) / sw
        for k, th in enumerate(TH): A[m]['hit'][k] += ((f >= th) & (T0 >= th) & ok).sum((1, 2)); A[m]['fc'][k] += ((f >= th) & ok).sum((1, 2))
n = len(used); day = lambda v: [round(float(np.mean(v[4 * d:4 * d + 4])), 4) for d in range(5)]; res = dict(note=__doc__, issues=n, first=min(used), last=max(used), thresholds=TH, observed_mean_by_day=day(omean / n), models={})
for m in MS:
    a = A[m]; r = dict(rmse_by_lead=[round(float(v), 3) for v in a['se'] / n], rmse_by_day=day(a['se'] / n), rmse=round(float((a['se'] / n).mean()), 3), mean_by_day=day(a['mean'] / n), csi_by_day={}, csi={}, area_ratio={})
    for k, th in enumerate(TH):
        H, Fc, Ob = (x[k].reshape(5, 4).sum(1) for x in (a['hit'], a['fc'], ob)); r['csi_by_day'][th] = [round(float(h / max(f + o - h, 1)), 4) for h, f, o in zip(H, Fc, Ob)]
        r['csi'][th] = round(float(H.sum() / max(Fc.sum() + Ob.sum() - H.sum(), 1)), 4); r['area_ratio'][th] = round(float(Fc.sum() / max(Ob.sum(), 1)), 3)
    res['models'][m] = r
(O / 'scores.json').write_text(json.dumps(res, indent=1)); print(n, 'issue times')
for m in MS: r = res['models'][m]; print(f'{m:8s} rmse', r['rmse'], r['rmse_by_day'], 'mean', r['mean_by_day'], 'csi', r['csi'], 'area', r['area_ratio'])
print('observed mean', res['observed_mean_by_day'])
