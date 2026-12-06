"""Figures of the 2024-present benchmark (seasons unseen by every model) for the README, the model guide and the PDF (user, 6 Dec 2026).
Usage: unseen_figs.py OUT_DIR   ->  trackformer_1_3_unseen_typhoons.png, _unseen_releases.png, _unseen_maps.png, _unseen_rain.png (rain only when its scores exist)
Numbers: output/benchmark-all-typhoons-20261206-v1/{unseen.json,unseen-extra.json,r11-intensity.json}, output/fields-unseen-20261206-v1/scores.json, output/rain-unseen-20261206-v1/scores.json"""
import sys, json, re, collections, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path('/Volumes/D/typhoon_predict'); OUT = Path(sys.argv[1]); O = ROOT / 'output/benchmark-all-typhoons-20261206-v1'
C = {'1.3': '#257de0', 'GFS': '#f47230', '1.2': '#00b894', '1.1': '#f2a600', 'same': '#9a9a9a', '1.3 map': '#7b61c9', 'obs': '#1f1f1f'}; INK = '#1f1f1f'; SUB = '#6b6b6b'; GRID = '#e6e6e6'
NAME = {'1.3': 'TrackFormer 1.3', 'GFS': 'NOAA GFS', '1.2': 'TrackFormer 1.2', '1.1': 'TrackFormer 1.1', 'same': 'No-change forecast', '1.3 map': '1.3 · one sampled map', 'obs': 'Observed'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
X = json.load(open(O / 'unseen-extra.json')); U = json.load(open(O / 'unseen.json'))['periods'][1]
st = lambda ms: next(t for t in X['sets'] if t['models'] == ms)
def head(ax, title, sub): ax.set_title(title, loc='left', fontsize=11.5, fontweight='bold', pad=20); ax.text(0, 1.025, sub, transform=ax.transAxes, color=SUB, fontsize=8.6, va='bottom')
def lines(ax, title, sub, vals, x, fmt, unit, label=True):
    used = []
    for m in sorted(vals, key=lambda m: -vals[m][-1]):
        v = vals[m]; ax.plot(x, v, color=C[m], lw=2, ls=(0, (4, 2)) if m in ('GFS', 'same') else '-', marker='o', ms=3.4, mec='white', mew=.6, label=NAME[m])
        if label:
            y = v[-1]; span = ax.get_ylim()
            ax.annotate(f'{NAME[m].replace("TrackFormer ", "")}  {fmt % y}', (x[-1], y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.6, color=C[m], fontweight='bold')
    ax.set_ylim(0, None); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xticks([24, 48, 72, 96, 120]); ax.set_xticklabels([f'+{t} h' for t in (24, 48, 72, 96, 120)]); ax.set_xlim(x[0] - 3, x[-1] + 30); ax.set_ylabel(unit); head(ax, title, sub)
def spread(ax):
    """move end labels apart"""
    t = sorted([a for a in ax.texts if a.get_fontweight() == 'bold' and a.xyann == (6, 0)], key=lambda a: a.xy[1]); lo, hi = ax.get_ylim(); gap = (hi - lo) * .055; last = -1e9
    for a in t:
        y = max(a.xy[1], last + gap); a.set_position((6, (y - a.xy[1]) / (hi - lo) * ax.get_window_extent().height * 72 / ax.figure.dpi)); last = y
def scatter(ax, a, b, rows):
    mx = max(max(r[2], r[3]) for r in rows) * 1.05; win = sum(r[2] < r[3] for r in rows)
    ax.fill([0, mx, mx], [0, mx, 0], color=C[a], alpha=.06, lw=0); ax.plot([0, mx], [0, mx], color=SUB, lw=.8, ls=(0, (3, 3)))
    for nm, yr, y, x, n in rows: ax.scatter(x, y, s=10 + 9 * n, color=C[a] if y < x else C[b], alpha=.75, edgecolor='white', linewidth=.7)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_aspect('equal'); ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlabel(f'{NAME[b]} route error (km)'); ax.set_ylabel('TrackFormer 1.3 route error (km)')
    ax.text(.97, .04, f'{NAME[a]} closer', transform=ax.transAxes, ha='right', color=C[a], fontweight='bold', fontsize=9); ax.text(.03, .95, f'{NAME[b]} closer', transform=ax.transAxes, color=C[b], fontweight='bold', fontsize=9)
    head(ax, f'Storm by storm: 1.3 against {NAME[b].replace("TrackFormer ", "").replace("NOAA ", "")}', f'one dot per storm, mean route error · 1.3 closer on {win} of {len(rows)} storms')
LEAD = list(range(6, 121, 6))
# ---- figure 1: every forecast, 1.3 / 1.2 / GFS
S = st(['1.3', '1.2', 'GFS']); R, P = S['route'], S['pressure']; MS = ['1.3', '1.2', 'GFS']; UR = U['route']['1.3+1.2+GFS']; UP = U['pressure']['1.3+1.2+GFS']
fig, ax = plt.subplots(2, 3, figsize=(16.5, 10)); n = f'{R["forecasts"]} forecasts, {R["storms"]} storms'
lines(ax[0, 0], 'Route error', f'km · {n} · mean 1.3 {UR["1.3"]["mean"]:.0f}, GFS {UR["GFS"]["mean"]:.0f}, 1.2 {UR["1.2"]["mean"]:.0f} km', {m: R[m]['err_by_lead'] for m in MS}, LEAD, '%.0f km', 'km')
lines(ax[0, 1], 'Central pressure error', f'hPa · {P["forecasts"]} forecasts · mean GFS {UP["GFS"]["mean"]:.1f}, 1.3 {UP["1.3"]["mean"]:.1f}, 1.2 {UP["1.2"]["mean"]:.1f} hPa', {m: P[m]['err_by_lead'] for m in MS}, LEAD, '%.1f hPa', 'hPa')
lines(ax[0, 2], 'Direction of motion', f'heading error of each 6 h step · mean 1.3 {R["1.3"]["head_mean"]:.0f}°, GFS {R["GFS"]["head_mean"]:.0f}°, 1.2 {R["1.2"]["head_mean"]:.0f}°', {m: R[m]['head_by_step'] for m in MS}, LEAD, '%.0f°', 'degrees')
rows = [r for r in U['storm_rows'] if r[8] and r[9] is not None]
scatter(ax[1, 0], '1.3', 'GFS', [(r[0], r[1], r[9], r[11], r[8]) for r in rows]); scatter(ax[1, 1], '1.3', '1.2', [(r[0], r[1], r[9], r[10], r[8]) for r in rows])
a = ax[1, 2]; a.axis('off'); head(a, 'Other measures', 'same forecasts · bold = best')
tab = [('Speed error of 6 h motion (km/h)', 'speed_abs', '%.1f', R, min), ('Path distance (km)', 'frechet', '%.0f', R, min), ('Motion similarity (1 = same)', 'motion_similarity', '%.2f', R, max), ('Pressure curve similarity', 'curve_similarity', '%.2f', P, max), ('24 h pressure change error (hPa)', 'change24', '%.1f', P, min), ('15 hPa / 24 h falls forecast', 'deepening_capture', '%.0f%%', P, max)]
for j, m in enumerate(MS): a.text(.74 + .13 * j, .9, NAME[m].replace('TrackFormer ', '').replace('NOAA ', ''), color=C[m], fontweight='bold', ha='right', transform=a.transAxes)
for i, (lab, k, f, src, best) in enumerate(tab):
    v = {m: src[m][k] * (100 if 'capture' in k else 1) for m in MS}; b = best(v, key=v.get); y = .78 - .125 * i; a.text(0, y, lab, transform=a.transAxes, fontsize=9.3)
    for j, m in enumerate(MS): a.text(.74 + .13 * j, y, f % v[m], ha='right', transform=a.transAxes, fontweight='bold' if m == b else 'normal')
for q in ax[0]: spread(q)
fig.suptitle('TrackFormer 1.3 on the storms of 2024–2026 — seasons no model saw in training or tuning', x=.012, ha='left', fontsize=14, fontweight='bold')
fig.text(.012, .012, 'One forecast per storm per day at 00 UTC; the same forecasts for every model; each storm counts once. 1.3 is not told where the storm is; 1.2 and 1.3 are told the analysed central pressure at issue time. NOAA GFS (dashed) is the operational forecast, for comparison only — never an input.', color=SUB, fontsize=8.8, wrap=True)
fig.tight_layout(rect=(0, .03, 1, .955), w_pad=3, h_pad=3.5); fig.savefig(OUT / 'trackformer_1_3_unseen_typhoons.png', dpi=140, facecolor='white'); plt.close(fig)
# ---- figure 2: every release (with 1.1) + 1.1 storm wind
S4 = st(['1.3', '1.2', '1.1', 'GFS']); R4, P4 = S4['route'], S4['pressure']; M4 = ['1.3', '1.2', '1.1', 'GFS']; I = json.load(open(O / 'r11-intensity.json')); by = collections.defaultdict(list)
for k, v in I.items():
    if int(k[:4]) >= 2024 and v['told']: by[k.split(':')[0]].append(v)
lm = lambda f: [float(np.mean([np.mean(q) for q in ([f(v, l) for v in vs if v['tw'][l] is not None] for vs in by.values()) if q])) for l in range(20)]
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.3)); n = f'{R4["forecasts"]} forecasts, {R4["storms"]} storms'
lines(ax[0], 'Route error · every TrackFormer release', f'km, lower is better · {n} of the released daily benchmark', {m: R4[m]['err_by_lead'] for m in M4}, LEAD, '%.0f km', 'km')
lines(ax[1], 'Central pressure error', f'hPa, lower is better · {P4["forecasts"]} forecasts', {m: P4[m]['err_by_lead'] for m in M4}, LEAD, '%.1f hPa', 'hPa')
lines(ax[2], 'Storm maximum wind · TrackFormer 1.1', f'kt, lower is better · {sum(map(len, by.values()))} forecasts, {len(by)} storms · only 1.1 forecasts it', {'1.1': lm(lambda v, l: abs(v['w'][l] - v['tw'][l])), 'same': lm(lambda v, l: abs(v['w0'] - v['tw'][l]))}, LEAD, '%.1f kt', 'knots')
for q in ax: spread(q)
fig.suptitle('TrackFormer 1.1, 1.2 and 1.3 on the storms of 2024–2026', x=.012, ha='left', fontsize=14, fontweight='bold')
fig.text(.012, .015, 'These forecasts need five full days of best track, so errors are larger than on every forecast. 1.1 is given the storm position, wind, pressure and wind radii at issue time; 1.2 the position and pressure; 1.3 only the pressure.', color=SUB, fontsize=8.8)
fig.tight_layout(rect=(0, .04, 1, .93), w_pad=3); fig.savefig(OUT / 'trackformer_1_3_unseen_releases.png', dpi=140, facecolor='white'); plt.close(fig)
# ---- figure 3: weather maps, 1.3 against GFS, whole globe
F = json.load(open(ROOT / 'output/fields-unseen-20261206-v1/scores.json')); T = next(t for t in F['tables'] if t['truth'] == 'gfs' and t['models'] == ['1.3', 'GFS']); D5 = [24, 48, 72, 96, 120]
keys = ['slp', 'w10', 't2m', 't850', 't500', 'w850', 'w700', 'w500', 'w300', 'w200', 'z850', 'z700', 'z500', 'z200', 't700']
fig, ax = plt.subplots(3, 5, figsize=(17, 10.2))
for q, k in zip(ax.ravel(), keys):
    nm, unit = re.match(r'(.*) \((.*)\)', F['names'][k]).groups(); v = {m: T['rmse'][m]['globe'][k] for m in ('1.3', 'GFS')}; lines(q, nm, f'{unit} · +120 h: 1.3 {v["1.3"][-1]:.2f}, GFS {v["GFS"][-1]:.2f}', v, D5, '%.2f', '', label=False); q.set_xlim(18, 126); q.set_xticks(D5); q.set_xticklabels([f'+{t}' for t in D5])
ax[0, 0].legend(frameon=False, fontsize=8.5, loc='upper left')
fig.suptitle(f'Weather maps of the whole globe, 2024–2026: TrackFormer 1.3 against NOAA GFS · {T["n"]} issue times', x=.012, ha='left', fontsize=14, fontweight='bold')
fig.text(.012, .012, 'Area-weighted root-mean-square error against the GFS analysis of the verifying time (wind = vector error), lower is better; x axis = forecast lead in hours. The truth is GFS’s own analysis, which favours GFS. Upper-air fields and pressure on a 2.5° grid, ground fields on 1°.', color=SUB, fontsize=8.8)
fig.tight_layout(rect=(0, .03, 1, .95), w_pad=2, h_pad=3.2); fig.savefig(OUT / 'trackformer_1_3_unseen_maps.png', dpi=140, facecolor='white'); plt.close(fig)
# ---- figure 4: rain
RP = ROOT / 'output/rain-unseen-20261206-v1/scores.json'
if RP.exists():
    import datetime as dt
    RS = json.load(open(RP)); RM = RS['models']; d = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%b %Y'); fig, ax = plt.subplots(2, 3, figsize=(16.5, 9.4))
    lines(ax[0, 0], 'Rain amount error', 'mm per 6 h, lower is better', {m: RM[m]['rmse_by_day'] for m in RM}, D5, '%.2f', 'mm')
    lines(ax[0, 1], 'Mean rain of the box', 'mm per 6 h · closer to observed is better', {**{m: RM[m]['mean_by_day'] for m in RM}, 'obs': RS['observed_mean_by_day']}, D5, '%.2f', 'mm')
    for q, th in zip((ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]), ('1', '5', '10', '25')): lines(q, f'Placement of rain of {th} mm or more', f'hit score 0–100, higher is better · forecast area ÷ observed: ' + ', '.join(f'{NAME[m].replace("TrackFormer ", "")} {RM[m]["area_ratio"][th]:.2f}' for m in RM if th in RM[m]['area_ratio']), {m: [100 * v for v in RM[m]['csi_by_day'][th]] for m in RM}, D5, '%.1f', 'hit score')
    for q in ax.ravel(): q.set_xlim(18, 160); q.set_xticks(D5); q.set_xticklabels([f'day {i}' for i in range(1, 6)]); spread(q)
    fig.suptitle(f'Rain over the West Pacific, {d(RS["first"])} – {d(RS["last"])}: TrackFormer 1.3 against NOAA GFS · {RS["issues"]} issue times', x=.012, ha='left', fontsize=14, fontweight='bold')
    fig.text(.012, .012, 'Six-hour rain, 0–60°N 100–180°E on 0.5° cells; truth = NOAA CMORPH satellite rain (public to 30 June 2026). 1.3 gives its expected rain (smooth) and sampled maps (realistic detail). Hit score = cells forecast and observed ÷ cells forecast or observed, × 100.', color=SUB, fontsize=8.8)
    fig.tight_layout(rect=(0, .03, 1, .95), w_pad=3, h_pad=3.5); fig.savefig(OUT / 'trackformer_1_3_unseen_rain.png', dpi=140, facecolor='white'); plt.close(fig)
print('figures ok', sorted(p.name for p in OUT.glob('trackformer_1_3_unseen_*.png')))
