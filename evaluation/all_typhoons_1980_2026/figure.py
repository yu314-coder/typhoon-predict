"""README picture of the all-typhoon benchmark: route error season by season with the years each model had seen, and one bar group per period.
usage: figure.py OUT.png"""
import json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
O = Path('/Volumes/D/typhoon_predict/output/benchmark-all-typhoons-20261206-v1'); r = json.load(open(O / 'scores.json'))
C = {'1.3': '#257de0', 'GFS': '#f47230', '1.2': '#00b894', '1.1': '#f2a600'}; INK = '#1f1f1f'; SUB = '#6b6b6b'; GRID = '#e6e6e6'; NM = {'1.3': 'TrackFormer 1.3', '1.2': 'TrackFormer 1.2', 'GFS': 'NOAA GFS'}
plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bdbdbd'})
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 9.4), gridspec_kw=dict(height_ratios=[1.15, 1]))
T = r['total']; fig.suptitle(f"All-typhoon benchmark: {T['storms']:,} Western Pacific storms, {T['cases']:,} daily forecasts, 1980–2026", x=.012, ha='left', fontsize=15, color=INK, weight='bold')
Y = [y for y in r['by_year'] if y['m13'] is not None]; top = max(max(y['m13'], y['m12']) for y in Y) * 1.18
for x0, x1, lab, col in ((1979.5, 2019.5, '1.3 trained on these seasons', '#f2a600'), (2019.5, 2021.5, '1.3\nvalidation', '#f2a600'), (2021.5, 2026.5, 'not seen\nby 1.3', '#2e9e5b')):
    a.axvspan(x0, x1, color=col, alpha=.09 if col == '#f2a600' else .12, lw=0); a.text((x0 + x1) / 2, top * .985, lab, ha='center', va='top', fontsize=9.5, color=SUB)
a.plot([1999.5, 2021.5], [top * .035] * 2, color=C['1.2'], lw=5, solid_capstyle='butt', alpha=.85); a.plot([2021.5, 2023.5], [top * .035] * 2, color=C['1.2'], lw=5, solid_capstyle='butt', alpha=.4)
a.text(2010.5, top * .06, '1.2 fitted on 2000–2021 (validated 2022–23)', ha='center', fontsize=9.5, color=SUB)
for k, m in (('m12', '1.2'), ('m13', '1.3')): a.plot([y['year'] for y in Y], [y[k] for y in Y], color=C[m], lw=2); a.text(2026.35, Y[-1][k], m, color=INK, va='center', fontsize=11, weight='bold')
G = [y for y in r['by_year'] if y['gfs'] is not None and y['gs'] >= 5]
if G: a.plot([y['year'] for y in G], [y['gfs'] for y in G], color=C['GFS'], lw=2, marker='o', ms=5); a.text(2026.35, G[-1]['gfs'] - top * .05, 'GFS', color=INK, va='center', fontsize=11, weight='bold')
a.set_xlim(1979.5, 2028); a.set_ylim(0, top); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.set_ylabel('Mean route error, +6 to +120 h (km)', color=INK); a.set_title('Season by season · each storm counts once · same forecasts for 1.3 and 1.2', loc='left', fontsize=11.5, color=INK)
xs = []; lab = []; x = 0
for p in r['periods']:
    k = next((q for q in ('1.3+1.2+GFS', '1.3+1.2') if q in p['route'] and (q == '1.3+1.2' or p['route'][q]['cases'] > .8 * p['route']['1.3+1.2']['cases'])), None)
    if not k: continue
    g = p['route'][k]; ms = k.split('+')
    for n, m in enumerate(ms):
        b.bar(x + n, g[m]['mean'], width=.86, color=C[m], edgecolor='white', linewidth=2); b.text(x + n, g[m]['mean'] + 6, f"{g[m]['mean']:.0f}", ha='center', va='bottom', fontsize=10.5, color=INK)
    st = {'training years': 'trained on', 'fitting years': 'fitted on', 'validation years': 'tuned on', 'not seen': 'unseen'}
    xs.append(x + (len(ms) - 1) / 2); lab.append(f"{p['period']}\n{g['storms']} storms\n{g['cases']:,} forecasts\n1.3 {st[p['seen']['1.3']]}\n1.2 {st[p['seen']['1.2']]}"); x += len(ms) + 1.1
b.set_xticks(xs); b.set_xticklabels(lab, fontsize=9.5, color=INK); b.yaxis.grid(True, color=GRID); b.set_axisbelow(True); b.set_ylabel('Mean route error (km)', color=INK); b.tick_params(axis='x', length=0)
b.set_title('By period · a clean comparison needs "unseen" for every model in the group', loc='left', fontsize=11.5, color=INK)
b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C[m]) for m in ('1.3', '1.2', 'GFS')], labels=[NM[m] for m in ('1.3', '1.2', 'GFS')], frameon=False, ncol=3, loc='upper left', fontsize=10, bbox_to_anchor=(.2, 1.0)); b.set_ylim(0, b.get_ylim()[1] * 1.2)
fig.text(.012, .012, 'One forecast per storm per day (00 UTC). Inside a group every model is scored on the same forecasts and leads; lead mean, then forecast, then storm, then all storms equally.\nGFS is the operational NOAA forecast, shown for comparison only (public archive from March 2021). \n1.2 is given the storm position; 1.3 is not; the GFS storm is followed from the observed position at +6 h.', fontsize=8.8, color=SUB, va='bottom')
fig.tight_layout(rect=(0, .07, 1, .955), h_pad=2.2); fig.savefig(sys.argv[1], dpi=150, facecolor='white'); print('ok')
