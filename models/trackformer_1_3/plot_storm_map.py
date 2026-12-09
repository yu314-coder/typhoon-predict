"""Draw the pressure map that predict_storm.py writes: whole globe on top, the storm area below.

    python plot_storm_map.py routes.json routes.storm_map.npz 48 map_048h.png      (48 = lead in hours)

Needs matplotlib. The map is slp_hpa_with_storms_global: the model's pressure map with every forecast storm drawn in at its forecast centre
and central pressure. Isobars every 4 hPa.
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

import storm_map


def main():
    routes = json.load(open(sys.argv[1])); lead = int(sys.argv[3])
    with np.load(sys.argv[2]) as z:
        i = list(z['lead_hours']).index(lead); lat = z['latitude_global']; lon = z['longitude_global']; slp = z['slp_hpa_with_storms_global'][i]
    storms = [(r['name'], r['points'][i + 1][1], r['points'][i + 1][2], r['pressure_hpa'][i]) for r in routes['routes'] if 'pressure_hpa' in r]
    storm_map.check(routes, dict(latitude=lat, longitude=lon, slp_hpa_with_storms=np.load(sys.argv[2])['slp_hpa_with_storms_global']))   # never draw a map that disagrees with the routes
    lon = np.r_[lon, 360.0]; slp = np.c_[slp, slp[:, :1]]; levels = np.arange(900, 1061, 4); norm = matplotlib.colors.TwoSlopeNorm(1012, 900, 1060)
    fig = plt.figure(figsize=(15, 13), facecolor='white'); top = fig.add_axes((.05, .50, .86, .43)); low = fig.add_axes((.05, .05, .86, .39)); bar = fig.add_axes((.925, .12, .012, .74))
    for ax in (top, low):
        fill = ax.contourf(lon, lat, slp, levels=levels, cmap='RdYlBu_r', norm=norm, extend='both'); lines = ax.contour(lon, lat, slp, levels=levels, colors='#22333b', linewidths=.45)
        for name, la, lo, p in storms:
            ax.plot(lo % 360, la, '+', color='black', ms=9, mew=1.6); ax.annotate(f'{name} {p:.0f} hPa {storm_map.storm_class(p)}', (lo % 360, la), xytext=(8, 8), textcoords='offset points', fontsize=10, fontweight='bold', bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5))
        ax.set_xlabel('Longitude °E'); ax.set_ylabel('Latitude')
    top.set_xlim(0, 360); top.set_ylim(-90, 90); top.set_title(f'TrackFormer 1.3 sea-level pressure with forecast storms, +{lead} h (whole globe)', loc='left', fontsize=13)
    if storms:
        _, la, lo, _ = min(storms, key=lambda s: s[3]); low.set_xlim(lo % 360 - 22, lo % 360 + 22); low.set_ylim(la - 10, la + 10)
    else:
        low.set_xlim(100, 180); low.set_ylim(0, 40)
    low.clabel(lines, levels[::2], fmt='%d', fontsize=8); low.set_title('Storm area (same map)', loc='left', fontsize=13); fig.colorbar(fill, cax=bar, label='hPa')
    fig.savefig(sys.argv[4], dpi=90); print('wrote', sys.argv[4])


if __name__ == '__main__':
    main()
