# definitions of run_13_fields.py without its run loop (imported by run_13_rain.py)
import csv, calendar, datetime as dt, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path('/Volumes/D/typhoon_predict'); REL = ROOT / 'release_assets/trackformer_1_3_20261205/models/trackformer_1_3'; sys.path.insert(0, str(REL))
from inputs import K20, prepare
from model import Ground, Weather, map_clock, surface_clock
G = ROOT / 'data/gfs_fields_unseen_20261206'; OUT = ROOT / 'output/fields-unseen-20261206-v1/m13'; OUT.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)
const = dict(np.load(REL / 'constants/constants.npz')); mean, std = const['mean'], const['std']; full = torch.load(REL / 'weights/full-model-1.3.96.pt', map_location='cpu', weights_only=True)
weather = Weather(); weather.load_state_dict(full['maps']); ground = Ground(mean, std); ground.load_state_dict(full['ground']); [m.eval().requires_grad_(False) for m in (weather, ground)]
T = [calendar.timegm(dt.datetime.fromisoformat(r['init_time_utc']).timetuple()) for r in csv.DictReader(open(ROOT / 'output/fields-unseen-20261206-v1/issue_times.csv')) if r['kind'] == 'forecast']
def analyses(t):
    z = [np.load(G / f'an_{t - 21600 * k}.npz') for k in range(4)]; up = np.stack([np.stack([z[k][n] / (100 if n == 'slp' else 1) for n in K20]) for k in range(3)])
    soil = np.where((z[0]['soilw'] >= 0) & (z[0]['soilw'] <= 1), z[0]['soilw'], 0); snow = np.where((z[0]['snow'] >= 0) & (z[0]['snow'] < 9000), z[0]['snow'], 0)   # sea points carry a missing-value code (as in the live reader)
    return dict(upper_1deg=up, ground_1deg=np.stack([np.stack([z[k]['u10'], z[k]['v10'], z[k]['t2m']]) for k in range(4)]), soil_1deg=soil, snow_1deg=snow, fine_t2m_c=np.zeros((4, 241, 321), 'f4'), fine_soil=np.zeros((241, 321), 'f4'), fine_snow=np.zeros((241, 321), 'f4'))
