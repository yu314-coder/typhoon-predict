# TrackFormer 1.4: model guide

TrackFormer 1.4 forecasts the weather of the whole globe at 0.5° and tropical cyclones in every
ocean, in six-hour steps to +120 h, from current weather only. The whole model is **one weight
file**, `trackformer-1.4.pt` (385 MB, 80 million weights), and one code file,
`trackformer_1_4.py`.

Released 23 December 2026. Research release, not an operational warning service.

## Run it

```bash
python -m pip install -r requirements.txt
```

```bash
python trackformer_1_4.py --latest --output forecast.npz
```

The script downloads the weight file next to itself the first time (and checks its SHA-256),
reads the current weather and storm reports from NOAA's public archive (about 25 MB, no account
needed), and writes `forecast.npz` and `forecast.routes.json`. For a past date use
`--issue 2026-09-07T00`; NOAA's bucket holds dates from late March 2021 on. A graphics processor (`cuda` or
Apple `mps`) is used when present and is not required.

From Python:

```python
import trackformer_1_4 as tf
issue = 1788739200                        # 7 September 2026 00 UTC, seconds since 1970
model = tf.TrackFormer14(tf.find_weights())
maps, routes = model.forecast(tf.read_inputs(issue), tf.read_storms(issue))
```

| Option | Meaning |
|---|---|
| `--latest` / `--issue` / `--inputs` | newest cycle / a given issue time (hour 00, 06, 12 or 18 UTC) / a file made with `--save-inputs` |
| `--save-inputs FILE` | keep the downloaded analyses, to run again offline |
| `--storms FILE` | your own storm list (JSON) in place of the reported storms; `none` for no storm |
| `--weights FILE`, `--device` | another place for the weight file; `cpu`, `cuda` or `mps` |

## What it reads

Only weather that is already known at the issue time. No forecast hour of GFS, and no forecast of
any other model or agency, is an input at any stage; the reader checks that every field it
downloads is an hour-zero field.

| Input | Times | Source |
|---|---|---|
| 20 fields from the ground to 200 hPa, 1° | issue time, −6 h, −12 h | GFS hour-zero file `pgrb2.1p00.f000` |
| Sea-level pressure, 10 m wind, 2 m temperature, 0.5° | issue time, −6, −12, −18, −24 h | GFS hour-zero file `pgrb2.0p25.f000` |
| Sea-level pressure and sea-surface temperature, 0.25° | issue time | the same file |
| Position and central pressure of each cyclone | issue time, −6 h, −12 h | warning-centre reports (`tcvitals`) stored with the cycle |

## What it writes

`forecast.npz`; all grids run north to south and from 0°E eastward unless noted.

| Key | Shape | Content |
|---|---|---|
| `pressure` | 20 × 361 × 720 | sea-level pressure (hPa) every 6 h, without the added cyclone cores |
| `pressure_daily` | 5 × 361 × 720 | finished sea-level pressure (hPa) at +24 … +120 h, with the cyclone cores |
| `wind` | 20 × 2 × 361 × 720 | 10 m wind, eastward and northward (m/s) |
| `temperature` | 20 × 361 × 720 | 2 m temperature (K) |
| `rain_expected` | 20 × 240 × 720 | expected rain (mm) in the 6 h ending at each lead, 60°N–60°S |
| `rain_chance` | 20 × 4 × 240 × 720 | chance (0–1) of at least 1, 10, 25 and 50 mm in those 6 h |
| `rain_realistic` | 20 × 240 × 720 | the same rain areas with a realistic spread of light and heavy amounts (mm) |
| `fields` | 20 × 20 × 73 × 144 | the 20 fields at 2.5°, first longitude 40°E; names and units in `field_names`, `field_units` |
| `routes` | JSON text | the same as `forecast.routes.json` |
| `lead_hours`, `latitude`, `longitude`, `rain_latitude`, `rain_longitude`, `issue` | | axes and issue time |

`forecast.routes.json`: for each cyclone its position now and at +24 … +120 h, and the lowest
pressure of the finished map near that position.

**Which pressure map to draw.** Use `pressure_daily` when cyclones matter: it holds the storm
cores at the forecast positions. `pressure` covers every six hours, but its cyclones are too shallow.

## How it works

1. **Maps.** A 2.5° network steps the 20 fields forward six hours at a time. At each step a 0.5°
   network adds pressure, wind and temperature in detail, and feeds that detail back. The sharp
   core of each cyclone is taken out of the starting map; otherwise it would stay behind at the
   place where the storm was.
2. **Routes.** For each cyclone a second, smaller weather network and five small networks give a
   first guess of the route. The route network then follows the storm day by day in a moving
   window on the 0.5° map.
3. **Storm cores.** The core carried along the route is put back on the daily map, and three small
   networks correct its depth ring by ring.
4. **Ground step.** A network corrects 10 m wind and 2 m temperature using the last day's analyses
   and the normal weather of the date (ERA5, 2008–2022).
5. **Rain.** A network reads the forecast maps and gives expected rain and chances.

Training: the 2.5° part began on ERA5 1980–2019; the 0.5° parts were trained on GFS hour-zero
analyses from 2023 to June 2025 at the latest; rain on CMORPH satellite rain corrected with NOAA
CPC rain gauges, 2023.

## Scores

![Forecast error by lead time of TrackFormer 1.4, TrackFormer 1.3 and NOAA GFS](../../docs/trackformer_1_4_benchmark.png)

| Error at +24 / +72 / +120 h (lower is better) | TrackFormer 1.4 | TrackFormer 1.3 | NOAA GFS |
|---|---:|---:|---:|
| Cyclone route, all oceans (km) | 89 / 235 / 465 | not forecast | 92 / 203 / 417 |
| Cyclone route, Western Pacific (km) | 93 / 277 / 583 | 106 / 289 / 578 | 106 / 271 / 550 |
| Lowest pressure of cyclones (hPa) | 5.2 / 11.1 / 13.1 | 14.0 / 18.6 / 20.5 | 3.9 / 7.0 / 9.2 |
| Pressure around cyclones (hPa) | 1.61 / 3.14 / 4.55 | 2.05 / 3.35 / 4.64 | 1.16 / 2.97 / 4.64 |
| Sea-level pressure, globe (hPa) | 1.29 / 2.67 / 4.44 | 2.20 / 3.59 / 5.00 | 0.77 / 2.06 / 3.84 |
| Temperature at 2 m, globe (K) | 1.23 / 1.61 / 1.97 | 1.77 / 2.06 / 2.32 | 0.72 / 1.33 / 1.89 |
| Wind at 10 m, globe (m/s) | 2.21 / 3.35 / 4.46 | 2.62 / 3.70 / 4.63 | 1.70 / 3.18 / 4.62 |
| Six-hour rain, 60°N–60°S (mm) | 2.57 / 2.77 / 2.95 | not forecast | 2.81 / 3.15 / 3.44 |

Root-mean-square error for maps; mean error for routes. Forecasts issued at 00 UTC from 1 July
2025, the same forecasts for every model in a row: 269 issue times for pressure, 135 for wind and
temperature, 40 for rain. Every model is compared at 0.5° with the GFS analysis of the verifying
time, which favours GFS. GFS is shown for comparison only.

What this shows:

- **Against 1.3**, 1.4 is better at every lead for global pressure, wind and temperature, and its
  cyclones are much closer to their real depth. 1.3 has no cyclone routes outside the Western
  Pacific and no global rain.
- **Against GFS**, 1.4 is better for rain amounts at every lead, for wind at +120 h, and for routes
  at +24 h. GFS is better for global pressure and temperature at every lead, for cyclone depth, and
  for routes from +48 h over all oceans (from +72 h in the Western Pacific).

## Limits

- Western Pacific routes at +120 h are level with 1.3 (583 against 578 km).
- For pressure around cyclones 1.4 is behind 1.3 in the Eastern and South Pacific at +96 and +120 h,
  and in the North Indian Ocean at +72 and +96 h (few cases there).
- Cyclones are still too shallow at long leads: the lowest pressure is off by 13 hPa at +120 h.
  The strongest winds near cyclones are on average 9–12 m/s too weak. Do not use the wind maps to
  judge how dangerous a storm is.
- The maps get smoother with lead time, as with any single forecast trained on average error.
- Rain amounts on the expected map are smooth. Use `rain_chance` or `rain_realistic` for heavy rain.
  GFS places daily rain of 1 mm or more on land slightly better.
- Cyclones that form after the issue time have no route and no added core.
- The scoring period was also used to accept or reject steps of 1.4, and the route network was
  chosen on its second half of 2025. Scores on new seasons can be somewhat worse.

## Files

| File | Content |
|---|---|
| `trackformer_1_4.py` | all code: networks, NOAA reader, forecast, command line |
| `trackformer-1.4.pt` | all weights and constants; SHA-256 `dbc2fb7d67d32123ff6cf7660657bdf497fe676999cf2020a82b2e6d0480d0ac` |

The weight file is on [Hugging Face](https://huggingface.co/euler314/trackformer-1.4) and in the
[GitHub release](https://github.com/yu314-coder/typhoon-predict/releases/tag/trackformer-1.4); it
holds plain tensors and loads with `torch.load(..., weights_only=True)`.

Code and weights: MIT licence. Weather data keep the terms of their providers (NOAA, ECMWF/Copernicus).
