# TrackFormer 1.3 — model guide

TrackFormer 1.3 forecasts the weather of the whole globe and the typhoons of the Western
Pacific in six-hour steps to +120 h. It reads only weather analyses valid at or before the
issue time. It runs in about 20 seconds on a laptop CPU.

Released 5 December 2026. Research release, not an operational warning service.

## What it forecasts

| Part | Area and grid | Output |
|---|---|---|
| Global maps | globe, 2.5° | sea-level pressure, temperature near the ground and aloft, wind at 850/700/500/300/200 hPa, heights, column water vapour (20 fields) |
| Ground | globe, 1° | 10 m wind, 2 m temperature |
| Fine temperature | 0–60°N, 100–180°E, 0.25° | 2 m temperature |
| Typhoon route | 0–60°N, 100–180°E | position every 6 h, storm and existence probability |
| Typhoon central pressure | same | central pressure every 6 h |
| Rain | 0–60°N, 100–180°E, 0.5° (members 0.25°) | expected 6-hour rain, chance of 1/5/10/25 mm and of 50/100 mm, 8 sampled maps |

Not in this release: sea-surface temperature / El Niño outlook, storm maximum wind and wind radii.

## Run the examples

```bash
python -m pip install -r requirements.txt
```

```bash
python predict.py example/analyses_20261205T00Z.npz forecast.npz
```

```bash
python predict_rain.py forecast.npz example/rain_inputs_20261205T00Z.npz rain.npz
```

```bash
python predict_storm.py example/storm_inputs_champi_20261019T00Z.npz example/fixes_champi_20261019T00Z.json routes.json
```

Run them from this folder. `--device mps` or `--device cuda` is accepted by `predict.py` and
`predict_rain.py`; the storm script runs on the CPU. The weights are in `weights/`
(`full-model-1.3.96.pt` SHA-256 `d73b9d82e2fb8eee160e15e4520dd449a54b11749312d069c6090f56e9a6b3b6`);
every file's hash is in `manifest.json`.

These three commands were checked on 5 December 2026: the weather and rain outputs equal the
project's live forecast for that cycle exactly, and the Champi route equals the one scored in
the benchmark to rounding.

## Input rule

Every input is an analysis of the weather **at or before the issue time**. In live use these
are NOAA GFS current-weather files (forecast hour zero), public a few hours after each
00/06/12/18 UTC cycle. No forecast of any other model is an input, at any stage.

For a named storm, the caller passes a "fix": the agency position and analysed central
pressure at issue time. The position only selects which of the model's own detected lows
carries the storm's name (nearest low within 300 km); it is not given to the networks. The
central pressure (and, if known, the value 12 h earlier) starts the central-pressure step.

## Input files

All grids run north to south. 1° grids are 181 × 360 starting at 90°N, 0°E. The 0.25° box
is 241 × 321 starting at 60°N, 100°E.

**`predict.py` — `analyses.npz`**

| Key | Shape | Content |
|---|---|---|
| `issue_seconds` | scalar | issue time, seconds since 1970 (a 00/06/12/18 UTC hour) |
| `upper_1deg` | 3 × 20 × 181 × 360 | issue time, −6 h, −12 h; fields in the order of `inputs.K20`: `slp` (hPa), `t995`, `t850` (K), `z500` (m), `u850 v850 u500 v500 u200 v200` (m/s), `z850 z700 z200` (m), `u700 v700 u300 v300` (m/s), `t500 t700` (K), `tcwv` (kg/m²) |
| `ground_1deg` | 4 × 3 × 181 × 360 | issue time, −6, −12, −18 h; 10 m `u`, `v` (m/s), 2 m temperature (K) |
| `soil_1deg`, `snow_1deg` | 181 × 360 | issue-time soil moisture of the top layer (m³/m³), water equivalent of snow (kg/m²) |
| `fine_t2m_c` | 4 × 241 × 321 | 2 m temperature (°C) at issue time, −6, −12, −18 h |
| `fine_soil`, `fine_snow` | 241 × 321 | issue-time soil moisture (m³/m³) and snow (kg/m²) |

With `--maps-only`, only `issue_seconds` and `upper_1deg` are needed.

**`predict_rain.py` — `rain_inputs.npz`**: `issue_seconds` and seven issue-time 0.25° box
fields: `slp` (Pa), `t2m`, `d2m` (K), `tcwv` (kg/m²), `u10`, `v10` (m/s), `cape` (J/kg).

**`predict_storm.py` — `storm_inputs.npz`**

| Key | Shape | Content |
|---|---|---|
| `issue_seconds`, `upper_1deg` | as above | the storm script runs the global maps itself (or pass `--forecast forecast.npz`) |
| `route_1deg` | 9 × 14 × 181 × 360 | −48 h … issue time, oldest first; fields in the order of `predict_storm.ROUTE_FIELDS`, sea-level pressure in **Pa** |
| `fine_slp_pa`, `fine_u10`, `fine_v10` | 241 × 321 | issue-time 0.25° sea-level pressure (Pa) and 10 m wind (m/s) |
| `sst_c` | 241 × 321 | issue-time surface temperature (°C); needed only for central pressure |
| `steering_uv` | 6 × 61 × 81 | issue-time 1° box wind: `u850 v850 u500 v500 u200 v200` (m/s); needed only for central pressure |

**`fixes.json`**: a list of `{"storm_id", "name", "latitude", "longitude", "pressure_hpa", "pressure_hpa_12h_ago"}`
(the last two optional).

## Output files

`forecast.npz`: `slp_hpa`, `t995_c`, `u850_ms`, `v850_ms` (20 × 73 × 144, first longitude 40°E);
`t2m_c`, `u10_ms`, `v10_ms` (20 × 181 × 360, first longitude 40°E); `fine_t2m_c` (20 × 241 × 321);
`box` (21 × 20 × 25 × 33: all 20 map fields over the West Pacific box in training units, lead 0
first) and `ground` (20 × 3 × 61 × 81), which the rain and storm scripts read; plus latitude,
longitude, lead and valid-time arrays.

`rain.npz`: `expected_mm`, `heavy50_probability`, `heavy100_probability` (20 × 120 × 160),
`mean_exceedance_probability` (20 × 4 × 120 × 160, thresholds 1/5/10/25 mm),
`members_quarter_degree_mm` (8 × 20 × 240 × 320). Amounts are mm in the 6 h ending at each
valid time.

`routes.json`: for each storm, `points` (`[lead hour, latitude, longitude]`, lead 0 is the
model's own start position), `pressure_hpa` (20 values), `storm_probability`,
`existence_probability`, and all `detected_lows`.

## How the parts connect

Diagrams of the data needed, the forecast flow and the training of each part are in
[`HOW_IT_WORKS.md`](HOW_IT_WORKS.md).

1. The **maps network** (a 10-block convolutional network on the 73 × 144 globe, wrapping in
   longitude) reads the last three analyses and steps the 20 fields forward six hours at a
   time, feeding its own output back in.
2. At each step the **ground part** turns the map features into 1° ground wind and
   temperature, and the **fine temperature step** refines temperature to 0.25° over the West
   Pacific box using terrain and the recent fine analyses.
3. The **storm heads** find the lows in the model's own pressure analysis, then read the
   forecast maps along the way to place each low at every lead. Two sets of heads are averaged.
4. The **central-pressure step** (five small networks, averaged) forecasts the change of
   central pressure along that route from the current pressure and the wind and sea
   temperature around it.
5. **Rain V61** reads the forecast maps and ground fields plus the issue-time fine analysis.

## Scores

<!--UNSEEN2426-->
### 2024–2026: every forecast of the unseen seasons

![Route error, central pressure error and direction of motion against forecast lead, and one dot per storm, for TrackFormer 1.3, 1.2 and NOAA GFS on the storms of 2024–2026](../../docs/trackformer_1_3_unseen_typhoons.png)

Every result here is from **2024–2026**, the seasons after the training and tuning years of every model, so no model has seen these storms. One forecast per storm per day at 00 UTC; the same forecasts for every model in a row; each storm counts once.

| Typhoons · 582 forecasts of 83 storms · lower is better | TrackFormer 1.3 | TrackFormer 1.2 | NOAA GFS |
| --- | ---: | ---: | ---: |
| Route error, mean of +6 to +120 h | 228 km | 359 km | 240 km |
| Route error at +24 h | 116 km | 172 km | 123 km |
| Route error at +72 h | 326 km | 538 km | 341 km |
| Route error at +120 h | 663 km | 984 km | 709 km |
| Direction error of 6-hour motion | 26.3° | 35.9° | 33.4° |
| Speed error of 6-hour motion | 7.7 km/h | 10.0 km/h | 10.0 km/h |
| Central pressure error · 570 forecasts | 7.7 hPa | 9.8 hPa | 6.2 hPa |
| Pressure curve similarity (higher is better) | 0.56 | 0.45 | 0.64 |

On route, 1.3 is level with the operational NOAA GFS forecast (difference -12 km, 95% interval -57 to +24) and 130 km ahead of 1.2; it holds the direction of motion better than both. GFS is still ahead on central pressure after the first day. 1.3 is not told where the storm is; 1.2 and 1.3 are told the analysed central pressure at issue time. GFS is shown for comparison only and is never an input.

### Every TrackFormer release

![Route and central pressure error of TrackFormer 1.1, 1.2, 1.3 and NOAA GFS, and the storm maximum wind of TrackFormer 1.1, on the storms of 2024–2026](../../docs/trackformer_1_3_unseen_releases.png)

| 123 forecasts of 37 storms · lower is better | 1.3 | 1.2 | 1.1 | NOAA GFS |
| --- | ---: | ---: | ---: | ---: |
| Route error, mean of +6 to +120 h | 322 km | 464 km | 902 km | 262 km |
| Route error at +120 h | 791 km | 1020 km | 1807 km | 709 km |
| Central pressure error | 10.5 hPa | 12.9 hPa | 13.8 hPa | 8.2 hPa |

These are the forecasts of the released daily benchmark, which need five full days of best track, so errors are larger than in the table above. TrackFormer 1.1 is the only release that forecasts the storm's maximum wind; against a forecast that keeps the wind of the issue time it is better at every lead.

### Weather maps of the whole globe

![Error against forecast lead of fifteen global fields for TrackFormer 1.3 and NOAA GFS](../../docs/trackformer_1_3_unseen_maps.png)

| 409 issue times · error at +24 / +72 / +120 h | TrackFormer 1.3 | NOAA GFS |
| --- | ---: | ---: |
| Sea-level pressure (hPa) | 2.05 / 3.50 / 4.92 | 0.70 / 1.98 / 3.75 |
| 10 m wind (m/s) | 2.60 / 3.67 / 4.61 | 1.70 / 3.16 / 4.59 |
| 2 m temperature (K) | 1.69 / 2.00 / 2.26 | 0.73 / 1.33 / 1.90 |
| 850 hPa wind (m/s) | 2.61 / 4.26 / 5.67 | 1.40 / 3.35 / 5.41 |
| 500 hPa wind (m/s) | 3.62 / 6.03 / 8.12 | 1.85 / 4.63 / 7.56 |
| 200 hPa wind (m/s) | 5.22 / 8.04 / 10.90 | 2.87 / 6.23 / 9.86 |
| 500 hPa height (m) | 14.81 / 30.98 / 48.50 | 4.93 / 17.34 / 36.34 |
| 850 hPa temperature (K) | 1.46 / 1.98 / 2.47 | 0.57 / 1.24 / 1.98 |

Root-mean-square error against the GFS analysis of the verifying time, so the truth favours GFS. GFS is ahead on every field; the gap is widest on the first day and narrowest for wind at +120 h. 1.3 makes these maps from GFS current-weather files of the issue time and the 18 hours before it, in about ten seconds on a laptop.

### Rain

![Rain amount error, mean rain and placement scores by forecast day for TrackFormer 1.3 and NOAA GFS](../../docs/trackformer_1_3_unseen_rain.png)

| 304 issue times, May 2024 – June 2026 · all five days | 1.3 expected rain | 1.3 sampled map | NOAA GFS |
| --- | ---: | ---: | ---: |
| Rain amount error (mm per 6 h, lower is better) | 3.82 | 5.17 | 4.56 |
| Hit score, 1 mm or more (higher is better) | 35.2 | 24.3 | 32.1 |
| Hit score, 5 mm or more (higher is better) | 21.7 | 14.9 | 21.8 |
| Hit score, 10 mm or more (higher is better) | 12.3 | 10.1 | 15.3 |
| Hit score, 25 mm or more (higher is better) | 4.0 | 4.8 | 8.2 |

Six-hour rain over the West Pacific box on 0.5° cells, against NOAA CMORPH satellite rain (public up to 30 June 2026, which sets the end of this benchmark). Hit score = cells where rain of that size was both forecast and observed, divided by cells where it was forecast or observed, × 100.

Scripts and scores: [`evaluation/unseen_2024_2026/`](../../evaluation/unseen_2024_2026/). A comparison with Google DeepMind WeatherNext on the same forecasts is being run and will be added.

### Released daily benchmark (270 storms)
<!--/UNSEEN2426-->

Released daily typhoon benchmark (270 storms, 1,473 forecasts; the same forecasts for every
model in a row; errors averaged over leads, then forecasts, then storms). Storms from 2024 on
were seen by none of the models in training:

| 2024 on · lower is better | 1.3 | 1.2 | 1.1 | NOAA GFS |
|---|---:|---:|---:|---:|
| Track error, mean +6 to +120 h (123 forecasts, 37 storms) | 318 km | 475 km | 911 km | 272 km |
| Track error at +24 h | 94 km | 142 km | 316 km | 78 km |
| Track error at +72 h | 315 km | 515 km | 1,017 km | 245 km |
| Track error at +120 h | 777 km | 1,059 km | 1,842 km | 751 km |
| Direction error of 6-hour motion | 24.7° | 33.8° | 52.9° | 28.6° |
| Central pressure error (117 forecasts, 35 storms) | 10.6 hPa | 13.4 hPa | — | 8.6 hPa |
| Pressure map error, West Pacific box | 1.29 hPa | 2.65 hPa | — | — |

GFS is the operational NOAA forecast, shown for comparison only; it is still ahead on track
and central pressure. 1.3 produced a route for 1,288 of the 1,473 forecasts (the others had
no model low within 300 km of the storm, or lacked a fine pressure file). On the 1980–1999
storms of the benchmark 1.3 scores 223 km, but those years are part of its training data, so
that figure is not a test.

Other parts, on the validation years 2020–21 (933 issue times): global 10 m wind vector error
2.32 / 3.46 / 4.43 m/s at +24 / +72 / +120 h (no-change forecast 6.27 / 7.62 / 7.82); land
2 m temperature in the West Pacific box 1.75 / 2.19 / 2.69 K with the fine step.

## Limits

- The maps are 2.5°: a typhoon's core is far smaller, so the pressure map shows storms too
  weak. Central pressure comes from the separate step, not from the map.
- Late-lead routes hedge between a westward and a recurving path; storms that turn north and
  speed up are the largest errors.
- Ground wind is too weak on average (about −0.4 m/s at +24 h, −1.2 m/s at +120 h).
- Day-to-day temperature change in the tropics is about half its real size.
- Fine temperature, rain, routes and central pressure exist only for 0–60°N, 100–180°E.
- The fine temperature step was stopped after epoch 2 of 3 and missed two of its preset
  targets at +72 and +120 h by 0.01–0.05 K.
- Rain uses the GFS CAPE field, which differs from the reanalysis CAPE it was trained on.

## Files

| Path | Content |
|---|---|
| `predict.py`, `predict_rain.py`, `predict_storm.py` | the three run scripts |
| `model.py`, `inputs.py` | network definitions; conversion of analyses to network inputs |
| `weights/` | `full-model-1.3.96.pt` (maps, ground, route heads, pressure step), `fine-temperature-1.3.97.pt`, `rain-v61.pt` |
| `constants/constants.npz` | normalisation, land and terrain fields, rain climatology |
| `sealed/` | original training scripts the weights were made with (see `sealed/README.md`) |
| `example/` | inputs for the three commands above, and Champi's observed track for checking |
| `manifest.json` | parts, scores and the SHA-256 of every file |
