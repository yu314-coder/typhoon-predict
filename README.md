---
license: mit
language:
  - en
  - zh
library_name: pytorch
tags:
  - pytorch
  - weather-forecasting
  - tropical-cyclones
  - typhoon
  - atmospheric-pressure
  - geospatial
  - time-series
  - open-source
  - reproducible-research
---

# TrackFormer 1.3 — global weather and typhoon forecasts

An open-source weather-research model that runs on an ordinary home computer. From the current weather alone it forecasts the whole globe every six hours to +120 h: pressure and wind maps, ground wind and temperature, and, for the Western Pacific, typhoon routes, central pressure, fine temperature and rain. A full forecast takes about 20 seconds on a laptop CPU.

**[Model guide: inputs, outputs, how to run](models/trackformer_1_3/README.md)** · [Live forecasts](https://trackformer-weather-lab.euler-yu.workers.dev/live) · [TrackFormer 1.2 (previous release)](models/trackformer_1_2_field/RELEASE_1_2.md)

## See the forecast: Typhoon Sinlaku (2026)

[![TrackFormer 1.3 pressure map, route and central pressure for Typhoon Sinlaku](docs/trackformer_1_3_sinlaku.gif)](docs/trackformer_1_3_sinlaku.mp4)

[Watch MP4](docs/trackformer_1_3_sinlaku.mp4) · issued 11 April 2026, 00 UTC · one run, no ensemble · one frame per six-hour lead. Sinlaku deepened to 896 hPa. Mean route error over the five days 50 km (NOAA GFS: 216 km); central pressure error 10.7 hPa, with the deepest point forecast at 921 hPa.

### More strong typhoons

Forecasts of storms that reached 940 hPa or deeper, none in the training data. These are chosen good cases, not typical ones: the average over all storms is in the results table below.

| Typhoon · issue time | Deepest observed | Route error, 5-day mean | NOAA GFS route | Central pressure error | Video |
| --- | ---: | ---: | ---: | ---: | --- |
| Sinlaku · 11 Apr 2026 00 UTC | 896 hPa | 50 km | 216 km | 10.7 hPa | [MP4](docs/trackformer_1_3_sinlaku.mp4) |
| Dolphin · 29 Jul 2026 00 UTC | 915 hPa | 80 km | 49 km | 8.5 hPa | [MP4](docs/trackformer_1_3_dolphin.mp4) |
| Ragasa · 18 Sep 2025 00 UTC | 905 hPa | 117 km | 205 km | 9.9 hPa | [MP4](docs/trackformer_1_3_ragasa.mp4) |
| Guchol · 7 Jun 2023 00 UTC (weaker storm; best route of 422 forecasts) | 960 hPa | 37 km | 135 km | 5.5 hPa | [MP4](docs/trackformer_1_3_guchol.mp4) |

| | |
| --- | --- |
| [![Ragasa 2025](docs/trackformer_1_3_ragasa.gif)](docs/trackformer_1_3_ragasa.mp4) | [![Dolphin 2026](docs/trackformer_1_3_dolphin.gif)](docs/trackformer_1_3_dolphin.mp4) |
| [![Guchol 2023](docs/trackformer_1_3_guchol.gif)](docs/trackformer_1_3_guchol.mp4) | |

## What it forecasts

![Sea-level pressure, ground wind, fine temperature and rain from one TrackFormer 1.3 forecast](docs/trackformer_1_3_products.png)

| Part | Area and grid |
| --- | --- |
| Pressure, temperature and wind maps (20 fields, surface to 200 hPa) | globe, 2.5° |
| 10 m wind and 2 m temperature | globe, 1° |
| 2 m temperature, fine | 0–60°N, 100–180°E, 0.25° |
| Typhoon route and central pressure | 0–60°N, 100–180°E |
| Rain: expected amount, chances, 8 sampled maps | 0–60°N, 100–180°E, 0.5° |

Every input is a weather analysis valid at or before the issue time (NOAA GFS current-weather files in live use), plus the agency-analysed central pressure of a named storm at issue time. No forecast of any other model is an input.

## How it works: data, forecast, training

Three pictures: what data the model needs, how one forecast is made, and how each part was
trained. Field names, shapes and file keys are explained in the [model guide](models/trackformer_1_3/README.md).

### 1. Data needed to run a forecast

Every input is an analysis of the weather valid at or before the issue time `T`. In live use
all of them come from NOAA GFS current-weather files (forecast hour zero,
`gfs.tHHz.pgrb2.0p25.f000` in the public bucket `noaa-gfs-bdp-pds`), about 3.5 hours after
each 00/06/12/18 UTC cycle. No forecast hour of GFS or of any other model is read.

![Table of every input array, the GFS current-weather files it is read from, and the part that reads it](docs/trackformer_1_3_diagram_data.png)

| Run | Minimum data |
|---|---|
| Global maps only (`predict.py --maps-only`) | `upper_1deg` from three GFS hour-zero files (T, T−6 h, T−12 h) |
| Maps + ground + fine temperature | four files (to T−18 h): add ground wind, 2 m temperature, soil water, snow |
| Rain | the forecast above + seven 0.25° fields from the file at T |
| Typhoon route | nine files (to T−48 h) for 14 fields; fine pressure and 10 m wind at T |
| Typhoon central pressure | the route + sea temperature and box wind at T + the agency's analysed central pressure at T (and T−12 h if known) |

The agency position in `fixes.json` only decides which of the model's own detected lows gets
the storm's name (the nearest one within 300 km). It is not passed to any network. The
release has no downloader: the caller builds these arrays from the GFS files.

### 2. How one forecast is made

![Flow of one forecast from the input analyses through the six model parts to the outputs](docs/trackformer_1_3_diagram_forecast.png)

One full run (maps, ground, fine temperature, rain, storms) takes about 20 seconds on a
laptop CPU. It is a single run, not an ensemble; the eight rain maps are samples from one
forecast.

### 3. How each part was trained

The parts were trained one after another. A finished part is frozen before the next part is
trained on its output, so a later part never changes an earlier one.

![The six training stages with their data, amount of training, loss and preset check](docs/trackformer_1_3_diagram_training.png)

Three things differ between training and use:

- **Analyses.** Training reads ERA5 reanalysis. Use reads GFS hour-zero files. The two
  differ slightly (for example about 2 K in 2 m temperature over land), and the rain part
  reads a GFS CAPE field that differs from the ERA5 CAPE it was trained on.
- **Present central pressure.** In training the pressure step is started from the
  best-track value. In use it is started from the agency's analysed value at issue time.
- **Later analyses.** Analyses after the issue time are used only as labels and for
  scoring. Storm-head set B read the true later maps of the training years while it was
  trained; in use it reads the model's own forecast.

Each part was accepted or rejected against rules written before its training started. A
separate audit scrambles the later inputs to confirm that the forecast does not change. The original
training scripts are in [`models/trackformer_1_3/sealed/`](models/trackformer_1_3/sealed/).

## Results

![TrackFormer 1.3, 1.2, 1.1 and NOAA GFS on the released daily typhoon benchmark, storms from 2024 on](docs/trackformer_1_3_benchmark.png)

Released daily typhoon benchmark, storms from 2024 on (seen by no model in training); the same forecasts for every model in a row, averaged over leads, then forecasts, then storms.

| Lower is better | TrackFormer 1.3 | TrackFormer 1.2 | TrackFormer 1.1 | NOAA GFS |
| --- | ---: | ---: | ---: | ---: |
| Track error, mean +6 to +120 h · 123 forecasts, 37 storms | 318 km | 475 km | 911 km | 272 km |
| Track error at +120 h | 777 km | 1,059 km | 1,842 km | 751 km |
| Direction error of 6-hour motion | 24.7° | 33.8° | 52.9° | 28.6° |
| Central pressure error · 117 forecasts, 35 storms | 10.6 hPa | 13.4 hPa | — | 8.6 hPa |
| Pressure map error, West Pacific box | 1.29 hPa | 2.65 hPa | — | — |

1.3 cuts the 1.2 track error by a third and halves its pressure-map error. The operational NOAA GFS forecast, shown for comparison only, is still ahead on track and central pressure. 1.3 produced a route for 1,288 of the benchmark's 1,473 forecasts. Its 223 km on the 1980–1999 storms is not a test, because those years are in its training data. [All numbers](models/trackformer_1_3/manifest.json) · [limits](models/trackformer_1_3/README.md#limits).

### All typhoons, 1980–2026

![Route error of TrackFormer 1.3, 1.2 and NOAA GFS on every Western Pacific storm 1980–2026, season by season and by period](docs/trackformer_1_3_all_typhoons.png)

A second, larger benchmark: every Western Pacific storm of 1980–2026 that reached tropical-storm strength (1,280 storms, 771 of them typhoons), one forecast per storm per day, 11,098 forecasts. Each period is marked with what the models had seen, because only unseen seasons are a test.

| Seasons | 1.3 had | 1.2 had | Storms | 1.3 | 1.2 | NOAA GFS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1980–1999 | trained on | unseen | 564 | 201 km | 394 km | — |
| 2000–2019 | trained on | fitted on | 510 | 177 km | 171 km | — |
| 2020–2021 | tuned on | fitted on | 47 | 191 km | 188 km | — |
| 2022–2023 | **unseen** | tuned on | 43 | 231 km | 398 km | 237 km |
| 2024–2026 | **unseen** | **unseen** | 83 | 228 km | 360 km | 240 km |

Mean route error, +6 to +120 h, same forecasts for every model in a row. On the unseen seasons 1.3 is level with GFS (difference −12 km, 95% interval −54 to +23) and 131 km ahead of 1.2. The means are lower than in the table above because this benchmark keeps short-lived storms. [Rules, pressure scores and limits](models/trackformer_1_3/BENCHMARK_ALL_TYPHOONS.md) · [every storm (CSV)](evaluation/all_typhoons_1980_2026/storms.csv).

## Run a 1.3 forecast

```bash
cd models/trackformer_1_3
python -m pip install -r requirements.txt
python predict.py example/analyses_20261205T00Z.npz forecast.npz
python predict_rain.py forecast.npz example/rain_inputs_20261205T00Z.npz rain.npz
python predict_storm.py example/storm_inputs_champi_20261019T00Z.npz example/fixes_champi_20261019T00Z.json routes.json
```

The weights (107 MB) are in `models/trackformer_1_3/weights/`, stored with Git LFS (run `git lfs pull` after cloning); main file SHA-256 `d73b9d82e2fb8eee160e15e4520dd449a54b11749312d069c6090f56e9a6b3b6`. The example outputs equal the project's own live forecast for that cycle exactly. To forecast another date, fill the input files described in the [model guide](models/trackformer_1_3/README.md#input-files) from the GFS hour-zero files of that cycle.

## Find what you need

| Location | Contents |
| --- | --- |
| `models/trackformer_1_3/` | TrackFormer 1.3: run scripts, weights, example inputs, model guide |
| `models/trackformer_1_2_field/` | TrackFormer 1.2 (previous release): [release page](models/trackformer_1_2_field/RELEASE_1_2.md), inference code and pressure-map tools |
| `training/trackformer_1_2/` | TrackFormer 1.2 original trainer, data utilities, configuration, asset hashes and tests |
| `evaluation/` | Saved scores, support, audits and provenance |
| `release_tools/` | Export, benchmark, plotting and publication utilities |
| `docs/` | 1.3 showcase pictures and video, 1.2 training PDF, one reference document, figures and one archived documentation snapshot |

## Open access and contribution

Project code and weights use [MIT](LICENSE), including commercial use, modification and redistribution. Downloads are public and ungated. Upstream weather data retain their own attribution/terms. [Licensing and openness](docs/REFERENCE.md#openness-md) · [Contribution guide](docs/REFERENCE.md#contributing-md) · [Citation](CITATION.cff).

Fork the repository or submit an issue/pull request with the exact model/data revision and relevant checks. Preserve causal inputs, masks, and matched evaluation support.

## Scope and limits

This is a research release, not an operational warning service. TrackFormer 1.3's limits are listed in its [model guide](models/trackformer_1_3/README.md#limits). Follow official warnings for safety-critical decisions.
