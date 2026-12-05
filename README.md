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

**[Model guide: inputs, outputs, how to run](models/trackformer_1_3/README.md)** · [Live forecasts](https://trackformer-weather-lab.euler-yu.workers.dev/live) · [TrackFormer 1.2 (previous release)](#trackformer-12--previous-release)

## See the forecast: Typhoon Sinlaku (2026)

[![TrackFormer 1.3 pressure map, route and central pressure for Typhoon Sinlaku](docs/trackformer_1_3_sinlaku.gif)](docs/trackformer_1_3_sinlaku.mp4)

[Watch MP4](docs/trackformer_1_3_sinlaku.mp4) · issued 11 April 2026, 00 UTC · one run, no ensemble. Sinlaku deepened to 896 hPa. Mean route error over the five days 50 km (NOAA GFS: 216 km); central pressure error 10.7 hPa, with the deepest point forecast at 921 hPa.

### More strong typhoons

Forecasts of storms that reached 940 hPa or deeper, none in the training data. These are chosen good cases, not typical ones: the average over all storms is in the results table below.

| Typhoon · issue time | Deepest observed | Route error, 5-day mean | NOAA GFS route | Central pressure error | Video |
| --- | ---: | ---: | ---: | ---: | --- |
| Sinlaku · 11 Apr 2026 00 UTC | 896 hPa | 50 km | 216 km | 10.7 hPa | [MP4](docs/trackformer_1_3_sinlaku.mp4) |
| Dolphin · 29 Jul 2026 00 UTC | 915 hPa | 80 km | 49 km | 8.5 hPa | [MP4](docs/trackformer_1_3_dolphin.mp4) |
| Nanmadol · 13 Sep 2022 00 UTC | 910 hPa | 102 km | 85 km | 9.6 hPa | [MP4](docs/trackformer_1_3_nanmadol.mp4) |
| Ragasa · 18 Sep 2025 00 UTC | 905 hPa | 117 km | 205 km | 9.9 hPa | [MP4](docs/trackformer_1_3_ragasa.mp4) |
| Guchol · 7 Jun 2023 00 UTC (weaker storm; best route of 422 forecasts) | 960 hPa | 37 km | 135 km | 5.5 hPa | [MP4](docs/trackformer_1_3_guchol.mp4) |

| | |
| --- | --- |
| [![Ragasa 2025](docs/trackformer_1_3_ragasa.gif)](docs/trackformer_1_3_ragasa.mp4) | [![Dolphin 2026](docs/trackformer_1_3_dolphin.gif)](docs/trackformer_1_3_dolphin.mp4) |
| [![Nanmadol 2022](docs/trackformer_1_3_nanmadol.gif)](docs/trackformer_1_3_nanmadol.mp4) | [![Guchol 2023](docs/trackformer_1_3_guchol.gif)](docs/trackformer_1_3_guchol.mp4) |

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

## Run a 1.3 forecast

```bash
cd models/trackformer_1_3
python -m pip install -r requirements.txt
python predict.py example/analyses_20261205T00Z.npz forecast.npz
python predict_rain.py forecast.npz example/rain_inputs_20261205T00Z.npz rain.npz
python predict_storm.py example/storm_inputs_champi_20261019T00Z.npz example/fixes_champi_20261019T00Z.json routes.json
```

The weights (107 MB) are in `models/trackformer_1_3/weights/`, stored with Git LFS (run `git lfs pull` after cloning); main file SHA-256 `d73b9d82e2fb8eee160e15e4520dd449a54b11749312d069c6090f56e9a6b3b6`. The example outputs equal the project's own live forecast for that cycle exactly. To forecast another date, fill the input files described in the [model guide](models/trackformer_1_3/README.md#input-files) from the GFS hour-zero files of that cycle.

# TrackFormer 1.2 — previous release

TrackFormer 1.2 evolves Western Pacific pressure and winds every six hours, then reads the typhoon track and central pressure from the same moving pressure core through +120 h.

**[Complete training manual · PDF](docs/TrackFormer_1.2_Training_and_Reproducibility.pdf)** · [Model input/output guide](models/trackformer_1_2_field/README.md) · [Reference and protocols](docs/REFERENCE.md)

### See the 1.2 forecast: Mangkhut (2018)

[![Trackformer 1.2 Mangkhut pressure and route forecast](docs/trackformer_1_2_mangkhut.gif)](https://huggingface.co/euler314/typhoon-predict/resolve/87a6e366b42bb4cc0edc95d2c50c55fca21a2c93/docs/trackformer_1_2_mangkhut.mp4)

[Watch MP4](https://huggingface.co/euler314/typhoon-predict/resolve/87a6e366b42bb4cc0edc95d2c50c55fca21a2c93/docs/trackformer_1_2_mangkhut.mp4) · 11 September 2018, 00 UTC · 50-member input-perturbation mean. This selected retrospective example illustrates the model, not typical or unseen-case skill.

### 1.2 results in the research report

Completed **1,473 daily starts / 270 storms**, all twenty +6 to +120 h leads. Comparator: **DeepMind WeatherNext Cyclones Mini <2024**, native 1°, one member, software v0.3.0. TrackFormer uses the same weights with 50 perturbed historical-input runs. This is a development comparison, not equal-compute or certified untouched-holdout evaluation.

| Metric · lower is better | TrackFormer 1.2 | DeepMind Mini |
| --- | ---: | ---: |
| Mean track error, +6 to +120 h | 471.20 km | 498.37 km |
| Day 5 track error, +120 h | 1031.63 km | 1031.91 km |
| Six-hour track-direction error | 34.96° | 39.76° |
| Central-pressure MAE · JMA | 12.84 hPa | 10.20 hPa |

Pressure uses **134 starts / 40 storms / 2,637 common valid records**, a subset of the same 270 storms. This does not imply the other storms lack observations. Errors are averaged within starts, then within storms, then equally across storms. For the strict 2025–2026 subset, **Mini is better on track: 258.7 km versus 469.4 km**, 61 starts / 18 storms. Historical overlap and unequal inputs/member counts limit interpretation. [Full results and period breakdowns](docs/REFERENCE.md#docs-deepmind-daily-benchmark-md) · [Machine-readable scores](evaluation/deepmind_daily/benchmark.json).

### Run a 1.2 forecast

Prepare a causal input packet using the [model guide](models/trackformer_1_2_field/README.md), then run from the repository root:

```bash
python -m pip install -r requirements.txt
curl --fail --location \
  "https://huggingface.co/euler314/typhoon-predict/resolve/main/models/trackformer_1_2_field/weights.pt" \
  --output models/trackformer_1_2_field/weights.pt
python models/trackformer_1_2_field/predict.py causal_issue_packet.npz forecast.npz --device mps
```

Download [weights.pt](https://huggingface.co/euler314/typhoon-predict/resolve/main/models/trackformer_1_2_field/weights.pt) into `models/trackformer_1_2_field/`. Use `--device cuda` or `--device cpu` as appropriate. The caller prepares the causal issue packet using the [input/output guide](models/trackformer_1_2_field/README.md). One clean run is distinct from a 50-member mean. Add `--pressure-map pressure_120h.png --map-lead 120` for an exported pressure image.

Inference-weight SHA-256: `db49f36e85a3766defc4c172746897a1f783705d1ce8e6f9dfb8e87ae1d902cb`.

### How the 1.2 forecast is connected

![Released model architecture](docs/trackformer_1_2_architecture.svg)

Nine historical weather analyses initialize a basin state and a moving pressure core. Both evolve during the six-hour rollout; the reported position and central pressure are read from the same core. Exported arrays retain the matching coordinates and support masks.

### Train and inspect 1.2

The **[single 106-page PDF](docs/TrackFormer_1.2_Training_and_Reproducibility.pdf)** contains the complete available data process, architecture, active losses, sampler, optimizer, curriculum, validation, checkpoint/resume behavior, records and reproduction commands, plus 40 original text-source/provenance files and an embedded exact-source ZIP.

The original training code remains in `training/trackformer_1_2/`. Exact arrays, masks, warm start and full selected optimizer checkpoint are [public on Hugging Face](https://huggingface.co/euler314/typhoon-predict/tree/main/training/trackformer_1_2); `download_assets.py` verifies hashes without tokens or Drive permissions. Fitting years are **2000–2021**, validation **2022–2023**, original test **2024–2025**: 13,949 / 1,041 / 1,195 windows, with 800 / 100 / 100 native-pressure subsets. Nine analyses span −48 to 0 h. Future fields and observations are targets only.

The selected report checkpoint is epoch 4; epoch 2 has the minimum saved validation loss. Its recorded 4,384 optimizer updates are compatible with effective batch 16 under the published four-epoch sampler, while the archived notebook recipe uses batch 10. The PDF distinguishes that inference from the missing original argv/runtime and raw IBTrACS snapshot ID. No bitwise full retraining is claimed.

## Find what you need

| Location | Contents |
| --- | --- |
| `models/trackformer_1_3/` | TrackFormer 1.3: run scripts, weights, example inputs, model guide |
| `models/trackformer_1_2_field/` | TrackFormer 1.2: inference architecture, loader and pressure-map tools |
| `training/trackformer_1_2/` | Original trainer, data utilities, configuration, asset hashes and tests |
| `evaluation/` | Saved scores, support, audits and provenance |
| `release_tools/` | Export, benchmark, plotting and publication utilities |
| `docs/` | 1.3 showcase pictures and video, 1.2 training PDF, one reference document, figures and one archived documentation snapshot |

## Open access and contribution

Project code and weights use [MIT](LICENSE), including commercial use, modification and redistribution. Downloads are public and ungated. Upstream weather data retain their own attribution/terms. [Licensing and openness](docs/REFERENCE.md#openness-md) · [Contribution guide](docs/REFERENCE.md#contributing-md) · [Citation](CITATION.cff).

Fork the repository or submit an issue/pull request with the exact model/data revision and relevant checks. Preserve causal inputs, masks, and matched evaluation support.

## Scope and limits

This is a research release, not an operational warning service. TrackFormer 1.3's limits are listed in its [model guide](models/trackformer_1_3/README.md#limits). For 1.2: the approximately 20 km core is learned reconstruction, not new native observations. Released 1.2 has no rainfall head or humidity input; auxiliary wind and pressure-derived radius diagnostics are not validated agency-equivalent surface-wind forecasts. Follow official warnings for safety-critical decisions.
