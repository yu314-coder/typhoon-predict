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

![TrackFormer 1.3 relative to NOAA GFS on every benchmark of 2024–2026: typhoon route, motion and central pressure, rain, and global maps](docs/trackformer_1_3_unseen_scorecard.png)

Every result is from **2024–2026**, the seasons after the training and tuning years of every model. One forecast per storm per day at 00 UTC, the same forecasts for every model.

| 2024–2026 · bold = best | TrackFormer 1.3 | TrackFormer 1.2 | NOAA GFS |
| --- | ---: | ---: | ---: |
| Typhoon route error, +6 to +120 h (582 forecasts, 83 storms) | **228 km** | 359 km | 240 km |
| Direction of storm motion | **26.3°** | 35.9° | 33.4° |
| Typhoon central pressure | 7.7 hPa | 9.8 hPa | **6.2 hPa** |
| Rain amount error, six-hour rain (304 issue times) | **3.82 mm** | — | 4.56 mm |
| Heavy rain placed right, 10 mm (higher is better) | 12.3 | — | **15.3** |
| Global 10 m wind at +72 h (409 issue times) | 3.67 m/s | — | **3.16 m/s** |
| Global sea-level pressure at +72 h | 3.50 hPa | — | **1.98 hPa** |

On typhoon routes 1.3 is level with the operational NOAA GFS forecast (difference -12 km, 95% interval -57 to +24) and 130 km ahead of 1.2, and it holds the direction and speed of motion better than both. It is ahead of GFS on rain amount and light rain. GFS is ahead on central pressure, heavy rain and the global maps, most clearly on pressure. 1.3 is not told where the storm is. GFS is shown for comparison only and is never an input. Full tables: [model guide](models/trackformer_1_3/README.md#scores) · scripts and scores: [`evaluation/unseen_2024_2026/`](evaluation/unseen_2024_2026/). A comparison with Google DeepMind WeatherNext is being run and will be added.

### Typhoons, lead by lead

![Route error, central pressure error and direction of motion against forecast lead, and one dot per storm](docs/trackformer_1_3_unseen_typhoons.png)

### Every TrackFormer release

![Route and central pressure error of TrackFormer 1.1, 1.2, 1.3 and NOAA GFS, and the storm maximum wind of TrackFormer 1.1](docs/trackformer_1_3_unseen_releases.png)

The 123 forecasts (37 storms) that every release can make: route error 902 km for 1.1, 464 km for 1.2, 322 km for 1.3 (GFS 262 km). 1.1 is the only release that forecasts the storm's maximum wind.

### Rain

![Rain amount error, mean rain and placement scores by forecast day](docs/trackformer_1_3_unseen_rain.png)

Six-hour rain over 0–60°N, 100–180°E against NOAA CMORPH satellite rain, May 2024 – June 2026.

### Global weather maps

![Error against forecast lead of eleven global fields for TrackFormer 1.3 and NOAA GFS](docs/trackformer_1_3_unseen_maps.png)

Scored against the GFS analysis of the verifying time, which favours GFS.

### All typhoons, 1980–2026

![Route error of TrackFormer 1.3, 1.2 and NOAA GFS on every Western Pacific storm 1980–2026, season by season and by period](docs/trackformer_1_3_all_typhoons.png)

A second, larger benchmark: every Western Pacific storm of 1980–2026 that reached tropical-storm strength (1,280 storms, 771 of them typhoons), one forecast per storm per day, 11,098 forecasts. Each period is marked with what the models had seen, because only unseen seasons are a test.

Mean route error, +6 to +120 h, on the seasons 1.3 has not seen: 231 km in 2022–2023 (1.2 398, GFS 237) and 228 km in 2024–2026 (1.2 360, GFS 240). On its training years (1980–2019) 1.3 scores 177–201 km, which is not a test. On the unseen seasons 1.3 is level with GFS (difference −12 km, 95% interval −54 to +23) and 131 km ahead of 1.2. [Rules, pressure scores and limits](models/trackformer_1_3/BENCHMARK_ALL_TYPHOONS.md) · [every storm (CSV)](evaluation/all_typhoons_1980_2026/storms.csv).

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
| [`docs/TrackFormer_1.3_Model_and_Benchmark.pdf`](docs/TrackFormer_1.3_Model_and_Benchmark.pdf) | TrackFormer 1.3 model guide, diagrams and the 2024–2026 benchmark as one PDF |
| `evaluation/unseen_2024_2026/` | Scores and scripts of the 2024–2026 benchmark (typhoons, global maps, rain) |
| Hugging Face | [TrackFormer collection](https://huggingface.co/collections/euler314/trackformer-6b15798cd5d5a1aeb69dc8c9): [1.3](https://huggingface.co/euler314/trackformer-1.3) (latest) · [1.2](https://huggingface.co/euler314/trackformer-1.2) · [1.1](https://huggingface.co/euler314/trackformer-1.1) |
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
