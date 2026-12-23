# TrackFormer 1.4: global weather and tropical-cyclone forecasts

An open-source weather-research model that runs on an ordinary home computer. From the current weather alone it forecasts the whole globe at 0.5° every six hours to +120 h: pressure, wind, temperature and rain, and the routes and depth of tropical cyclones in every ocean. The whole model is one weight file and one code file.

**[Model guide: inputs, outputs, how to run, limits](models/trackformer_1_4/README.md)** · [Download release 1.4](https://github.com/yu314-coder/typhoon-predict/releases/tag/trackformer-1.4) · [Hugging Face](https://huggingface.co/euler314/trackformer-1.4) · [TrackFormer 1.3 (previous release)](models/trackformer_1_3/RELEASE_1_3.md)

## Run a forecast

```bash
cd models/trackformer_1_4
python -m pip install -r requirements.txt
python trackformer_1_4.py --latest --output forecast.npz
```

The script downloads the weights (385 MB, once) and the current weather (about 25 MB) by itself. For a past date use `--issue 2026-09-07T00`.

## See a forecast

![Pressure, wind and temperature forecast at +72 h beside the analysed weather, and the rain forecast](docs/trackformer_1_4_forecast.png)

Issued 7 September 2026, 00 UTC; the right column is the weather analysed three days later. An ordinary case, not a chosen best one.

## New against 1.3

| | TrackFormer 1.4 | TrackFormer 1.3 |
| --- | --- | --- |
| Pressure map | globe, 0.5° | globe, 2.5° |
| 10 m wind and 2 m temperature | globe, 0.5° | globe, 1° |
| Rain | 60°N–60°S, 0.5° | Western Pacific box, 0.5° |
| Cyclone routes | every ocean, daily | Western Pacific, every 6 h |
| Files | one weight file, one code file, reads NOAA's archive itself | several scripts, inputs prepared by the user |

1.3 still has things 1.4 does not: routes and central pressure every six hours, 0.25° temperature over the Western Pacific, and sampled rain maps.

## Results

![Forecast error by lead time of TrackFormer 1.4, TrackFormer 1.3 and NOAA GFS](docs/trackformer_1_4_benchmark.png)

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

Forecasts issued at 00 UTC from 1 July 2025, compared at 0.5° with the GFS analysis of the verifying time, which favours GFS. 1.4 is better than 1.3 at every lead for global pressure, wind and temperature. GFS is still better for global pressure and temperature, cyclone depth and longer routes; 1.4 is better for rain amounts. [Rules and limits](models/trackformer_1_4/README.md#limits)

## Input rule

Every input is weather already known at the issue time: NOAA GFS hour-zero files, and the position and central pressure of each cyclone as reported by the warning centres. No forecast of any other model or agency is an input. GFS forecasts appear here for comparison only.

## Find what you need

| Location | Contents |
| --- | --- |
| `models/trackformer_1_4/` | TrackFormer 1.4: code and model guide (weights: [release](https://github.com/yu314-coder/typhoon-predict/releases/tag/trackformer-1.4) or [Hugging Face](https://huggingface.co/euler314/trackformer-1.4)) |
| `models/trackformer_1_3/` | TrackFormer 1.3 (previous release): [release page](models/trackformer_1_3/RELEASE_1_3.md), run scripts, weights, example inputs |
| `models/trackformer_1_2_field/` | TrackFormer 1.2: [release page](models/trackformer_1_2_field/RELEASE_1_2.md), inference code and pressure-map tools |
| `release_tools/` | Scripts of the automatic TrackFormer 1.2 forecast workflows |
| `docs/` | Pictures, videos and PDF guides of the releases |

## Open access and contribution

Project code and weights use [MIT](LICENSE), including commercial use, modification and redistribution. Downloads are public and ungated. Upstream weather data retain their own attribution and terms. [Citation](CITATION.cff).

## Scope and limits

This is a research release, not an operational warning service. The limits of 1.4 are listed in its [model guide](models/trackformer_1_4/README.md#limits). Follow official warnings for safety-critical decisions.
