# Benchmark on the unseen seasons, 2024–2026

Scores and scripts behind the Results section of the main README. Every forecast here is of a season after the training and
tuning years of every model.

| File | Content |
| --- | --- |
| `issue_times.csv` | the 409 issue times (every 00 UTC with a Western Pacific storm, May 2024 – November 2026) and the verifying times |
| `typhoons.json` | route and central pressure error per model set: mean, +24/+72/+120 h, differences with 95% intervals |
| `typhoon_measures.json` | error at every lead, direction and speed of motion, path distance, pressure curve measures |
| `trackformer_1_1_pressure_wind.json` | TrackFormer 1.1 central pressure and maximum wind for its 137 benchmark forecasts, with the best-track values |
| `maps.json` | TrackFormer 1.3 and NOAA GFS: error of 15 global fields at +24…+120 h, by region, against the GFS analysis |
| `rain.json` | six-hour rain over the West Pacific box against NOAA CMORPH satellite rain (issue times to June 2026) |
| `scripts/` | the scripts that fetched the data, ran the models and wrote these files (paths are those of the project machine) |

Rules: the same forecasts for every model inside a comparison; each storm counts once; TrackFormer inputs are analyses valid at
or before the issue time (NOAA GFS current-weather files, hour zero). NOAA GFS forecasts are a comparison only, never an input.
A comparison with Google DeepMind WeatherNext on the same forecasts is being run and will be added.
