# TrackFormer 1.3 — all-typhoon benchmark, 1980–2026

Every Western Pacific storm of the 1980–2026 seasons that reached tropical-storm strength: **1,280 storms (771 typhoons), 11,098 forecasts**. Run 6 December 2026.

![Route error season by season and by period](../../docs/trackformer_1_3_all_typhoons.png)

## Rules

- **Storms.** IBTrACS Western Pacific, seasons 1980–2026 (file of 20 November 2026), peak wind of at least 34 kt (JTWC or Tokyo). 64 kt or more counts as a typhoon.
- **Cases.** Each storm has its own cases: one forecast per day at 00 UTC while the storm is inside 0–60°N, 100–180°E and has a best-track point 24 h later. Leads +6 to +120 h.
- **Same sample.** Inside one comparison every model is scored on the same forecasts and the same leads (those where the best track and every model have a point; at least +6 to +24 h).
- **Averaging.** Leads, then forecasts of a storm, then storms with equal weight. Intervals: storms resampled 2,000 times.
- **1.3** is not told where the storm is. Its own low nearest the best-track point (within 300 km) is scored. It has a route for 9,235 forecasts; 1,230 lack a fine pressure analysis on disk and 629 have no model low within 300 km. Inputs: ERA5 analyses to 2022, NOAA GFS hour-zero files from 2023. Its pressure step is told the analysed central pressure at issue time.
- **1.2** (released weights, one clean run) is given the storm position, its last 6-hour motion and the pressure at issue time. It ran on all forecasts.
- **NOAA GFS** is the operational forecast, for comparison only and never an input. Its storm is followed from the observed position at +6 h. The public archive of this GFS version starts on 22 March 2021.
- **1.1** exists only for the forecasts of the released 270-storm benchmark.

## What each period can show

| Seasons | Storms | Forecasts | 1.3 | 1.2 | GFS routes | Reading |
|---|---:|---:|---|---|---:|---|
| 1980–1999 | 575 | 5,641 | trained on | unseen | — | Not a test of 1.3: it learned from these storms. |
| 2000–2019 | 528 | 4,128 | trained on | fitted on | 52 | Not a test of either model. |
| 2020–2021 | 49 | 392 | tuned on | fitted on | 214 | Not a clean test. |
| 2022–2023 | 44 | 343 | unseen | tuned on | 343 | Clean test of 1.3; 1.2 was tuned on these years. |
| 2024–2026 | 84 | 594 | unseen | unseen | 594 | Clean test of every model. |

## Route error (km)

| Seasons | Models compared | Storms | Forecasts | Model | All leads | +24 h | +72 h | +120 h |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 1980–1999 | 1.3 · 1.2 | 564 | 4,540 | 1.3 | 201 | 119 | 262 | 476 |
| 1980–1999 | 1.3 · 1.2 | 564 | 4,540 | 1.2 | 394 | 196 | 568 | 1015 |
| 1980–1999 | 1.3 · 1.2 · 1.1 | 214 | 1,080 | 1.3 | 216 | 99 | 214 | 472 |
| 1980–1999 | 1.3 · 1.2 · 1.1 | 214 | 1,080 | 1.2 | 470 | 162 | 505 | 1035 |
| 1980–1999 | 1.3 · 1.2 · 1.1 | 214 | 1,080 | 1.1 | 799 | 267 | 885 | 1681 |
| 2000–2019 | 1.3 · 1.2 | 510 | 3,444 | 1.3 | 177 | 106 | 242 | 467 |
| 2000–2019 | 1.3 · 1.2 | 510 | 3,444 | 1.2 | 171 | 96 | 250 | 497 |
| 2020–2021 | 1.3 · 1.2 | 47 | 325 | 1.3 | 191 | 112 | 290 | 512 |
| 2020–2021 | 1.3 · 1.2 | 47 | 325 | 1.2 | 188 | 104 | 311 | 537 |
| 2020–2021 | 1.3 · 1.2 · GFS | 23 | 176 | 1.3 | 204 | 117 | 282 | 525 |
| 2020–2021 | 1.3 · 1.2 · GFS | 23 | 176 | 1.2 | 186 | 108 | 279 | 432 |
| 2020–2021 | 1.3 · 1.2 · GFS | 23 | 176 | GFS | 209 | 108 | 324 | 561 |
| 2022–2023 | 1.3 · 1.2 | 43 | 301 | 1.3 | 231 | 128 | 342 | 626 |
| 2022–2023 | 1.3 · 1.2 | 43 | 301 | 1.2 | 398 | 185 | 669 | 1420 |
| 2022–2023 | 1.3 · 1.2 · GFS | 43 | 301 | 1.3 | 231 | 128 | 342 | 626 |
| 2022–2023 | 1.3 · 1.2 · GFS | 43 | 301 | 1.2 | 398 | 185 | 669 | 1420 |
| 2022–2023 | 1.3 · 1.2 · GFS | 43 | 301 | GFS | 237 | 124 | 345 | 710 |
| 2024–2026 | 1.3 · 1.2 | 83 | 566 | 1.3 | 228 | 117 | 328 | 664 |
| 2024–2026 | 1.3 · 1.2 | 83 | 566 | 1.2 | 360 | 173 | 542 | 989 |
| 2024–2026 | 1.3 · 1.2 · GFS | 83 | 566 | 1.3 | 228 | 117 | 328 | 664 |
| 2024–2026 | 1.3 · 1.2 · GFS | 83 | 566 | 1.2 | 360 | 173 | 542 | 989 |
| 2024–2026 | 1.3 · 1.2 · GFS | 83 | 566 | GFS | 240 | 123 | 343 | 711 |
| 2024–2026 | 1.3 · 1.2 · 1.1 | 37 | 107 | 1.3 | 324 | 93 | 328 | 802 |
| 2024–2026 | 1.3 · 1.2 · 1.1 | 37 | 107 | 1.2 | 474 | 140 | 520 | 1049 |
| 2024–2026 | 1.3 · 1.2 · 1.1 | 37 | 107 | 1.1 | 906 | 310 | 1025 | 1814 |
| 2024–2026 | 1.3 · 1.2 · 1.1 · GFS | 37 | 107 | 1.3 | 324 | 93 | 328 | 802 |
| 2024–2026 | 1.3 · 1.2 · 1.1 · GFS | 37 | 107 | 1.2 | 474 | 140 | 520 | 1049 |
| 2024–2026 | 1.3 · 1.2 · 1.1 · GFS | 37 | 107 | 1.1 | 906 | 310 | 1025 | 1814 |
| 2024–2026 | 1.3 · 1.2 · 1.1 · GFS | 37 | 107 | GFS | 264 | 74 | 242 | 717 |

1.3 minus 1.2, mean route error with 95% interval, and the share of storms on which 1.3 is closer:

- 1980–1999 (trained on / unseen): -193 km (-204 to -183), 96% of storms
- 2000–2019 (trained on / fitted on): +5 km (-2 to +13), 45% of storms
- 2020–2021 (tuned on / fitted on): +3 km (-26 to +31), 51% of storms
- 2022–2023 (unseen / tuned on): -167 km (-216 to -118), 91% of storms
- 2024–2026 (unseen / unseen): -131 km (-157 to -107), 89% of storms
- 2022–2023, 1.3 minus GFS: -6 km (-52 to +43), 1.3 closer on 51% of storms
- 2024–2026, 1.3 minus GFS: -12 km (-54 to +23), 1.3 closer on 46% of storms

## Central pressure error (hPa)

| Seasons | Storms | Forecasts | 1.3 | 1.2 | GFS |
|---|---:|---:|---:|---:|---:|
| 1980–1999 | 534 | 3,967 | 5.5 | 13.2 | — |
| 2000–2019 | 509 | 3,383 | 5.5 | 7.1 | — |
| 2020–2021 | 47 | 322 | 7.3 | 5.5 | — |
| 2022–2023 | 43 | 294 | 7.7 | 10.2 | 6.6 |
| 2024–2026 | 83 | 552 | 7.7 | 9.7 | 6.2 |

## Sea-level pressure map error, West Pacific box (hPa, all leads)

| Seasons | Issue times | 1.3 | 1.2 | No-change forecast |
|---|---:|---:|---:|---:|
| 1980–1999 | 2,917 | 1.18 | 2.75 | 3.75 |
| 2000–2019 | 2,422 | 1.15 | 2.50 | 3.67 |
| 2020–2021 | 231 | 1.19 | 2.52 | 3.77 |
| 2022–2023 | 200 | 1.20 | 2.56 | 3.49 |
| 2024–2026 | 404 | 1.34 | 2.65 | 3.63 |

## Reading the result

- On storms no model had seen (2024–2026) 1.3 has a mean route error of 228 km, 1.2 360 km and GFS 240 km. The 1.3–GFS difference is inside its interval, so the two are level here; 1.3 is clearly ahead of 1.2.
- 2000–2021 shows what training does: 1.2 was fitted on those seasons and scores as well as 1.3 there, then returns to about 400 km on the seasons after. For the same reason the 1980–2019 numbers of 1.3 are not a test.
- 1.3's unseen-year error (about 230 km) is some 30–50 km above its training-year error (about 180–200 km).
- This benchmark keeps short-lived storms and forecasts whose best track ends before +120 h, so its means are lower than those of the released 270-storm benchmark, which needs a full five days of best track for every forecast (there, 2024 on: 1.3 318 km, GFS 272 km).
- GFS is still ahead on central pressure in the unseen years.
- 1.3 is scored only where it found the storm itself (83% of forecasts); 1.2 is handed the position. Forecasts without a 1.3 route are left out of the comparisons, which may favour 1.3.

## Files

Per-storm results for all 1,280 storms: [`storms.csv`](../../evaluation/all_typhoons_1980_2026/storms.csv). All numbers: [`scores.json`](../../evaluation/all_typhoons_1980_2026/scores.json). The scripts beside them (`run_13.py`, `run_12.py`, `fetch_gfs.py`, `score.py`, `figure.py`) are the ones that were run; they read the project's data archives, which are not in this repository.
