# TrackFormer 1.3 — data, forecast and training diagrams

Three diagrams: what data the model needs, how one forecast is made, and how each part was
trained. Field names, shapes and file keys are those of [`README.md`](README.md) in this folder.

## 1. Data needed to run a forecast

Every input is an analysis of the weather valid at or before the issue time `T`. In live use
all of them come from NOAA GFS current-weather files (forecast hour zero,
`gfs.tHHz.pgrb2.0p25.f000` in the public bucket `noaa-gfs-bdp-pds`), about 3.5 hours after
each 00/06/12/18 UTC cycle. No forecast hour of GFS or of any other model is read.

```mermaid
flowchart LR
  subgraph SRC["Public sources"]
    G0["GFS hour-zero file at T"]
    G1["GFS hour-zero files<br/>T-6h, T-12h, T-18h"]
    G2["GFS hour-zero files<br/>T-24h ... T-48h<br/>(storm route only)"]
    AG["Agency bulletin at T<br/>storm name, position,<br/>central pressure<br/>(and pressure at T-12h)"]
    ST["Fixed files in constants.npz<br/>land, terrain, normalisation,<br/>rain climatology"]
  end

  subgraph AN["analyses.npz — predict.py"]
    U["upper_1deg<br/>3 times x 20 fields x 181 x 360<br/>T, T-6h, T-12h<br/>sea-level pressure, T near ground,<br/>T 850/700/500, heights 850/700/500/200,<br/>wind 850/700/500/300/200,<br/>column water vapour"]
    GR["ground_1deg<br/>4 times x 3 x 181 x 360<br/>10 m wind u, v and 2 m temperature<br/>T ... T-18h"]
    SO["soil_1deg, snow_1deg<br/>top-layer soil water, snow at T"]
    FT["fine_t2m_c<br/>4 times x 241 x 321 (0.25 deg box)<br/>fine_soil, fine_snow at T"]
  end

  subgraph RI["rain_inputs.npz — predict_rain.py"]
    RF["7 fields at T, 0.25 deg box<br/>sea-level pressure, 2 m temperature,<br/>dew point, column water vapour,<br/>10 m wind u, v, CAPE"]
  end

  subgraph SI["storm_inputs.npz + fixes.json — predict_storm.py"]
    R9["route_1deg<br/>9 times x 14 fields x 181 x 360<br/>T-48h ... T every 6 h"]
    FP["fine_slp_pa, fine_u10, fine_v10<br/>0.25 deg box at T"]
    SS["sst_c (0.25 deg box)<br/>steering_uv: wind 850/500/200<br/>on the 1 deg box, at T"]
    FX["fixes.json<br/>name, position, central pressure,<br/>pressure 12 h earlier"]
  end

  G0 --> U
  G1 --> U
  G0 --> GR
  G1 --> GR
  G0 --> SO
  G0 --> FT
  G1 --> FT
  G0 --> RF
  G0 --> R9
  G1 --> R9
  G2 --> R9
  G0 --> FP
  G0 --> SS
  AG --> FX
```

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

## 2. How one forecast is made

```mermaid
flowchart TB
  IN1["upper_1deg<br/>T, T-6h, T-12h"] --> PREP["inputs.py<br/>regrid 1 deg to 2.5 deg (73 x 144, from 40E)<br/>normalise 20 fields<br/>add land, height, latitude, calendar"]
  PREP --> MAPS

  subgraph LOOP["Repeated 20 times: +6 h ... +120 h"]
    MAPS["MAPS NETWORK (1.3.92)<br/>10 dilated convolution blocks, width 160<br/>wraps in longitude<br/>reads the last 3 states (68 channels)<br/>writes the 6-hour change of 20 fields"]
    MAPS -->|"new state fed back<br/>as the newest of 3"| MAPS
    MAPS -->|"features, raised to 1 deg"| GRD["GROUND PART (1.3.96)<br/>also reads ground wind and temperature<br/>at T ... T-18h, soil water, snow,<br/>land, height, local solar time"]
    GRD --> FINE["FINE TEMPERATURE STEP (1.3.97)<br/>0.25 deg box, corrects the ground temperature<br/>reads fine temperature at T ... T-18h,<br/>fine soil water and snow, terrain<br/>and height difference, local time, lead"]
  end

  MAPS --> O1["Global maps, 2.5 deg<br/>20 fields x 20 leads"]
  GRD --> O2["10 m wind and 2 m temperature<br/>globe, 1 deg x 20 leads"]
  FINE --> O3["2 m temperature<br/>0-60N 100-180E, 0.25 deg x 20 leads"]

  O1 -->|"West Pacific box, 20 fields"| RAIN
  O2 -->|"box ground fields"| RAIN
  RIN["rain_inputs.npz<br/>7 fine fields at T"] --> RAIN["RAIN V61<br/>V58 network + 12 extra forecast inputs<br/>(no recent observed rain is given)"]
  RAIN --> O4["Expected 6-hour rain, 0.5 deg<br/>chance of 1/5/10/25 mm and 50/100 mm<br/>8 sampled maps at 0.25 deg"]

  SIN["route_1deg<br/>9 analyses T-48h ... T"] --> LOWS["FIND LOWS (fixed rule, no network)<br/>pressure minus its 5-cell mean,<br/>local minimum below -0.3;<br/>follow each low back through<br/>the past maps for its past motion"]
  LOWS --> HEADS
  O1 -->|"forecast box fields<br/>at every lead"| HEADS
  FIN["fine pressure and 10 m wind at T<br/>1 deg wind at 5 levels at T"] --> HEADS["STORM HEADS (1.3.89)<br/>two sets of 1.3.71-design heads, averaged<br/>start map: where the centre is on the fine patch<br/>route step: moves each low with the forecast wind,<br/>issue-time fine wind fading out by about +36 h"]
  HEADS --> O5["For every low: position every 6 h,<br/>storm probability, existence probability"]

  FIX["fixes.json<br/>agency position and pressure"] -->|"position: picks the nearest low<br/>within 300 km, nothing else"| NAME["Named route"]
  O5 --> NAME
  NAME --> PRES
  FIX -->|"central pressure at T and T-12h"| PRES
  PIN["sst_c and steering_uv at T"] --> PRES["CENTRAL-PRESSURE STEP (1.3.74)<br/>5 small recurrent networks, averaged<br/>at each route point: sea temperature, land,<br/>wind shear, 200 hPa outflow, 850 hPa spin,<br/>forward speed, room to deepen"]
  PRES --> O6["Central pressure every 6 h"]
```

One full run (maps, ground, fine temperature, rain, storms) takes about 20 seconds on a
laptop CPU. It is a single run, not an ensemble; the eight rain maps are samples from one
forecast.

## 3. How each part was trained

The parts were trained one after another. A finished part is frozen before the next part is
trained on its output, so a later part never changes an earlier one.

```mermaid
flowchart TB
  subgraph DATA["Training data"]
    E25["ERA5 reanalysis, 2.5 deg, globe<br/>20 fields every 6 h, 1980-2023<br/>(from WeatherBench2)"]
    E1["ERA5 1 deg, globe<br/>10 m wind, 2 m temperature,<br/>soil water, snow, from 2000"]
    EF["ERA5 0.25 deg, 0-60N 100-180E<br/>2 m temperature, sea-level pressure,<br/>10 m wind, dew point, water vapour,<br/>CAPE, sea temperature"]
    EW["ERA5 1 deg wind at 5 levels"]
    BT["IBTrACS best tracks, Western Pacific<br/>position and central pressure<br/>(labels; pressure also a stand-in input)"]
    CM["CMORPH satellite rain, 0.25 deg<br/>(labels)"]
  end

  subgraph SPLIT["Years"]
    TR["Training: 1980-2019<br/>(ground part: 2000-2019)"]
    VA["Validation and preset pass rules:<br/>2020-2021 (933 issue times)"]
    TE["Unseen tests: 2022 on<br/>benchmark table: 2024 on"]
  end

  E25 --> M1["STAGE 1 - MAPS NETWORK<br/>1.3.84 (northern half, 10 fields)<br/>to 1.3.90 (globe, 20 fields, 8,000 updates)<br/>to 1.3.92 (12,000 more updates, batch 2)<br/>the network runs 0-12 of its own steps,<br/>then 8 more steps are scored<br/>loss: squared error of each 6 h step,<br/>weighted by cos(latitude)"]
  M1 --> F1["frozen"]

  F1 --> M2["STAGE 2 - GROUND PART (1.3.96)<br/>6,000 updates, batch 2, peak rate 2e-4<br/>only the ground part learns<br/>loss: error of 10 m wind and 2 m temperature<br/>+ size of the 6 h and 24 h<br/>temperature change over land"]
  E1 --> M2
  M2 --> F2["frozen"]

  F2 --> M3["STAGE 3 - FINE TEMPERATURE (1.3.97)<br/>planned 3 epochs, stopped after epoch 2<br/>6 issue times x 3 leads per batch, peak rate 3e-4<br/>learns a correction to the stage 2 temperature<br/>loss: Huber error, land weighted x2<br/>+ 6 h and 24 h change in size and place"]
  EF --> M3

  E25 --> M4["STAGE 4 - STORM HEADS (1.3.89)<br/>set A: 1.3.71 heads, 3 epochs, lows found<br/>by the fixed rule and matched to best tracks<br/>set B: the same heads, 1 more epoch<br/>on the true later maps of the training years<br/>the two sets are averaged, not retrained"]
  EF --> M4
  EW --> M4
  BT --> M4

  BT --> M5["STAGE 5 - CENTRAL-PRESSURE STEP (1.3.74)<br/>5 seeds x 40 epochs, on the CPU<br/>input route: the true route<br/>and two noisy copies<br/>loss: pressure level + its 6 h and 24 h<br/>change, large changes weighted more"]
  EF --> M5
  EW --> M5

  F2 --> M6["STAGE 6 - RAIN V61<br/>starts from Rain V58 epoch 2<br/>2 epochs, 7,716 training starts,<br/>2 starts x 4 leads per batch<br/>loss: chance of each threshold,<br/>expected amount, and a two-member<br/>score for the sampled maps"]
  EF --> M6
  CM --> M6

  M1 --> REL
  M2 --> REL
  M3 --> REL
  M4 --> REL
  M5 --> REL
  M6 --> REL["RELEASE 1.3 (internal 1.3.104)<br/>full-model-1.3.96.pt<br/>fine-temperature-1.3.97.pt<br/>rain-v61.pt"]
```

| Part | Learns from (inputs → labels) | Amount of training | Preset check before use |
|---|---|---|---|
| Maps network | three past ERA5 states → the next ERA5 states | 1980–2019; 20,000 updates on the globe after the half-globe start | route of fixed storm heads at +72 / +120 h and 500 hPa wind error, on 933 validation issues |
| Ground part | frozen map features + past ERA5 ground fields → ERA5 10 m wind, 2 m temperature | 2000–2019; 6,000 updates | wind and temperature error rules on the same 933 issues |
| Fine temperature | stage 2 forecast + past fine temperature → ERA5 0.25° temperature | to 2019; 2 of 3 planned epochs | land temperature rules at +24 / +72 / +120 h (two missed by 0.01–0.05 K) |
| Storm heads | lows in the maps + fine patches → best-track position | training years to 2019; 3 epochs + 1 epoch | route error at +24 / +72 / +120 h on validation storms |
| Central-pressure step | present pressure + conditions along the route → best-track pressure | 1980–2019; 5 seeds × 40 epochs | pressure error and curve similarity on unseen storms |
| Rain V61 | stage 2 forecast + fine fields at T → CMORPH rain | 7,716 starts; 2 epochs | rain error, heavy-rain chance skill, sampled-map score |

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
training scripts are in [`sealed/`](sealed/).
