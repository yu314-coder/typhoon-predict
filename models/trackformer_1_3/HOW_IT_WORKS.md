# TrackFormer 1.3 — data, forecast and training diagrams

Three pictures: what data the model needs, how one forecast is made, and how each part was
trained. Field names, shapes and file keys are those of [`README.md`](README.md) in this folder.

## 1. Data needed to run a forecast

Every input is an analysis of the weather valid at or before the issue time `T`. In live use
all of them come from NOAA GFS current-weather files (forecast hour zero,
`gfs.tHHz.pgrb2.0p25.f000` in the public bucket `noaa-gfs-bdp-pds`), about 3.5 hours after
each 00/06/12/18 UTC cycle. No forecast hour of GFS or of any other model is read.

![Table of every input array, the GFS current-weather files it is read from, and the part that reads it](../../docs/trackformer_1_3_diagram_data.png)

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

![Flow of one forecast from the input analyses through the six model parts to the outputs](../../docs/trackformer_1_3_diagram_forecast.png)

One full run (maps, ground, fine temperature, rain, storms) takes about 20 seconds on a
laptop CPU. It is a single run, not an ensemble; the eight rain maps are samples from one
forecast.

## 3. How each part was trained

The parts were trained one after another. A finished part is frozen before the next part is
trained on its output, so a later part never changes an earlier one.

![The six training stages with their data, amount of training, loss and preset check](../../docs/trackformer_1_3_diagram_training.png)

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
