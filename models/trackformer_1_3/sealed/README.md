# Sealed sources

These are the original training scripts of the parts of TrackFormer 1.3, copied unchanged.
The `predict*.py` scripts load only the network classes and feature functions from them, so
the released weights run on exactly the code they were trained with. They are not meant to be
run directly: they expect the project's training archives, and paths inside them point at the
author's disk.

| File | Part |
|---|---|
| `train_full_model_1396_worker.py` | global maps (frozen 1.3.92 network) and ground wind / temperature (1.3.96) — reference only |
| `train_fine_temperature_1397_worker.py` | 0.25° temperature step (1.3.97, epoch 2) — reference only |
| `route_1371/` | typhoon route heads (1.3.71 design; 1.3.89 uses two sets of heads). `objects.npz` holds only the two normalisation vectors |
| `pressure_1366_worker.py` | central-pressure step network and features (weights: 1.3.74) |
| `rain_v58_worker.py`, `rain_v61_worker.py` | rain network (V58 trunk, V61 inputs) |
