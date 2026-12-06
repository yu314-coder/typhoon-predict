# Sealed sources

These are the original training scripts of the parts of TrackFormer 1.3, with their contents
unchanged (only the file names were shortened). The `predict*.py` scripts load only the network
classes and feature functions from them, so the released weights run on exactly the code they
were trained with. They are not meant to be run directly: they expect the project's training
archives, and paths inside them point at the author's disk. Numbers such as `1396` or `V58`
inside these files and inside the weight files are labels of the training runs that led to
1.3; the released model has one name, TrackFormer 1.3.

| File | Part |
|---|---|
| `train_maps_ground_worker.py` | global maps and ground wind / temperature — reference only |
| `train_fine_temperature_worker.py` | 0.25° temperature step — reference only |
| `route/` | typhoon route heads (two sets, averaged). `objects.npz` holds only the two normalisation vectors |
| `pressure_worker.py` | central-pressure step network and features |
| `rain_trunk_worker.py`, `rain_worker.py` | rain network (trunk and inputs) |
