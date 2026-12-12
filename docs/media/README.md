# Reconstruction animations

These files are visual checks of the reconstructions discussed in the manuscript. Each frame is a model output, not a schematic.

| File | Content |
|---|---|
| `hero_wake.gif` | Opening wipe on the held-out cylinder wake: Bayes estimate against the learned reconstruction from 4 sensors, with the frame-MAE trace |
| `prior_gain.gif` | Darcy contrast sweep and the Gaussian-prior control: permeability, pressure, Bayes estimate, learned correction, and the recorded gain |
| `cylinder_wake.gif` | Held-out cylinder-wake snapshots from 4 sensors: truth, Bayes estimate, learned reconstructor, and absolute error |
| `sst_argo.gif` | Consecutive weekly SST fields from real Argo floats: OISST field, OI, learned reconstructor, and absolute error |
| `air_stations.gif` | Consecutive monthly air-temperature anomalies from real stations: 20CRv3 anomaly, OI, learned reconstructor, and absolute error |
| `darcy_unseen_boundary.gif` | Darcy pressure under an unseen boundary profile: Bayes estimate, learned correction, Voronoi-CNN, and Senseiver |
| `heat_moved_sink.gif` | Heat-source layouts after the sink moves to the left edge: condition-aware Bayes estimate, learned correction, training-sink Bayes estimate, and Senseiver |

MP4 copies sit beside the GIFs. PNG files are representative frames.

Regenerate them after the datasets and checkpoints are available:

```bash
SFR_DATA_ROOT=/path/to/data SFR_CKPT_ROOT=/path/to/notes/runs python3 scripts/make_readme_media.py
```

The numbers printed on each frame are the error of that frame. The averages reported in the paper are in `REPRODUCE.md` and `notes/runs/`.
