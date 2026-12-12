# When does a learned reconstructor beat the Bayes estimate?

Sparse-sensor field reconstruction under unseen conditions.

This repository is the review copy of the study. It contains the method, baselines, audit scripts, recorded metrics, figures, and reconstruction animations used to inspect the main comparisons.

<p align="center">
  <img src="docs/media/hero_wake.gif" alt="Four sensors reconstructing a shedding cylinder wake" width="960">
</p>

The opening animation wipes from the Bayes estimate into the learned reconstruction of a held-out wake, observed at four sensors.

<p align="center">
  <img src="paper/figures/fig1_concept.png" alt="Decision rule for learning on top of the Bayes estimate" width="920">
</p>

## The question

A physical field is observed at a few sensors. The operating condition — a boundary value, a forcing, or the position of a heat sink — is known at test time and may differ from training. The same prior and the known physics already define a Bayes estimate, or its best linear form when the prior is not Gaussian. The study asks when a network can improve on that estimate, and whether the improvement survives a change of condition.

When the condition acts through a known operator, the physics-prior estimate stays optimal under unseen conditions. A correction started from that estimate can gain only where the linear estimate leaves structure behind: a non-Gaussian prior, or a nonlinear operator. With real sensors and an imperfect training product, that rule cannot be applied in advance.

## Key results

| Setting | What the comparison shows |
|---|---|
| Heat-source layouts, moved sink | Bayes estimate through the moved-sink operator: **0.094 K**. The same estimator built for the training sink: **1.58 K**. |
| Darcy flow, binary permeability | Learned correction lowers the ensemble Bayes error by **12–20%** across the contrast sweep. |
| Darcy flow, Gaussian prior at matched nonlinearity | Gain falls to about **−0.7% to +0.3%**. |
| Darcy, unseen forcing and boundary pressure | Bayes-start correction stays ahead of diffusion models by about **2–6×**. |
| Weekly SST, published protocol | Bayes estimate, relative \(L_2\) **0.037–0.033** with 10–100 sensors, below the reported networks. Seasonal cycle alone: **0.039**. |
| Cylinder wake, published benchmark | Networks win, as expected for a strongly non-Gaussian limit cycle. |
| SST at held-out Argo floats | Learned reconstructor **0.513 K**, OI **0.540 K**, better in all 214 test weeks. |
| Air temperature at held-out stations | OI **0.457 K**; learned variants **0.472–0.484 K**. |
| Real-data losses | Errors concentrate on anomalies outside the training climate. Training on stretched anomalies, or combining the network with OI, removes those losses. |

## When the correction helps

The correction is useful when the prior is non-Gaussian. On the clean test split, binary Darcy permeability keeps a recorded gain of about 15–20% across the contrast sweep. The same operator with a Gaussian prior leaves the gain near zero. Bars are the recorded two-seed test gains; the maps are seed-0 reconstructions.

<p align="center">
  <img src="docs/media/prior_gain.gif" alt="Darcy gain across permeability contrast and a Gaussian prior" width="980">
</p>

[MP4](docs/media/prior_gain.mp4) · [still frame](docs/media/prior_gain.png)

## Reconstruction comparisons

The animations below are rendered from the trained models and the study fields. Frame labels show the error of that frame. Paper averages are listed above and in [REPRODUCE.md](REPRODUCE.md).

### Cylinder wake, 4 sensors

Held-out snapshots of the published wake. The learned reconstructor follows the shedding vortices. The Bayes estimate, built from the training covariance, misses the phase.

<p align="center">
  <img src="docs/media/cylinder_wake.gif" alt="Cylinder wake reconstruction from four sensors" width="960">
</p>

[MP4](docs/media/cylinder_wake.mp4) · [still frame](docs/media/cylinder_wake.png)

### Weekly sea-surface temperature from Argo floats

Consecutive test weeks. Black points are the input floats. The paper scores held-out floats, not the gridded field; the maps show the reconstructed ocean state that those scores come from.

<p align="center">
  <img src="docs/media/sst_argo.gif" alt="Weekly SST reconstruction from Argo floats" width="960">
</p>

[MP4](docs/media/sst_argo.mp4) · [still frame](docs/media/sst_argo.png)

### Monthly air temperature from stations

Consecutive test months. On this product the held-out station score favours OI. The maps show the anomaly field reconstructed from the input stations.

<p align="center">
  <img src="docs/media/air_stations.gif" alt="Monthly air-temperature reconstruction from station readings" width="960">
</p>

[MP4](docs/media/air_stations.mp4) · [still frame](docs/media/air_stations.png)

### Darcy pressure under an unseen boundary profile

The learned correction starts from the Bayes estimate built with the known boundary pressure, then solves the PDE again. Voronoi-CNN is given the condition channels. Senseiver sees the sensors only.

<p align="center">
  <img src="docs/media/darcy_unseen_boundary.gif" alt="Darcy pressure reconstruction under an unseen boundary profile" width="980">
</p>

[MP4](docs/media/darcy_unseen_boundary.mp4) · [still frame](docs/media/darcy_unseen_boundary.png)

### Heat-source layout after the sink moves

The condition-aware Bayes estimate and the correction started from it follow the moved sink. The estimator built for the training sink, and the condition-blind network, keep the training geometry.

<p align="center">
  <img src="docs/media/heat_moved_sink.gif" alt="Heat-source reconstruction after the sink moves" width="980">
</p>

[MP4](docs/media/heat_moved_sink.mp4) · [still frame](docs/media/heat_moved_sink.png)

## Paper figures

The figures can be redrawn from the metric files in `notes/runs/` with `python3 scripts/make_figures.py`.

| | |
|---|---|
| <img src="paper/figures/fig2_gain_follows_prior.png" alt="Gain over the Bayes estimate follows the prior" width="460"> | <img src="paper/figures/fig3_unseen_conditions.png" alt="Transfer to unseen conditions" width="460"> |
| Gain beyond the Bayes estimate follows the prior, not the operator nonlinearity. | Starting from the Bayes estimate transfers to unseen forcing, boundary pressure, and sink position. |
| <img src="paper/figures/fig4_audit.png" alt="Published benchmarks against the Bayes estimate" width="460"> | <img src="paper/figures/fig5_real_data.png" alt="Real-sensor comparison with interpolation" width="460"> |
| Published sparse-sensor benchmarks against the Bayes estimate of the same protocol. | Real sensors: SST against OI, the prospective test, extrapolation errors, and the combination with OI. |

## Method, in brief

1. Build the physics-prior estimate under the condition that is known at test time.
2. Learn only a correction. Its inputs include sensor residuals returned through the operator, or through the adjoint of an exact solver.
3. Return an exact PDE solution under that condition.
4. Learn the correction where the prior is non-Gaussian or the operator is nonlinear. Keep the Bayes estimate where the linear estimate already matches the prior.
5. On real products, combine the learned field with OI when anomalies leave the training climate.

## Repository layout

```text
sparse_field_recon/      models, solvers, geometry, physics operators
scripts/                 training, evaluation, data generation, figures, animations
scripts/audit/           published-benchmark audit and real-data analysis
third_party/             vendored baselines; original licenses retained
data/                    dataset layout and public sources
notes/runs/              recorded metrics, logs, and per-observation arrays
notes/prospective/       pre-registration record and prospective scores
paper/figures/           figures used by this page and by the study
docs/media/              reconstruction animations for this page
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
source scripts/setup_env.sh
```

A CUDA GPU is required for training. Figure regeneration from the recorded metrics, and viewing the animations, can run on CPU.

## Reproduce

[REPRODUCE.md](REPRODUCE.md) lists the commands that regenerate data, train models, evaluate, and rebuild Figures 1–5. [data/README.md](data/README.md) describes where the public arrays belong.

Trained weights (`*.pt`) are omitted because of size. Re-running the training commands recreates them under `notes/runs/`. The JSON and NPZ files already in `notes/runs/` are sufficient to redraw the figures.

## Citation

If you use this code, cite the accompanying manuscript and this repository.

```bibtex
@misc{li2026sparsefield,
  title        = {When does a learned reconstructor beat the Bayes estimate?},
  author       = {Li, Yinbao},
  year         = {2026},
  howpublished = {\url{https://github.com/Yinbao-Li/Sparse_Field_Recon}}
}
```

## License

Study code is released under the MIT License. Third-party directories keep their original licenses; see [third_party/README.md](third_party/README.md).
