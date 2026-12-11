# Sparse Field Reconstruction

Code and recorded results for the manuscript

**When does a learned reconstructor beat the Bayes estimate?**
Sparse-sensor field reconstruction under unseen conditions.

This repository is the review copy of the study. It contains the method, baselines, audit scripts, figure generation, the manuscript source, and the metric files used to redraw the paper figures.

## Layout

```text
sgfdiff/                 models, solvers, geometry, physics operators
scripts/                 training, evaluation, data generation, figures
scripts/audit/           published-benchmark audit and real-data analysis
third_party/recfno/      minimal loader / FNO pieces used by the baselines
third_party/FunDPS/      FunDPS baseline (original license retained)
third_party/authors/     Senseiver and Voronoi-CNN author code (original licenses retained)
third_party/pylib/       neuraloperator dependency used by FunDPS
data/                    datasets and generation targets (see data/README.md)
notes/runs/              recorded metrics, logs, and per-observation arrays
notes/prospective/       pre-registration record and prospective scores
paper/                   manuscript, supplement, and figures
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/third_party/recfno:$PWD/third_party/pylib${PYTHONPATH:+:$PYTHONPATH}"
export SFR_DATA_ROOT="$PWD/data"
```

A CUDA GPU is required for training. Figure regeneration from the recorded metrics can run on CPU.

## Reproduce

See [REPRODUCE.md](REPRODUCE.md) for the commands that regenerate data, train models, evaluate, and rebuild Figures 1–5.

## Checkpoints

Trained weights (`*.pt`) are omitted because of size. Re-running the commands in `REPRODUCE.md` recreates them under `notes/runs/`. The JSON / NPZ metric files already in `notes/runs/` are sufficient to redraw the figures without retraining.

## Citation

If you use this code, cite the accompanying manuscript. Author list and DOI will be added at submission.
