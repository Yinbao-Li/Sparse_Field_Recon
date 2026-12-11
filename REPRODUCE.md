# Reproduction guide

Run every command from the repository root after the install steps in `README.md`.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/third_party/recfno:$PWD/third_party/pylib${PYTHONPATH:+:$PYTHONPATH}"
export SFR_DATA_ROOT="$PWD/data"
```

## 1. Prepare data

```bash
python3 scripts/gen_tfrhss.py
python3 scripts/gen_darcy_ood.py
python3 scripts/argo_prep.py prep
```

The contrast-sweep datasets are generated into `data/darcy_contrast/`:

```bash
for r in 1.1 1.5 2 4 8 16; do
  python3 scripts/gen_darcy_ood.py --contrast "$r" --out "data/darcy_contrast/r${r}"
done
python3 scripts/gen_darcy_ood.py --contrast 1.1 --prior gauss --out data/darcy_contrast/gauss
```

After those files exist:

```bash
python3 scripts/darcy_contrast_sweep.py nonlin
python3 scripts/darcy_contrast_sweep.py summary
```

Place public SST, Argo, air-temperature, and prospective products as described in `data/README.md` before the real-data commands.

## 2. Controlled systems

Heat-source layouts:

```bash
python3 scripts/tfrhss_source.py train --seed 0 --bayes
python3 scripts/tfrhss_source.py eval --seed 0 --bayes
```

Repeat for seeds 1 and 2.

Darcy Bayes-start correction:

```bash
python3 scripts/darcy_source.py train --seed 0 --bayes
python3 scripts/darcy_source.py eval --seed 0 --bayes
```

Repeat for seeds 1 and 2.

No-learning adjoint descent:

```bash
python3 scripts/darcy_adjoint_baseline.py tune
python3 scripts/darcy_adjoint_baseline.py eval
```

Condition-shift check:

```bash
python3 scripts/theory_condition_shift.py
python3 scripts/theory_condition_shift.py darcy
```

## 3. Baselines

```bash
python3 scripts/baselines_sparse.py train --task darcyood --model voronoi --seed 0
python3 scripts/baselines_sparse.py train --task darcyood --model senseiver --seed 0
python3 scripts/baselines_sparse.py train --task tfrhss --model voronoi --seed 0
python3 scripts/baselines_sparse.py train --task tfrhss --model senseiver --seed 0
python3 scripts/diffusion_baseline.py train --seed 0
PYTHONPATH="$PWD/third_party/pylib:$PYTHONPATH" python3 scripts/fundps_baseline.py train --seed 0
python3 scripts/fundps_baseline.py tune --seed 0
python3 scripts/fundps_baseline.py eval --seed 0
python3 scripts/aggregate_baselines.py
python3 scripts/table_baselines.py
```

Train the learned baselines for seeds 0, 1, and 2 where the paper reports three seeds. FunDPS is reported for seed 0.

## 4. Published-benchmark audit

```bash
python3 scripts/audit/bayes_gate.py
python3 scripts/audit/sst_voronoi_protocol.py
python3 scripts/audit/sst_protocol_anom.py
python3 scripts/audit/rerun_authors_sst.py voronoi --hours 6
python3 scripts/audit/rerun_authors_sst.py senseiver --hours 4
```

## 5. Real sensors

```bash
python3 scripts/sst_argo.py tune
python3 scripts/sst_argo.py train --arm direct --seed 0
python3 scripts/sst_argo.py eval --seeds 0 1 2
python3 scripts/sst_teacher_resolvable.py
python3 scripts/air_ghcn.py prep
python3 scripts/air_ghcn.py tune
python3 scripts/air_ghcn.py train --arm direct --seed 0
python3 scripts/air_ghcn.py eval --seeds 0 1 2
python3 scripts/prospective.py prep hadisst
python3 scripts/prospective.py criterion hadisst
python3 scripts/prospective.py train hadisst --arm direct --seed 0
python3 scripts/audit/per_obs_analyze.py
python3 scripts/audit/fixes_eval.py
python3 scripts/audit/amp_calib.py
```

`per_obs_dump.py` and `per_obs_shift.py` take a case name, for example `weekly` or `ncep1`. Prospective products are `oisst_monthly`, `hadisst`, `cobe2`, `ersst5`, and `ncep1`.

Amplitude-augmentation retraining uses the same real-data trainers with `AMP_AUG=1.5`.

## 6. Figures

The recorded metrics in `notes/runs/` are enough to rebuild the paper figures:

```bash
python3 scripts/make_figures.py
```

Outputs are written to `paper/figures/`.

## 7. Manuscript

```bash
cd paper
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

## Expected headline numbers

These are the values reported in the manuscript. Small seed-level differences can appear after a full retrain; figure regeneration from the stored metrics should match the paper.

| Result | Reported value |
|---|---|
| Heat-source Bayes estimate, moved sink | 0.094 K |
| Same estimator built for the training sink | 1.58 K |
| Darcy learned correction vs ensemble Bayes estimate | 12–20% lower error for the binary prior |
| Gaussian prior at matched nonlinearity | about −0.7% to +0.3% |
| Weekly SST Bayes estimate, 10–100 sensors | relative L2 0.037–0.033 |
| Seasonal cycle, no sensors | relative L2 0.039 |
| SST learner vs OI at held-out Argo floats | 0.513 K vs 0.540 K |
| Air temperature, 20CRv3, OI vs learners | 0.457 K vs 0.472–0.484 K |

## Notes for reviewers

- Random seeds used by the paper are the integers passed as `--seed`.
- Sensor corruptions are drawn with the fixed generators inside each evaluation script, so models are scored on the same failures.
- Checkpoints are not shipped. Use the commands above to retrain, or inspect `notes/runs/` for the recorded evaluation files.
- `third_party/` contains external baselines required to repeat the published comparisons.
