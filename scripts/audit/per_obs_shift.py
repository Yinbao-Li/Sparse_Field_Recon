#!/usr/bin/env python3
"""Is the learner's loss explained by test anomalies outside the training range (distribution shift)?
For each held-out observation: z = anomaly / training s.d. of that cell's anomaly; 'outside' if the anomaly exceeds
the cell's training-period 0.5-99.5 % range. Reports amplitude slopes (prediction anomaly vs observed anomaly) for
OI and learner, and the gain inside vs outside the training range."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
case = sys.argv[1]; npz = sys.argv[2] if len(sys.argv) > 2 else case; sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT / 'scripts'))
if case == 'weekly':
    import sst_argo as S
elif case == 'air20cr':
    import air_ghcn; S = air_ghcn.configure()
else:
    import prospective; S = prospective.configure(case)
import sst_argo
cube, ocean, t = S.load_cube(); H, W = ocean.shape
tr = np.arange(S.TRAIN.start, S.TRAIN.stop)
X = sst_argo.design(t[tr]); Y = cube[tr].reshape(len(tr), -1)
beta = np.linalg.lstsq(X, Y.astype(np.float64), rcond=None)[0].astype(np.float32)
A = Y - X @ beta
lo, hi, sd = np.percentile(A, 0.5, 0), np.percentile(A, 99.5, 0), A.std(0)
del A, Y
R = dict(np.load(ROOT / f'notes/runs/per_obs/{npz}.npz'))
# recover cell index of each obs: not stored -> recompute in same order as per_obs_dump
cells_all = []
wk = S.argo_weeks(S.TEST0, len(t))
for w, (cells, y) in wk.items():
    ia, ib = S.split(w, cells); cells_all.append(cells[ib])
c = np.concatenate(cells_all); assert len(c) == len(R['y'])
an = R['anom']; z = an / np.maximum(sd[c], 1e-3)
out_rng = (an < lo[c]) | (an > hi[c])
g = np.abs(R['e_learn']) - np.abs(R['e_oi'])
res = {'case': npz, 'frac_outside_train_range': float(out_rng.mean()),
       'gain_inside': float(g[~out_rng].mean()), 'gain_outside': float(g[out_rng].mean()),
       'mean_z': float(z.mean()), 'frac_|z|>2': float((np.abs(z) > 2).mean()),
       'slope_oi': float(np.polyfit(an, an + R['e_oi'], 1)[0]), 'slope_learn': float(np.polyfit(an, an + R['e_learn'], 1)[0]),
       'bias_oi': float(R['e_oi'].mean()), 'bias_learn': float(R['e_learn'].mean())}
for k, (a_, b_) in {'z<-2': (-1e9, -2), '-2..-1': (-2, -1), '-1..1': (-1, 1), '1..2': (1, 2), 'z>2': (2, 1e9)}.items():
    m = (z >= a_) & (z < b_); res['gain_' + k] = (float(g[m].mean()) if m.any() else None, float(m.mean()))
print(json.dumps(res))
with open(ROOT / 'notes/runs/per_obs/shift.jsonl', 'a') as f:
    f.write(json.dumps(res) + '\n')
