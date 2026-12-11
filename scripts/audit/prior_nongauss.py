#!/usr/bin/env python3
"""Non-Gaussianity of the training product's anomaly field (training period only, no sensors, no training).

Anomaly = product - (seasonal + trend fit of sst_argo.design) on the training periods, as in sst_argo.Prior.
Statistics (pooled over cells after standardising each cell by its own s.d.):
  kurt_anom : excess kurtosis of anomalies
  kurt_grad : excess kurtosis of the zonal + meridional anomaly gradients (fronts -> heavy tails)
  skew_anom : mean |skewness| per cell
Same CLI as teacher_diag.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
case = sys.argv[1]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT / 'scripts'))
if case == 'weekly':
    import sst_argo as S
elif case == 'air20cr':
    import air_ghcn
    S = air_ghcn.configure()
else:
    import prospective
    S = prospective.configure(case)
import sst_argo

cube, ocean, t = S.load_cube()
tr = np.arange(S.TRAIN.start, S.TRAIN.stop)
X = sst_argo.design(t[tr])
Y = cube[tr].reshape(len(tr), -1).astype(np.float64)
beta = np.linalg.lstsq(X, Y, rcond=None)[0]
A = (Y - X @ beta).reshape(len(tr), *ocean.shape)
A = A[::max(1, len(tr) // 400)]                       # <= ~400 periods
sd = A.std(0)
good = ocean & (sd > 1e-3)
Z = A / np.where(good, sd, 1)[None]


def exk(v):
    v = v - v.mean()
    return float((v ** 4).mean() / (v ** 2).mean() ** 2 - 3)


m = good
gx = (Z[:, :, 1:] - Z[:, :, :-1])[:, m[:, 1:] & m[:, :-1]]
gy = (Z[:, 1:, :] - Z[:, :-1, :])[:, m[1:] & m[:-1]]
za = Z[:, m]
skew = np.abs(((za - za.mean(0)) ** 3).mean(0) / za.std(0) ** 3).mean()
# robust versions: drop ice-affected / near-constant cells (|lat| > 60 or anomaly sd < 0.1 K), use per-cell medians
H_, W_ = ocean.shape
is_air = case in ('air20cr', 'ncep1')
latg = (np.arange(H_) - 89.0) if is_air else (89.5 - np.arange(H_))
mr = good & (np.abs(latg)[:, None] <= 60) & (sd >= 0.1)
zr = Z[:, mr]
kc = ((zr - zr.mean(0)) ** 4).mean(0) / zr.var(0) ** 2 - 3
gxr = (Z[:, :, 1:] - Z[:, :, :-1])[:, mr[:, 1:] & mr[:, :-1]]
gyr = (Z[:, 1:, :] - Z[:, :-1, :])[:, mr[1:] & mr[:-1]]
g = np.concatenate([gxr, gyr], 1)
kg = ((g - g.mean(0)) ** 4).mean(0) / g.var(0) ** 2 - 3
extra = {'med_kurt_anom': float(np.median(kc)), 'med_kurt_grad': float(np.median(kg)),
         'p90_kurt_grad': float(np.percentile(kg, 90)), 'frac_cells_kurt_gt1': float((kc > 1).mean())}
res = {**extra, 'case': case + (f"_blur{S._TB:g}_bias{S._TA:g}" if case == 'weekly' else ''), 'periods': int(A.shape[0]),
       'anom_sd_K': float(np.sqrt((A[:, m] ** 2).mean())), 'kurt_anom': exk(za.ravel()),
       'kurt_grad': exk(np.concatenate([gx.ravel(), gy.ravel()])), 'skew_anom': float(skew)}
print(json.dumps(res))
with open(ROOT / 'notes/runs/prior_nongauss.jsonl', 'a') as f:
    f.write(json.dumps(res) + '\n')
