#!/usr/bin/env python3
"""Why does the learner beat OI on SST but not on air temperature? CPU diagnostics, no training.

For one case, over (a sample of) the test periods: discrepancy r = in-situ value - training product at the sensor cell.
Reports its spread, its empirical semivariogram vs great-circle lag, and the nugget fraction (variance not shared by
sensors 0-1.5 deg apart), i.e. how much of the teacher-vs-sensor mismatch is small-scale and invisible to neighbours.
Compared with the learner's synthetic training noise (U(0.1, 0.6) K -> rms 0.38 K).

  python3 scripts/audit/teacher_diag.py weekly            (TEACHER_BLUR / TEACHER_BIAS env as in sst_argo)
  python3 scripts/audit/teacher_diag.py air20cr
  python3 scripts/audit/teacher_diag.py <prospective product>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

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

cube, ocean, t = S.load_cube()
H, W = ocean.shape
wk = S.argo_weeks(S.TEST0, len(t))
keys = sorted(wk)[::max(1, len(wk) // 48)]
EDGES = np.array([0, 1.5, 3, 6, 12, 24])
sv, cnt = np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
rs = []
for w in keys:
    cells, y = wk[w]
    r = y - cube[w].ravel()[cells]
    rs.append(r)
    rows, cols = cells // W, cells % W
    # latitude of row: SST grids row 0 = 89.5N; air grid row r = -89 + r
    is_air = case in ('air20cr', 'ncep1')
    latd = (-89.0 + rows) if is_air else (89.5 - rows)
    lond = cols + (0.0 if is_air else 0.5)
    p = np.stack([np.cos(np.deg2rad(latd)) * np.cos(np.deg2rad(lond)), np.cos(np.deg2rad(latd)) * np.sin(np.deg2rad(lond)),
                  np.sin(np.deg2rad(latd))], 1)
    tr = cKDTree(p)
    pairs = tr.query_pairs(2 * np.sin(np.deg2rad(EDGES[-1]) / 2), output_type='ndarray')
    if len(pairs) == 0:
        continue
    d = np.rad2deg(2 * np.arcsin(np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1) / 2))
    g = 0.5 * (r[pairs[:, 0]] - r[pairs[:, 1]]) ** 2
    b = np.digitize(d, EDGES) - 1
    ok = (b >= 0) & (b < len(EDGES) - 1)
    sv += np.bincount(b[ok], g[ok], minlength=len(sv)); cnt += np.bincount(b[ok], minlength=len(sv))
r = np.concatenate(rs)
r = r - r.mean()
var = float(r.var())
gam = (sv / np.maximum(cnt, 1)).tolist()
res = {'case': case + (f"_blur{S._TB:g}_bias{S._TA:g}" if case == 'weekly' else ''), 'n_periods': len(keys), 'n_obs': int(len(r)),
       'rmse_disc': float(np.sqrt((np.concatenate(rs) ** 2).mean())), 'sd_disc': float(np.sqrt(var)),
       'mad_disc': float(np.abs(np.concatenate(rs)).mean()),
       'kurtosis': float(((r / r.std()) ** 4).mean() - 3), 'lag_edges_deg': EDGES.tolist(), 'semivar': gam,
       'pairs': cnt.astype(int).tolist(), 'nugget_frac': gam[0] / var, 'nugget_sd': float(np.sqrt(gam[0]))}
print(json.dumps(res))
with open(ROOT / 'notes/runs/teacher_diag.jsonl', 'a') as f:
    f.write(json.dumps(res) + '\n')
