#!/usr/bin/env python3
"""Input-side out-of-range indicator for every held-out observation (same order as per_obs_dump.py).
For each period: anomalies of the INPUT sensors from the training seasonal-plus-trend fit are flagged if outside the
0.5-99.5 % training range of their cell; ood_local = fraction of flagged inputs within 5 cells (11x11 window) of each
held-out observation, ood_any = at least one flagged input there. Uses no held-out values.

  python3 scripts/audit/per_obs_oodin.py <case> [--period test|val]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--period', default='test')
a = ap.parse_args(); sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT / 'scripts'))
if a.case == 'weekly':
    import sst_argo as S
elif a.case == 'air20cr':
    import air_ghcn; S = air_ghcn.configure()
else:
    import prospective; S = prospective.configure(a.case)
import sst_argo
cube, ocean, t = S.load_cube(); H, W = ocean.shape
tr = np.arange(S.TRAIN.start, S.TRAIN.stop)
X = sst_argo.design(t[tr]); Y = cube[tr].reshape(len(tr), -1)
beta = np.linalg.lstsq(X, Y.astype(np.float64), rcond=None)[0].astype(np.float32)
A = Y - X @ beta; del Y
lo, hi = np.percentile(A, 0.5, 0), np.percentile(A, 99.5, 0); del A
wk = S.argo_weeks(S.TEST0, len(t)) if a.period == 'test' else S.argo_weeks(S.VAL.start, S.TEST0)
loc, anyf = [], []
for w, (cells, y) in wk.items():
    ia, ib = S.split(w, cells)
    clim = (sst_argo.design(t[[w]]) @ beta)[0]
    ci = cells[ia]; an = y[ia] - clim[ci]
    flag = ((an < lo[ci]) | (an > hi[ci])).astype(np.float32)
    m = np.zeros(H * W, np.float32); m[ci] = 1
    f = np.zeros(H * W, np.float32); f[ci] = flag
    n = uniform_filter(m.reshape(H, W), 11, mode=('nearest', 'wrap')).ravel()
    k = uniform_filter(f.reshape(H, W), 11, mode=('nearest', 'wrap')).ravel()
    cb = cells[ib]
    loc.append(np.where(n[cb] > 0, k[cb] / np.maximum(n[cb], 1e-9), 0).astype(np.float32))
    anyf.append((k[cb] > 1e-6).astype(np.uint8))
tag = a.case + ('' if a.period == 'test' else '_val')
np.savez(ROOT / f'notes/runs/per_obs/{tag}_oodin.npz', ood_local=np.concatenate(loc), ood_any=np.concatenate(anyf))
print(tag, 'frac obs with any OOD input nearby', np.concatenate(anyf).mean())
