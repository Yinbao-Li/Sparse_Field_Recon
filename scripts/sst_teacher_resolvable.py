#!/usr/bin/env python3
"""Teacher criterion, operational form: score the training product AFTER it is corrected by the same input sensors.

For each test week, product p (the degraded OISST teacher at the level set by TEACHER_BLUR / TEACHER_BIAS) is used
as the OI background instead of the climatology: mean = p + A^T z with residuals y_in - p[idx_in], the same anomaly
covariance A and noise level sigma as the OI baseline of that level. Scored at the held-out Argo floats with the same
split as sst_argo.evaluate. What remains is the part of the teacher's error that the input sensors cannot reveal,
which is the part a learner trained on the product inherits. Needs no training.

  TEACHER_BLUR=3 python3 scripts/sst_teacher_resolvable.py
  python3 scripts/sst_teacher_resolvable.py --air
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

_argv, sys.argv = sys.argv, sys.argv[:1]
sys.path.insert(0, __import__('os').path.dirname(__file__))
import sst_argo as S  # noqa: E402
sys.argv = _argv


def main():
    dev = torch.device('cpu')
    cube, ocean_np, t = S.load_cube()
    prior = S.Prior(cube, ocean_np, t, dev)
    sigma = json.loads((S.OUT / 'oi_sigma.json').read_text())['sigma']
    wk = S.argo_weeks(S.TEST0, len(t))
    out = {'oi': [], 'product': [], 'product_corrected': []}
    with torch.no_grad():
        for w, (cells, y) in wk.items():
            a, b = S.split(w, cells)
            yi = torch.from_numpy(y[a]).float(); ci = torch.from_numpy(cells[a]).long()
            U = prior.a[:, ci]
            L = torch.linalg.cholesky((U @ U.T + sigma ** 2 * torch.eye(prior.n)).double())
            for name, bg in (('oi', prior.clim(w).view(-1)), ('product', None),
                             ('product_corrected', torch.from_numpy(cube[w]).view(-1))):
                if bg is None:
                    m = torch.from_numpy(cube[w]).view(-1)
                else:
                    z = torch.cholesky_solve((U @ (yi - bg[ci])).unsqueeze(1).double(), L).float().squeeze(1)
                    m = bg + prior.a.T @ z
                out[name].append(float(np.abs(m.numpy()[cells[b]] - y[b]).mean()))
    res = {k: float(np.mean(v)) for k, v in out.items()}
    res['level'] = S.OUT.name or 'reference'
    res['n_weeks'] = len(wk)
    (S.OUT / 'teacher_resolvable.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    if '--air' in sys.argv:                  # GHCN stations vs 20CRv3 (same data globals as air_ghcn.py)
        import air_ghcn
        S = air_ghcn.configure()
    main()
