#!/usr/bin/env python3
"""Per-held-out-observation errors of OI, the learned model (seed mean) and the training product, with local context.
Same splits, sigma and networks as sst_argo.evaluate. CPU by default. Output: notes/runs/per_obs/<case>.npz with
  period, lat, dist (cells to nearest input), n5 (inputs within 5 cells), y, e_oi, e_learn, e_prod,
  oi_sd (OI posterior s.d.), anom (y - climatology), resid_in_local (mean |y_in - product| of inputs within 5 cells).

  python3 scripts/audit/per_obs_dump.py weekly | air20cr | <prospective product> [--in-frac 0.5]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('case'); ap.add_argument('--in-frac', type=float, default=0.5); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--period', default='test', choices=['test', 'val'])
a = ap.parse_args()
sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT / 'scripts'))
if a.case == 'weekly':
    import sst_argo as S
elif a.case == 'air20cr':
    import air_ghcn
    S = air_ghcn.configure()
else:
    import prospective
    S = prospective.configure(a.case)
S.IN_FRAC = a.in_frac
torch.set_num_threads(8)
dev = torch.device('cpu')
cube, ocean_np, t = S.load_cube()
H, W = ocean_np.shape
prior = S.Prior(cube, ocean_np, t, dev)
ocean = torch.from_numpy(ocean_np)
sigma = json.loads((S.OUT / 'oi_sigma.json').read_text())['sigma']
nets = []
for s in a.seeds:
    p = S.OUT / f'direct_s{s}' / 'best.pt'
    n = S.Net('direct', ocean); n.load_state_dict(torch.load(p, map_location=dev)); n.eval(); nets.append(n)
is_air = a.case in ('air20cr', 'ncep1')
latg = (np.arange(H) - 89.0) if is_air else (89.5 - np.arange(H))
rec = {k: [] for k in ('period', 'lat', 'dist', 'n5', 'y', 'e_oi', 'e_learn', 'e_prod', 'oi_sd', 'anom', 'resid_in_local')}
wk = S.argo_weeks(S.TEST0, len(t)) if a.period == 'test' else S.argo_weeks(S.VAL.start, S.TEST0)
with torch.no_grad():
    for w, (cells, y) in wk.items():
        ia, ib = S.split(w, cells)
        inp = S.make_inputs(prior, [w], [cells[ia]], [y[ia]], [sigma], dev)
        oi = inp[0][0, 0].view(-1).numpy()
        sd = inp[1][0, 0].view(-1).numpy()
        L = np.mean([n(*inp, None)[0, 0].view(-1).numpy() for n in nets], 0)
        prod = cube[w].ravel()
        clim = prior.clim(w).view(-1).numpy()
        dist = inp[6][0, 0].view(-1).numpy()
        m = np.zeros(H * W, np.float32); m[cells[ia]] = 1
        n5 = uniform_filter(m.reshape(H, W), size=11, mode=('nearest', 'wrap')).ravel() * 121
        r = np.zeros(H * W, np.float32); r[cells[ia]] = np.abs(y[ia] - prod[cells[ia]])
        rl = uniform_filter(r.reshape(H, W), size=11, mode=('nearest', 'wrap')).ravel() * 121 / np.maximum(n5, 1e-6)
        cb, yb = cells[ib], y[ib]
        for k, v in (('period', np.full(len(cb), w)), ('lat', latg[cb // W]), ('dist', dist[cb]), ('n5', n5[cb]), ('y', yb),
                     ('e_oi', oi[cb] - yb), ('e_learn', L[cb] - yb), ('e_prod', prod[cb] - yb), ('oi_sd', sd[cb]),
                     ('anom', yb - clim[cb]), ('resid_in_local', rl[cb])):
            rec[k].append(np.asarray(v, np.float32))
out = ROOT / 'notes/runs/per_obs'; out.mkdir(parents=True, exist_ok=True)
tag = a.case + (f"_amp{__import__('os').environ['AMP_AUG']}" if __import__('os').environ.get('AMP_AUG') else '') + ('' if a.in_frac == 0.5 else f'_in{a.in_frac}') + ('' if a.period == 'test' else '_val')
np.savez(out / f'{tag}.npz', **{k: np.concatenate(v) for k, v in rec.items()})
R = {k: np.concatenate(v) for k, v in rec.items()}
print(tag, 'n', len(R['y']), 'OI', np.abs(R['e_oi']).mean(), 'learn', np.abs(R['e_learn']).mean(), 'prod', np.abs(R['e_prod']).mean())
