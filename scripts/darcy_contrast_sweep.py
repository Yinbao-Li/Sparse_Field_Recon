#!/usr/bin/env python3
"""Decision-rule test: gain of the learned Bayes-start correction over the classical (ensemble) Bayes estimator
as a function of how nonlinear the permeability -> pressure map is (permeability contrast a_hi/a_lo, geometric
mean fixed at 6). Corollary (Supplementary Note 2): gain -> 0 as the map becomes linear.

  python3 scripts/darcy_contrast_sweep.py nonlin      -> nonlinearity eta(r) per contrast
  python3 scripts/darcy_contrast_sweep.py summary     -> table + figure from the per-contrast eval.json files

eta = E||S(a) - S(abar) - J(abar)[a - abar]|| / E||S(a) - S(abar)||   (relative second-order remainder; f=1, g=0)
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_field_recon.physics.darcy_solver import solve  # noqa: E402

DATA = data_file('darcy_contrast')
RUNS = ROOT / 'notes/runs/fluid'
CONTRASTS = ('1.1', '1.5', '2', '4', '8', '16')
OUT = RUNS / 'darcy_contrast'


def nonlin(n=64, eps=1e-4):
    dev = torch.device('cuda')
    res = {}
    for r in CONTRASTS:
        with h5py.File(DATA / f'r{r}' / 'darcy_ood.h5') as h:
            abar = torch.as_tensor(h['train/a'][:2000]).double().mean(0, keepdim=True).to(dev)
            A = torch.as_tensor(h['test/a'][:n]).double().to(dev)
        num, den = [], []
        for i in range(0, n, 16):
            a = A[i:i + 16]; b = len(a)
            f = torch.ones(b, 128, 128, device=dev, dtype=torch.float64)
            g = {'top': torch.zeros(b, 128, device=dev, dtype=torch.float64)}
            ab = abar.expand(b, -1, -1)
            s0 = solve(ab, f, g)
            d = a - ab
            jd = (solve(ab + eps * d, f, g) - solve(ab - eps * d, f, g)) / (2 * eps)
            sa = solve(a, f, g)
            num.append((sa - s0 - jd).flatten(1).norm(dim=1)); den.append((sa - s0).flatten(1).norm(dim=1))
        eta = float(torch.cat(num).mean() / torch.cat(den).mean())
        res[r] = eta
        print(f'contrast {r}: eta = {eta:.4f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'nonlinearity.json').write_text(json.dumps(res, indent=1))


def summary():
    eta = json.loads((OUT / 'nonlinearity.json').read_text())
    rows = []
    for r in CONTRASTS:
        runs = sorted((RUNS / f'darcyood_r{r}').glob('source_bayes_s*/eval.json'))
        if not runs:
            continue
        for split in ('test', 'ood_bc'):
            for cond in ('clean', 'drop 0.2', 'drop 0.3'):
                ours = [json.loads(p.read_text())[split]['PhysGeo-S_bayes'][cond]['mae'] for p in runs
                        if split in json.loads(p.read_text())]
                ens = [json.loads(p.read_text())[split]['Ensemble OI (aware)'][cond]['mae'] for p in runs
                       if split in json.loads(p.read_text())]
                if not ours:
                    continue
                gains = [100 * (1 - o / e) for o, e in zip(ours, ens)]
                rows.append({'contrast': float(r), 'eta': eta[r], 'split': split, 'cond': cond, 'n_seeds': len(ours),
                             'ours': float(np.mean(ours)), 'ens': float(np.mean(ens)),
                             'gain_pct': float(np.mean(gains)), 'gain_sd': float(np.std(gains, ddof=1)) if len(gains) > 1 else None})
    (OUT / 'summary.json').write_text(json.dumps(rows, indent=1))
    for x in rows:
        print(f"r={x['contrast']:>4} eta={x['eta']:.4f} {x['split']:6s} {x['cond']:9s} ours {x['ours']*1e4:.3f} "
              f"ens {x['ens']*1e4:.3f} gain {x['gain_pct']:+.1f}% (n={x['n_seeds']})")
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        for split, mk in (('test', 'o'), ('ood_bc', 's')):
            pts = [(x['eta'], x['gain_pct']) for x in rows if x['split'] == split and x['cond'] == 'clean']
            if pts:
                e, gn = zip(*sorted(pts))
                ax.plot(e, gn, mk + '-', label={'test': 'training conditions', 'ood_bc': 'unseen boundary pressure'}[split])
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_xscale('log'); ax.set_xlabel(r'nonlinearity $\eta$ of $a\mapsto u$'); ax.set_ylabel('gain over Bayes estimator (%)')
        ax.legend(frameon=False, fontsize=8); fig.tight_layout()
        fig.savefig(OUT / 'gain_vs_nonlinearity.pdf'); fig.savefig(OUT / 'gain_vs_nonlinearity.png', dpi=200)
    except Exception as e:  # noqa: BLE001
        print('plot skipped:', e)


if __name__ == '__main__':
    {'nonlin': nonlin, 'summary': summary}[sys.argv[1]]()
