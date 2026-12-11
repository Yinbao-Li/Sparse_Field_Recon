#!/usr/bin/env python3
"""No-learning ablation of Bayes-start PhysGeo-S (Darcy): adjoint descent through the exact solver.

Same start (ensemble physics-prior Bayes estimate of the permeability under the KNOWN condition), same bounded
parametrisation a = A_LO + (A_HI - A_LO) sigmoid(z), same exact solver and adjoint, same sensor misfit; the
learned UNet update is replaced by Adam steps on
    J(z) = 1/2 sum_i keep_i (s_i - u(x_i)/STD)^2 / tau^2 + lambda/2 ||z - z0||^2 / N^2 .
Hyper-parameters (lr, lambda, #steps) tuned on validation (training conditions). Corruption draws are identical
to darcy_source.evaluate, so rows are paired with PhysGeo-S_bayes and the ensemble estimator.

  python3 scripts/darcy_adjoint_baseline.py tune
  python3 scripts/darcy_adjoint_baseline.py eval
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import darcy_source as DS  # noqa: E402
sys.argv = _argv
P, STD, TASK = DS.P, DS.STD, DS.TASK
OUT = DS.OUT / 'adjoint_baseline'
CHECK = (3, 10, 30, 100, 300, 1000)


def descend(s, keep, sig, f, g, prior, lr, lam, steps=max(CHECK), record=CHECK):
    """Returns {k: u (B,N,N) physical} at the recorded step counts."""
    pr, pc = torch.as_tensor(P.TASKS[TASK]['pos'][:, 0], device=s.device), torch.as_tensor(P.TASKS[TASK]['pos'][:, 1], device=s.device)
    _, a_hat = prior
    q = ((a_hat - DS.A_LO) / (DS.A_HI - DS.A_LO)).clamp(0.02, 0.98)
    z0 = torch.log(q / (1 - q))
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    tau = sig.clamp_min(0.05).view(-1, 1)
    n2 = z.shape[-1] ** 2
    out = {}
    if 0 in record:
        out[0] = DS.solve(DS.A_LO + (DS.A_HI - DS.A_LO) * torch.sigmoid(z0), f, {'top': g}).detach()
    for k in range(1, steps + 1):
        u = DS.solve(DS.A_LO + (DS.A_HI - DS.A_LO) * torch.sigmoid(z), f, {'top': g})
        r = keep * (s - u[:, pr, pc] / STD) / tau
        J = 0.5 * (r ** 2).sum() + 0.5 * lam * ((z - z0) ** 2).sum() / n2
        opt.zero_grad(); J.backward(); opt.step()
        if k in record:
            with torch.no_grad():
                out[k] = DS.solve(DS.A_LO + (DS.A_HI - DS.A_LO) * torch.sigmoid(z), f, {'top': g})
    return out


def draw(ds, i, b, mode, v, bi, dev):
    s, y, f, g = DS.batches(ds, torch.arange(i, i + b), dev)
    g_ = torch.Generator().manual_seed(1000 + bi)
    keep = torch.ones_like(s); sig = torch.zeros(b, device=dev)
    if mode == 'noise':
        s = s + (torch.randn(s.shape, generator=g_) * v).to(dev); sig[:] = v
    elif mode == 'rand':
        keep = (torch.rand(s.shape, generator=g_) >= v).float().to(dev)
    elif mode == 'region':
        k = s.shape[1]
        keep = P.region_keep(P.SPEC[TASK]['pos'], torch.full((b,), int(round(v * k)), device=dev),
                             torch.randint(0, k, (b,), generator=g_).to(dev)).float()
    keep[keep.sum(1) == 0, 0] = 1.0
    return s, y, f, g, keep, sig


def tune():
    dev = torch.device('cuda')
    E0 = DS.EnsPrior(*DS.ens_members(dev), dev)
    va = P.DarcyOODDataset(P.TASKS[TASK]['val_index'][:32])
    res = []
    for lr in (0.1, 0.3, 1.0):
        for lam in (0.0, 10.0, 100.0, 1000.0):
            errs = {k: [] for k in CHECK}
            t0 = time.time()
            for cname, mode, v in (('clean', 'none', 0), ('drop 0.2', 'rand', 0.2)):
                for bi, i in enumerate(range(0, 32, 16)):
                    s, y, f, g, keep, sig = draw(va, i, 16, mode, v, bi, dev)
                    pri = DS.batch_prior(E0, s, keep, sig)
                    out = descend(s, keep, sig, f, g, pri, lr, lam)
                    for k, u in out.items():
                        errs[k].append((u - y[:, 0] * STD).abs().mean().item())
            row = {'lr': lr, 'lam': lam, **{f'k{k}': float(np.mean(e)) for k, e in errs.items()}}
            res.append(row)
            print(json.dumps(row), f'({time.time() - t0:.0f}s)', flush=True)
    best = min(((r[f'k{k}'], r['lr'], r['lam'], k) for r in res for k in CHECK))
    best3 = min(((r['k3'], r['lr'], r['lam'], 3) for r in res))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tune.json').write_text(json.dumps({'scan': res, 'best': best, 'best_k3': best3}, indent=1))
    print('best', best, 'best at 3 steps', best3)


@torch.no_grad()
def _noop():
    pass


def evaluate(n=200):
    dev = torch.device('cuda')
    # ADJ_TUNE: reuse another dataset's tuned hyper-parameters; ADJ_SPLITS: subset of splits (near-linear controls)
    tj = json.loads(Path(os.environ.get('ADJ_TUNE', OUT / 'tune.json')).read_text())
    _, lr3, lam3, _ = tj['best_k3']
    # compute budget: fewest steps within 2 % of the best validation error (k=1000 on 4,800 test fields ~ 20 h)
    e_best = tj['best'][0]
    ok = [(k, r[f'k{k}'], r['lr'], r['lam']) for r in tj['scan'] for k in CHECK if r[f'k{k}'] <= 1.02 * e_best]
    kbest = min(o[0] for o in ok)
    _, _, lr, lam = min((o for o in ok if o[0] == kbest), key=lambda o: o[1])
    print('adjoint eval: best val', e_best, '-> using', kbest, 'steps, lr', lr, 'lam', lam, flush=True)
    E0 = DS.EnsPrior(*DS.ens_members(dev), dev)
    res = {}
    t = P.TASKS[TASK]
    OUT.mkdir(parents=True, exist_ok=True)
    for split in os.environ.get('ADJ_SPLITS', 'test ood_forcing ood_bc').split():
        ds = P.DarcyOODDataset(t[f'{split}_index'][:n])
        T = ds.data[:, 0].double()
        levels = torch.quantile(T.flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        conds = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[TASK]['sig_test']] + list(P.SPEC[TASK]['drops'])
        cache = {}
        for cname, mode, v in conds:
            preds = {'Ensemble OI (aware)': [], f'Adjoint descent ({kbest} steps, tuned)': [], 'Adjoint descent (3 steps)': []}
            for bi, i in enumerate(range(0, n, 16)):
                b = min(16, n - i)
                s, y, f, g, keep, sig = draw(ds, i, b, mode, v, bi, dev)
                if split == 'test':
                    pri = DS.batch_prior(E0, s, keep, sig)
                else:
                    ens = []
                    for j in range(b):
                        if i + j not in cache:
                            cache[i + j] = DS._compact(DS.EnsPrior.from_condition(DS.ens_members(dev)[0], f[j], g[j], dev))
                        ens.append(cache[i + j])
                    pri = DS.batch_prior(ens, s, keep, sig)
                preds['Ensemble OI (aware)'].append(pri[0].cpu())
                with torch.enable_grad():
                    ob = descend(s, keep, sig, f, g, pri, lr, lam, steps=kbest, record=(kbest,))
                    o3 = descend(s, keep, sig, f, g, pri, lr3, lam3, steps=3, record=(3,))
                preds[f'Adjoint descent ({kbest} steps, tuned)'].append(ob[kbest].cpu())
                preds['Adjoint descent (3 steps)'].append(o3[3].cpu())
            for m, lst in preds.items():
                Pk = torch.cat(lst).double() / STD
                disp = DS.contour_displacement(Pk, T, levels)
                row = {'mae': float((Pk - T).abs().mean() * STD), 'contour_disp_px': float(np.nanmean(disp)),
                       **P.law_metrics(TASK, Pk.float().unsqueeze(1))}
                res.setdefault(split, {}).setdefault(m, {})[cname] = row
                print(split, m, cname, json.dumps({k: round(x, 6) for k, x in row.items()}), flush=True)
        (OUT / 'eval.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    {'tune': tune, 'eval': evaluate}[sys.argv[1]]()
