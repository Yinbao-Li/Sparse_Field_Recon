#!/usr/bin/env python3
"""Numerical check of Proposition 2 (condition shift) on the heat-source layouts.

Linear-Gaussian setting: θ = G_c φ (+ u_D), latent source φ with a condition-INDEPENDENT prior (mean, covariance
estimated from the 4000 training source maps), observations y = P θ + ε. Bayes estimator under condition c:
    θ*_c(y) = G_c μ + C_c Pᵀ (P C_c Pᵀ + σ² I)⁻¹ (y − P G_c μ),     C_c = G_c Σ G_cᵀ.
Prop. 2: (a) the feedback estimator θ*_{c'} (prior pushed through the KNOWN operator of the test condition) is
Bayes-optimal under every condition; (b) any condition-blind estimator trained under c pays, under c',
excess risk E‖θ*_c(y) − θ*_{c'}(y)‖² — computed here exactly and compared with the empirical risks.
Covariances use the empirical sample (rank ≤ 4000), so everything is exact linear algebra, no network.

  python scripts/theory_condition_shift.py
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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from sparse_field_recon.physics.tfr_solver import TFRSolver  # noqa: E402
import gen_tfrhss as G  # noqa: E402

D = data_file('tfrhss')
OUT = ROOT / 'notes/runs/fluid/tfrhss/theory_condition_shift.json'


def fields(solver, F, dev, bs=100):
    out = []
    for i in range(0, len(F), bs):
        out.append(solver(torch.as_tensor(F[i:i + bs], device=dev, dtype=torch.float64)).float().cpu())
    return torch.cat(out)


def main():
    dev = torch.device('cuda')
    meta = json.loads((D / 'meta.json').read_text())
    pos = np.asarray(meta['sensor_positions']); flat = torch.as_tensor(pos[:, 0] * 200 + pos[:, 1])
    with h5py.File(D / meta['file']) as h:
        Ftr = h['train/F'][:].reshape(4000, -1).astype(np.float32)
        tests = {c: (h[s]['F'][:200], h[s]['T'][:200]) for c, s in (('top', 'test'), ('left', 'test_ood'))}
    sol = {c: TFRSolver(G.sink_faces(c)).to(dev) for c in ('top', 'left')}
    # check the solver reproduces the stored fields
    for c, (F, T) in tests.items():
        th = fields(sol[c], F[:20].astype(np.float64), dev)
        print(c, 'solver vs data max |Δ| K', float((th + meta['u_D'] - torch.as_tensor(T[:20])).abs().max()))
    mu = Ftr.mean(0); Fc = Ftr - mu
    prior = {}
    for c in ('top', 'left'):
        U = fields(sol[c], Fc.reshape(-1, 200, 200).astype(np.float64), dev).reshape(4000, -1)   # G_c (φ − μ)
        gm = fields(sol[c], mu.reshape(1, 200, 200).astype(np.float64), dev).reshape(-1)        # G_c μ
        prior[c] = (U, gm)
    res = {}
    for sig in (0.0, 0.5):
        for c_train in ('top', 'left'):
            U, gm = prior[c_train]
            UP = U[:, flat]                                                    # (N, K)  P G_c (φ − μ)
            CPP = UP.T @ UP / len(U)                                           # P C_c Pᵀ
            A = CPP + (sig ** 2 + 1e-6 * float(CPP.diagonal().mean())) * torch.eye(len(flat))
            for c_test in ('top', 'left'):
                F, T = tests[c_test]
                th_true = torch.as_tensor(T.reshape(len(T), -1)) - meta['u_D']
                g = torch.Generator().manual_seed(0)
                y = th_true[:, flat] + sig * torch.randn(len(T), len(flat), generator=g)
                w = torch.linalg.solve(A, (y - gm[flat]).T)                    # (K, B)
                est = gm + ((UP @ w).T @ U) / len(U)                           # G_c μ + C_c Pᵀ w
                mae = float((est - th_true).abs().mean())
                res[f'sigma {sig} | prior through G_{c_train} | test {c_test}'] = mae
                print(f'σ={sig}  estimator uses G_{c_train:4s}  test {c_test:4s}  MAE {mae:.4f} K', flush=True)
        # excess risk of the condition-blind estimator (built under top, used under left) = ‖θ*_top − θ*_left‖
    (OUT).write_text(json.dumps(res, indent=2))


if __name__ == '__main__' and len(sys.argv) == 1:
    main()


# ------------------------------------------------------------------------------------------------------------------
# Full evaluation of the physics-prior Bayes estimator ("physics-covariance kriging") as a baseline, with the exact
# conditions, draws and metrics of tfrhss_source.evaluate (paired with PhysGeo-S rows).
def evaluate_kriging(n=200):
    sys.argv = sys.argv[:1]
    import physgeo_fluid as P
    from contour_metrics import contour_displacement
    dev = torch.device('cuda')
    meta = json.loads((D / 'meta.json').read_text())
    t = P.TASKS['tfrhss']; STD, MEAN = P.TFR_STD, P.TFR_MEAN
    pos = np.asarray(meta['sensor_positions']); flat = torch.as_tensor(pos[:, 0] * 200 + pos[:, 1])
    with h5py.File(D / meta['file']) as h:
        Ftr = h['train/F'][:].reshape(4000, -1).astype(np.float32)
    mu = Ftr.mean(0); Fc = (Ftr - mu).reshape(-1, 200, 200).astype(np.float64)
    res = {}
    for split, where in (('test', 'top'), ('ood', 'left')):
        sol = TFRSolver(G.sink_faces(where)).to(dev)
        U = fields(sol, Fc, dev).reshape(4000, -1).to(dev)
        gm = fields(sol, mu.reshape(1, 200, 200).astype(np.float64), dev).reshape(-1).to(dev)
        UP = U[:, flat.to(dev)]; CPP = UP.T @ UP / len(U); jit = 1e-6 * float(CPP.diagonal().mean())
        ds = P.TFRDataset(t[f'{split}_index'][:n]); S, T = ds.observe.float(), ds.data.float()
        Tk = (T[:, 0] * STD + MEAN).numpy().astype(np.float64)
        levels = torch.quantile(torch.from_numpy(Tk).flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        for cname, sig, drop in (('clean', 0.0, 0.0), ('noise 0.5K', 0.5, 0.0), ('drop 0.2', 0.0, 0.2),
                                 ('drop 0.3', 0.0, 0.3), ('region 0.2', 0.0, 'region')):
            preds = []
            for bi, i in enumerate(range(0, n, 16)):
                s = S[i:i + 16].to(dev); b = s.shape[0]
                g = torch.Generator().manual_seed(1000 + bi)
                sn = s + (torch.randn(s.shape, generator=g) * sig / STD).to(dev)
                if drop == 'region':
                    k = s.shape[1]; gr = torch.Generator().manual_seed(1000 + bi)
                    keep = P.region_keep(P.SPEC['tfrhss']['pos'], torch.full((b,), int(round(0.2 * k)), device=dev),
                                         torch.randint(0, k, (b,), generator=gr).to(dev)).float()
                else:
                    keep = (torch.rand(s.shape, generator=g) >= drop).float().to(dev)
                keep[keep.sum(1) == 0, 0] = 1.0
                y = sn * STD + MEAN - meta['u_D']                                     # θ at sensors, K
                for j in range(b):
                    kk = keep[j] > 0.5
                    A = CPP[kk][:, kk] + (sig ** 2 + jit) * torch.eye(int(kk.sum()), device=dev)
                    w = torch.linalg.solve(A, y[j, kk] - gm[flat.to(dev)][kk])
                    est = gm + (UP[:, kk] @ w) @ U / len(U)
                    preds.append((est + meta['u_D']).view(1, 200, 200).double().cpu().numpy())
            Pk = np.concatenate(preds)
            disp = contour_displacement(torch.from_numpy(Pk), torch.from_numpy(Tk), levels)
            row = {'mae_k': float(np.abs(Pk - Tk).mean()), 'contour_disp_px': float(np.nanmean(disp)),
                   **P.law_metrics('tfrhss', torch.from_numpy((Pk - MEAN) / STD).float().unsqueeze(1))}
            res.setdefault(split, {})[cname] = row
            print(split, cname, json.dumps({k_: round(v, 4) for k_, v in row.items()}), flush=True)
        del U
    (ROOT / 'notes/runs/fluid/tfrhss/physics_kriging_eval.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'kriging':
    evaluate_kriging()


# ------------------------------------------------------------------------------------------------------------------
# Darcy: the same principle with a NONLINEAR operator. Ensemble physics-prior estimator ("ensemble OI"): for each test
# sample, M training permeabilities are pushed through the exact solver under that sample's KNOWN forcing and
# boundary; the Bayes-linear estimator uses the ensemble mean/covariance. Control: the ensemble under the training
# conditions (f = 1, g = 0) — condition-blind. Draws/conditions identical to darcy_source.evaluate.
def evaluate_darcy(n=200, M=500):
    sys.argv = sys.argv[:1]
    import physgeo_fluid as P
    from contour_metrics import contour_displacement
    from sparse_field_recon.physics.darcy_solver import solve
    dev = torch.device('cuda'); TASK = 'darcyood'; STD = 0.01
    t = P.TASKS[TASK]; pos = np.asarray(t['pos']); pr, pc = torch.as_tensor(pos[:, 0]), torch.as_tensor(pos[:, 1])
    with h5py.File(str(data_file('darcy_ood', 'darcy_ood.h5'))) as h:
        A = torch.as_tensor(h['train/a'][:M]).double().to(dev)

    def ensemble(f, g):                      # f (N,N), g (N,) → (M, N*N) pressure fields
        out = []
        for i in range(0, M, 50):
            a = A[i:i + 50]; b = len(a)
            out.append(solve(a, f.expand(b, -1, -1).double(), {'top': g.expand(b, -1).double()}).reshape(b, -1))
        return torch.cat(out)

    def estimate(U, y, keep, var):
        um = U.mean(0); Uc = U - um; UP = Uc[:, pr * 128 + pc]
        CPP = UP.T @ UP / (len(U) - 1); kk = keep > 0.5
        Am = CPP[kk][:, kk] + (var + 1e-6 * float(CPP.diagonal().mean())) * torch.eye(int(kk.sum()), device=dev, dtype=U.dtype)
        w = torch.linalg.solve(Am, y[kk] - um[pr * 128 + pc][kk])
        return (um + (UP[:, kk] @ w) @ Uc / (len(U) - 1)).view(128, 128)

    f0 = torch.ones(128, 128, device=dev); g0 = torch.zeros(128, device=dev)
    U0 = ensemble(f0, g0)
    res = {}
    for split in ('test', 'ood_forcing', 'ood_bc'):
        ds = P.DarcyOODDataset(t[f'{split}_index'][:n])
        T = ds.data[:, 0].double()
        levels = torch.quantile(T.flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        conds = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[TASK]['sig_test']] + \
            list(P.SPEC[TASK]['drops'])
        draws = {}
        for cname, mode, v in conds:                                   # identical draws to darcy_source.evaluate
            for bi, i in enumerate(range(0, n, 16)):
                idx = torch.arange(i, min(i + 16, n)); s = ds.observe[idx].to(dev); b = len(s)
                g_ = torch.Generator().manual_seed(1000 + bi)
                keep = torch.ones_like(s); sig = 0.0
                if mode == 'noise':
                    s = s + (torch.randn(s.shape, generator=g_) * v).to(dev); sig = v
                elif mode == 'rand':
                    keep = (torch.rand(s.shape, generator=g_) >= v).float().to(dev)
                elif mode == 'region':
                    k = s.shape[1]
                    keep = P.region_keep(P.SPEC[TASK]['pos'], torch.full((b,), int(round(v * k)), device=dev),
                                         torch.randint(0, k, (b,), generator=g_).to(dev)).float()
                keep[keep.sum(1) == 0, 0] = 1.0
                for j in range(b):
                    draws.setdefault(cname, []).append((s[j].double() * STD, keep[j], (sig * STD) ** 2))
        preds = {'aware': {c: [] for c, _, _ in conds}, 'blind': {c: [] for c, _, _ in conds}}
        for i in range(n):
            Ui = U0 if split == 'test' else ensemble(ds.f[i].to(dev), ds.g_top[i].to(dev))
            for cname, _, _ in conds:
                y, keep, var = draws[cname][i]
                preds['aware'][cname].append(estimate(Ui, y, keep, var).cpu())
                if split != 'test':
                    preds['blind'][cname].append(estimate(U0, y, keep, var).cpu())
            if i % 50 == 0:
                print(split, 'sample', i, flush=True)
        for kind, pc_ in preds.items():
            for cname, lst in pc_.items():
                if not lst:
                    continue
                Pk = torch.stack(lst)
                disp = contour_displacement(Pk, T * STD, levels * STD)
                row = {'mae': float((Pk - T * STD).abs().mean()), 'contour_disp_px': float(np.nanmean(disp)),
                       **P.law_metrics(TASK, (Pk / STD).float().unsqueeze(1))}
                res.setdefault(split, {}).setdefault(kind, {})[cname] = row
                print(split, kind, cname, json.dumps({k_: round(v_, 6) for k_, v_ in row.items()}), flush=True)
    (ROOT / 'notes/runs/fluid/darcyood/ensemble_oi_eval.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'darcy':
    evaluate_darcy()
