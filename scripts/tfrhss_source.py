#!/usr/bin/env python3
"""PhysGeo-S: source-predicting PhysGeo-R for TFR-HSS (unseen boundary conditions).

The network never outputs the temperature. It outputs the heat-source map φ ≥ 0, which does not depend on
where the sink is; the field is always the exact solution θ = G_BC φ under the KNOWN boundary condition
(differentiable GPU solver, sparse_field_recon/physics/tfr_solver.py). Reconstruction is an unrolled fit:

  φ₀ = relu(G Pᵀ α),  α = (P G G Pᵀ + λ I)⁻¹ d                      (min-norm source kriging, true BC)
  for k = 1..K:  θ_k = G φ_k,   r = keep·(d − P θ_k),   b = G Pᵀ r      (residual back-projected, true BC)
                 g_k = soft SDF of θ_k at its own quantile levels     (self-geometry, no GT contours)
                 φ_{k+1} = softplus(φ_k + UNet[φ_k, b, θ_k, g_k, φ₀, σ, k])
  T = u_D + G φ_K

Physics is exact by construction: φ ≥ 0 ⇒ no band between consecutive isotherms absorbs heat and no interior
cold spot (discrete maximum principle), energy balance holds, and the BC is imposed exactly. Geometry enters
as the self-extracted contour SDF of each iterate. Trained with the sink on top only (same supervision as the
baselines: sensors → field, L1); evaluated on the top-sink test and the left-sink OOD test by swapping G.

  python scripts/tfrhss_source.py train --seed 0
  python scripts/tfrhss_source.py eval --seed 0
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import physgeo_fluid as P  # noqa: E402
import gen_tfrhss as G  # noqa: E402
from contour_metrics import contour_displacement  # noqa: E402
sys.argv = _argv

from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels  # noqa: E402
from sparse_field_recon.physics.tfr_solver import TFRSolver  # noqa: E402

STD, MEAN = P.TFR_STD, P.TFR_MEAN
PHI_S = 1e4                     # source scale (W/m²)
OUT = P.RUNS / 'tfrhss'


_PRIOR = {}


def _source_prior():
    if 'F' not in _PRIOR:
        import h5py
        meta = json.loads((P.TFR_DIR / 'meta.json').read_text())
        with h5py.File(P.TFR_DIR / meta['file']) as h:
            F_ = torch.as_tensor(h['train/F'][:]).reshape(4000, -1).float()
        mu = F_.mean(0); _PRIOR['F'] = (F_ - mu, mu)
    return _PRIOR['F']


class BCOps(nn.Module):
    """Everything that depends on the boundary condition: solver, Green columns at sensors."""

    def __init__(self, where, pos):
        super().__init__()
        self.solver = TFRSolver(G.sink_faces(where))
        pos = np.asarray(pos)
        self.register_buffer('flat', torch.as_tensor(pos[:, 0] * G.N + pos[:, 1]))
        GP = self.solver.green_cols(self.flat.tolist())                   # (K, n, n)  G e_i (K / (W/m²))
        GGP = self.solver(GP)                                             # G G e_i
        self.register_buffer('GP', GP.float())
        self.register_buffer('M2', GGP.reshape(len(GP), -1)[:, self.flat].float())   # P G G Pᵀ
        self.gp_scale = float(GP.abs().amax())
        # physics-prior Bayes estimator (Prop. 2): empirical source prior (training maps) pushed through THIS G.
        Fc, mu = _source_prior()                                          # (N, n²) centred, (n²,)
        GPf = GP.reshape(len(GP), -1).float().cpu()                       # rows of G at sensors (G symmetric)
        UP = Fc @ GPf.T                                                   # (N, K)  P G (φ − μ)
        self.register_buffer('Qp', (Fc.T @ UP / len(Fc)).T.contiguous())  # (K, n²)  (Σ Gᵀ Pᵀ)ᵀ
        self.register_buffer('Cpp', UP.T @ UP / len(Fc))                  # (K, K)   P G Σ Gᵀ Pᵀ
        self.register_buffer('mu_s', GPf @ mu)                            # (K,)     P G μ
        self.register_buffer('mu', mu.view(G.N, G.N))

    def solve(self, phi):
        return self.solver(phi.double()).float()

    def sample(self, th):
        return th.reshape(len(th), -1)[:, self.flat]


class UNet(nn.Module):
    def __init__(self, cin, w=32):
        super().__init__()

        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.e1, self.e2, self.e3 = blk(cin, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        self.mid = blk(4 * w, 4 * w)
        self.d3, self.d2, self.d1 = blk(8 * w, 2 * w), blk(4 * w, w), blk(2 * w, w)
        self.out = nn.Conv2d(w, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.avg_pool2d(e1, 2)); e3 = self.e3(F.avg_pool2d(e2, 2))  # 200,100,50
        m = self.mid(F.avg_pool2d(e3, 2))                                                       # 25
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)  # noqa: E731
        d3 = self.d3(torch.cat([up(m, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1)


class PhysGeoS(nn.Module):
    def __init__(self, n_iter=4, w=32, use_geo=True, use_solver=True, bayes=False):
        super().__init__()
        self.n_iter, self.use_geo, self.use_solver, self.bayes = n_iter, use_geo, use_solver, bayes
        cin = 5 + (len(P.Q) if use_geo else 0) + 1        # φ, b, θ, φ₀, σ, geo…, step
        self.net = UNet(cin, w)

    def init_phi(self, ops, d, keep, tau):
        """Min-norm non-negative-clipped source kriging under the true BC (no network)."""
        B = len(d)
        m = float(ops.M2.diagonal().mean())
        alpha = torch.zeros_like(d)
        for i in range(B):
            kk = keep[i] > 0.5
            A = ops.M2[kk][:, kk] + (tau[i] ** 2) * 1e-3 * m * torch.eye(int(kk.sum()), device=d.device)
            alpha[i, kk] = torch.linalg.solve(A, d[i, kk])
        return torch.einsum('bk,khw->bhw', alpha, ops.GP)

    @staticmethod
    def init_phi_bayes(ops, d, keep, sigma_k):
        """Posterior mean of the source under the empirical prior and THIS BC (physics-prior kriging, Prop. 2)."""
        out = []
        jit = 1e-6 * float(ops.Cpp.diagonal().mean())
        for i in range(len(d)):
            kk = keep[i] > 0.5
            A = ops.Cpp[kk][:, kk] + (float(sigma_k[i]) ** 2 + jit) * torch.eye(int(kk.sum()), device=d.device)
            w = torch.linalg.solve(A, d[i, kk] - ops.mu_s[kk])
            out.append(ops.mu + (w @ ops.Qp[kk]).view(G.N, G.N))
        return torch.stack(out)

    def forward(self, ops, s, keep, sigma, return_all=False):
        """s, sigma normalised (data units / STD); returns list of θ/STD iterates (B,1,n,n) and φ."""
        d = s * STD                                                       # K above u_D
        tau = (sigma * STD).clamp_min(0.05)
        if self.bayes:                          # raw posterior mean (may be negative); positivity imposed at the end
            phi0 = self.init_phi_bayes(ops, d, keep, sigma * STD)
        else:
            phi0 = F.relu(self.init_phi(ops, d, keep, tau))
        phi = phi0
        outs = []
        sig_ch = (sigma / 0.05).view(-1, 1, 1, 1).expand(-1, 1, G.N, G.N)
        if not self.use_solver:                 # control: same network/inputs, but it updates the field directly
            return self._forward_field(ops, d, keep, tau, phi0, sig_ch, return_all)
        for k in range(self.n_iter):
            th = ops.solve(phi)
            r = keep * (d - ops.sample(th)) / tau.view(-1, 1)
            b = torch.einsum('bk,khw->bhw', r, ops.GP) / ops.gp_scale
            thn = (th / STD).unsqueeze(1)
            feats = [phi.unsqueeze(1) / PHI_S, b.unsqueeze(1) / 25.0, thn, phi0.unsqueeze(1) / PHI_S, sig_ch]
            if self.use_geo:
                feats.append(extract_geometry_channels(thn, P.Q, scale=5.0))
            feats.append(torch.full_like(thn, k / self.n_iter))
            dphi = self.net(torch.cat(feats, 1))[:, 0] * PHI_S
            if self.bayes and k < self.n_iter - 1:
                phi = phi + dphi                          # free updates from the Bayes start
            else:
                phi = F.softplus(phi + dphi, beta=0.05)   # ≈ relu; offset 14 W/m² ≪ source scale (structure)
            if return_all:
                outs.append(thn)
        th = ops.solve(phi)
        outs.append((th / STD).unsqueeze(1))
        return outs, phi


    def _forward_field(self, ops, d, keep, tau, phi0, sig_ch, return_all):
        th = ops.solve(phi0)                    # same kriging start, then free field updates (no solver, no φ ≥ 0)
        outs = []
        for k in range(self.n_iter):
            r = keep * (d - ops.sample(th)) / tau.view(-1, 1)
            b = torch.einsum('bk,khw->bhw', r, ops.GP) / ops.gp_scale
            thn = (th / STD).unsqueeze(1)
            feats = [thn, b.unsqueeze(1) / 25.0, thn, phi0.unsqueeze(1) / PHI_S, sig_ch]
            if self.use_geo:
                feats.append(extract_geometry_channels(thn, P.Q, scale=5.0))
            feats.append(torch.full_like(thn, k / self.n_iter))
            th = th + self.net(torch.cat(feats, 1))[:, 0] * STD
            if return_all and k < self.n_iter - 1:
                outs.append((th / STD).unsqueeze(1))
        outs.append((th / STD).unsqueeze(1))
        return outs, None


def train(seed, iters, bs, lr, use_geo, tag, dev, use_solver=True):
    torch.manual_seed(seed); np.random.seed(seed)
    t = P.TASKS['tfrhss']
    ops = BCOps('top', t['pos']).to(dev)
    model = PhysGeoS(use_geo=use_geo, use_solver=use_solver, bayes='_bayes' in tag).to(dev)
    tr = P.TFRDataset(t['train_index']); va = P.TFRDataset(t['val_index'][:200])
    loader = torch.utils.data.DataLoader(tr, batch_size=bs, shuffle=True, drop_last=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    out = OUT / f'source{tag}_s{seed}'; out.mkdir(parents=True, exist_ok=True)
    smax = P.SPEC['tfrhss']['sigma_max']
    best, it, t0 = 1e9, 0, time.time()
    log = []
    while it < iters:
        for s, y in loader:
            s, y = s.to(dev), y.to(dev)
            sn, keep, sig = P.corrupt('tfrhss', s, smax)
            outs, _ = model(ops, sn, keep, sig, return_all=True)
            wts = [0.3] * (len(outs) - 1) + [1.0]
            loss = sum(w * F.l1_loss(o, y) for w, o in zip(wts, outs)) / sum(wts)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); it += 1
            if it % 1000 == 0 or it == iters:
                v = validate(model, ops, va, dev)
                log.append({'it': it, 'loss': loss.item(), **v})
                print(f'source{tag} s{seed} it{it} loss={loss.item():.5f} val={json.dumps(v)} ({time.time()-t0:.0f}s)',
                      flush=True)
                score = v['clean'] + v['drop 0.2']
                if score < best:
                    best = score; torch.save(model.state_dict(), out / 'best.pt')
                (out / 'log.json').write_text(json.dumps(log, indent=1))
            if it >= iters:
                break


@torch.no_grad()
def validate(model, ops, va, dev):
    model.eval()
    res = {}
    for name, drop in (('clean', 0.0), ('drop 0.2', 0.2)):
        g = torch.Generator().manual_seed(7)
        errs = []
        for i in range(0, len(va), 16):
            s = va.observe[i:i + 16].to(dev); y = va.data[i:i + 16].to(dev)
            keep = (torch.rand(s.shape, generator=g) >= drop).float().to(dev)
            keep[keep.sum(1) == 0, 0] = 1.0
            o, _ = model(ops, s, keep, torch.zeros(len(s), device=dev))
            errs.append((o[-1] - y).abs().mean().item() * STD)
        res[name] = float(np.mean(errs))
    model.train()
    return res


@torch.no_grad()
def evaluate(seed, tag, use_geo, dev, n=200, use_solver=True):
    """Same conditions/generators as scripts/tfrhss_physfit.py (comparable rows)."""
    t = P.TASKS['tfrhss']
    model = PhysGeoS(use_geo=use_geo, use_solver=use_solver, bayes='_bayes' in tag).to(dev)
    model.load_state_dict(torch.load(OUT / f'source{tag}_s{seed}' / 'best.pt', map_location=dev)); model.eval()
    res = {}
    for split, where in (('test', 'top'), ('ood', 'left')):
        ops = BCOps(where, t['pos']).to(dev)
        ds = P.TFRDataset(t[f'{split}_index'][:n])
        S, T = ds.observe.float(), ds.data.float()
        Tk = (T[:, 0] * STD + MEAN).numpy().astype(np.float64)
        levels = torch.quantile(torch.from_numpy(Tk).flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        for cname, sig, drop in (('clean', 0.0, 0.0), ('noise 0.5K', 0.5, 0.0), ('drop 0.2', 0.0, 0.2),
                                 ('drop 0.3', 0.0, 0.3), ('region 0.2', 0.0, 'region')):
            preds = {'Green source kriging (no network)': [], f'PhysGeo-S{tag}': []}
            for bi, i in enumerate(range(0, n, 16)):
                s = S[i:i + 16].to(dev); b = s.shape[0]
                g = torch.Generator().manual_seed(1000 + bi)
                sn = s + (torch.randn(s.shape, generator=g) * sig / STD).to(dev)
                if drop == 'region':                     # same draw as physgeo_fluid.evaluate (regional outage)
                    k = s.shape[1]; gr = torch.Generator().manual_seed(1000 + bi)
                    keep = P.region_keep(P.SPEC['tfrhss']['pos'], torch.full((b,), int(round(0.2 * k)), device=dev),
                                         torch.randint(0, k, (b,), generator=gr).to(dev)).float()
                else:
                    keep = (torch.rand(s.shape, generator=g) >= drop).float().to(dev)
                keep[keep.sum(1) == 0, 0] = 1.0
                sg = torch.full((b,), sig / STD, device=dev)
                tau = (sg * STD).clamp_min(0.05)
                phi0 = F.relu(model.init_phi(ops, sn * STD, keep, tau))
                preds['Green source kriging (no network)'].append((ops.solve(phi0) + MEAN).cpu().numpy())
                o, _ = model(ops, sn, keep, sg)
                preds[f'PhysGeo-S{tag}'].append((o[-1][:, 0] * STD + MEAN).cpu().numpy())
            for m, lst in preds.items():
                Pk = np.concatenate(lst).astype(np.float64)
                disp = contour_displacement(torch.from_numpy(Pk), torch.from_numpy(Tk), levels)
                row = {'mae_k': float(np.abs(Pk - Tk).mean()), 'max_k': float(np.abs(Pk - Tk).max()),
                       'contour_disp_px': float(np.nanmean(disp)),
                       **P.law_metrics('tfrhss', torch.from_numpy((Pk - MEAN) / STD).float().unsqueeze(1))}
                res.setdefault(split, {}).setdefault(m, {})[cname] = row
                print(split, m, cname, json.dumps({k_: round(v, 4) for k_, v in row.items()}), flush=True)
    (OUT / f'source{tag}_s{seed}' / 'eval.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval', 'smoke'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=15000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--no-geo', action='store_true')
    ap.add_argument('--no-solver', action='store_true')
    ap.add_argument('--bayes', action='store_true', help='start from the physics-prior Bayes estimate (Prop. 2)')
    args = ap.parse_args()
    dev = torch.device('cuda')
    tag = ('_nogeo' if args.no_geo else '') + ('_nosolver' if args.no_solver else '') + ('_bayes' if args.bayes else '')
    if args.mode == 'smoke':
        t = P.TASKS['tfrhss']
        ops = BCOps('top', t['pos']).to(dev)
        m = PhysGeoS(use_geo=not args.no_geo, use_solver=not args.no_solver, bayes=args.bayes).to(dev)
        va = P.TFRDataset(t['val_index'][:8])
        s, y = va.observe.to(dev), va.data.to(dev)
        keep = torch.ones_like(s)
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        o, phi = m(ops, s, keep, torch.zeros(len(s), device=dev), return_all=True)
        loss = F.l1_loss(o[-1], y); loss.backward()
        torch.cuda.synchronize()
        print('iterate MAE K', [round(float((x - y).abs().mean()) * STD, 4) for x in o], 'phi min', float(phi.min()) if phi is not None else None,
              'step s', round(time.time() - t0, 3), 'peak GB', torch.cuda.max_memory_allocated() / 1e9)
        return
    if args.mode == 'train':
        train(args.seed, args.iters, args.bs, args.lr, not args.no_geo, tag, dev, not args.no_solver)
    evaluate(args.seed, tag, not args.no_geo, dev, use_solver=not args.no_solver)


if __name__ == '__main__':
    main()
