#!/usr/bin/env python3
"""PhysGeo-S for Darcy flow: predict the permeability, let the exact solver apply the KNOWN forcing and boundary.

Permeability a(x) does not depend on the forcing f or the boundary pressure g; the field always is the exact
solution u = S(a; f, g) of −∇·(a∇u) = f (differentiable GPU solver, sparse_field_recon/physics/darcy_solver.py).
Unrolled fit over a bounded permeability a = 3 + 9·sigmoid(z):
    u_k = S(a_k; f, g)                                    (structure: exact physics, minimum principle exact)
    J_k = ½ Σ_i keep_i (s_i − u_k(x_i))² / τ²,   ∇_z J_k  via the adjoint solve      (feedback through physics)
    z_{k+1} = z_k + UNet[z_k, u_k, ∇_z J_k, g(u_k), S(a_k; f, 0), S(a_k; 0, g), σ, k]
Geometry: self-extracted contour SDF of each iterate g(u_k). Trained on f = 1, g = 0 only (L1 on the field, no
permeability labels, no contour labels). Tested on the same conditions and on unseen forcing / boundary pressure.

  python scripts/darcy_source.py train --seed 0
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import physgeo_fluid as P  # noqa: E402
from contour_metrics import contour_displacement  # noqa: E402
from tfrhss_source import UNet  # noqa: E402
sys.argv = _argv

from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels  # noqa: E402
from sparse_field_recon.physics.darcy_solver import solve  # noqa: E402

STD = 0.01
OUT = P.RUNS / ('darcyood' + __import__('os').environ.get('DOOD_TAG', ''))
TASK = 'darcyood'


H5 = str(P.DOOD_DIR / 'darcy_ood.h5')
_META = json.loads((P.DOOD_DIR / 'meta.json').read_text())
A_LO, A_HI = _META.get('a_lo', 3.0), _META.get('a_hi', 12.0)
A_MID, A_HALF = (A_LO + A_HI) / 2, (A_HI - A_LO) / 2
M_ENS = int(__import__('os').environ.get('DOOD_MENS', 500))


class EnsPrior:
    """Physics-prior Bayes estimator (Prop. 2): M training permeabilities pushed through the exact solver under a
    KNOWN condition; Bayes-linear posterior means of pressure u and permeability a given the working sensors."""

    def __init__(self, A, U, dev):
        self.dev = dev
        pos = np.asarray(P.TASKS[TASK]['pos']); self.fl = torch.as_tensor(pos[:, 0] * 128 + pos[:, 1], device=dev)
        Af, Uf = A.reshape(len(A), -1).double(), U.reshape(len(U), -1).double()
        self.am, self.um = Af.mean(0), Uf.mean(0)
        self.Ac, self.Uc = Af - self.am, Uf - self.um
        self.UP = self.Uc[:, self.fl]; self.C = self.UP.T @ self.UP / (len(A) - 1)
        self.jit = 1e-6 * float(self.C.diagonal().mean())

    @classmethod
    def from_condition(cls, A, f, g, dev):
        U = torch.cat([solve(A[i:i + 50], f.expand(len(A[i:i + 50]), -1, -1).double(),
                             {'top': g.expand(len(A[i:i + 50]), -1).double()}) for i in range(0, len(A), 50)])
        return cls(A, U, dev)

    def posterior(self, y, keep, sigma_phys):
        """y (K,) physical; returns u_hat, a_hat (128,128)."""
        kk = keep > 0.5
        Am = self.C[kk][:, kk] + (float(sigma_phys) ** 2 + self.jit) * torch.eye(int(kk.sum()), device=self.dev, dtype=self.C.dtype)
        w = torch.linalg.solve(Am, y.double()[kk] - self.um[self.fl][kk])
        n1 = len(self.Ac) - 1
        c = (self.UP[:, kk] @ w)
        Uc, Ac = self.Uc.to(self.dev, c.dtype), self.Ac.to(self.dev, c.dtype)
        return (self.um + c @ Uc / n1).view(128, 128), (self.am + c @ Ac / n1).view(128, 128)


_ENS = {}


def ens_members(dev):
    if 'A' not in _ENS:
        import h5py
        with h5py.File(H5) as h:
            _ENS['A'] = torch.as_tensor(h['train/a'][:M_ENS]).double().to(dev)
            _ENS['U'] = torch.as_tensor(h['train/u'][:M_ENS]).double().to(dev)      # = S(a; f=1, g=0)
    return _ENS['A'], _ENS['U']


def _compact(e):
    """Keep only what the posterior needs, in float32 on the CPU (cache for many OOD samples)."""
    for k in ('Ac', 'Uc'):
        setattr(e, k, getattr(e, k).float().cpu())
    return e


def batch_prior(ens, s, keep, sigma):
    """s, sigma normalised; ens: EnsPrior or list of EnsPrior (one per sample)."""
    us, as_ = [], []
    for j in range(len(s)):
        e = ens[j] if isinstance(ens, list) else ens
        u, a = e.posterior(s[j] * STD, keep[j], sigma[j] * STD)
        us.append(u); as_.append(a)
    return torch.stack(us).float(), torch.stack(as_).float()


class PhysGeoSDarcy(torch.nn.Module):
    def __init__(self, n_iter=3, w=32, use_geo=True, bayes=False):
        super().__init__()
        self.n_iter, self.use_geo, self.bayes = n_iter, use_geo, bayes
        self.net = UNet(4 + 3 + (len(P.Q) if use_geo else 0) + 1 + (2 if bayes else 0), w)
        pos = torch.as_tensor(P.TASKS[TASK]['pos'])
        self.register_buffer('pr', pos[:, 0]); self.register_buffer('pc', pos[:, 1])

    def field(self, z, f, g):
        a = A_LO + (A_HI - A_LO) * torch.sigmoid(z)
        return solve(a, f, {'top': g}), a

    def forward(self, s, keep, sigma, f, g, return_all=False, prior=None):
        """s, sigma normalised (units of STD); f (B,N,N); g (B,N) physical. Returns list of u/STD iterates.
        prior: (u_hat, a_hat) physics-prior Bayes estimates under the known condition (bayes mode)."""
        B, N = f.shape[0], f.shape[-1]
        tau = sigma.clamp_min(0.05).view(-1, 1)
        if self.bayes:
            u_hat, a_hat = prior
            q = ((a_hat - A_LO) / (A_HI - A_LO)).clamp(0.02, 0.98)
            z = torch.log(q / (1 - q))
            pri = [(u_hat / STD).unsqueeze(1), ((a_hat - A_MID) / A_HALF).unsqueeze(1)]
        else:
            z = torch.zeros(B, N, N, device=f.device)
            pri = []
        zero_f, zero_g = torch.zeros_like(f), torch.zeros_like(g)
        sig_ch = (sigma / 0.05).view(-1, 1, 1, 1).expand(-1, 1, N, N)
        outs = []
        for k in range(self.n_iter):
            with torch.enable_grad():                                    # feedback: misfit gradient via adjoint
                zd = z.detach().requires_grad_(True)
                u_k, a_k = self.field(zd, f, g)
                r = keep * (s - u_k[:, self.pr, self.pc] / STD) / tau
                J = 0.5 * (r ** 2).sum()
                gz = torch.autograd.grad(J, zd)[0]
            gz = gz / gz.flatten(1).std(1).clamp_min(1e-12).view(-1, 1, 1)
            u_k = u_k.detach() if not self.training else self.field(z, f, g)[0]
            un = (u_k / STD).unsqueeze(1)
            with torch.no_grad():
                uf = solve(a_k.detach(), f, None) / STD                  # response to forcing alone
                ug = solve(a_k.detach(), zero_f, {'top': g}) / STD      # response to boundary pressure alone
            feats = [z.unsqueeze(1) / 4, un, gz.unsqueeze(1), (f - 1).unsqueeze(1),
                     uf.unsqueeze(1), ug.unsqueeze(1), sig_ch] + pri
            if self.use_geo:
                feats.append(extract_geometry_channels(un, P.Q, scale=5.0))
            feats.append(torch.full_like(un, k / self.n_iter))
            z = z + self.net(torch.cat(feats, 1))[:, 0] * 4
            if return_all:
                outs.append(un)
        u, a = self.field(z, f, g)
        outs.append((u / STD).unsqueeze(1))
        return outs, a


def batches(ds, idx, dev):
    return (ds.observe[idx].to(dev), ds.data[idx].to(dev), ds.f[idx].to(dev), ds.g_top[idx].to(dev))


def train(seed, iters, bs, lr, use_geo, tag, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    t = P.TASKS[TASK]
    tr = P.DarcyOODDataset(t['train_index']); va = P.DarcyOODDataset(t['val_index'][:160])
    bayes = '_bayes' in tag
    model = PhysGeoSDarcy(use_geo=use_geo, bayes=bayes).to(dev)
    E0 = EnsPrior(*ens_members(dev), dev) if bayes else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    out = OUT / f'source{tag}_s{seed}'; out.mkdir(parents=True, exist_ok=True)
    smax = P.SPEC[TASK]['sigma_max']
    best, t0, log = 1e9, time.time(), []
    for it in range(1, iters + 1):
        idx = torch.randint(0, len(tr), (bs,))
        s, y, f, g = batches(tr, idx, dev)
        sn, keep, sig = P.corrupt(TASK, s, smax)
        pri = batch_prior(E0, sn, keep, sig) if bayes else None
        outs, _ = model(sn, keep, sig, f, g, return_all=True, prior=pri)
        wts = [0.3] * (len(outs) - 1) + [1.0]
        loss = sum(w * F.l1_loss(o, y) for w, o in zip(wts, outs)) / sum(wts)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if it % 500 == 0 or it == iters:
            v = validate(model, va, dev, E0)
            log.append({'it': it, 'loss': loss.item(), **v})
            print(f'source{tag} s{seed} it{it} loss={loss.item():.5f} val={json.dumps(v)} ({time.time()-t0:.0f}s)', flush=True)
            if v['clean'] + v['drop 0.2'] < best:
                best = v['clean'] + v['drop 0.2']; torch.save(model.state_dict(), out / 'best.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))


@torch.no_grad()
def validate(model, va, dev, E0=None):
    model.eval(); res = {}
    for name, drop in (('clean', 0.0), ('drop 0.2', 0.2)):
        g_ = torch.Generator().manual_seed(7); errs = []
        for i in range(0, len(va), 16):
            idx = torch.arange(i, min(i + 16, len(va)))
            s, y, f, g = batches(va, idx, dev)
            keep = (torch.rand(s.shape, generator=g_) >= drop).float().to(dev); keep[keep.sum(1) == 0, 0] = 1
            z0 = torch.zeros(len(s), device=dev)
            o, _ = model(s, keep, z0, f, g, prior=batch_prior(E0, s, keep, z0) if E0 is not None else None)
            errs.append((o[-1] - y).abs().mean().item())
        res[name] = float(np.mean(errs))
    model.train()
    return res


@torch.no_grad()
def evaluate(seed, tag, use_geo, dev, n_test=200, n_ood=200, splits=('test', 'ood_forcing', 'ood_bc')):
    """Same conditions and corruption draws as physgeo_fluid.evaluate (comparable with its eval_*.json)."""
    t = P.TASKS[TASK]
    bayes = '_bayes' in tag
    model = PhysGeoSDarcy(use_geo=use_geo, bayes=bayes).to(dev)
    model.load_state_dict(torch.load(OUT / f'source{tag}_s{seed}' / 'best.pt', map_location=dev)); model.eval()
    E0 = EnsPrior(*ens_members(dev), dev) if bayes else None
    ens_cache = {}                       # per-sample ensembles under the sample's known condition (OOD splits)
    res = {}
    for split in splits:
        n = n_test if split == 'test' else n_ood
        ds = P.DarcyOODDataset(t[f'{split}_index'][:n])
        T = ds.data[:, 0].double()
        levels = torch.quantile(T.flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        conds = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[TASK]['sig_test']] + \
            list(P.SPEC[TASK]['drops'])
        if bayes and split != 'test':
            ens_cache.clear()
        for cname, mode, v in conds:
            preds = {f'PhysGeo-S{tag}': [], f'PhysGeo-S{tag} | told f=1, g=0 (wrong if OOD)': [], 'Ensemble OI (aware)': []}
            for bi, i in enumerate(range(0, n, 16)):
                idx = torch.arange(i, min(i + 16, n))
                s, y, f, g = batches(ds, idx, dev); b = len(s)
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
                pri = pri0 = None
                if bayes:
                    pri0 = batch_prior(E0, s, keep, sig)
                    if split == 'test':
                        pri = pri0
                    else:
                        ens = []
                        for j, ii in enumerate(idx.tolist()):
                            if ii not in ens_cache:
                                ens_cache[ii] = _compact(EnsPrior.from_condition(ens_members(dev)[0], f[j], g[j], dev))
                            ens.append(ens_cache[ii])
                        pri = batch_prior(ens, s, keep, sig)
                preds[f'PhysGeo-S{tag}'].append(model(s, keep, sig, f, g, prior=pri)[0][-1].cpu())
                if bayes:
                    preds['Ensemble OI (aware)'].append((pri[0] / STD).unsqueeze(1).cpu())
                if split != 'test':
                    preds[f'PhysGeo-S{tag} | told f=1, g=0 (wrong if OOD)'].append(
                        model(s, keep, sig, torch.ones_like(f), torch.zeros_like(g), prior=pri0)[0][-1].cpu())
            for m, lst in preds.items():
                if not lst:
                    continue
                Pk = torch.cat(lst)
                disp = contour_displacement(Pk[:, 0].double(), T, levels)
                row = {'mae': float((Pk[:, 0].double() - T).abs().mean() * STD),
                       'contour_disp_px': float(np.nanmean(disp)), **P.law_metrics(TASK, Pk.float())}
                res.setdefault(split, {}).setdefault(m, {})[cname] = row
                print(split, m, cname, json.dumps({k_: round(v_, 6) for k_, v_ in row.items()}), flush=True)
    (OUT / f'source{tag}_s{seed}' / 'eval.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval', 'smoke'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=10000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--no-geo', action='store_true')
    ap.add_argument('--bayes', action='store_true', help='start from the ensemble physics-prior Bayes estimate')
    ap.add_argument('--n-ood', type=int, default=200)
    ap.add_argument('--splits', nargs='+', default=['test', 'ood_forcing', 'ood_bc'])
    args = ap.parse_args()
    dev = torch.device('cuda')
    tag = ('_nogeo' if args.no_geo else '') + ('_bayes' if args.bayes else '')
    if args.mode == 'smoke':
        va = P.DarcyOODDataset(P.TASKS[TASK]['val_index'][:8])
        m = PhysGeoSDarcy(use_geo=not args.no_geo, bayes=args.bayes).to(dev)
        s, y, f, g = batches(va, torch.arange(8), dev)
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        z0 = torch.zeros(8, device=dev); k1 = torch.ones_like(s)
        pri = batch_prior(EnsPrior(*ens_members(dev), dev), s, k1, z0) if args.bayes else None
        if pri is not None:
            print('prior u MAE (norm)', round(float((pri[0] / STD - y[:, 0]).abs().mean()), 4))
        o, a = m(s, k1, z0, f, g, return_all=True, prior=pri)
        F.l1_loss(o[-1], y).backward(); torch.cuda.synchronize()
        print('iterate MAE (norm)', [round(float((x - y).abs().mean()), 4) for x in o], 'a range', float(a.min()), float(a.max()),
              'step s', round(time.time() - t0, 3), 'peak GB', torch.cuda.max_memory_allocated() / 1e9)
        return
    if args.mode == 'train':
        train(args.seed, args.iters, args.bs, args.lr, not args.no_geo, tag, dev)
    evaluate(args.seed, tag, not args.no_geo, dev, n_ood=args.n_ood, splits=tuple(args.splits))


if __name__ == '__main__':
    main()
