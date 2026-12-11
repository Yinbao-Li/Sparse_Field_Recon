#!/usr/bin/env python3
"""DiffusionPDE-style generative baseline for Darcy flow (Huang et al., NeurIPS 2024).

A diffusion prior is learned over the JOINT state x = (permeability a, pressure u) from training pairs (f = 1, g = 0).
Reconstruction = diffusion posterior sampling (DPS) guided by
    sensor loss    ‖m ⊙ (s − u₀(sensors))‖² / (τ² · #kept)
    PDE loss       ‖A(a₀) u₀ − b(a₀; f, g)‖² / ‖b‖²     with the KNOWN forcing f and boundary pressure g of the test case
where (a₀, u₀) is the denoiser's clean estimate. The PDE guidance makes it a condition-aware generative competitor:
it is told the unseen forcing/boundary at test time, like PhysGeo-S. Guidance weights are chosen on validation data
(training conditions only). Same corruption draws and metrics as darcy_source.evaluate.

  python scripts/diffusion_baseline.py train --seed 0
  python scripts/diffusion_baseline.py tune  --seed 0
  python scripts/diffusion_baseline.py eval  --seed 0
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import physgeo_fluid as P  # noqa: E402
from contour_metrics import contour_displacement  # noqa: E402
sys.argv = _argv
from sparse_field_recon.physics.darcy_solver import apply_A, rhs  # noqa: E402

TASK, STD, N = 'darcyood', 0.01, 128
OUT = P.RUNS / 'darcyood'
H5 = str(data_file('darcy_ood', 'darcy_ood.h5'))


# ------------------------------------------------------------------------------------------------ network
class TimeEmb(nn.Module):
    def __init__(self, d):
        super().__init__(); self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, 4 * d))

    def forward(self, t):                                       # t in [0, 1]
        f = torch.exp(torch.arange(self.d // 2, device=t.device) * (-math.log(1e4) / (self.d // 2)))
        a = 1000 * t[:, None] * f[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], 1))


class ResBlock(nn.Module):
    def __init__(self, a, b, td):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.t = nn.Linear(td, b)
        self.n2, self.c2 = nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class DiffUNet(nn.Module):
    def __init__(self, c=2, w=64, mult=(1, 2, 2, 4)):
        super().__init__()
        td = 4 * w; self.temb = TimeEmb(w)
        self.inp = nn.Conv2d(c, w, 3, padding=1)
        ch = [w * m for m in mult]
        self.down, prev = nn.ModuleList(), w
        for c_ in ch:
            self.down.append(nn.ModuleList([ResBlock(prev, c_, td), ResBlock(c_, c_, td)])); prev = c_
        self.mid = nn.ModuleList([ResBlock(prev, prev, td), ResBlock(prev, prev, td)])
        self.up = nn.ModuleList()
        for c_ in reversed(ch):
            self.up.append(nn.ModuleList([ResBlock(prev + c_, c_, td), ResBlock(c_, c_, td)])); prev = c_
        self.out = nn.Sequential(nn.GroupNorm(8, prev), nn.SiLU(), nn.Conv2d(prev, c, 3, padding=1))

    def forward(self, x, t):
        te = self.temb(t); h = self.inp(x); skips = []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, te), te); skips.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        for b in self.mid:
            h = b(h, te)
        for i, (b1, b2) in enumerate(self.up):
            sk = skips.pop()
            if h.shape[-1] != sk.shape[-1]:
                h = F.interpolate(h, size=sk.shape[-2:], mode='nearest')
            h = b2(b1(torch.cat([h, sk], 1), te), te)
        return self.out(h)


# ------------------------------------------------------------------------------------------------ diffusion
def alpha_bar(t):                                               # cosine schedule, t in [0, 1]
    return torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2


def to_x(a, u):
    return torch.stack([(a - 7.5) / 4.5, u / STD], 1)


def from_x(x):
    return 7.5 + 4.5 * x[:, 0].clamp(-1, 1), x[:, 1] * STD


def load_split(split):
    import h5py
    with h5py.File(H5) as h:
        return {k: torch.as_tensor(h[f'{split}/{k}'][:]) for k in ('a', 'u', 'f', 'g_top')}


def train(seed, iters, bs, lr, dev):
    torch.manual_seed(seed)
    d = load_split('train'); X = to_x(d['a'], d['u'])
    net = DiffUNet().to(dev); ema = DiffUNet().to(dev); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    out = OUT / f'diffusion_s{seed}'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(1, iters + 1):
        x0 = X[torch.randint(0, len(X), (bs,))].to(dev)
        t = torch.rand(bs, device=dev) * 0.999 + 1e-3
        ab = alpha_bar(t).view(-1, 1, 1, 1); eps = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        loss = F.mse_loss(net(xt, t), eps)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        for g in opt.param_groups:
            g['lr'] = lr * min(1.0, it / 1000)
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.mul_(0.999).add_(p, alpha=0.001)
        if it % 2000 == 0 or it == iters:
            print(f'diffusion s{seed} it{it} loss={loss.item():.5f} ({time.time()-t0:.0f}s)', flush=True)
            torch.save(ema.state_dict(), out / 'ema.pt')


def pde_residual(a, u, f, g):
    h = 1.0 / N
    A = apply_A(u.double(), a.double(), h); b = rhs(a.double(), f.double(), {'top': g.double()}, h)
    return ((A - b) ** 2).flatten(1).sum(1) / (b ** 2).flatten(1).sum(1)


def sample(net, s, keep, sigma, f, g, w_obs, w_pde, steps=200, dev='cuda', gen=None):
    """DPS with DDIM (η = 1) steps. s, sigma in normalised units (÷STD); f (B,N,N), g (B,N) physical."""
    B = len(s); pos = torch.as_tensor(P.TASKS[TASK]['pos'], device=dev); pr, pc = pos[:, 0], pos[:, 1]
    tau = sigma.clamp_min(0.02).view(-1, 1)
    x = torch.randn(B, 2, N, N, device=dev, generator=gen)
    ts = torch.linspace(1.0, 1e-3, steps + 1, device=dev)
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        ab, abn = alpha_bar(t).clamp_min(1e-3), alpha_bar(tn).clamp_min(1e-3)   # t=1 gives ab=0 -> inf
        x = x.detach().requires_grad_(True)
        eps = net(x, t.expand(B))
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        a0, u0 = from_x(x0)
        lo = (keep * (s - u0[:, pr, pc] / STD) ** 2 / tau ** 2).sum(1) / keep.sum(1)
        # DPS (Chung et al. 2023): step along the gradient of the residual NORM, not its square
        L = w_obs * (lo + 1e-12).sqrt().sum()
        if w_pde > 0:
            L = L + w_pde * (pde_residual(a0, u0, f, g).float() + 1e-12).sqrt().sum()
        grad = torch.nan_to_num(torch.autograd.grad(L, x)[0])
        with torch.no_grad():
            sig = ((1 - abn) / (1 - ab) * (1 - ab / abn)).clamp_min(0).sqrt()
            dir_ = (1 - abn - sig ** 2).clamp_min(0).sqrt() * eps
            x = abn.sqrt() * x0.clamp(-1.5, 3) + dir_ + sig * torch.randn(x.shape, device=dev, generator=gen)
            x = x - grad                                         # DPS step (step size absorbed in the weights)
    return from_x(x0.detach())


@torch.no_grad()
def _draw(ds, i0, b, cname, mode, v, bi, dev):
    s = ds.observe[i0:i0 + b].to(dev)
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
    return s, keep, sig


def load_ema(seed, dev):
    net = DiffUNet().to(dev); net.load_state_dict(torch.load(OUT / f'diffusion_s{seed}' / 'ema.pt', map_location=dev))
    return net.eval().requires_grad_(False)


def tune(seed, dev, n=32, steps=200):
    """Grid over guidance weights on VALIDATION (training conditions), clean + 20 % missing."""
    net = load_ema(seed, dev); t = P.TASKS[TASK]
    ds = P.DarcyOODDataset(t['val_index'][:n]); best = None; log = []
    for w_obs in (1.0, 2.0, 3.0):
        for w_pde in (0.0, 0.03, 0.1, 0.3):
            errs = []
            for cname, mode, v in (('clean', 'none', 0), ('drop 0.2', 'rand', 0.2)):
                for bi, i in enumerate(range(0, n, 16)):
                    b = min(16, n - i); s, keep, sig = _draw(ds, i, b, cname, mode, v, bi, dev)
                    gen = torch.Generator(device=dev).manual_seed(bi)
                    _, u = sample(net, s, keep, sig, ds.f[i:i + b].to(dev), ds.g_top[i:i + b].to(dev), w_obs, w_pde, steps, dev, gen)
                    errs.append((u - ds.data[i:i + b, 0].to(dev) * STD).abs().mean().item())
            e = float(np.mean(errs)); log.append({'w_obs': w_obs, 'w_pde': w_pde, 'val_mae': e})
            print('tune', w_obs, w_pde, e, flush=True)
            if best is None or e < best[0]:
                best = (e, w_obs, w_pde)
    (OUT / f'diffusion_s{seed}' / 'tune.json').write_text(json.dumps({'best': best, 'grid': log}, indent=2))
    return best


def evaluate(seed, dev, n=200, steps=200):
    net = load_ema(seed, dev); t = P.TASKS[TASK]
    _, w_obs, w_pde = json.loads((OUT / f'diffusion_s{seed}' / 'tune.json').read_text())['best']
    res = {}
    for split in ('test', 'ood_forcing', 'ood_bc'):
        ds = P.DarcyOODDataset(t[f'{split}_index'][:n]); T = ds.data[:, 0].double()
        levels = torch.quantile(T.flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        conds = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[TASK]['sig_test']] + \
            list(P.SPEC[TASK]['drops'])
        for cname, mode, v in conds:
            preds = []
            for bi, i in enumerate(range(0, n, 16)):
                b = min(16, n - i); s, keep, sig = _draw(ds, i, b, cname, mode, v, bi, dev)
                gen = torch.Generator(device=dev).manual_seed(10_000 * seed + bi)
                _, u = sample(net, s, keep, sig, ds.f[i:i + b].to(dev), ds.g_top[i:i + b].to(dev), w_obs, w_pde, steps, dev, gen)
                preds.append((u / STD).cpu())
            Pk = torch.cat(preds).double()
            disp = contour_displacement(Pk, T, levels)
            row = {'mae': float((Pk - T).abs().mean() * STD), 'contour_disp_px': float(np.nanmean(disp)),
                   **P.law_metrics(TASK, Pk.float().unsqueeze(1))}
            res.setdefault(split, {})[cname] = row
            print(split, cname, json.dumps({k: round(x, 6) for k, x in row.items()}), flush=True)
    (OUT / f'diffusion_s{seed}' / 'eval.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'tune', 'eval', 'smoke', 'all'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=60000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--steps', type=int, default=200)
    args = ap.parse_args(); dev = torch.device('cuda')
    if args.mode == 'smoke':
        train(args.seed, 20, 4, args.lr, dev)
        net = load_ema(args.seed, dev); ds = P.DarcyOODDataset(P.TASKS[TASK]['val_index'][:4])
        s, keep, sig = _draw(ds, 0, 4, 'clean', 'none', 0, 0, dev)
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        a, u = sample(net, s, keep, sig, ds.f[:4].to(dev), ds.g_top[:4].to(dev), 1.0, 30.0, 5, dev)
        print('smoke sample ok', tuple(u.shape), 's/step', round((time.time() - t0) / 5, 3),
              'peak GB', torch.cuda.max_memory_allocated() / 1e9)
        return
    if args.mode in ('train', 'all'):
        train(args.seed, args.iters, args.bs, args.lr, dev)
    if args.mode in ('tune', 'all'):
        tune(args.seed, dev, steps=args.steps)
    if args.mode in ('eval', 'all'):
        evaluate(args.seed, dev, steps=args.steps)


if __name__ == '__main__':
    main()
