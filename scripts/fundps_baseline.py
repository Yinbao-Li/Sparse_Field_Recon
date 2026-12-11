#!/usr/bin/env python3
"""FunDPS baseline (Yao, Mammadov et al., NeurIPS 2025; github.com/neuraloperator/FunDPS) on our Darcy protocol.

Uses the official FunDPS network (EDMPrecond + SongUNO neural operator, Darcy training config: cbase 64,
cres [1,2,4,4], 4 blocks, attention at 8, fmult 0.5, rank 0.1, dropout 0.13), the official EDM loss with GRF/RBF
noise sampler (scale 0.05), training at 64x64 and sampling at 128x128 (function-space), and the official guided
Heun sampler (sigma 80 -> 0.002, rho 7; observation guidance coefficient 1 for sigma > 1 else sigma, PDE guidance
0 for sigma > 1 else sigma; gradient taken w.r.t. x_t through the denoiser). Adaptations to our benchmark: the
joint field is (a, u) of our Darcy data; observations are OUR 25 pressure sensors with the same corruption draws
as every other method; the PDE-guidance residual uses the TRUE known forcing f and boundary pressure g of each
sample (our finite-volume operator), so the baseline is told the unseen condition. Guidance weights tuned on
validation (training conditions).

  PYTHONPATH=third_party/pylib python3 scripts/fundps_baseline.py train|tune|eval --seed 0
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FUN = fundps_root()
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import diffusion_baseline as D  # noqa: E402  (our data split, corruption draws, PDE residual, metrics)
sys.argv = _argv
sys.path.insert(0, str(FUN))
from training.loss import EDMLossWithSampler  # noqa: E402
from training.networks import EDMPrecond  # noqa: E402
from training.noise_samplers import RBFKernel  # noqa: E402

P, STD, TASK, N = D.P, D.STD, D.TASK, D.N
OUT = D.OUT
A_MU, A_SD = 7.5, 4.5
CONDS_EVAL = ('clean', 'drop 0.2', 'drop 0.3', 'region 0.2', 'noise 0.03')


def build(res):
    return EDMPrecond(img_resolution=res, img_channels=2, model_type='SongUNO', embedding_type='positional',
                      encoder_type='standard', decoder_type='standard', channel_mult_noise=1, resample_filter=[1, 1],
                      model_channels=64, channel_mult=[1, 2, 4, 4], cond=False, attn_resolutions=[8], num_blocks=4,
                      fmult=0.5, rank=0.1, dropout=0.13, use_fp16=False)


class Norm:
    """z-score per channel, scaled to the EDM data std 0.5."""

    def __init__(self, U):
        self.u_mu, self.u_sd = float(U.mean()), float(U.std())

    def fwd(self, a, u):
        return torch.stack([(a - A_MU) / A_SD, (u - self.u_mu) / self.u_sd], 1) * 0.5

    def inv(self, x):
        return A_MU + A_SD * 2 * x[:, 0], self.u_mu + self.u_sd * 2 * x[:, 1]


TRAIN_MB = int(__import__('os').environ.get('FUNDPS_TRAIN_MB', 8))


def train(seed, iters, bs, lr, dev):
    torch.manual_seed(seed)
    d = D.load_split('train')
    norm = Norm(d['u'])
    X = norm.fwd(d['a'], d['u'])
    X = F.interpolate(X, size=(64, 64), mode='bilinear', align_corners=False)         # official: train at 64
    net = build(64).to(dev); ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = EDMLossWithSampler(sampler=RBFKernel(2, 64, 64, scale=0.05, device=dev))
    out = OUT / f'fundps_s{seed}'; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(1, iters + 1):
        x = X[torch.randint(0, len(X), (bs,))].to(dev)
        for g in opt.param_groups:
            g['lr'] = lr * min(1.0, it / 2000)
        opt.zero_grad()
        acc = max(1, bs // TRAIN_MB)  # gradient accumulation: same batch and same mean loss, less GPU memory
        for xc in x.chunk(acc):
            loss = loss_fn(net, xc).mean() * len(xc) / len(x)
            loss.backward()
        loss = loss * len(x) / len(xc)
        for p in net.parameters():
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=1e5, neginf=-1e5, out=p.grad)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - 0.999)
        if it % 1000 == 0 or it == iters:
            print(f'fundps s{seed} it{it} loss={loss.item():.4f} ({time.time() - t0:.0f}s)', flush=True)
            torch.save({'ema': ema.state_dict(), 'u_mu': norm.u_mu, 'u_sd': norm.u_sd}, out / 'ema.pt')


def load(seed, dev):
    ck = torch.load(OUT / f'fundps_s{seed}' / 'ema.pt', map_location=dev)
    net = build(64).to(dev).eval().requires_grad_(False)
    net.load_state_dict(ck['ema'])
    norm = Norm(torch.zeros(2)); norm.u_mu, norm.u_sd = ck['u_mu'], ck['u_sd']
    return net, norm


_RBF = {}


def sample(net, norm, s, keep, sig, f, g, w_obs, w_pde, steps, dev, gen_seed):
    """Official FunDPS guided Heun sampler at 128x128; s, sig normalised by STD (our units)."""
    B = len(s)
    if 'k' not in _RBF:
        _RBF['k'] = RBFKernel(2, N, N, scale=0.05, device=dev)
    torch.manual_seed(gen_seed)
    pos = torch.as_tensor(P.TASKS[TASK]['pos'], device=dev); pr, pc = pos[:, 0], pos[:, 1]
    smin, smax, rho = 0.002, 80.0, 7.0
    i_ = torch.arange(steps, dtype=torch.float64, device=dev)
    ts = (smax ** (1 / rho) + i_ / (steps - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    ts = torch.cat([ts, torch.zeros_like(ts[:1])])
    x_next = _RBF['k'].sample(B).to(torch.float64) * ts[0]
    n_obs = keep.sum(1).clamp_min(1)
    for i, (tc, tn) in enumerate(zip(ts[:-1], ts[1:])):
        x_cur = x_next.detach().clone().requires_grad_(True)
        x_N = net(x_cur, tc).to(torch.float64)
        d_cur = (x_cur - x_N) / tc
        x_next = x_cur + (tn - tc) * d_cur
        if i < steps - 1:
            with torch.no_grad():  # the guidance gradient flows only through x_N; no graph needed here (same result)
                x_N2 = net(x_next.detach(), tn).to(torch.float64)
            x_next = x_next.detach()
            x_next = x_cur + (tn - tc) * (0.5 * d_cur + 0.5 * (x_next - x_N2) / tn)
            a0, u0 = norm.inv(x_N)
            # sparse observation loss in the normalised space of the u channel (official: normalize=True, mse)
            r = ((u0[:, pr, pc] - s * STD) / (norm.u_sd * 2)) * keep
            L = w_obs * (1.0 if tc > 1 else float(tc)) * ((r ** 2).sum(1) / n_obs).sum()
            if w_pde > 0 and tc <= 1:
                L = L + w_pde * float(tc) * D.pde_residual(a0.clamp(min=1e-3), u0, f, g).sum()
            grad = torch.nan_to_num(torch.autograd.grad(L, x_cur)[0])
            x_next = x_next - grad
        x_next = x_next.detach()
    a, u = norm.inv(x_next)
    return a.float(), u.float()


MB = int(__import__('os').environ.get('FUNDPS_MB', 2))  # sampling micro-batch (GPU memory); corruption draws unchanged


def sample_mb(net, norm, s, keep, sig, f, g, w_obs, w_pde, steps, dev, gen_seed):
    outs = [sample(net, norm, s[j:j + MB], keep[j:j + MB], sig[j:j + MB], f[j:j + MB], g[j:j + MB], w_obs, w_pde, steps,
                   dev, gen_seed * 100 + j) for j in range(0, len(s), MB)]
    return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])


def run_split(net, norm, ds, n, conds, w_obs, w_pde, steps, dev, seed):
    preds = {}
    for cname, mode, v in conds:
        lst = []
        for bi, i in enumerate(range(0, n, 16)):
            b = min(16, n - i)
            s, keep, sig = D._draw(ds, i, b, cname, mode, v, bi, dev)
            _, u = sample_mb(net, norm, s, keep, sig, ds.f[i:i + b].to(dev), ds.g_top[i:i + b].to(dev), w_obs, w_pde,
                          steps, dev, 10_000 * seed + bi)
            lst.append((u / STD).cpu())
        preds[cname] = torch.cat(lst).double()
    return preds


def all_conds():
    c = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[TASK]['sig_test']] + list(P.SPEC[TASK]['drops'])
    return [x for x in c if x[0] in CONDS_EVAL]


def tune(seed, dev, steps, n=32):
    net, norm = load(seed, dev)
    ds = P.DarcyOODDataset(P.TASKS[TASK]['val_index'][:n]); T = ds.data[:, 0].double()
    log, best = [], None
    for w_obs in (1e3, 1e4, 5e4, 2e5):
        for w_pde in (0.0, 1.0, 10.0):
            pr = run_split(net, norm, ds, n, [('clean', 'none', 0), ('drop 0.2', 'rand', 0.2)], w_obs, w_pde, steps, dev, seed)
            e = float(np.mean([(p - T).abs().mean().item() * STD for p in pr.values()]))
            log.append({'w_obs': w_obs, 'w_pde': w_pde, 'val_mae': e}); print(log[-1], flush=True)
            if best is None or e < best[0]:
                best = (e, w_obs, w_pde)
    (OUT / f'fundps_s{seed}' / 'tune.json').write_text(json.dumps({'scan': log, 'best': best, 'steps': steps}, indent=1))


def evaluate(seed, dev, steps, n=100):
    net, norm = load(seed, dev)
    _, w_obs, w_pde = json.loads((OUT / f'fundps_s{seed}' / 'tune.json').read_text())['best']
    res = {}
    for split in ('test', 'ood_forcing', 'ood_bc'):
        ds = P.DarcyOODDataset(P.TASKS[TASK][f'{split}_index'][:n]); T = ds.data[:, 0].double()
        levels = torch.quantile(T.flatten(1), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        pr = run_split(net, norm, ds, n, all_conds(), w_obs, w_pde, steps, dev, seed)
        for cname, Pk in pr.items():
            disp = D.contour_displacement(Pk, T, levels)
            row = {'mae': float((Pk - T).abs().mean() * STD), 'contour_disp_px': float(np.nanmean(disp)),
                   **P.law_metrics(TASK, Pk.float().unsqueeze(1))}
            res.setdefault(split, {})[cname] = row
            print(split, cname, json.dumps({k: round(x, 6) for k, x in row.items()}), flush=True)
        (OUT / f'fundps_s{seed}' / 'eval.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'tune', 'eval', 'smoke'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=60000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--steps', type=int, default=500)
    a = ap.parse_args(); dev = torch.device('cuda')
    if a.mode == 'smoke':
        train(99, 20, 4, a.lr, dev)
        net, norm = load(99, dev)
        ds = P.DarcyOODDataset(P.TASKS[TASK]['val_index'][:4])
        s, keep, sig = D._draw(ds, 0, 4, 'clean', 'none', 0, 0, dev)
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        _, u = sample_mb(net, norm, s, keep, sig, ds.f[:4].to(dev), ds.g_top[:4].to(dev), 5e4, 1.0, 5, dev, 0)
        print('smoke ok', tuple(u.shape), 's/step', round((time.time() - t0) / 5, 3), 'peak GB', torch.cuda.max_memory_allocated() / 1e9)
    else:
        {'train': lambda: train(a.seed, a.iters, a.bs, a.lr, dev), 'tune': lambda: tune(a.seed, dev, a.steps),
         'eval': lambda: evaluate(a.seed, dev, a.steps)}[a.mode]()
