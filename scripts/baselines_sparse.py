#!/usr/bin/env python3
"""Modern sparse-sensor reconstruction baselines, trained under the SAME corruption as PhysGeo (fair).

  voronoi   Voronoi-tessellation CNN (Fukami et al., Nat. Mach. Intell. 2021): input = Voronoi field of the WORKING
            sensors + sensor mask (+ known-condition channels: Darcy forcing f and top-wall pressure g; TFR-HSS
            heat-sink mask), 8 conv layers, 48 filters, 7×7 kernels. Condition channels make it a
            condition-aware baseline: it is told the unseen condition at test time but was trained on one.
  senseiver Senseiver (Santos et al., Nat. Mach. Intell. 2023), Perceiver-IO style: sensor tokens = value embedding
            + Fourier features of the position, cross-attention into a latent array, self-attention, decoder queries
            at every grid point; missing sensors are dropped via the attention mask.
Both handle any subset of working sensors natively. Eval uses the same conditions and random draws as
scripts/physgeo_fluid.py evaluate (comparable rows).

  python scripts/baselines_sparse.py train --task darcyood --model voronoi --seed 0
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
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import physgeo_fluid as P  # noqa: E402
from contour_metrics import contour_displacement  # noqa: E402
sys.argv = _argv
from sparse_field_recon.models.sst_robust import region_keep  # noqa: E402

SPLIT_IDX = {'darcyood': ('test', 'ood_forcing', 'ood_bc'), 'tfrhss': ('test', 'ood'), 'ns': ('test',)}


def conditions(task, ds, idx, split, dev):
    """Known-condition channels (B, C, H, W) or None."""
    if task == 'darcyood':
        f = ds.f[idx].to(dev) - 1.0
        g = ds.g_top[idx].to(dev) / P.TASKS[task]['std']
        H = f.shape[-1]
        gimg = torch.zeros_like(f); gimg[:, 0, :] = g                       # boundary pressure on the top row
        return torch.stack([f, gimg], 1)
    if task == 'tfrhss':
        meta = json.loads((P.TFR_DIR / 'meta.json').read_text())
        cells = meta['sink_left_cells'] if split == 'ood' else meta['sink_top_cells']
        m = torch.zeros(200 * 200, device=dev); m[cells] = 1.0
        return m.view(1, 1, 200, 200).expand(len(idx), -1, -1, -1)
    return None


def n_cond(task):
    return {'darcyood': 2, 'tfrhss': 1}.get(task, 0)


class VoronoiCNN(nn.Module):
    def __init__(self, pos, h, w, c_extra=0, filters=48, layers=8, k=7):
        super().__init__()
        pos = torch.as_tensor(pos).float()
        yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing='ij')
        d = (yy[None] - pos[:, 0, None, None]) ** 2 + (xx[None] - pos[:, 1, None, None]) ** 2   # (K, H, W)
        self.register_buffer('dist', d)
        p = torch.zeros(len(pos), h, w); p[torch.arange(len(pos)), pos[:, 0].long(), pos[:, 1].long()] = 1
        self.register_buffer('pmask', p)
        mods, c = [], 2 + c_extra
        for i in range(layers - 1):
            mods += [nn.Conv2d(c, filters, k, padding=k // 2), nn.ReLU()]; c = filters
        mods += [nn.Conv2d(c, 1, k, padding=k // 2)]
        self.net = nn.Sequential(*mods)

    def forward(self, s, keep, cond=None):
        d = self.dist.unsqueeze(0) + (1 - keep)[:, :, None, None] * 1e12         # missing sensors never nearest
        nn_idx = d.argmin(1)                                                    # (B, H, W)
        vor = torch.gather(s, 1, nn_idx.flatten(1)).view_as(nn_idx).float()
        mask = (self.pmask.unsqueeze(0) * keep[:, :, None, None]).sum(1)
        x = [vor.unsqueeze(1), mask.unsqueeze(1)] + ([cond] if cond is not None else [])
        return self.net(torch.cat(x, 1))


def fourier(xy, n_freq=16, max_freq=None):
    """max_freq None: octave frequencies 2^k π (original); else Perceiver-IO linear bands 1..max_freq/2 (≤ grid Nyquist)."""
    if max_freq is None:
        f = 2.0 ** torch.arange(n_freq, device=xy.device).float() * math.pi
    else:
        f = torch.linspace(1.0, max_freq / 2.0, n_freq, device=xy.device) * math.pi
    a = xy.unsqueeze(-1) * f                                                    # (..., 2, n_freq)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)                        # (..., 4 n_freq)


class Senseiver(nn.Module):
    def __init__(self, pos, h, w, d=128, latents=128, heads=4, depth=4, n_freq=16, chunk=8192, nyquist=False, dropout=0.0):
        super().__init__()
        pos = torch.as_tensor(pos).float()
        mf = max(h, w) if nyquist else None
        self.register_buffer('spos', fourier(torch.stack([pos[:, 0] / (h - 1), pos[:, 1] / (w - 1)], -1), n_freq, mf))
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing='ij')
        self.register_buffer('qpos', fourier(torch.stack([yy, xx], -1).view(-1, 2), n_freq, mf))
        self.h, self.w, self.chunk = h, w, chunk
        pe = 4 * n_freq
        self.tok = nn.Linear(1 + pe, d)
        self.lat = nn.Parameter(torch.randn(latents, d) * 0.02)
        self.enc = nn.MultiheadAttention(d, heads, batch_first=True)
        self.enc_ln = nn.LayerNorm(d)
        self.proc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout, batch_first=True, norm_first=True), depth)
        self.q = nn.Linear(pe, d)
        self.dec = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, s, keep, cond=None):
        B = len(s)
        tok = self.tok(torch.cat([s.unsqueeze(-1), self.spos.expand(B, -1, -1)], -1))
        z = self.lat.expand(B, -1, -1)
        z = z + self.enc(self.enc_ln(z), tok, tok, key_padding_mask=keep < 0.5)[0]
        z = self.proc(z)
        outs = []
        for i in range(0, self.qpos.shape[0], self.chunk):
            q = self.q(self.qpos[i:i + self.chunk]).expand(B, -1, -1)
            outs.append(self.out(q + self.dec(q, z, z)[0]))
        return torch.cat(outs, 1).view(B, 1, self.h, self.w)


def build(model, task):
    t = P.TASKS[task]; h, w = t['out_size']
    if model == 'voronoi':
        return VoronoiCNN(P.SPEC[task]['pos'], h, w, c_extra=n_cond(task))
    if model == 'senseiver2':                        # tuned: same architecture, trained at lr 1e-4 (see notes)
        return Senseiver(P.SPEC[task]['pos'], h, w)
    if model == 'senseiver3':                        # tuned + Nyquist-limited Fourier bands
        return Senseiver(P.SPEC[task]['pos'], h, w, n_freq=32, nyquist=True)
    return Senseiver(P.SPEC[task]['pos'], h, w)


def train(task, model, seed, iters, bs, lr, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    t = P.TASKS[task]
    tr = P.SPEC[task]['ds'](t['train_index'], t['mean'], t['std'])
    va = P.SPEC[task]['ds'](t['val_index'][:160], t['mean'], t['std'])
    m = build(model, task).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    out = P.RUNS / task / f'base_{model}_s{seed}'; out.mkdir(parents=True, exist_ok=True)
    smax = P.SPEC[task]['sigma_max']
    best, t0, log = 1e9, time.time(), []
    for it in range(1, iters + 1):
        idx = torch.randint(0, len(tr), (bs,))
        s, y = tr.observe[idx].to(dev).float(), tr.data[idx].to(dev).float()
        sn, keep, _ = P.corrupt(task, s, smax)
        loss = F.l1_loss(m(sn, keep, conditions(task, tr, idx, 'train', dev)), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if it % 1000 == 0 or it == iters:
            m.eval()
            with torch.no_grad():
                g = torch.Generator().manual_seed(7); e = []
                for i in range(0, len(va), 16):
                    idx = torch.arange(i, min(i + 16, len(va)))
                    s, y = va.observe[idx].to(dev).float(), va.data[idx].to(dev).float()
                    keep = (torch.rand(s.shape, generator=g) >= 0.2).float().to(dev); keep[keep.sum(1) == 0, 0] = 1
                    e.append(0.5 * (F.l1_loss(m(s, torch.ones_like(s), conditions(task, va, idx, 'val', dev)), y).item()
                                    + F.l1_loss(m(s, keep, conditions(task, va, idx, 'val', dev)), y).item()))
            v = float(np.mean(e)); m.train()
            log.append({'it': it, 'loss': loss.item(), 'val': v})
            print(f'{task} {model} s{seed} it{it} loss={loss.item():.5f} val={v:.5f} ({time.time()-t0:.0f}s)', flush=True)
            if v < best:
                best = v; torch.save(m.state_dict(), out / 'best.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))


@torch.no_grad()
def evaluate(task, model, seed, dev, n=200):
    t = P.TASKS[task]
    m = build(model, task).to(dev)
    m.load_state_dict(torch.load(P.RUNS / task / f'base_{model}_s{seed}' / 'best.pt', map_location=dev)); m.eval()
    k = len(P.SPEC[task]['pos'])
    res = {}
    for split in SPLIT_IDX[task]:
        ds = P.SPEC[task]['ds'](t[f'{split}_index'][:n], t['mean'], t['std'])
        S, T = ds.observe[:n].float(), ds.data[:n].float()
        levels = torch.quantile(T[:, 0].flatten(1).double(), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
        conds = [('clean', 'none', 0)] + [(f'noise {v}', 'noise', v) for v in P.SPEC[task]['sig_test']] + list(P.SPEC[task]['drops'])
        for cname, mode, v in conds:
            preds = []
            for bi, i in enumerate(range(0, n, 16)):
                idx = torch.arange(i, min(i + 16, n))
                s = S[idx].to(dev); b = len(s)
                g = torch.Generator().manual_seed(1000 + bi)
                keep = torch.ones_like(s)
                if mode == 'noise':
                    s = s + (torch.randn(s.shape, generator=g) * v).to(dev)
                elif mode == 'rand':
                    keep = (torch.rand(s.shape, generator=g) >= v).float().to(dev)
                elif mode == 'region':
                    keep = region_keep(P.SPEC[task]['pos'], torch.full((b,), int(round(v * k)), device=dev),
                                       torch.randint(0, k, (b,), generator=g).to(dev))
                keep[keep.sum(1) == 0, 0] = 1.0
                preds.append(m(s, keep, conditions(task, ds, idx, split, dev)).cpu())
            Pr = torch.cat(preds)
            disp = contour_displacement(Pr[:, 0].double(), T[:, 0].double(), levels)
            row = {'mae': float((Pr - T).abs().mean() * t['std']), 'contour_disp_px': float(np.nanmean(disp)),
                   **P.law_metrics(task, Pr)}
            res.setdefault(split, {})[cname] = row
            print(task, model, split, cname, json.dumps({k_: round(v_, 6) for k_, v_ in row.items()}), flush=True)
    (P.RUNS / task / f'base_{model}_s{seed}' / 'eval.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval', 'smoke'])
    ap.add_argument('--task', choices=['darcyood', 'tfrhss', 'ns'], required=True)
    ap.add_argument('--model', choices=['voronoi', 'senseiver', 'senseiver2', 'senseiver3'], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=15000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args()
    dev = torch.device('cuda')
    if args.mode == 'smoke':
        t = P.TASKS[args.task]
        va = P.SPEC[args.task]['ds'](t['val_index'][:args.bs], t['mean'], t['std'])
        m = build(args.model, args.task).to(dev)
        s, y = va.observe.to(dev).float(), va.data.to(dev).float()
        sn, keep, _ = P.corrupt(args.task, s, P.SPEC[args.task]['sigma_max'])
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        loss = F.l1_loss(m(sn, keep, conditions(args.task, va, torch.arange(len(s)), 'val', dev)), y); loss.backward()
        torch.cuda.synchronize()
        print(args.task, args.model, 'params', sum(p.numel() for p in m.parameters()), 'loss', loss.item(),
              'step s', round(time.time() - t0, 3), 'peak GB', round(torch.cuda.max_memory_allocated() / 1e9, 2))
        return
    if args.mode == 'train':
        train(args.task, args.model, args.seed, args.iters, args.bs, args.lr, dev)
    evaluate(args.task, args.model, args.seed, dev)


if __name__ == '__main__':
    main()
