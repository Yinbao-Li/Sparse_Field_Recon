#!/usr/bin/env python3
"""Darcy flow with known forcing/boundary conditions, including unseen conditions (own GPU FV solver).

    −∇·(a ∇u) = f  on [0,1]², u = g on the walls,  128 × 128 cells
Permeability as in the FNO Darcy benchmark: a = 12 where ψ ≥ 0, 3 otherwise, ψ ~ GRF N(0, (−Δ + τ²)^{−α}),
α = 2, τ = 3. Splits (permeability drawn from the same law in every split):
  train 4000 / val 500 / test 500   f = 1, g = 0                                  (as the benchmark)
  ood_forcing 500                   f = 1 + 4 exp(−|x − x0|² / (2·0.08²)), x0 ~ U[0.25, 0.75]²  (injection well)
  ood_bc 500                        f = 1, g_top(x) = A sin(π x), A ~ U(0.004, 0.012)            (raised top wall)
Forcing and boundary values are stored (they are the KNOWN conditions); permeability is stored for analysis only
and is never given to any model.
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_field_recon.physics.darcy_solver import solve  # noqa: E402

OUT = data_file('darcy_ood')
N = 128


def grf(b, gen, dev, alpha=2.0, tau=3.0):
    k = torch.fft.fftfreq(N, d=1.0 / N, device=dev)
    kx, ky = torch.meshgrid(k, k, indexing='ij')
    sig = tau ** (0.5 * (2 * alpha - 2))
    coef = N ** 2 * math.sqrt(2.0) * sig * ((4 * math.pi ** 2) * (kx ** 2 + ky ** 2) + tau ** 2) ** (-alpha / 2.0)
    coef[0, 0] = 0.0
    xi = torch.randn(b, N, N, 2, device=dev, generator=gen)
    return torch.fft.ifft2(coef * torch.complex(xi[..., 0], xi[..., 1])).real


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--contrast', type=float, default=4.0, help='a_hi / a_lo; geometric mean fixed at 6 (4 -> 3/12)')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--prior', choices=['binary', 'gauss'], default='binary')
    ap.add_argument('--s', type=float, default=0.05, help='gauss: a = 6 (1 + s g), g unit-variance GRF')
    args = ap.parse_args()
    out = Path(args.out)
    a_hi, a_lo = 6.0 * math.sqrt(args.contrast), 6.0 / math.sqrt(args.contrast)
    if args.prior == 'gauss':
        a_hi, a_lo = 6.0 * (1 + 6 * args.s), 6.0 * (1 - 6 * args.s)    # +-6 sd: bounds for the model's parametrisation
    g_sd = float(grf(400, torch.Generator(device='cuda').manual_seed(1), torch.device('cuda')).std())
    dev = torch.device('cuda')
    gen = torch.Generator(device=dev).manual_seed(2026)
    out.mkdir(parents=True, exist_ok=True)
    x = (torch.arange(N, device=dev, dtype=torch.float64) + 0.5) / N
    Y, X = torch.meshgrid(x, x, indexing='ij')                       # row = y (top row 0), col = x
    sizes = {'train': 4000, 'val': 500, 'test': 500, 'ood_forcing': 500, 'ood_bc': 500}
    with h5py.File(out / 'darcy_ood.h5', 'w') as hf:
        for split, n in sizes.items():
            A, U, Fs, G = [], [], [], []
            for i in range(0, n, 100):
                b = min(100, n - i)
                if args.prior == 'gauss':
                    a = (6.0 * (1 + args.s * grf(b, gen, dev) / g_sd)).double()
                else:
                    a = torch.where(grf(b, gen, dev) >= 0, a_hi, a_lo).double()
                f = torch.ones(b, N, N, device=dev, dtype=torch.float64)
                gtop = torch.zeros(b, N, device=dev, dtype=torch.float64)
                if split == 'ood_forcing':
                    x0 = 0.25 + 0.5 * torch.rand(b, 2, device=dev, generator=gen, dtype=torch.float64)
                    r2 = (X - x0[:, 0, None, None]) ** 2 + (Y - x0[:, 1, None, None]) ** 2
                    f = f + 4 * torch.exp(-r2 / (2 * 0.08 ** 2))
                if split == 'ood_bc':
                    amp = 0.004 + 0.008 * torch.rand(b, 1, device=dev, generator=gen, dtype=torch.float64)
                    gtop = amp * torch.sin(math.pi * x).view(1, -1)
                u = solve(a, f, {'top': gtop})
                A.append(a.float().cpu()); U.append(u.float().cpu()); Fs.append(f.float().cpu()); G.append(gtop.float().cpu())
            U = torch.cat(U)
            hf[f'{split}/u'] = U.numpy(); hf[f'{split}/a'] = torch.cat(A).numpy()
            hf[f'{split}/f'] = torch.cat(Fs).numpy(); hf[f'{split}/g_top'] = torch.cat(G).numpy()
            print(split, tuple(U.shape), 'u max mean %.5f std %.5f' % (U.amax((1, 2)).mean(), U.std()), flush=True)
    g = [21, 42, 63, 84, 105]
    meta = {'file': 'darcy_ood.h5', 'sizes': sizes, 'sensor_positions': [[r, c] for r in g for c in g],
            'std': 0.01, 'mean': 0.0, 'N': N, 'a_lo': a_lo, 'a_hi': a_hi, 'contrast': args.contrast, 'prior': args.prior, 's': args.s}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
