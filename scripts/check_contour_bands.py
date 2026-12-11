#!/usr/bin/env python3
"""Do consecutive contours obey physical relations, and do current models respect them? (Heat)

For each test field T (K) and levels c_k = GT quantiles q ∈ {0.1, …, 0.9}:
  flux   Φ(c)  = Σ over 4-neighbour pairs (i,j) with T_i > c ≥ T_j of (T_i − T_j)
                 = heat leaving the region {T > c} across its contour (grid units, κ const).
                 Discrete divergence theorem: Φ(c) = Σ_{T_i > c} r_i, r = −Δ_h T (walls insulated).
  band   S_k   = Φ(c_k) − Φ(c_{k+1})  = heat produced between consecutive contours (≥ 0 if sources ≥ 0)
  width  via contour displacement: mean distance (px) between predicted and true contour at c_k
         (symmetric Chamfer over contour pixels, exact distance transform).

Checks:
  A  identity Φ(c) = enclosed source (sanity, must hold to round-off)
  B  physics on GT: Φ ≥ 0 and non-increasing in c (S_k ≥ 0); share of source-free bands
  C  conditioning: relative change of Φ / S_k vs pointwise source r under small smooth field
     perturbations (RMS 0.01 and 0.05 K)
  D  models: relative flux error, band-source error, monotonicity violations, contour displacement
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import eval_physgeo_full as E  # noqa: E402
sys.argv = _argv

QS = torch.linspace(0.1, 0.9, 9)
N = 200


def flux_and_source(T, levels):
    """T (B,H,W) K; levels (B,L). Returns Φ (B,L) via edge sums and via enclosed source."""
    out_e, out_s = [], []
    up = F.pad(T.unsqueeze(1), (1, 1, 1, 1), mode='replicate')[:, 0]
    lap = (up[:, 2:, 1:-1] + up[:, :-2, 1:-1] + up[:, 1:-1, 2:] + up[:, 1:-1, :-2] - 4 * T)
    r = -lap
    for k in range(levels.shape[1]):
        c = levels[:, k].view(-1, 1, 1)
        inside = (T > c)
        phi = 0.0
        for a, b in ((T[:, 1:, :], T[:, :-1, :]), (T[:, :, 1:], T[:, :, :-1])):
            ia, ib = (a > c), (b > c)
            phi = phi + ((a - b) * (ia & ~ib)).sum(dim=(1, 2)) + ((b - a) * (ib & ~ia)).sum(dim=(1, 2))
        out_e.append(phi)
        out_s.append((r * inside).sum(dim=(1, 2)))
    return torch.stack(out_e, 1), torch.stack(out_s, 1), r


def smooth_noise(shape, rms, gen, sigma=4.0):
    x = torch.randn(shape, generator=gen, dtype=torch.float64)
    rad = int(3 * sigma)
    k = torch.exp(-torch.arange(-rad, rad + 1, dtype=torch.float64) ** 2 / (2 * sigma ** 2)); k /= k.sum()
    x = x.unsqueeze(1)
    x = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode='reflect'), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, rad, rad), mode='reflect'), k.view(1, 1, -1, 1))[:, 0]
    return x * rms / x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()


def contour_displacement(P, T, levels):
    """Mean symmetric distance (px) between contours of P and T at each level. (B,L)"""
    B, L = levels.shape
    out = np.zeros((B, L))
    for b in range(B):
        for k in range(L):
            c = float(levels[b, k])
            mt, mp = (T[b] > c).numpy(), (P[b] > c).numpy()

            def edge(m):
                e = np.zeros_like(m)
                e[:-1] |= m[:-1] != m[1:]; e[:, :-1] |= m[:, :-1] != m[:, 1:]
                return e
            et, ep = edge(mt), edge(mp)
            if et.sum() == 0 or ep.sum() == 0:
                out[b, k] = np.nan; continue
            dt_p = distance_transform_edt(~ep)
            dt_t = distance_transform_edt(~et)
            out[b, k] = 0.5 * (dt_p[et].mean() + dt_t[ep].mean())
    return out


def stats_vs_gt(P, T, levels, phi_t, s_t):
    phi_p, _, _ = flux_and_source(P, levels)
    s_p = phi_p[:, :-1] - phi_p[:, 1:]
    big = phi_t.abs() > 1e-3
    rel_flux = ((phi_p - phi_t).abs()[big] / phi_t.abs()[big]).mean().item()
    scale = phi_t[:, :1].abs()                              # total enclosed heat at the lowest level
    rel_band = ((s_p - s_t).abs() / scale).mean().item()
    viol = (s_p < -0.01 * scale).float().mean().item()      # band with net heat sink (unphysical)
    disp = contour_displacement(P, T, levels)
    return {'flux_rel_err': rel_flux, 'band_src_err_frac_total': rel_band,
            'band_violation_rate': viol, 'contour_disp_px': float(np.nanmean(disp)),
            'contour_disp_px_p95': float(np.nanpercentile(disp, 95))}


def main():
    dev = torch.device('cuda')
    ds = E.HeatDataset(list(E.TEST_INDEX)[:N])
    S = torch.tensor(ds.observe).float()
    Tn = ds.data[:, 0].double()
    T = Tn * E.STD + 308.0
    levels = torch.quantile(T.flatten(1), QS.double(), dim=1).T          # (B, L)
    res = {}

    # A + B on ground truth
    phi_e, phi_s, r = flux_and_source(T, levels)
    s_t = phi_e[:, :-1] - phi_e[:, 1:]
    scale = phi_e[:, :1].abs()
    res['A_identity_max_rel_dev'] = ((phi_e - phi_s).abs() / phi_e.abs().clamp_min(1e-9)).max().item()
    res['B_flux_negative_rate'] = (phi_e < 0).float().mean().item()
    res['B_band_violation_rate'] = (s_t < -0.01 * scale).float().mean().item()
    res['B_source_free_band_rate(<2% of total)'] = (s_t.abs() < 0.02 * scale).float().mean().item()
    res['B_total_flux_lowest_level_K'] = scale.mean().item()

    # C conditioning
    g = torch.Generator().manual_seed(0)
    for rms in (0.01, 0.05):
        d = smooth_noise(T.shape, rms, g)
        pe, _, rp = flux_and_source(T + d, levels)
        sp = pe[:, :-1] - pe[:, 1:]
        res[f'C_rms{rms}K_flux_rel_change'] = ((pe - phi_e).abs() / phi_e.abs().clamp_min(1e-9)).mean().item()
        res[f'C_rms{rms}K_band_change_frac_total'] = ((sp - s_t).abs() / scale).mean().item()
        res[f'C_rms{rms}K_pointwise_source_rel_change'] = ((rp - r).norm(dim=(1, 2)) / r.norm(dim=(1, 2))).mean().item()
    print(json.dumps(res, indent=1), flush=True)

    # D models (clean and 20 % missing, mean-fill / mask-aware)
    models = {}
    for name in ['RecFNO', 'SGF-RecFNO']:
        m, _, _ = E.load_model(name); models[name] = m.to(dev).eval()
    models['PhysGeo-R s2'] = E.load_physgeo_r(str(E.RUNS / 'physgeo_r_s2' / 'best_physgeo_r.pt'), dev)
    rows = {}
    for mname, f in models.items():
        for cname, dp in (('clean', 0.0), ('drop 0.2', 0.2)):
            preds = []
            for bi, i in enumerate(range(0, N, 16)):
                s = S[i:i + 16].to(dev)
                sc, sn, keep = E.corrupt(s, bi, 0.0, dp, 'mean')
                with torch.no_grad():
                    p = f(E.masked_input(sn, keep, 0.0)) if isinstance(f, E.MaskedModel) else f(sc)
                preds.append(p[:, 0].double().cpu())
            P = torch.cat(preds) * E.STD + 308.0
            mae = (P - T).abs().mean().item()
            st = stats_vs_gt(P, T, levels, phi_e, s_t)
            rows[f'{mname} | {cname}'] = {'mae_k': mae, **st}
            print(mname, cname, json.dumps({k: round(v, 4) for k, v in rows[f'{mname} | {cname}'].items()}), flush=True)
    res['D_models'] = rows
    out = ROOT / 'notes/runs/heat_fm/contour_bands_check.json'
    out.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
