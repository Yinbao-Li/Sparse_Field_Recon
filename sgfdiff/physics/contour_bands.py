"""Physics between consecutive contours (steady heat conduction, constant κ, insulated walls).

For the model's OWN contours at levels c_1 < … < c_K (per-sample quantiles of its field, no labels):
    Φ(c)  = heat crossing the contour at level c  = Σ_{u_i > c} r_i,   r = −Δ_h u   (divergence theorem)
    S_k   = Φ(c_k) − Φ(c_{k+1})                     = heat produced in the band between them
Laws (verified on every ground-truth field, scripts/check_contour_bands.py):
    S_k ≥ 0  (no band absorbs heat; sources are non-negative and the cold strip lies below c_1)
    Φ(c_K) ≥ 0
The soft version uses σ((u − c)/ε) for band membership so it is differentiable.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULT_Q = tuple(i / 10 for i in range(1, 10))


def laplacian_source(u_k: torch.Tensor) -> torch.Tensor:
    """r = −Δ_h u (grid units, Kelvin), replicate padding = insulated walls. u_k (B,1,H,W) in K."""
    up = F.pad(u_k, (1, 1, 1, 1), mode='replicate')
    lap = up[..., 2:, 1:-1] + up[..., :-2, 1:-1] + up[..., 1:-1, 2:] + up[..., 1:-1, :-2] - 4 * u_k
    return -lap


def band_fluxes(u_k: torch.Tensor, quantiles=DEFAULT_Q, eps_k: float = 0.05):
    """Φ at the field's own quantile levels. Returns Φ (B,K) and the levels (B,K)."""
    b = u_k.shape[0]
    flat = u_k.reshape(b, -1)
    q = torch.tensor(quantiles, device=u_k.device, dtype=u_k.dtype)
    levels = torch.quantile(flat.detach(), q, dim=1).T                     # (B,K) self-extracted
    r = laplacian_source(u_k).reshape(b, 1, -1)
    w = torch.sigmoid((flat.unsqueeze(1) - levels.unsqueeze(-1)) / eps_k)  # (B,K,HW) soft {u > c}
    return (r * w).sum(-1), levels


def band_sign_loss(u_k: torch.Tensor, quantiles=DEFAULT_Q, eps_k: float = 0.05) -> torch.Tensor:
    """Hinge on unphysical bands (net heat sink) and negative contour flux, scaled by total flux."""
    phi, _ = band_fluxes(u_k, quantiles, eps_k)
    scale = phi[:, :1].detach().abs().clamp_min(1e-3)
    s = phi[:, :-1] - phi[:, 1:]
    return (F.relu(-s) / scale).mean() + (F.relu(-phi[:, -1:]) / scale).mean()


def band_violation_rate(u_k: torch.Tensor, quantiles=DEFAULT_Q, tol: float = 0.01) -> torch.Tensor:
    """Share of bands with net heat sink beyond tol × total flux (hard indicators)."""
    with torch.no_grad():
        phi, _ = band_fluxes(u_k, quantiles, eps_k=1e-4)
        s = phi[:, :-1] - phi[:, 1:]
        return (s < -tol * phi[:, :1].abs()).float().mean()
