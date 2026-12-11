"""PhysGeo-R stage 3: inference-time observation / physics / geometry consistency fit.

Given the network field u0, sensor readings s (normalised), keep mask and noise
level σ (K), solve for a source correction ψ and offset c:

    u(ψ, c) = u0 + c + G(ψ),    G = zero-flux Poisson response, so r(u) = r(u0) + ψ

    E = w_data · mean_i keep_i · Huber((u(p_i) - s_i) · 50 / τ)      τ = max(σ, τ_min)
      + w_neg  · mean( relu(-blur(r0 + ψ)) · M )                     smoothed source ≥ 0
      + w_sink · var( u on the cold strip ) / σ_s²                    one sink temperature
      + w_geo  · mean( (SDF(u) - SDF(u0))² )                          keep own geometry
      + w_reg  · mean( ψ² )

Nothing here uses ground-truth contours or the true source: only the readings,
known PDE structure, and the model's own geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels
from sparse_field_recon.physics.heat_selfphys import (
    DX, SINK_C0, SINK_C1, SINK_ROW, SRC_SCALE, STD_K, implied_source, kappa,
    pde_mask, poisson_with_sink, to_kelvin,
)


@dataclass
class FitConfig:
    steps: int = 60
    lr: float = 0.1            # step ≈ lr · τ in Kelvin terms (scaled per batch)
    w_data: float = 1.0
    w_neg: float = 1.0
    w_sink: float = 1.0
    w_geo: float = 1.0
    w_reg: float = 1e-3
    tau_min: float = 0.01      # K, floor on the sensor-misfit scale
    huber_delta: float = 2.0   # in units of τ
    sink_scale: float = 0.05   # K
    src_smooth: float = 4.0    # px Gaussian σ before the source ≥ 0 test (true sources ≥ 8 px wide)
    quantiles: tuple = (0.2, 0.4, 0.6, 0.8)
    sdf_scale: float = 5.0


def _blur(x, sigma):
    if sigma <= 0:
        return x
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))


def green(psi: torch.Tensor, u0: torch.Tensor) -> torch.Tensor:
    """Field change (normalised) whose implied source change is ψ (SRC_SCALE units).

    Zero-flux walls, cold strip held fixed: added heat leaves through the strip
    (the offset c separately moves the strip temperature).
    """
    m = pde_mask(*psi.shape[-2:], device=psi.device, dtype=psi.dtype)
    k = kappa(to_kelvin(u0))
    rhs = -(DX ** 2) * psi * m * SRC_SCALE / k
    return poisson_with_sink(rhs) / STD_K


def consistency_fit(u0, sensors, keep, sigma_k, positions, cfg: FitConfig):
    """u0 (B,1,H,W); sensors/keep (B,K); sigma_k float or (B,) in K; positions (K,2) long."""
    u0 = u0.detach()
    b = u0.shape[0]
    dev, dt = u0.device, u0.dtype
    if not torch.is_tensor(sigma_k):
        sigma_k = torch.full((b,), float(sigma_k), device=dev, dtype=dt)
    tau = sigma_k.clamp_min(cfg.tau_min).view(b, 1)
    m = pde_mask(*u0.shape[-2:], device=dev, dtype=dt)
    with torch.no_grad():
        r0 = implied_source(u0) * m
        sdf0 = extract_geometry_channels(u0, cfg.quantiles, scale=cfg.sdf_scale)
    psi = torch.zeros_like(u0, requires_grad=True)
    c = torch.zeros(b, 1, 1, 1, device=dev, dtype=dt, requires_grad=True)
    # Adam steps are ~lr in parameter units, so scale them to the misfit scale τ:
    # offset c (normalised) moves ≈ lr·τ K per step; one unit of ψ over a ~20 px blob
    # moves the field ≈ 2.5 K, so ψ gets lr·τ/2.5.
    tau_s = float(tau.mean())
    opt = torch.optim.Adam([
        {'params': [c], 'lr': cfg.lr * tau_s / STD_K},
        {'params': [psi], 'lr': cfg.lr * tau_s / 2.5},
    ])
    rr, cc = positions[:, 0], positions[:, 1]
    with torch.enable_grad():
        for _ in range(cfg.steps):
            u = u0 + c + green(psi, u0)
            mis = (u[:, 0][:, rr, cc] - sensors) * STD_K / tau
            e_data = (F.huber_loss(mis, torch.zeros_like(mis), delta=cfg.huber_delta, reduction='none') * keep).sum(1) \
                / keep.sum(1).clamp_min(1)
            e_neg = (F.relu(-_blur((r0 + psi) * m, cfg.src_smooth)) * m).mean(dim=(1, 2, 3))
            sink = u[:, 0, SINK_ROW, SINK_C0:SINK_C1] * STD_K
            e_sink = sink.var(dim=-1) / cfg.sink_scale ** 2
            if cfg.w_geo > 0:
                sdf = extract_geometry_channels(u, cfg.quantiles, scale=cfg.sdf_scale)
                e_geo = ((sdf - sdf0) ** 2).mean(dim=(1, 2, 3))
            else:
                e_geo = torch.zeros(b, device=dev, dtype=dt)
            e_reg = (psi ** 2).mean(dim=(1, 2, 3))
            e = (cfg.w_data * e_data + cfg.w_neg * e_neg + cfg.w_sink * e_sink
                 + cfg.w_geo * e_geo + cfg.w_reg * e_reg).sum()
            opt.zero_grad()
            e.backward()
            opt.step()
    with torch.no_grad():
        return u0 + c + green(psi, u0)
