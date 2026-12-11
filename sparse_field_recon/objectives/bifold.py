"""Bifold Phys+Geom objectives with observation robustness for Heat GCFI."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from sparse_field_recon.framework.consistency import geometry_consistency_loss
from sparse_field_recon.physics.heat_operators import discrete_laplacian


def augment_sensors(
    sensors: torch.Tensor,
    noise_std: float = 0.05,
    dropout_p: float = 0.1,
    relative: bool = False,
) -> torch.Tensor:
    """Simulate dirty real observations: Gaussian noise + random sensor dropout.

    If relative=True, noise_std is a fraction of per-batch sensor std
    (more realistic for normalized Heat observations ~std 0.1).
    """
    out = sensors
    if noise_std > 0:
        if relative:
            scale = sensors.detach().std(dim=list(range(1, sensors.dim())), keepdim=True).clamp_min(1e-4)
            out = out + (noise_std * scale) * torch.randn_like(out)
        else:
            out = out + noise_std * torch.randn_like(out)
    if dropout_p > 0:
        mask = (torch.rand_like(out) > dropout_p).to(out.dtype)
        # dropped sensors → batch-wise mean of remaining (avoids NaNs / hard zeros bias)
        fill = (out * mask).sum(dim=0, keepdim=True) / mask.sum(dim=0, keepdim=True).clamp_min(1.0)
        out = out * mask + fill * (1.0 - mask)
    return out


def gather_at_sensors(field: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """field (B,1,H,W), positions (K,2) → (B,K)."""
    # advanced indexing
    r = positions[:, 0].long()
    c = positions[:, 1].long()
    return field[:, 0][:, r, c]


def robust_l1(a: torch.Tensor, b: torch.Tensor, delta: float = 0.05) -> torch.Tensor:
    """Huber-like robust residual (smooth L1)."""
    return F.smooth_l1_loss(a, b, beta=delta)


def contour_weight_from_sdf(sdf: torch.Tensor, band: float = 0.35) -> torch.Tensor:
    """
    Soft mask peaked near iso-contours: high where |SDF| small.
    sdf: (B,K,H,W) → weight (B,1,H,W) in (0,1].
    """
    prox = 1.0 - sdf.abs().mean(dim=1, keepdim=True)  # near contour → closer to 1
    # emphasize a band around contours
    w = torch.sigmoid((prox - (1.0 - band)) * 8.0)
    return w.clamp(0.05, 1.0)


def bifold_phys_geom_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sdf_pred: torch.Tensor,
    quantiles: Sequence[float],
    sdf_scale: float = 5.0,
    lambda_field: float = 1.0,
    lambda_geom: float = 0.5,
    lambda_phys: float = 0.2,
    lambda_couple: float = 0.3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Bifold objective:
      - field fidelity
      - geometry (SDF / gradient consistency)
      - physics (global Laplace structure match)
      - coupling: physics error weighted on geometric contours
        (forces phys & geom to agree where structure matters)
    """
    loss_field = F.l1_loss(pred, target)
    loss_geom = geometry_consistency_loss(
        pred, target, quantiles=quantiles, sdf_scale=sdf_scale,
    )
    lap_p = discrete_laplacian(pred)
    lap_t = discrete_laplacian(target)
    loss_phys = F.l1_loss(lap_p, lap_t)

    w = contour_weight_from_sdf(sdf_pred)
    loss_couple = (w * (lap_p - lap_t).abs()).mean()

    total = (
        lambda_field * loss_field
        + lambda_geom * loss_geom
        + lambda_phys * loss_phys
        + lambda_couple * loss_couple
    )
    parts = {
        'total': total,
        'field': loss_field,
        'geom': loss_geom,
        'phys': loss_phys,
        'couple': loss_couple,
    }
    return total, parts


def observation_consistency_loss(
    pred: torch.Tensor,
    clean_sensors: torch.Tensor,
    positions: torch.Tensor,
    delta: float = 0.05,
) -> torch.Tensor:
    """Pull field back to clean observations (denoising target at sensor sites)."""
    pred_s = gather_at_sensors(pred, positions)
    return robust_l1(pred_s, clean_sensors, delta=delta)
