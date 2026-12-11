"""Geometry-consistency objectives for GCFI refinement."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from sparse_field_recon.geometry.levelset_sdf import field_quantile_levels, soft_levelset_sdf, spatial_gradients


def geometry_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    sdf_scale: float = 5.0,
    w_sdf: float = 1.0,
    w_grad: float = 0.25,
) -> torch.Tensor:
    """
    Differentiable geometry consistency.

    Levels are taken from the target field (detached) so that both prediction and
    target are compared against the same level-set geometry.
    """
    with torch.no_grad():
        levels = field_quantile_levels(target, quantiles)
    sdf_pred = soft_levelset_sdf(pred, levels, scale=sdf_scale)
    sdf_tgt = soft_levelset_sdf(target, levels, scale=sdf_scale)
    loss_sdf = F.l1_loss(sdf_pred, sdf_tgt)

    pgx, pgy = spatial_gradients(pred)
    tgx, tgy = spatial_gradients(target)
    loss_grad = F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)
    return w_sdf * loss_sdf + w_grad * loss_grad
