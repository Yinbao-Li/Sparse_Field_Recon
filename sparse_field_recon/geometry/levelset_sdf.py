"""Differentiable iso-contour / level-set SDF proxies (multi-field safe).

Same mathematical core as SGF-RecFNO's soft isotherm SDF, but named for
level sets of a generic scalar field (Heat, SST, Darcy pressure, etc.).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

DEFAULT_QUANTILES = (0.2, 0.4, 0.6, 0.8)


def field_quantile_levels(field: torch.Tensor, quantiles: Sequence[float] = DEFAULT_QUANTILES):
    """Per-sample quantile levels. field: (B, 1, H, W) → levels: (B, K)."""
    flat = field.reshape(field.shape[0], -1)
    q = torch.tensor(list(quantiles), device=field.device, dtype=field.dtype)
    return torch.quantile(flat, q, dim=1).T.contiguous()


def spatial_gradients(field: torch.Tensor):
    left = F.pad(field, (1, 0, 0, 0))[:, :, :, :-1]
    right = F.pad(field, (0, 1, 0, 0))[:, :, :, 1:]
    gx = 0.5 * (right - left)
    top = F.pad(field, (0, 0, 1, 0))[:, :, :-1, :]
    bottom = F.pad(field, (0, 0, 0, 1))[:, :, 1:, :]
    gy = 0.5 * (bottom - top)
    return gx, gy


def soft_levelset_sdf(
    field: torch.Tensor,
    levels: torch.Tensor,
    scale: float = 5.0,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Signed-distance proxy to level sets. field (B,1,H,W), levels (B,K) → (B,K,H,W)."""
    gx, gy = spatial_gradients(field)
    grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + eps)
    sdfs = []
    for k in range(levels.shape[1]):
        lv = levels[:, k].view(-1, 1, 1, 1)
        phi = (field - lv) / grad_mag
        sdfs.append(torch.tanh(phi / scale))
    return torch.cat(sdfs, dim=1)


def extract_geometry_channels(
    field: torch.Tensor,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    scale: float = 5.0,
) -> torch.Tensor:
    """Quantile levels from `field` then soft SDF stack."""
    levels = field_quantile_levels(field, quantiles)
    return soft_levelset_sdf(field, levels, scale=scale)
