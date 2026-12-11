"""Basic field + uncertainty metrics (Kelvin when std is temperature scale)."""
from __future__ import annotations

import torch


def field_metrics(pred: torch.Tensor, target: torch.Tensor, std: float = 50.0) -> dict:
    err = (pred - target).abs()
    mse = ((pred - target) ** 2).mean()
    return {
        'mae_k': float((err * std).mean().item()),
        'rmse_k': float((mse.sqrt() * std).item()),
        'max_ae_k': float((err * std).max().item()),
        'rel_l2': float(
            (torch.linalg.norm((pred - target).reshape(pred.shape[0], -1), dim=1)
             / (torch.linalg.norm(target.reshape(target.shape[0], -1), dim=1) + 1e-8)
             ).mean().item()
        ),
    }


def aggregate_uncertainty(samples: torch.Tensor, target: torch.Tensor, q: float = 0.9) -> dict:
    """samples: (B, N, 1, H, W). Simple interval coverage using pointwise std."""
    mean = samples.mean(dim=1)
    std = samples.std(dim=1, unbiased=False).clamp_min(1e-8)
    # normal approx: z for 90% ≈ 1.645
    z = 1.645 if abs(q - 0.9) < 1e-6 else 1.96
    lo, hi = mean - z * std, mean + z * std
    cover = ((target >= lo) & (target <= hi)).float().mean()
    return {
        'mean_std': float(std.mean().item()),
        f'coverage_{int(q*100)}': float(cover.item()),
    }
