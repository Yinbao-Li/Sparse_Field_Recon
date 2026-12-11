"""Differentiable Heat / Laplace operators for physics-structured GCFI."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def discrete_laplacian(field: torch.Tensor) -> torch.Tensor:
    """5-point Laplacian. field: (B,1,H,W)."""
    # reflect pad keeps size; interior stencil approximates Δ
    padded = F.pad(field, (1, 1, 1, 1), mode='replicate')
    center = padded[:, :, 1:-1, 1:-1]
    up = padded[:, :, :-2, 1:-1]
    down = padded[:, :, 2:, 1:-1]
    left = padded[:, :, 1:-1, :-2]
    right = padded[:, :, 1:-1, 2:]
    return up + down + left + right - 4.0 * center


def fourier_laplacian(field: torch.Tensor) -> torch.Tensor:
    """Spectral Laplacian via FFT (periodic-friendly; good soft physics prior)."""
    b, _, h, w = field.shape
    field_ft = torch.fft.rfft2(field)
    ky = torch.fft.fftfreq(h, d=1.0, device=field.device, dtype=field.dtype)
    kx = torch.fft.rfftfreq(w, d=1.0, device=field.device, dtype=field.dtype)
    ky = ky.view(1, 1, h, 1)
    kx = kx.view(1, 1, 1, -1)
    # Δ <-> -4π² (kx²+ky²) with unit grid; use -(kx²+ky²) in cycle units
    lap_mult = -((2.0 * torch.pi * ky) ** 2 + (2.0 * torch.pi * kx) ** 2)
    return torch.fft.irfft2(field_ft * lap_mult, s=(h, w))


def physics_laplacian_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match differential structure: ||Δpred - Δtarget||_1."""
    return F.l1_loss(discrete_laplacian(pred), discrete_laplacian(target))


def sensor_consistency_loss(
    pred: torch.Tensor,
    sensors: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """
    Soft observation consistency.
    positions: (K, 2) long/int with (row, col).
    sensors: (B, K)
    """
    # gather pred at sensor locations
    # pred (B,1,H,W)
    vals = []
    for k in range(positions.shape[0]):
        r = int(positions[k, 0].item())
        c = int(positions[k, 1].item())
        vals.append(pred[:, 0, r, c])
    pred_s = torch.stack(vals, dim=1)
    return F.l1_loss(pred_s, sensors)
