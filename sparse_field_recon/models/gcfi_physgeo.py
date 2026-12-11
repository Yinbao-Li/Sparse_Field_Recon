"""GCFI-PhysGeo: geometry + physics structured field inference for Heat.

Roles:
  - Geometry: differentiable soft-SDF + FiLM spectral refine (iso-contour structure)
  - Physics: Fourier Poisson / harmonic corrector reflecting Laplace structure
            of diffusion-type fields (Δu ≈ known differential structure)

Pipeline:
  sensors → CoarseFNO → û
         → GeomFiLMRefine(û, SDF(û)) → û
         → PhysicsCorrector(û)         → û   (learnable one-step Poisson cleanup)
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from sparse_field_recon.geometry.levelset_sdf import DEFAULT_QUANTILES, extract_geometry_channels
from sparse_field_recon.models.gcfi_hybridgeo import SpectralFiLMRefine
from sparse_field_recon.physics.heat_operators import discrete_laplacian


class FourierPhysicsCorrector(nn.Module):
    """
    One learnable physics step:
      r = Δû
      solve Δφ ≈ -r in Fourier space  →  φ = F^{-1}( F(r) / (|k|^2+ε) )
      û ← û + α · φ

    This gives the network an explicit harmonic / diffusion-structure role,
    not only a black-box residual CNN.
    """

    def __init__(self, init_alpha: float = 0.1):
        super().__init__()
        a = min(max(float(init_alpha), 1e-3), 1.0 - 1e-3)
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(a / (1.0 - a))))
        self.eps = 1e-4

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_alpha)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        b, _, h, w = field.shape
        r = discrete_laplacian(field)
        r_ft = torch.fft.rfft2(r)
        ky = torch.fft.fftfreq(h, d=1.0, device=field.device, dtype=field.dtype).view(1, 1, h, 1)
        kx = torch.fft.rfftfreq(w, d=1.0, device=field.device, dtype=field.dtype).view(1, 1, 1, -1)
        k2 = (ky ** 2 + kx ** 2).clamp_min(self.eps)
        # Poisson: Δφ = -r  =>  φ_hat = r_hat / (4π² k2) with cycle freq; use k2 in fftfreq units
        # fftfreq units: multiply by (2π)^2 for physical Laplace consistency with fourier_laplacian
        denom = (2.0 * torch.pi) ** 2 * k2
        # zero-mode: no correction mean drift
        inv = torch.zeros_like(denom)
        mask = k2 > (self.eps * 10)
        inv = torch.where(mask, 1.0 / denom, inv)
        phi = torch.fft.irfft2(r_ft * inv, s=(h, w))
        return field + self.alpha * phi


class GCFIPhysGeo(nn.Module):
    def __init__(
        self,
        coarse_net: nn.Module,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        sdf_scale: float = 5.0,
        geom_steps: int = 1,
        phys_steps: int = 1,
        spectral_width: int = 32,
        spectral_modes: int = 24,
    ):
        super().__init__()
        self.coarse_net = coarse_net
        self.quantiles = tuple(quantiles)
        self.sdf_scale = float(sdf_scale)
        self.geom_steps = max(1, int(geom_steps))
        self.phys_steps = max(0, int(phys_steps))
        n_sdf = len(self.quantiles)
        self.geom_refine = SpectralFiLMRefine(
            sdf_ch=n_sdf, width=spectral_width, modes1=spectral_modes, modes2=spectral_modes,
        )
        self.phys_corrector = FourierPhysicsCorrector(init_alpha=0.05)

    def forward(self, sensors: torch.Tensor, return_aux: bool = False):
        coarse = self.coarse_net(sensors)
        field = coarse
        sdf_last = None
        for _ in range(self.geom_steps):
            sdf_last = extract_geometry_channels(field, self.quantiles, scale=self.sdf_scale)
            field = field + self.geom_refine(field, sdf_last)
        for _ in range(self.phys_steps):
            field = self.phys_corrector(field)
        if return_aux:
            return {
                'field': field,
                'coarse': coarse,
                'sdf_self': sdf_last if sdf_last is not None else extract_geometry_channels(
                    field, self.quantiles, scale=self.sdf_scale,
                ),
                'phys_alpha': self.phys_corrector.alpha.detach(),
                'lap_pred': discrete_laplacian(field),
            }
        return field
