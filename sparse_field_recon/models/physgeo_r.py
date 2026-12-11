"""PhysGeo-R: self-geometry + self-physics field inference (Heat).

    sensors (+ mask) → coarse FNO → û
      → self-geometry lift  SDF(û)            (own field, no GT contours)
      → geometry FiLM refine                  û ← û + G(û, SDF)
      → self-physics step (× phys_steps):
            r   = -div(kappa grad û)          implied source of the own field
            f̂   = r + C(r, û, SDF)            learned source cleaner (zero-init → identity)
            û  ← û + β · NeumannSolve(f̂ - r)  physics-consistent correction
      → field, f̂

Nothing at inference uses ground-truth contours or the true source.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_field_recon.geometry.levelset_sdf import DEFAULT_QUANTILES, extract_geometry_channels
from sparse_field_recon.models.gcfi_hybridgeo import SpectralFiLMRefine
from sparse_field_recon.physics.heat_selfphys import implied_source, pde_mask, physics_correction

R_CLIP = 10.0


class SourceCleaner(nn.Module):
    """Dilated-conv residual on the implied source. Output starts at zero (identity)."""

    def __init__(self, n_sdf: int, width: int = 48, dilations=(1, 2, 4, 8, 16, 1)):
        super().__init__()
        layers, c_in = [], 2 + n_sdf
        for d in dilations:
            layers += [nn.Conv2d(c_in, width, 3, padding=d, dilation=d), nn.GELU()]
            c_in = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, r, u, sdf):
        x = torch.cat([r.clamp(-R_CLIP, R_CLIP) / R_CLIP, u, sdf], dim=1)
        return self.out(self.body(x)) * R_CLIP


class SelfPhysicsStep(nn.Module):
    def __init__(self, n_sdf: int, width: int = 48):
        super().__init__()
        self.cleaner = SourceCleaner(n_sdf, width=width)
        self.raw_beta = nn.Parameter(torch.tensor(0.0))  # β = 2·sigmoid → 1 at init

    @property
    def beta(self):
        return 2.0 * torch.sigmoid(self.raw_beta)

    def forward(self, u, sdf):
        r = implied_source(u)
        m = pde_mask(*u.shape[-2:], device=u.device, dtype=u.dtype)
        f_hat = r + self.cleaner(r, u, sdf) * m
        du = physics_correction(u, f_hat, r)
        return u + self.beta * du, f_hat, r


class PhysGeoR(nn.Module):
    def __init__(
        self,
        coarse_net: nn.Module,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        sdf_scale: float = 5.0,
        phys_steps: int = 1,
        spectral_width: int = 32,
        spectral_modes: int = 24,
        cleaner_width: int = 48,
    ):
        super().__init__()
        self.coarse_net = coarse_net
        self.quantiles = tuple(quantiles)
        self.sdf_scale = float(sdf_scale)
        n_sdf = len(self.quantiles)
        self.geom_refine = SpectralFiLMRefine(
            sdf_ch=n_sdf, width=spectral_width, modes1=spectral_modes, modes2=spectral_modes,
        )
        self.phys = nn.ModuleList([SelfPhysicsStep(n_sdf, width=cleaner_width) for _ in range(phys_steps)])

    def sdf(self, field):
        return extract_geometry_channels(field, self.quantiles, scale=self.sdf_scale)

    def forward(self, sensors: torch.Tensor, return_aux: bool = False, phys: bool = True):
        coarse = self.coarse_net(sensors)
        sdf = self.sdf(coarse)
        field = coarse + self.geom_refine(coarse, sdf)
        geom_field = field
        f_hat = r = None
        if phys:
            for step in self.phys:
                sdf_f = self.sdf(field)
                field, f_hat, r = step(field, sdf_f)
        if not return_aux:
            return field
        return {
            'field': field, 'coarse': coarse, 'geom_field': geom_field,
            'sdf_self': self.sdf(field), 'f_hat': f_hat, 'r_implied': r,
        }
