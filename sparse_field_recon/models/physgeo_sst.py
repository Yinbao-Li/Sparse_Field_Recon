"""PhysGeo-R for NOAA SST.

  ① coarse   : Voronoi FNO (warm-started from the RecFNO-Voronoi SST checkpoint)
  ② geometry : soft SDFs of the model's OWN field at ocean quantile levels → FiLM spectral refine
  ③ physics  : hard land mask + hard freezing floor (SST ≥ −1.8 °C); in training, an
               ocean-diffusion residual loss (A u ≈ A t, coasts no-flux)
  ④ robust   : gated branch (sparse_field_recon/models/sst_robust.py), added in stage 2
  ⑤ fit      : ocean-diffusion consistency fit at inference (sparse_field_recon/solvers/sst_fit.py)

Flags `geo` / `phys` switch ② / ③ off for ablations. No ground-truth contours are used anywhere.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels
from sparse_field_recon.models.gcfi_hybridgeo import SpectralFiLMRefine
from sparse_field_recon.physics.sst_phys import apply_floor


def ocean_sdf(u, ocean, quantiles, scale=5.0):
    """Self-geometry on the ocean only: land is filled with the sample's ocean mean so that
    quantile levels (and contours) come from sea temperatures."""
    n = ocean.sum()
    mean = (u * ocean).sum(dim=(1, 2, 3), keepdim=True) / n
    filled = u * ocean + mean * (1 - ocean)
    return extract_geometry_channels(filled, quantiles, scale=scale) * ocean


class PhysGeoSST(nn.Module):
    def __init__(self, coarse, ocean, quantiles=(0.2, 0.4, 0.6, 0.8), sdf_scale=5.0,
                 geo=True, phys=True, width=32, modes=24):
        super().__init__()
        self.coarse = coarse
        self.q, self.sdf_scale = tuple(quantiles), sdf_scale
        self.geo, self.phys = geo, phys
        self.register_buffer('ocean', ocean.float().view(1, 1, *ocean.shape[-2:]), persistent=False)
        if geo:
            self.refine = SpectralFiLMRefine(sdf_ch=len(self.q), width=width, modes1=modes, modes2=modes)

    def forward(self, x, return_aux=False):
        c = self.coarse(x) * self.ocean
        sdf = ocean_sdf(c, self.ocean, self.q, self.sdf_scale)
        u = c + self.refine(c, sdf) if self.geo else c
        if self.phys:
            u = apply_floor(u)
        u = u * self.ocean
        if return_aux:
            return {'field': u, 'coarse': c, 'sdf_self': sdf}
        return u
