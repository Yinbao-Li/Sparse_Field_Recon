"""Frozen PhysGeo + zero-init field residual corrector for noise robustness.

Bifold phys+geom stays inside frozen PhysGeo. Noise resistance is learned as a
field-space residual that is identity on clean inputs (zero-init + clean loss).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels
from sparse_field_recon.solvers.corrector_solver import ResidualCorrectorBackbone


class PhysGeoWithFieldCorrector(nn.Module):
    """
    sensors → PhysGeo (frozen) → û0
            → û = û0 + Corrector(û0, sensors, SDF(û0))
    """

    def __init__(
        self,
        physgeo: nn.Module,
        sensor_dim: int = 25,
        grid=(200, 200),
        base_channels: int = 32,
        depth: int = 3,
        n_sdf: int = 4,
    ):
        super().__init__()
        self.physgeo = physgeo
        self.corrector = ResidualCorrectorBackbone(
            sensor_dim=sensor_dim,
            grid=grid,
            base_channels=base_channels,
            depth=depth,
            geom_channels=n_sdf,
            sensor_feat=16,
        )

    def freeze_physgeo(self):
        self.physgeo.eval()
        for p in self.physgeo.parameters():
            p.requires_grad_(False)

    def forward(self, sensors: torch.Tensor, return_aux: bool = False):
        with torch.no_grad():
            base = self.physgeo(sensors, return_aux=True)
        coarse = base['field']
        # geometry cue from frozen bifold prediction
        quantiles = getattr(self.physgeo, 'quantiles', (0.2, 0.4, 0.6, 0.8))
        sdf_scale = float(getattr(self.physgeo, 'sdf_scale', 5.0))
        geom = extract_geometry_channels(coarse, quantiles, scale=sdf_scale)
        refined, residual = self.corrector(coarse, sensors, geom)
        if return_aux:
            return {
                'field': refined,
                'coarse': coarse,
                'residual': residual,
                'sdf_self': geom,
                'physgeo_field': coarse,
                'phys_alpha': base.get('phys_alpha'),
            }
        return refined
