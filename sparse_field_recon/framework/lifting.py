"""Differentiable geometry lifting for GCFI."""
from __future__ import annotations

from typing import Sequence

import torch

from sparse_field_recon.geometry import extract_geometry_channels, field_quantile_levels
from .interfaces import GeometryLifter
from .state import GeometryState, InferenceState


class LevelSetGeometryLifter(GeometryLifter):
    def __init__(self, quantiles: Sequence[float] = (0.2, 0.4, 0.6, 0.8), sdf_scale: float = 5.0):
        self.quantiles = tuple(quantiles)
        self.sdf_scale = sdf_scale

    @torch.no_grad()
    def lift(self, state: InferenceState) -> GeometryState:
        levels = field_quantile_levels(state.coarse, self.quantiles)
        channels = extract_geometry_channels(state.coarse, self.quantiles, scale=self.sdf_scale)
        return GeometryState(
            channels=channels,
            levels=levels,
            metadata={'quantiles': self.quantiles, 'sdf_scale': self.sdf_scale},
        )
