"""Core state objects for Geometry-Constrained Field Inference (GCFI)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class ObservationBatch:
    sensors: torch.Tensor
    target: Optional[torch.Tensor] = None
    field_id: Optional[torch.Tensor] = None
    metadata: Optional[Dict] = None


@dataclass
class GeometryState:
    channels: Optional[torch.Tensor]
    levels: Optional[torch.Tensor] = None
    metadata: Optional[Dict] = None


@dataclass
class InferenceState:
    coarse: torch.Tensor
    refined: Optional[torch.Tensor] = None
    residual: Optional[torch.Tensor] = None
    geometry: Optional[GeometryState] = None
    aux: Optional[Dict] = None
