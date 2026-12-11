"""Approach-level pipeline for Geometry-Constrained Field Inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .interfaces import CoarseInitializer, GeometryLifter, InferenceSolver
from .state import InferenceState, ObservationBatch


@dataclass
class GCFIProblem:
    initializer: CoarseInitializer
    solver: InferenceSolver
    lifter: Optional[GeometryLifter] = None
    refine_steps: int = 1

    def infer(self, sensors: torch.Tensor, target: torch.Tensor = None, field_id: torch.Tensor = None):
        batch = ObservationBatch(sensors=sensors, target=target, field_id=field_id)
        state = self.initializer.initialize(batch)
        steps = max(1, int(self.refine_steps))
        for step in range(steps):
            if self.lifter is not None:
                state.geometry = self.lifter.lift(state)
            state = self.solver.solve(batch, state)
            # iterative GCFI: re-lift geometry from the latest refined field
            if step + 1 < steps and state.refined is not None:
                state.coarse = state.refined.detach()
        return state
