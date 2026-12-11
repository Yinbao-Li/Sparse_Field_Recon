"""Abstract interfaces separating the GCFI framework from individual solvers."""
from __future__ import annotations

from abc import ABC, abstractmethod

from .state import GeometryState, InferenceState, ObservationBatch


class CoarseInitializer(ABC):
    @abstractmethod
    def initialize(self, batch: ObservationBatch) -> InferenceState:
        raise NotImplementedError


class GeometryLifter(ABC):
    @abstractmethod
    def lift(self, state: InferenceState) -> GeometryState:
        raise NotImplementedError


class InferenceSolver(ABC):
    @abstractmethod
    def solve(self, batch: ObservationBatch, state: InferenceState) -> InferenceState:
        raise NotImplementedError
