"""GCFI solver implementation using deterministic residual correction."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_field_recon.framework.interfaces import CoarseInitializer, InferenceSolver
from sparse_field_recon.framework.state import InferenceState, ObservationBatch
from sparse_field_recon.models.blocks import Down, ResBlock, SensorToGrid, Up


class StageAInitializer(CoarseInitializer):
    def __init__(self, stage_a: nn.Module):
        self.stage_a = stage_a

    @torch.no_grad()
    def initialize(self, batch: ObservationBatch) -> InferenceState:
        coarse = self.stage_a(batch.sensors)
        return InferenceState(coarse=coarse, aux={'initial_coarse': coarse})


class TeacherInitializer(CoarseInitializer):
    """Frozen high-capacity teacher (e.g. RecFNO / SGF-RecFNO) as GCFI coarse init."""

    def __init__(self, teacher: nn.Module, forward_fn, name: str = 'teacher'):
        self.teacher = teacher
        self.forward_fn = forward_fn
        self.name = name
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def initialize(self, batch: ObservationBatch) -> InferenceState:
        coarse = self.forward_fn(self.teacher, batch.sensors)
        return InferenceState(coarse=coarse, aux={'initial_coarse': coarse, 'teacher': self.name})


class ResidualCorrectorBackbone(nn.Module):
    def __init__(self, sensor_dim: int = 25, grid=(200, 200), base_channels: int = 32, depth: int = 3, geom_channels: int = 0, sensor_feat: int = 16):
        super().__init__()
        self.geom_channels = geom_channels
        self.sensor = SensorToGrid(sensor_dim, out_channels=sensor_feat, grid=grid)
        in_ch = 1 + sensor_feat + geom_channels
        self.in_conv = nn.Conv2d(in_ch, base_channels, 3, padding=1)
        channels = [base_channels * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList([Down(channels[i], channels[i + 1]) for i in range(depth)])
        self.mid = ResBlock(channels[-1])
        self.ups = nn.ModuleList([Up(channels[i] + channels[i - 1], channels[i - 1]) for i in range(depth, 0, -1)])
        self.out = nn.Sequential(nn.GroupNorm(8, base_channels), nn.SiLU(), nn.Conv2d(base_channels, 1, 3, padding=1))
        # Near-identity start: do not destroy a strong coarse init (RecFNO/SGF).
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, coarse: torch.Tensor, sensors: torch.Tensor, geom=None):
        sens = self.sensor(sensors)
        parts = [coarse, sens]
        if self.geom_channels > 0:
            if geom is None:
                geom = torch.zeros(coarse.shape[0], self.geom_channels, coarse.shape[2], coarse.shape[3], device=coarse.device, dtype=coarse.dtype)
            parts.append(geom)
        x = F.silu(self.in_conv(torch.cat(parts, dim=1)))
        skips = [x]
        for down in self.downs:
            x = down(x); skips.append(x)
        x = self.mid(skips.pop())
        for up in self.ups:
            x = up(x, skips.pop())
        residual = self.out(x)
        refined = coarse + residual
        return refined, residual


class DeterministicResidualSolver(InferenceSolver, nn.Module):
    def __init__(self, backbone: ResidualCorrectorBackbone):
        nn.Module.__init__(self)
        self.backbone = backbone

    def solve(self, batch: ObservationBatch, state: InferenceState) -> InferenceState:
        geom = None if state.geometry is None else state.geometry.channels
        refined, residual = self.backbone(state.coarse, batch.sensors, geom)
        state.refined = refined
        state.residual = residual
        return state
