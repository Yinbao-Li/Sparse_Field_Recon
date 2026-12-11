"""Deterministic residual corrector: coarse + geometry + sensors -> refined field."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_field_recon.geometry import extract_geometry_channels
from .blocks import Down, ResBlock, SensorToGrid, Up
from .stage_a import StageANet


class ResidualCorrectorNet(nn.Module):
    def __init__(
        self,
        sensor_dim: int = 25,
        grid=(200, 200),
        base_channels: int = 32,
        depth: int = 3,
        geom_channels: int = 0,
        sensor_feat: int = 16,
    ):
        super().__init__()
        self.geom_channels = geom_channels
        self.sensor = SensorToGrid(sensor_dim, out_channels=sensor_feat, grid=grid)
        in_ch = 1 + sensor_feat + geom_channels  # coarse + sensor + geom
        self.in_conv = nn.Conv2d(in_ch, base_channels, 3, padding=1)

        channels = [base_channels * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList([Down(channels[i], channels[i + 1]) for i in range(depth)])
        self.mid = ResBlock(channels[-1])
        self.ups = nn.ModuleList([Up(channels[i] + channels[i - 1], channels[i - 1]) for i in range(depth, 0, -1)])
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 3, padding=1),
        )

    def forward(self, coarse: torch.Tensor, sensors: torch.Tensor, geom: torch.Tensor | None = None):
        sens = self.sensor(sensors)
        parts = [coarse, sens]
        if self.geom_channels > 0:
            if geom is None:
                geom = torch.zeros(
                    coarse.shape[0], self.geom_channels, coarse.shape[2], coarse.shape[3],
                    device=coarse.device, dtype=coarse.dtype,
                )
            parts.append(geom)
        x = F.silu(self.in_conv(torch.cat(parts, dim=1)))
        skips = [x]
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = self.mid(skips.pop())
        for up in self.ups:
            x = up(x, skips.pop())
        residual = self.out(x)
        return coarse + residual, residual


class ResidualCorrectorPipeline(nn.Module):
    def __init__(
        self,
        stage_a: StageANet,
        corrector: ResidualCorrectorNet,
        quantiles: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        sdf_scale: float = 5.0,
        use_geometry: bool = True,
        freeze_stage_a: bool = True,
    ):
        super().__init__()
        self.stage_a = stage_a
        self.corrector = corrector
        self.quantiles = tuple(quantiles)
        self.sdf_scale = sdf_scale
        self.use_geometry = use_geometry
        if freeze_stage_a:
            for p in self.stage_a.parameters():
                p.requires_grad = False
            self.stage_a.eval()

    @torch.no_grad()
    def coarse_and_geom(self, sensors: torch.Tensor):
        coarse = self.stage_a(sensors)
        geom = None
        if self.use_geometry:
            geom = extract_geometry_channels(coarse, self.quantiles, scale=self.sdf_scale)
        return coarse, geom

    def forward(self, sensors: torch.Tensor):
        coarse, geom = self.coarse_and_geom(sensors)
        refined, residual = self.corrector(coarse, sensors, geom)
        return {'coarse': coarse, 'geom': geom, 'refined': refined, 'residual': residual}
