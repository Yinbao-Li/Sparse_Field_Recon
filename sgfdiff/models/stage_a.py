"""Stage-A coarse reconstructor: sensors → full field (deterministic)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Down, ResBlock, SensorToGrid, Up


class StageANet(nn.Module):
    """U-Net coarse reconstructor from sparse sensors."""

    def __init__(
        self,
        sensor_dim: int = 25,
        grid=(200, 200),
        base_channels: int = 32,
        depth: int = 3,
        sensor_feat: int = 16,
    ):
        super().__init__()
        self.sensor = SensorToGrid(sensor_dim, out_channels=sensor_feat, grid=grid)
        self.in_conv = nn.Conv2d(sensor_feat, base_channels, 3, padding=1)

        channels = [base_channels * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList(
            [Down(channels[i], channels[i + 1]) for i in range(depth)]
        )
        self.mid = ResBlock(channels[-1])
        self.ups = nn.ModuleList(
            [Up(channels[i] + channels[i - 1], channels[i - 1]) for i in range(depth, 0, -1)]
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 3, padding=1),
        )

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.in_conv(self.sensor(sensors)))
        skips = [x]
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = self.mid(skips.pop())
        for up in self.ups:
            x = up(x, skips.pop())
        return self.out(x)
