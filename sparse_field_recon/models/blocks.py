"""Minimal conv blocks shared by Stage-A and the FM denoiser."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int, emb_dim: int = 0):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.emb = nn.Linear(emb_dim, channels) if emb_dim > 0 else None

    def forward(self, x, emb=None):
        h = F.silu(self.norm1(self.conv1(x)))
        if self.emb is not None and emb is not None:
            h = h + self.emb(emb)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return x + h


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.block = ResBlock(out_ch, emb_dim)

    def forward(self, x, emb=None):
        return self.block(self.conv(x), emb)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.block = ResBlock(out_ch, emb_dim)

    def forward(self, x, skip, emb=None):
        x = F.interpolate(x, size=skip.shape[-2:], mode='nearest')
        x = torch.cat([x, skip], dim=1)
        return self.block(self.conv(x), emb)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous t in [0, 1]. t: (B,)"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class SensorToGrid(nn.Module):
    """Map K sensor values → coarse spatial feature map, then upsample to HxW."""

    def __init__(self, sensor_dim: int, out_channels: int = 16, hidden: int = 128, grid=(200, 200)):
        super().__init__()
        self.grid = grid
        self.fc = nn.Sequential(
            nn.Linear(sensor_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_channels * 12 * 12),
        )
        self.out_channels = out_channels
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        # sensors: (B, K) or (B, K, 1...)
        if sensors.dim() > 2:
            sensors = sensors.reshape(sensors.shape[0], -1)
        b = sensors.shape[0]
        x = self.fc(sensors).view(b, self.out_channels, 12, 12)
        x = F.interpolate(x, size=self.grid, mode='bilinear', align_corners=False)
        return self.refine(x)
