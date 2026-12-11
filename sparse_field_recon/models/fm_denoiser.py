"""Conditional flow-matching velocity network for sparse field reconstruction."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Down, ResBlock, SensorToGrid, Up, timestep_embedding


class ConditionalFMNet(nn.Module):
    """
    Predict velocity v_θ(x_t, t | sensors, coarse, geom, field_id).

    Default use case is residual flow matching, where x_t is a noisy residual and
    `coarse` is the frozen Stage-A prediction. For backwards compatibility,
    `coarse=None` falls back to zeros.
    """

    def __init__(
        self,
        sensor_dim: int = 25,
        grid=(200, 200),
        base_channels: int = 32,
        depth: int = 3,
        time_dim: int = 64,
        field_emb_dim: int = 16,
        n_fields: int = 4,
        geom_channels: int = 0,
        sensor_feat: int = 16,
    ):
        super().__init__()
        self.geom_channels = geom_channels
        self.sensor = SensorToGrid(sensor_dim, out_channels=sensor_feat, grid=grid)
        in_ch = 1 + 1 + sensor_feat + geom_channels  # noisy state + coarse + sensor feat + geom
        self.in_conv = nn.Conv2d(in_ch, base_channels, 3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )
        self.field_emb = nn.Embedding(n_fields, field_emb_dim)
        self.cond_dim = time_dim + field_emb_dim
        self.time_dim = time_dim

        channels = [base_channels * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList(
            [Down(channels[i], channels[i + 1], emb_dim=self.cond_dim) for i in range(depth)]
        )
        self.mid = ResBlock(channels[-1], emb_dim=self.cond_dim)
        self.ups = nn.ModuleList(
            [
                Up(channels[i] + channels[i - 1], channels[i - 1], emb_dim=self.cond_dim)
                for i in range(depth, 0, -1)
            ]
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 3, padding=1),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        sensors: torch.Tensor,
        field_id: torch.Tensor,
        geom: torch.Tensor | None = None,
        coarse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sens = self.sensor(sensors)
        if coarse is None:
            coarse = torch.zeros_like(x_t)
        parts = [x_t, coarse, sens]
        if self.geom_channels > 0:
            if geom is None:
                geom = torch.zeros(
                    x_t.shape[0], self.geom_channels, x_t.shape[2], x_t.shape[3],
                    device=x_t.device, dtype=x_t.dtype,
                )
            parts.append(geom)
        x = F.silu(self.in_conv(torch.cat(parts, dim=1)))

        temb = self.time_mlp(timestep_embedding(t, self.time_dim))
        femb = self.field_emb(field_id.long().view(-1))
        emb = torch.cat([temb, femb], dim=-1)

        skips = [x]
        for down in self.downs:
            x = down(x, emb)
            skips.append(x)
        x = self.mid(skips.pop(), emb)
        for up in self.ups:
            x = up(x, skips.pop(), emb)
        return self.out(x)
