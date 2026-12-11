"""GCFI-HybriGeo v2: dual-path refine with FiLM geometry + anti-collapse gate.

v1 issues fixed:
  - gate floor so local path cannot fully die
  - SDF-FiLM spectral modulation (+ spatial SDF inject)
  - local path can be disabled for curriculum
  - global spectral path always contributes
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_field_recon.geometry.levelset_sdf import (
    DEFAULT_QUANTILES,
    extract_geometry_channels,
    spatial_gradients,
)
from sparse_field_recon.models.blocks import Down, ResBlock, SensorToGrid, Up
from sparse_field_recon.models.gcfi_embed import SpectralConv2d, SpectralRefineBlock


def sdf_pyramid(field: torch.Tensor, quantiles: Sequence[float], sdf_scale: float, scales=(1, 2, 4)):
    sdf0 = extract_geometry_channels(field, quantiles, scale=sdf_scale)
    outs = [sdf0]
    for s in scales[1:]:
        if s <= 1:
            continue
        outs.append(F.avg_pool2d(sdf0, kernel_size=s, stride=s))
    return outs


class GeometryGate(nn.Module):
    """Soft spatial gate with hard floor to prevent dead local path."""

    def __init__(self, hidden: int = 16, floor: float = 0.05):
        super().__init__()
        self.floor = float(floor)
        self.net = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(self, field: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        gx, gy = spatial_gradients(field)
        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        prox = 1.0 - sdf.abs().mean(dim=1, keepdim=True)
        raw = torch.sigmoid(self.net(torch.cat([grad, prox], dim=1)))
        return self.floor + (1.0 - self.floor) * raw


class SpectralFiLMRefine(nn.Module):
    """Fourier residual with SDF-FiLM (global) + spatial SDF inject."""

    def __init__(self, sdf_ch: int, width: int = 32, modes1: int = 24, modes2: int = 24):
        super().__init__()
        self.lift = nn.Conv2d(1, width, 1)
        self.sdf_spatial = nn.Conv2d(sdf_ch, width, 1)
        self.sdf_pool = nn.AdaptiveAvgPool2d(1)
        self.film = nn.Sequential(
            nn.Linear(sdf_ch, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.film[-1].bias.data[:width] = 1.0

        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, field: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        x = self.lift(field) + self.sdf_spatial(sdf)
        gamma, beta = self.film(self.sdf_pool(sdf).flatten(1)).chunk(2, dim=1)
        x = x * gamma[:, :, None, None] + beta[:, :, None, None]
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = self.smooth(x)
        return self.out(x)


class LocalGeoUNet(nn.Module):
    def __init__(self, in_ch: int, sdf_ch: int, base: int = 32, depth: int = 3):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch + sdf_ch, base, 3, padding=1)
        channels = [base * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList()
        self.sdf_proj = nn.ModuleList()
        for i in range(depth):
            self.downs.append(Down(channels[i], channels[i + 1]))
            self.sdf_proj.append(nn.Conv2d(sdf_ch, channels[i + 1], 1))
        self.mid = ResBlock(channels[-1])
        self.ups = nn.ModuleList(
            [Up(channels[i] + channels[i - 1], channels[i - 1]) for i in range(depth, 0, -1)]
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, base),
            nn.GELU(),
            nn.Conv2d(base, 1, 3, padding=1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, sdf_levels: Sequence[torch.Tensor]) -> torch.Tensor:
        h = F.gelu(self.in_conv(torch.cat([x, sdf_levels[0]], dim=1)))
        skips = [h]
        for i, down in enumerate(self.downs):
            h = down(h)
            sdf_i = sdf_levels[min(i + 1, len(sdf_levels) - 1)]
            if sdf_i.shape[-2:] != h.shape[-2:]:
                sdf_i = F.interpolate(sdf_i, size=h.shape[-2:], mode='bilinear', align_corners=False)
            h = h + self.sdf_proj[i](sdf_i)
            skips.append(h)
        h = self.mid(skips.pop())
        for up in self.ups:
            h = up(h, skips.pop())
        return self.out(h)


class GCFIHybriGeo(nn.Module):
    def __init__(
        self,
        coarse_net: nn.Module,
        sensor_dim: int = 25,
        grid=(200, 200),
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        sdf_scale: float = 5.0,
        refine_steps: int = 2,
        spectral_width: int = 32,
        spectral_modes: int = 24,
        local_base: int = 32,
        local_depth: int = 3,
        sensor_feat: int = 8,
        gate_floor: float = 0.05,
        use_film: bool = True,
    ):
        super().__init__()
        self.coarse_net = coarse_net
        self.quantiles = tuple(quantiles)
        self.sdf_scale = float(sdf_scale)
        self.refine_steps = max(1, int(refine_steps))
        self.use_local = True
        self.use_film = bool(use_film)
        n_sdf = len(self.quantiles)

        self.sensor_map = SensorToGrid(sensor_dim, out_channels=sensor_feat, grid=grid)
        self.gate = GeometryGate(hidden=16, floor=gate_floor)
        if self.use_film:
            self.global_refine = SpectralFiLMRefine(
                sdf_ch=n_sdf, width=spectral_width, modes1=spectral_modes, modes2=spectral_modes,
            )
        else:
            self.global_refine = SpectralRefineBlock(
                in_channels=1 + n_sdf, width=spectral_width,
                modes1=spectral_modes, modes2=spectral_modes,
            )
        self.local_refine = LocalGeoUNet(
            in_ch=1 + sensor_feat, sdf_ch=n_sdf, base=local_base, depth=local_depth,
        )

    def set_use_local(self, enabled: bool):
        self.use_local = bool(enabled)

    def _one_step(self, field: torch.Tensor, sensors: torch.Tensor):
        sdf_levels = sdf_pyramid(field, self.quantiles, self.sdf_scale, scales=(1, 2, 4))
        sdf0 = sdf_levels[0]
        if self.use_film:
            delta_g = self.global_refine(field, sdf0)
        else:
            delta_g = self.global_refine(torch.cat([field, sdf0], dim=1))

        if self.use_local:
            gate = self.gate(field, sdf0)
            sens = self.sensor_map(sensors)
            delta_l = self.local_refine(torch.cat([field, sens], dim=1), sdf_levels)
            delta = delta_g + gate * delta_l
        else:
            gate = torch.zeros(field.shape[0], 1, field.shape[2], field.shape[3], device=field.device, dtype=field.dtype)
            delta_l = torch.zeros_like(field)
            delta = delta_g
        return field + delta, sdf0, gate, delta_g, delta_l

    def forward(self, sensors: torch.Tensor, return_aux: bool = False):
        coarse = self.coarse_net(sensors)
        field = coarse
        sdf_last = gate_last = None
        delta_g_acc = delta_l_acc = None
        for _ in range(self.refine_steps):
            field, sdf_last, gate_last, dg, dl = self._one_step(field, sensors)
            delta_g_acc = dg if delta_g_acc is None else delta_g_acc + dg
            delta_l_acc = dl if delta_l_acc is None else delta_l_acc + dl
        if return_aux:
            return {
                'field': field,
                'coarse': coarse,
                'sdf_self': sdf_last,
                'gate': gate_last,
                'delta_global': delta_g_acc,
                'delta_local': delta_l_acc,
                'use_local': self.use_local,
            }
        return field
