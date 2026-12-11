"""GCFI-native end-to-end reconstructor for Heat polish.

sensors → coarse (RecFNO-class FNO) → differentiable SDF lift → spectral refine
(optional multi-step re-lift). Geometry is inside the forward, not a bolt-on head.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_field_recon.geometry.levelset_sdf import DEFAULT_QUANTILES, extract_geometry_channels


class SpectralConv2d(nn.Module):
    """Minimal 2D spectral convolution (same form as RecFNO / SGF-RecFNO)."""

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        return torch.einsum('bixy,ioxy->boxy', input, weights)

    def forward(self, x):
        b = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            b, self.out_channels, x.size(-2), x.size(-1) // 2 + 1,
            dtype=torch.cfloat, device=x.device,
        )
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1,
        )
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2,
        )
        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))


class SpectralRefineBlock(nn.Module):
    """Fourier residual refine on [field, SDF] — zero-init output (identity start)."""

    def __init__(self, in_channels, width=32, modes1=24, modes2=24):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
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
        self.out = nn.Conv2d(width, 1, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = self.lift(x)
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = self.smooth(x)
        return self.out(x)


class GCFIEmbedNet(nn.Module):
    """
    End-to-end GCFI:
      coarse = FNORecon(sensors)
      for t in 1..T:
          geom = soft_SDF(current)   # differentiable
          current = current + SpectralRefine([current, geom])
    """

    def __init__(
        self,
        coarse_net: nn.Module,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        sdf_scale: float = 5.0,
        refine_width: int = 32,
        refine_modes: int = 24,
        refine_steps: int = 1,
    ):
        super().__init__()
        self.coarse_net = coarse_net
        self.quantiles = tuple(quantiles)
        self.sdf_scale = float(sdf_scale)
        self.refine_steps = max(1, int(refine_steps))
        n_sdf = len(self.quantiles)
        self.refine_net = SpectralRefineBlock(
            in_channels=1 + n_sdf,
            width=refine_width,
            modes1=refine_modes,
            modes2=refine_modes,
        )

    def forward(self, sensors: torch.Tensor, return_aux: bool = False):
        coarse = self.coarse_net(sensors)
        field = coarse
        sdf_last = None
        delta_acc = None
        for _ in range(self.refine_steps):
            sdf = extract_geometry_channels(field, self.quantiles, scale=self.sdf_scale)
            delta = self.refine_net(torch.cat([field, sdf], dim=1))
            field = field + delta
            sdf_last = sdf
            delta_acc = delta if delta_acc is None else delta_acc + delta
        if return_aux:
            return {
                'field': field,
                'coarse': coarse,
                'sdf_self': sdf_last,
                'delta': delta_acc,
            }
        return field
