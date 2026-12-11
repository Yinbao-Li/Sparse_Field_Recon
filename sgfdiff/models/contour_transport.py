"""Contour transport: move the field's own contours to the right place instead of adding values.

    d, ρ  = net([u, SDF(u) at own quantile levels, sensor-support map, σ])   (zero-init)
    u'    = u + gate · ( u(x − d(x)) − u + ρ )
    gate  = 1 − exp(−(σ / 0.05 K + #missing))     → exactly u for clean, complete readings

A warp moves a contour together with its fine detail and keeps neighbouring contours ordered as
long as x − d(x) does not fold (penalised through the Jacobian). ρ is a small value residual.
Geometry: the SDF channels are self-extracted (no ground-truth contours).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.fno import SpectralConv2d


class ContourTransport(nn.Module):
    def __init__(self, positions, n_sdf, h, w, width=32, modes=16, max_disp=24.0, sigma_ref=0.05, std=50.0):
        super().__init__()
        self.h, self.w, self.max_disp, self.sigma_ref, self.std = h, w, max_disp, sigma_ref, std
        pos = torch.as_tensor(positions).long()
        rr, cc = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing='ij')
        # Gaussian support of each sensor (K,H,W), splatted with its keep flag at run time
        g = torch.exp(-((rr - pos[:, 0, None, None].float()) ** 2 + (cc - pos[:, 1, None, None].float()) ** 2)
                      / (2 * 20.0 ** 2))
        self.register_buffer('support', g, persistent=False)
        ys, xs = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        self.register_buffer('base_grid', torch.stack([gx, gy], -1).unsqueeze(0), persistent=False)
        cin = 1 + n_sdf + 1 + 1
        self.lift = nn.Conv2d(cin, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(3)])
        self.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(3)])
        self.local = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u, sdf, keep, sigma_k):
        """u (B,1,H,W) normalised; sdf (B,n,H,W); keep (B,K); sigma_k (B,) Kelvin."""
        b = u.shape[0]
        sup = torch.einsum('bk,khw->bhw', keep, self.support).unsqueeze(1)
        sig = (sigma_k.view(b, 1, 1, 1) / self.std).expand(b, 1, self.h, self.w)
        z = self.lift(torch.cat([u, sdf, sup, sig], 1))
        for i, (s, p) in enumerate(zip(self.spec, self.pw)):
            z = s(z) + p(z)
            z = F.gelu(z)
        z = self.local(z)
        out = self.head(z)
        d = torch.tanh(out[:, :2]) * self.max_disp                       # pixels, (dx, dy)
        rho = out[:, 2:3]
        scale = torch.tensor([2.0 / (self.w - 1), 2.0 / (self.h - 1)], device=u.device)
        grid = self.base_grid - d.permute(0, 2, 3, 1) * scale
        warped = F.grid_sample(u, grid, mode='bilinear', padding_mode='border', align_corners=True)
        gate = 1.0 - torch.exp(-(sigma_k.view(b, 1, 1, 1) / self.sigma_ref + (1 - keep).sum(1).view(b, 1, 1, 1)))
        return u + gate * (warped - u + rho), d, gate

    @staticmethod
    def regularisers(d):
        """Smoothness of d and a fold penalty on x − d(x) (Jacobian determinant ≥ 0.2)."""
        dxx = d[:, 0, :, 1:] - d[:, 0, :, :-1]
        dxy = d[:, 0, 1:, :] - d[:, 0, :-1, :]
        dyx = d[:, 1, :, 1:] - d[:, 1, :, :-1]
        dyy = d[:, 1, 1:, :] - d[:, 1, :-1, :]
        smooth = (dxx ** 2).mean() + (dxy ** 2).mean() + (dyx ** 2).mean() + (dyy ** 2).mean()
        a = 1 - dxx[:, :-1, :]
        e = 1 - dyy[:, :, :-1]
        det = a * e - dxy[:, :, :-1] * dyx[:, :-1, :]
        fold = F.relu(0.2 - det).mean()
        return smooth, fold
