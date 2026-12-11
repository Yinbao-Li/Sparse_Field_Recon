"""Physics for NOAA SST (weekly, 1° grid, 180×360, normalised T/40).

Known physics used (nothing learned, nothing from ground-truth contours):
  * land carries no sea temperature: the field lives on the ocean mask only;
  * seawater freezes at about −1.8 °C, so SST ≥ −1.8 °C (12 % of ocean pixels sit on it: sea ice);
  * heat moves by diffusion/advection inside the ocean, not across land: coasts are no-flux walls,
    longitude is periodic, and grid cells shrink as cos(latitude).

`OceanOperator` is the symmetric diffusion operator A (finite volume on the sphere, no-flux at
coasts) with mass matrix M = cos(lat). `green(ψ)` returns δ = (A + εM)⁻¹ M ψ, a smooth field change
that stays inside the basin where the correction is applied (solved by conjugate gradients,
differentiable through an implicit adjoint solve).
"""
from __future__ import annotations

import math

import torch

STD_C = 40.0
FLOOR_C = -1.8
FLOOR_N = FLOOR_C / STD_C


def apply_floor(u: torch.Tensor) -> torch.Tensor:
    """Hard freezing floor (normalised units)."""
    return torch.clamp(u, min=FLOOR_N)


class OceanOperator(torch.nn.Module):
    def __init__(self, ocean: torch.Tensor, eps_cells: float = 10.0, cos_min: float = 0.1):
        super().__init__()
        ocean = ocean.float().cpu().view(1, 1, *ocean.shape[-2:])
        h, w = ocean.shape[-2:]
        lat = (90.0 - (torch.arange(h).float() + 0.5) * 180.0 / h) * math.pi / 180.0
        c = torch.cos(lat).clamp_min(cos_min).view(1, 1, h, 1)
        lat_f = (90.0 - torch.arange(1, h).float() * 180.0 / h) * math.pi / 180.0
        c_f = torch.cos(lat_f).clamp_min(cos_min).view(1, 1, h - 1, 1)
        m = ocean
        # east face of every cell (periodic in longitude)
        w_e = (m * torch.roll(m, -1, dims=-1)) / c
        # south face between row i and i+1
        w_s = m[..., :-1, :] * m[..., 1:, :] * c_f
        self.register_buffer('ocean', m, persistent=False)
        self.register_buffer('w_e', w_e, persistent=False)
        self.register_buffer('w_s', w_s, persistent=False)
        self.register_buffer('mass', (c * m), persistent=False)
        self.eps = 1.0 / eps_cells ** 2

    def A(self, u):
        """Diffusion operator −div(∇u) with no-flux coasts (symmetric positive semi-definite)."""
        de = torch.roll(u, -1, dims=-1) - u
        fe = self.w_e * de                      # flux to the east neighbour
        out = -fe + torch.roll(fe, 1, dims=-1)
        ds = u[..., 1:, :] - u[..., :-1, :]
        fs = self.w_s * ds
        out[..., :-1, :] -= fs
        out[..., 1:, :] += fs
        return out * self.ocean

    def H(self, u):
        return self.A(u) + self.eps * self.mass * u

    def solve(self, rhs, iters=200, tol=1e-6):
        """CG for H x = rhs on ocean cells (batched)."""
        m = self.ocean
        x = torch.zeros_like(rhs)
        r = rhs * m
        p = r.clone()
        rs = (r * r).sum(dim=(1, 2, 3), keepdim=True)
        r0 = rs.clamp_min(1e-30)
        for _ in range(iters):
            hp = self.H(p)
            alpha = rs / (p * hp).sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-30)
            x = x + alpha * p
            r = r - alpha * hp
            rs_new = (r * r).sum(dim=(1, 2, 3), keepdim=True)
            if bool((rs_new / r0).max() < tol ** 2):
                break
            p = r + (rs_new / rs.clamp_min(1e-30)) * p
            rs = rs_new
        return x * m

    def green(self, psi):
        return _GreenFn.apply(psi, self)


class _GreenFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, psi, op):
        ctx.op = op
        with torch.no_grad():
            return op.solve(op.mass * psi)

    @staticmethod
    def backward(ctx, g):
        op = ctx.op
        with torch.no_grad():
            return op.mass * op.solve(g), None
