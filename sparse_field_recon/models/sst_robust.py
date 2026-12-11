"""Gap- and noise-robust SST reconstruction on top of a frozen clean model.

    x      = Voronoi input rebuilt from the sensors that are present
    u0     = frozen clean PhysGeo-R stage-1 model on x
    Δ      = g([x, u0, self-SDF(u0), distance to nearest present sensor, ocean])   small FNO, zero-init
    u      = floor((u0 + gate · Δ)) ⊙ ocean,   gate = 1 − exp(−(σ/0.05 K + #missing))
             (floor = freezing point −1.8 °C, kept after the correction)

Clean, complete readings give gate = 0, so clean accuracy is exactly the base model's.
Geometry guidance is the base model's own SDF (no ground-truth contours); the land mask
is a hard physical constraint.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.fno import SpectralConv2d
from sparse_field_recon.physics.sst_phys import apply_floor


class SensorGrid(nn.Module):
    """Voronoi map, mask, coordinates and distance-to-nearest-present-sensor."""

    def __init__(self, positions, h, w):
        super().__init__()
        rows = torch.arange(h).float()
        cols = torch.arange(w).float()
        rr, cc = torch.meshgrid(rows, cols, indexing='ij')
        pos = torch.as_tensor(positions).long()
        d2 = (rr.reshape(-1, 1) - pos[:, 0].float()) ** 2 + (cc.reshape(-1, 1) - pos[:, 1].float()) ** 2
        self.register_buffer('d2', d2, persistent=False)            # (HW, K)
        self.register_buffer('pos', pos, persistent=False)
        self.register_buffer('coor', torch.stack([cc / w, (h - 1 - rr) / h], 0), persistent=False)
        self.h, self.w = h, w

    def forward(self, s, keep):
        b = s.shape[0]
        # per sample, so memory stays at one (HW, K) table instead of B of them
        dmin, idx = [], []
        for i in range(b):
            d2 = self.d2.masked_fill((keep[i] < 0.5).unsqueeze(0), float('inf'))
            m, j = d2.min(-1)
            dmin.append(m); idx.append(j)
        dmin, idx = torch.stack(dmin), torch.stack(idx)
        grid = torch.gather(s, 1, idx).view(b, 1, self.h, self.w)
        mask = torch.zeros(b, 1, self.h, self.w, device=s.device, dtype=s.dtype)
        mask[:, 0, self.pos[:, 0], self.pos[:, 1]] = keep
        x = torch.cat([grid, mask, self.coor.unsqueeze(0).expand(b, -1, -1, -1)], 1)
        dist = (dmin.sqrt() / 50.0).view(b, 1, self.h, self.w)
        return x, dist


def region_keep(positions, n_drop, centre_idx):
    """Keep mask (B,K) that removes the n_drop sensors nearest to each sample's centre sensor.

    Models a regional outage (e.g. a basin's buoys failing together) rather than scattered gaps.
    """
    pos = torch.as_tensor(positions, device=centre_idx.device).float()
    d = ((pos.unsqueeze(0) - pos[centre_idx].unsqueeze(1)) ** 2).sum(-1)   # (B,K)
    order = d.argsort(1)
    keep = torch.ones_like(d)
    ar = torch.arange(pos.shape[0], device=d.device).unsqueeze(0)
    n_drop = torch.as_tensor(n_drop, device=d.device).view(-1, 1)
    drop_sorted = (ar < n_drop).float()
    keep.scatter_(1, order, 1 - drop_sorted)
    return keep


class ResidualFNO(nn.Module):
    def __init__(self, cin, width=32, modes=24, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(cin, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x):
        z = self.lift(x)
        for i, (s, p) in enumerate(zip(self.spec, self.pw)):
            z = s(z) + p(z)
            if i < len(self.spec) - 1:
                z = F.gelu(z)
        return self.proj(z)


class RobustSST(nn.Module):
    def __init__(self, base, positions, ocean, n_sdf, h=180, w=360, sigma_ref=0.05, width=32, modes=24,
                 floor=True, use_sdf=True, oi=None, open_gate=False):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.grid = SensorGrid(positions, h, w)
        self.register_buffer('ocean', ocean.float().view(1, 1, h, w), persistent=False)
        self.sigma_ref = sigma_ref
        self.floor = floor
        self.use_sdf = use_sdf
        self.oi = oi                      # classical optimal-interpolation prior (hybrid), or None
        self.open_gate = open_gate        # True: branch also acts on clean, complete input
        self.g = ResidualFNO(4 + 1 + n_sdf + 1 + 1 + (1 if oi is not None else 0), width, modes)

    def forward(self, s, keep, sigma_k, return_aux=False):
        """s, keep (B,K) normalised readings / 1 = present; sigma_k (B,) or float, Kelvin."""
        b = s.shape[0]
        if not torch.is_tensor(sigma_k):
            sigma_k = torch.full((b,), float(sigma_k), device=s.device)
        x, dist = self.grid(s, keep)
        self.base.eval()
        with torch.no_grad():
            aux = self.base(x, return_aux=True)
            u0 = aux['field'] * self.ocean
            sdf = aux['sdf_self'] if self.use_sdf else torch.zeros_like(aux['sdf_self'])
        gate = 1.0 - torch.exp(-(sigma_k.view(b, 1, 1, 1) / self.sigma_ref
                                 + (1 - keep).sum(1).view(b, 1, 1, 1)))
        feats = [x, u0, sdf, dist, self.ocean.expand(b, -1, -1, -1)]
        if self.oi is not None:
            with torch.no_grad():
                feats.append(self.oi(s, keep, sigma_k) * self.ocean)
        if self.open_gate:
            gate = torch.ones_like(gate)
        delta = self.g(torch.cat(feats, 1))
        u = u0 + gate * delta
        if self.floor:
            u = apply_floor(u)
        u = u * self.ocean
        if return_aux:
            return {'field': u, 'base': u0, 'delta': delta, 'gate': gate}
        return u
