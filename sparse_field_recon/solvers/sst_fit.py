"""PhysGeo-R stage ⑤ for SST: ocean-physics consistency fit at inference.

Correction δ = G ψ with G = (A + εM)⁻¹ M the ocean diffusion Green's operator (no-flux coasts,
periodic longitude, spherical cell areas). Minimising

    Σ_i keep_i (u0(p_i) + δ(p_i) − s_i)² / τ²  +  λ · δᵀ (A + εM) δ

has its minimiser in the span of the sensors' Green's functions (representer theorem):
δ = Σ_i α_i g_i, g_i = G e_i. That is Gaussian-process regression whose covariance is the
ocean physics itself, so corrections spread smoothly, stay inside the basin, and never jump
across land. Closed form per sample:

    α_keep = (G_kk + λ τ² I)⁻¹ r_keep,   r = s − u0(p)

τ = max(σ, τ_min) in Kelvin. Afterwards the freezing floor and land mask are applied again.
Nothing here uses ground-truth fields or contours.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sparse_field_recon.physics.sst_phys import STD_C, OceanOperator, apply_floor


@dataclass
class SSTFitConfig:
    eps_cells: float = 10.0     # screening length of the diffusion prior (grid cells ≈ degrees)
    lam: float = 1.0            # misfit-vs-smoothness balance
    tau_min: float = 0.05       # K
    amp: float = 1.0            # prior amplitude scale (G is multiplied by amp)
    cov: str = 'diffusion'      # 'diffusion' (physics) | 'climatology' (training covariance) | 'both'


class SSTConsistencyFit(torch.nn.Module):
    def __init__(self, ocean, positions, cfg: SSTFitConfig = SSTFitConfig(), oi=None):
        """oi: OptimalInterpolation (its training covariance), needed for cov = climatology / both."""
        super().__init__()
        self.cfg = cfg
        dev = ocean.device
        self.op = OceanOperator(ocean, eps_cells=cfg.eps_cells).to(dev)
        pos = torch.as_tensor(positions, device=dev).long()
        k = pos.shape[0]
        h, w = ocean.shape[-2:]
        e = torch.zeros(k, 1, h, w, device=dev)
        e[torch.arange(k), 0, pos[:, 0], pos[:, 1]] = 1.0
        cols = []
        with torch.no_grad():
            for i in range(0, k, 32):
                cols.append(self.op.solve(self.op.mass * e[i:i + 32], iters=2000, tol=1e-7))
        g = torch.cat(cols, 0)[:, 0]                      # (K, H, W)
        gs = g[:, pos[:, 0], pos[:, 1]]                   # (K, K), symmetric up to solver tolerance
        if cfg.cov != 'diffusion':
            gc = oi.c_fs.T.float().reshape(k, h, w).to(dev)
            gcs = oi.c_ss.float().to(dev)
            if cfg.cov == 'climatology':
                g, gs = gc, gcs
            else:   # both, each normalised by its mean sensor variance
                nd, nc = gs.diagonal().mean(), gcs.diagonal().mean()
                g, gs = g / nd + gc / nc, gs / nd + gcs / nc
        g, gs = g * cfg.amp, gs * cfg.amp
        self.register_buffer('g', g, persistent=False)
        self.register_buffer('gs', 0.5 * (gs + gs.T), persistent=False)
        self.register_buffer('pos', pos, persistent=False)
        self.register_buffer('ocean', ocean.float().view(1, 1, h, w), persistent=False)

    @torch.no_grad()
    def forward(self, u0, s, keep, sigma_k, floor=True):
        """u0 (B,1,H,W) normalised; s, keep (B,K); sigma_k float or (B,) Kelvin."""
        b, k = s.shape
        if not torch.is_tensor(sigma_k):
            sigma_k = torch.full((b,), float(sigma_k), device=s.device)
        tau = sigma_k.clamp_min(self.cfg.tau_min) / STD_C                     # normalised
        r = (s - u0[:, 0, self.pos[:, 0], self.pos[:, 1]]) * keep
        km = keep.unsqueeze(2) * keep.unsqueeze(1)
        eye = torch.eye(k, device=s.device).unsqueeze(0)
        a = self.gs.unsqueeze(0) * km + eye * (self.cfg.lam * tau.view(b, 1, 1) ** 2 * keep.unsqueeze(2)
                                               + (1 - keep).unsqueeze(2))
        alpha = torch.linalg.solve(a, r.unsqueeze(-1)).squeeze(-1) * keep
        delta = torch.einsum('bk,khw->bhw', alpha, self.g).unsqueeze(1)
        u = u0 + delta
        if floor:
            u = apply_floor(u)
        return u * self.ocean
