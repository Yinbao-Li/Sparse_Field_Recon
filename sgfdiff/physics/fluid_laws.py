"""Contour laws for Darcy pressure and cylinder-wake vorticity (verified on ground truth,
notes/CONTOUR_LAWS.md). All act on the model's OWN field; no labels.

Darcy  −∇·(a∇p) = f > 0  ⇒  no interior pressure minimum (minimum principle).
       Penalty: depth of every interior local minimum, relu(min of 4 neighbours − p).
Cylinder (vorticity ω, wake = columns ≥ WAKE_COL)
       • spacing law in each shed vortex core: area enclosed by level c is linear in ln(ω0/c)
         (Lamb–Oseen); penalty = residual of that linear fit, relative to the core area
       • circulation of consecutive same-sign vortices does not grow downstream
       • zero vorticity at the inflow (first columns)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

WAKE_COL = 50


# ----------------------------------------------------------------------------- Darcy
def interior_minima_depth(p: torch.Tensor, border: int = 2) -> torch.Tensor:
    """p (B,1,H,W). Per-pixel depth of strict local minima vs 4-neighbours (0 elsewhere)."""
    up = F.pad(p, (1, 1, 1, 1), mode='replicate')
    nb = torch.stack([up[..., 2:, 1:-1], up[..., :-2, 1:-1], up[..., 1:-1, 2:], up[..., 1:-1, :-2]], 0).amin(0)
    depth = F.relu(nb - p)
    m = torch.zeros_like(p)
    m[..., border:-border, border:-border] = 1.0
    return depth * m


def darcy_law_loss(p: torch.Tensor) -> torch.Tensor:
    scale = (p.amax(dim=(1, 2, 3)) - p.amin(dim=(1, 2, 3))).detach().clamp_min(1e-6).view(-1, 1, 1, 1)
    return (interior_minima_depth(p) / scale).sum(dim=(1, 2, 3)).mean()


def darcy_minima_count(p: torch.Tensor, rel_tol: float = 1e-6) -> torch.Tensor:
    with torch.no_grad():
        scale = (p.amax(dim=(1, 2, 3)) - p.amin(dim=(1, 2, 3))).view(-1, 1, 1, 1)
        return (interior_minima_depth(p) > rel_tol * scale).sum(dim=(1, 2, 3)).float()


# ----------------------------------------------------------------------------- cylinder
def _cores(w: torch.Tensor, rel_thr=0.3, max_cores=10, radius=10):
    """Detached peak detection of shed vortices: list per sample of (row, col, sign)."""
    out = []
    with torch.no_grad():
        for f in w[:, 0]:
            wake = f[:, WAKE_COL:]
            thr = rel_thr * wake.abs().max()
            pool = F.max_pool2d(wake.abs()[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0]
            pk = (wake.abs() == pool) & (wake.abs() > thr)
            rr, cc = torch.nonzero(pk, as_tuple=True)
            vals = wake.abs()[rr, cc]
            order = vals.argsort(descending=True)[:max_cores]
            out.append([(int(rr[i]), int(cc[i]) + WAKE_COL, int(torch.sign(wake[rr[i], cc[i]]))) for i in order])
    return out


def cylinder_law_loss(w: torch.Tensor, radius=10, levels=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), eps_rel=0.03):
    """Spacing-law residual + downstream circulation growth + inflow vorticity (all ≥ 0)."""
    b, _, h, wd = w.shape
    cores = _cores(w, radius=radius)
    lv = torch.tensor(levels, device=w.device, dtype=w.dtype)
    x = torch.log(1.0 / lv)                                   # ln(ω0/c), c = level·ω0
    xc = x - x.mean()
    spacing, growth, n_sp, n_gr = 0.0, 0.0, 0, 0
    for i in range(b):
        circ = []
        for (r, c, s) in cores[i]:
            r0, r1, c0, c1 = max(r - radius, 0), min(r + radius + 1, h), max(c - radius, 0), min(c + radius + 1, wd)
            patch = s * w[i, 0, r0:r1, c0:c1]
            w0 = patch.max()
            eps = eps_rel * w0.detach().clamp_min(1e-6)
            area = torch.sigmoid((patch.unsqueeze(0) - (lv * w0).view(-1, 1, 1)) / eps).sum(dim=(1, 2))   # (L,)
            a_c = area - area.mean()
            slope = (a_c * xc).sum() / (xc * xc).sum()
            resid = a_c - slope * xc
            spacing = spacing + (resid ** 2).mean() / area.mean().detach().clamp_min(1.0) ** 2
            n_sp += 1
            circ.append((c, s, (F.relu(patch)).sum()))
        for sgn in (1, -1):
            seq = sorted([(c, g) for c, s_, g in circ if s_ == sgn], key=lambda t: t[0])
            for (c_a, g_a), (c_b, g_b) in zip(seq[:-1], seq[1:]):
                growth = growth + F.relu(g_b - g_a) / g_a.detach().clamp_min(1e-6)
                n_gr += 1
    inflow = w[..., :, :3].abs().mean() / w.abs().amax().detach().clamp_min(1e-6)
    sp = spacing / max(n_sp, 1)
    gr = growth / max(n_gr, 1)
    return sp, gr, inflow


def cylinder_law_metrics(w: torch.Tensor):
    """Hard diagnostics: mean spacing-law R², share of downstream circulation increases, inflow |ω| ratio."""
    with torch.no_grad():
        b, _, h, wd = w.shape
        cores = _cores(w)
        lv = torch.tensor((0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), device=w.device, dtype=w.dtype)
        x = torch.log(1.0 / lv); xc = x - x.mean()
        r2s, inc, tot = [], 0, 0
        for i in range(b):
            circ = []
            for (r, c, s) in cores[i]:
                r0, r1, c0, c1 = max(r - 10, 0), min(r + 11, h), max(c - 10, 0), min(c + 11, wd)
                patch = s * w[i, 0, r0:r1, c0:c1]
                w0 = patch.max()
                area = (patch.unsqueeze(0) > (lv * w0).view(-1, 1, 1)).float().sum(dim=(1, 2))
                a_c = area - area.mean()
                ss = (a_c ** 2).sum()
                if ss > 0:
                    slope = (a_c * xc).sum() / (xc * xc).sum()
                    r2s.append(float(1 - ((a_c - slope * xc) ** 2).sum() / ss))
                circ.append((c, s, float(F.relu(patch).sum())))
            for sgn in (1, -1):
                seq = sorted([(c, g) for c, s_, g in circ if s_ == sgn])
                for (_, ga), (_, gb) in zip(seq[:-1], seq[1:]):
                    inc += int(gb > ga * 1.02); tot += 1
        return {'spacing_r2': float(sum(r2s) / max(len(r2s), 1)),
                'circ_increase_rate': inc / max(tot, 1),
                'inflow_ratio': float(w[..., :, :3].abs().mean() / w.abs().amax())}
