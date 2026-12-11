"""Self-physics operators for the Heat benchmark (PhysGeo-R).

    -div( kappa grad T ) = f,  insulated (Neumann) walls except a Dirichlet sink strip.

Calibrated on the stored Heat data (test 5000-5031), which does NOT follow
`generate_temperature6000.py` literally: the sink is on row 199 (cols 90..109),
and constant kappa fits best (negative implied-source mass 0.4% vs 1.9% for
kappa(T) = 1 + 0.05 (T - 298)). KAPPA_COEF keeps the nonlinear option.

Everything here acts on the *model's own* field. Nothing needs ground-truth
contours or the true source at inference.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MEAN_K, STD_K = 308.0, 50.0
L_DOMAIN, N_GRID = 0.1, 200
DX = L_DOMAIN / (N_GRID - 1)
T_REF = 298.0
KAPPA_COEF = 0.0       # 0.05 = generator script's law; 0 fits the stored data best
SRC_SCALE = 1.0e5          # source amplitudes are 3e4 .. 1.2e5 per bump
SINK_ROW, SINK_C0, SINK_C1 = N_GRID - 1, 90, 110


def to_kelvin(u: torch.Tensor) -> torch.Tensor:
    return u * STD_K + MEAN_K


def kappa(T: torch.Tensor) -> torch.Tensor:
    return 1.0 + KAPPA_COEF * (T - T_REF)


def implied_source(u: torch.Tensor) -> torch.Tensor:
    """r = -div(kappa(T) grad T) of a normalised field u (B,1,H,W), in SRC_SCALE units.

    Replicate padding = zero-flux wall, as in the generator's mirror BC.
    Differences are taken on u (not on T ~ 300 K) to keep float32 precision.
    """
    up = F.pad(u, (1, 1, 1, 1), mode='replicate')
    kp = kappa(to_kelvin(up))
    c = up[..., 1:-1, 1:-1]
    kc = kp[..., 1:-1, 1:-1]
    flux = 0.0
    for sl in ((slice(2, None), slice(1, -1)), (slice(None, -2), slice(1, -1)),
               (slice(1, -1), slice(2, None)), (slice(1, -1), slice(None, -2))):
        kn = 0.5 * (kc + kp[(..., *sl)])
        flux = flux + kn * (up[(..., *sl)] - c)
    return -flux * (STD_K / (DX ** 2) / SRC_SCALE)


def pde_mask(h: int = N_GRID, w: int = N_GRID, device=None, dtype=torch.float32) -> torch.Tensor:
    """1 where the PDE holds (interior, not the sink strip), 0 on the wall ring and sink."""
    m = torch.zeros(1, 1, h, w, device=device, dtype=dtype)
    m[..., 1:-1, 1:-1] = 1.0
    m[..., SINK_ROW, SINK_C0:SINK_C1] = 0.0
    return m


def sink_mask(h: int = N_GRID, w: int = N_GRID, device=None, dtype=torch.float32) -> torch.Tensor:
    m = torch.zeros(1, 1, h, w, device=device, dtype=dtype)
    m[..., SINK_ROW, SINK_C0:SINK_C1] = 1.0
    return m


def neumann_poisson_solve(rhs: torch.Tensor) -> torch.Tensor:
    """Solve Δ_h x = rhs with zero-flux walls (5-point stencil, grid units).

    Uses the even (half-sample) mirror extension, which diagonalises the
    replicate-padded Laplacian exactly. The zero mode (mean) is set to 0.
    """
    b, c, h, w = rhs.shape
    ext = torch.cat([rhs, rhs.flip(-1)], dim=-1)
    ext = torch.cat([ext, ext.flip(-2)], dim=-2)
    ft = torch.fft.rfft2(ext)
    ky = torch.arange(2 * h, device=rhs.device, dtype=rhs.dtype).view(-1, 1)
    kx = torch.arange(w + 1, device=rhs.device, dtype=rhs.dtype).view(1, -1)
    lam = (2 - 2 * torch.cos(torch.pi * ky / h)) + (2 - 2 * torch.cos(torch.pi * kx / w))
    lam[0, 0] = 1.0
    sol = ft / (-lam)
    sol[..., 0, 0] = 0.0
    x = torch.fft.irfft2(sol, s=(2 * h, 2 * w))[..., :h, :w]
    return x


def physics_correction(u: torch.Tensor, f_hat: torch.Tensor, r: torch.Tensor | None = None) -> torch.Tensor:
    """Linearised update δu so that the implied source of u+δu moves toward f_hat.

    -kappa Δ δT ≈ f_hat - r  →  Δ_h δT = -dx² (f_hat - r) SRC_SCALE / kappa
    Returned in normalised units.
    """
    if r is None:
        r = implied_source(u)
    m = pde_mask(*u.shape[-2:], device=u.device, dtype=u.dtype)
    k = kappa(to_kelvin(u))
    rhs = -(DX ** 2) * (f_hat - r) * SRC_SCALE / k * m
    rhs = rhs - rhs.mean(dim=(-2, -1), keepdim=True)
    dT = neumann_poisson_solve(rhs)
    return dT / STD_K


_SINK_BASIS: dict = {}


def _sink_basis(h, w, device, dtype):
    """N(e_j) for each sink cell j: zero-flux response to a unit point source there."""
    key = (h, w, str(device), dtype)
    if key not in _SINK_BASIS:
        cols = torch.arange(SINK_C0, SINK_C1, device=device)
        n = cols.numel()
        e = torch.zeros(n, 1, h, w, device=device, dtype=dtype)
        e[torch.arange(n), 0, SINK_ROW, cols] = 1.0
        e = e - e.mean(dim=(-2, -1), keepdim=True)
        basis = neumann_poisson_solve(e)                      # (n,1,H,W)
        A = basis[:, 0, SINK_ROW, SINK_C0:SINK_C1].T          # A[k, j] = N(e_j)[sink k]
        M = torch.zeros(n + 1, n + 1, device=device, dtype=torch.float64)
        M[:n, :n] = A.double()
        M[:n, n] = -1.0
        M[n, :n] = 1.0
        _SINK_BASIS[key] = (basis, torch.linalg.inv(M).to(dtype))
    return _SINK_BASIS[key]


def poisson_with_sink(rhs: torch.Tensor) -> torch.Tensor:
    """Solve Δ_h x = rhs with zero-flux walls and x = 0 on the whole sink strip.

    The net injected heat leaves through the sink: sink cells get point sources a_j
    with Σ a_j = -Σ rhs, chosen so the field is one common level λ on the strip,
    then λ is subtracted. Exact (Schur complement on 20 cells), no CG needed.
    """
    b, _, h, w = rhs.shape
    basis, Minv = _sink_basis(h, w, rhs.device, rhs.dtype)
    n = basis.shape[0]
    x0 = neumann_poisson_solve(rhs - rhs.mean(dim=(-2, -1), keepdim=True))
    total = rhs.sum(dim=(1, 2, 3))
    vec = torch.cat([-x0[:, 0, SINK_ROW, SINK_C0:SINK_C1], -total.view(b, 1)], dim=1)   # (b, n+1)
    sol = vec @ Minv.T
    a, lam = sol[:, :n], sol[:, n]
    x = x0 + torch.einsum('bj,jchw->bchw', a, basis)
    return x - lam.view(b, 1, 1, 1)
