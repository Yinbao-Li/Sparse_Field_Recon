"""Differentiable GPU solver for steady Darcy flow  −∇·(a ∇u) = f  on the unit square.

Cell-centred finite volumes on an N×N grid (h = 1/N), harmonic-mean face permeability, Dirichlet data g on the
four walls imposed at the faces (flux 2 a_cell (u − g)/h²). Solved by batched preconditioned conjugate gradients;
the preconditioner is the constant-coefficient Dirichlet Laplacian (diagonal in the orthonormal DST-II basis)
scaled by each sample's mean permeability.

Gradients use the implicit-function theorem (no unrolling of CG): with residual R(u, a) = A(a)u − b(a),
    ∂L/∂a = −(∂R/∂a)ᵀ λ,   A(a) λ = ∂L/∂u   (A symmetric),
and ∂L/∂f = λ, ∂L/∂g via autograd of R.
"""
from __future__ import annotations

import math

import torch


def dst2_matrix(n, dtype=torch.float64):
    i = torch.arange(n, dtype=dtype)
    k = torch.arange(1, n + 1, dtype=dtype)
    S = torch.sin(math.pi * k.view(-1, 1) * (i.view(1, -1) + 0.5) / n) * math.sqrt(2.0 / n)
    S[-1] /= math.sqrt(2.0)
    return S


def _faces(a):
    """Harmonic-mean face permeabilities: vertical (B, N-1, N) and horizontal (B, N, N-1)."""
    av = 2 * a[:, 1:, :] * a[:, :-1, :] / (a[:, 1:, :] + a[:, :-1, :])
    ah = 2 * a[:, :, 1:] * a[:, :, :-1] / (a[:, :, 1:] + a[:, :, :-1])
    return av, ah


def apply_A(u, a, h):
    """A(a) u for zero boundary data (B, N, N)."""
    av, ah = _faces(a)
    out = torch.zeros_like(u)
    dv = av * (u[:, 1:, :] - u[:, :-1, :])
    dh = ah * (u[:, :, 1:] - u[:, :, :-1])
    out[:, :-1, :] -= dv; out[:, 1:, :] += dv
    out[:, :, :-1] -= dh; out[:, :, 1:] += dh
    bw = torch.zeros_like(u)                                   # Dirichlet faces: 2 a_cell
    bw[:, 0, :] += 2 * a[:, 0, :]; bw[:, -1, :] += 2 * a[:, -1, :]
    bw[:, :, 0] += 2 * a[:, :, 0]; bw[:, :, -1] += 2 * a[:, :, -1]
    return (out + bw * u) / h ** 2


def rhs(a, f, g, h):
    """b = f + boundary terms. g: dict side → (B, N) boundary values or None (zero)."""
    b = f.clone()
    if g is not None:
        for side, val in g.items():
            if side == 'top':
                b[:, 0, :] = b[:, 0, :] + 2 * a[:, 0, :] * val / h ** 2
            elif side == 'bottom':
                b[:, -1, :] = b[:, -1, :] + 2 * a[:, -1, :] * val / h ** 2
            elif side == 'left':
                b[:, :, 0] = b[:, :, 0] + 2 * a[:, :, 0] * val / h ** 2
            elif side == 'right':
                b[:, :, -1] = b[:, :, -1] + 2 * a[:, :, -1] * val / h ** 2
    return b


class _Precond:
    def __init__(self, n, h, dev, dtype):
        self.S = dst2_matrix(n, dtype).to(dev)
        lam = (2 - 2 * torch.cos(math.pi * torch.arange(1, n + 1, dtype=dtype, device=dev) / n)) / h ** 2
        self.inv = 1.0 / (lam.view(-1, 1) + lam.view(1, -1))

    def __call__(self, r, abar):
        S = self.S
        return S.T @ ((S @ r @ S.T) * self.inv) @ S / abar.view(-1, 1, 1)


_PC = {}


def pcg(a, b, h, tol=1e-8, maxit=500, x0=None):
    n = a.shape[-1]
    key = (n, a.device, a.dtype)
    if key not in _PC:
        _PC[key] = _Precond(n, h, a.device, a.dtype)
    M = _PC[key]
    abar = a.mean((1, 2))
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - apply_A(x, a, h)
    z = M(r, abar); p = z.clone()
    rz = (r * z).sum((1, 2))
    bn = b.flatten(1).norm(dim=1).clamp_min(1e-30)
    for it in range(maxit):
        Ap = apply_A(p, a, h)
        alpha = rz / (p * Ap).sum((1, 2)).clamp_min(1e-300)
        x = x + alpha.view(-1, 1, 1) * p
        r = r - alpha.view(-1, 1, 1) * Ap
        if (r.flatten(1).norm(dim=1) / bn).max() < tol:
            break
        z = M(r, abar)
        rz_new = (r * z).sum((1, 2))
        p = z + (rz_new / rz.clamp_min(1e-300)).view(-1, 1, 1) * p
        rz = rz_new
    return x


class DarcySolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, f, gtop, gbot, gleft, gright, h):
        g = {'top': gtop, 'bottom': gbot, 'left': gleft, 'right': gright}
        with torch.no_grad():
            u = pcg(a, rhs(a, f, g, h), h)
        ctx.save_for_backward(a, f, gtop, gbot, gleft, gright, u)
        ctx.h = h
        return u

    @staticmethod
    def backward(ctx, gu):
        a, f, gt, gb, gl, gr, u = ctx.saved_tensors
        h = ctx.h
        with torch.no_grad():
            lam = pcg(a, gu.contiguous(), h)
        with torch.enable_grad():
            a_ = a.detach().requires_grad_(True)
            gs = [x.detach().requires_grad_(True) for x in (gt, gb, gl, gr)]
            R = apply_A(u.detach(), a_, h) - rhs(a_, f.detach(), dict(zip(('top', 'bottom', 'left', 'right'), gs)), h)
            grads = torch.autograd.grad(R, [a_] + gs, grad_outputs=lam, allow_unused=True)
        ga = -grads[0]
        gg = [None if x is None else -x for x in grads[1:]]
        return (ga, lam, *gg, None)


def solve(a, f, g=None, h=None):
    """a, f (B, N, N); g dict of boundary values (B, N) (missing sides = 0). Differentiable in a, f, g."""
    n = a.shape[-1]
    h = 1.0 / n if h is None else h
    z = torch.zeros(a.shape[0], n, dtype=a.dtype, device=a.device)
    g = g or {}
    dt = a.dtype                                    # solve in float64 (PCG to 1e-8), return in the caller's dtype
    d = lambda x: x.double()  # noqa: E731
    u = DarcySolve.apply(d(a), d(f), d(g.get('top', z)), d(g.get('bottom', z)), d(g.get('left', z)),
                         d(g.get('right', z)), h)
    return u.to(dt)


if __name__ == '__main__':
    import time
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    torch.manual_seed(0)
    dev = torch.device('cuda'); n = 64; h = 1 / n
    a = torch.where(torch.randn(2, n, n, device=dev) > 0, 12.0, 3.0).double()
    f = torch.ones(2, n, n, device=dev, dtype=torch.float64)
    g = {'top': 0.01 * torch.sin(math.pi * torch.linspace(0, 1, n, device=dev, dtype=torch.float64)).expand(2, n)}
    t0 = time.time(); u = solve(a, f, g); torch.cuda.synchronize(); print('pcg time', round(time.time() - t0, 3))
    # reference: dense operator from apply_A columns (small n)
    an = a[0].cpu()
    E = torch.eye(n * n, dtype=torch.float64).reshape(-1, n, n)
    cols = torch.cat([apply_A(E[i:i + 512], an.expand(min(512, n * n - i), n, n), h) for i in range(0, n * n, 512)])
    A = sp.csc_matrix(cols.reshape(n * n, n * n).T.numpy())
    bref = rhs(a[:1].cpu(), f[:1].cpu(), {'top': g['top'][:1].cpu()}, h)[0].reshape(-1).numpy()
    uref = spla.spsolve(A, bref).reshape(n, n)
    print('max |u − u_ref| / max|u|', float(np.abs(u[0].cpu().numpy() - uref).max() / np.abs(uref).max()))
    print('symmetric', float(abs(A - A.T).max()))
    # gradient check vs finite differences (log a)
    la = torch.log(a).clone().requires_grad_(True)
    w = torch.randn_like(f)
    L = (solve(torch.exp(la), f, g) * w).sum(); L.backward()
    d = torch.randn_like(la) * 1e-4
    with torch.no_grad():
        fd = ((solve(torch.exp(la + d), f, g) * w).sum() - (solve(torch.exp(la - d), f, g) * w).sum()) / 2
    print('grad check: autograd', float((la.grad * d).sum()), 'finite diff', float(fd))
