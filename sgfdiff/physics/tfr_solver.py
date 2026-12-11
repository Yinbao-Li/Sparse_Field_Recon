"""Exact, differentiable GPU solver for the TFR-HSS finite-volume heat problem.

    A_BC θ = φ,   θ = T − u_D,   A_BC = A_N + c U Uᵀ   (c = 2k/h², U selects the sink cells)

A_N (5-point, cell-centred, insulated walls) is diagonalised by the orthonormal DCT-II. It is singular
(constant mode), so we write A_BC = M + V C Vᵀ with M = A_N + β 1 1ᵀ (invertible, still DCT-diagonal)
and V = [U, 1], C = diag(c, …, c, −β), and apply Woodbury. Everything is dense batched matmuls on the GPU,
so autograd works through the solve. Identical (to round-off) to the sparse LU used to generate the data.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def dct_matrix(n, dtype=torch.float64):
    i = torch.arange(n, dtype=dtype)
    C = torch.cos(math.pi * (i.view(1, -1) + 0.5) * i.view(-1, 1) / n) * math.sqrt(2.0 / n)
    C[0] /= math.sqrt(2.0)
    return C                                                   # rows = basis vectors, orthonormal


class TFRSolver(torch.nn.Module):
    def __init__(self, sink_cells, n=200, k=1.0, h=0.1 / 200, dtype=torch.float64):
        super().__init__()
        self.n, self.k, self.h = n, k, h
        a = k / h ** 2
        self.c = 2 * a
        C = dct_matrix(n, dtype)
        lam1 = 2 - 2 * torch.cos(math.pi * torch.arange(n, dtype=dtype) / n)
        lam = a * (lam1.view(-1, 1) + lam1.view(1, -1))
        beta = a                                              # any β > 0; scale-matched for conditioning
        lam[0, 0] = beta * n * n
        self.register_buffer('C', C)
        self.register_buffer('inv_lam', 1.0 / lam)
        sink = torch.as_tensor(list(sink_cells))
        self.register_buffer('sink', sink)
        m = len(sink)
        V = torch.zeros(n * n, m + 1, dtype=dtype)
        V[sink, torch.arange(m)] = 1.0
        V[:, m] = 1.0
        Cd = torch.full((m + 1,), self.c, dtype=dtype); Cd[m] = -beta
        MiV = self._minv(V.T.reshape(m + 1, n, n)).reshape(m + 1, -1).T          # (n², m+1)
        S = torch.diag(1.0 / Cd) + V.T @ MiV
        self.register_buffer('V', V)
        self.register_buffer('MiV', MiV)
        self.register_buffer('Sinv', torch.linalg.inv(S))

    def _minv(self, b):                                       # b (B, n, n)
        C = self.C.to(b.dtype)
        return C.T @ ((C @ b @ C.T) * self.inv_lam.to(b.dtype)) @ C

    def forward(self, phi):
        """phi (B, n, n) source (W/m²) → θ = T − u_D (K). Runs in the solver dtype."""
        dt = phi.dtype
        b = phi.to(self.C.dtype)
        y = self._minv(b)
        yf = y.reshape(len(b), -1)
        corr = (yf @ self.V) @ self.Sinv.T @ self.MiV.T        # Vᵀ M⁻¹ b → S⁻¹ → M⁻¹ V
        return (yf - corr).reshape(b.shape).to(dt)

    def green_cols(self, flat_idx):
        """G e_i for the given flat cell indices → (len, n, n)."""
        e = torch.zeros(len(flat_idx), self.n * self.n, dtype=self.C.dtype, device=self.C.device)
        e[torch.arange(len(flat_idx)), torch.as_tensor(flat_idx, device=e.device)] = 1.0
        return self.forward(e.reshape(-1, self.n, self.n))


if __name__ == '__main__':
    import sys
    import time
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'scripts'))
    import gen_tfrhss as G
    import h5py
    dev = torch.device('cuda')
    with h5py.File(G.OUT / 'tfrhss_a_random.h5', 'r') as hf:
        for split, where in (('test', 'top'), ('test_ood', 'left')):
            F = torch.from_numpy(hf[f'{split}/F'][:16].astype(np.float64)).to(dev)
            T = torch.from_numpy(hf[f'{split}/T'][:16].astype(np.float64)).to(dev)
            s = TFRSolver(G.sink_faces(where)).to(dev)
            torch.cuda.synchronize(); t0 = time.time()
            th = s(F)
            torch.cuda.synchronize()
            print(split, 'max |err| K', float((th + G.UD - T).abs().max()), 'time/16', round(time.time() - t0, 4))
            th32 = s(F.float())
            print('  float32 path max err', float((th32.double() + G.UD - T).abs().max()))
