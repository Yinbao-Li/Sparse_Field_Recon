"""Classical sparse-sensor reconstruction baselines (no deep learning).

OptimalInterpolation  best linear unbiased estimate with the training (climatological) covariance:
                      x̂ = μ + C_fs[:, k] (C_ss[k, k] + (σ² + r) I)⁻¹ (s_k − μ_s[k])
                      using only the present sensors k. Standard in oceanography (Gandin; Bretherton et al.).
GappyPOD              POD modes Φ of training anomalies; coefficients from the present sensors by ridge
                      regression; x̂ = μ + Φ a  (Everson & Sirovich 1995).

Both handle missing sensors and known noise σ natively. Fields and sensors are normalised (T/40).
"""
from __future__ import annotations

import torch


class _Base:
    def __init__(self, fields, positions):
        """fields (N,1,H,W) training fields (land = 0); positions (K,2)."""
        f = fields[:, 0].reshape(fields.shape[0], -1).double()
        self.shape = fields.shape[-2:]
        self.mu = f.mean(0)
        self.a = f - self.mu
        self.idx = (positions[:, 0] * self.shape[1] + positions[:, 1]).long()

    def _out(self, x):
        return x.float().view(-1, 1, *self.shape)


class OptimalInterpolation(_Base):
    def __init__(self, fields, positions, reg=1e-6):
        super().__init__(fields, positions)
        n = self.a.shape[0]
        a_s = self.a[:, self.idx]
        self.c_fs = (self.a.T @ a_s) / (n - 1)          # (HW, K)
        self.c_ss = (a_s.T @ a_s) / (n - 1)             # (K, K)
        self.reg = reg

    def to(self, dev):
        for n in ('mu', 'idx', 'c_fs', 'c_ss'):
            setattr(self, n, getattr(self, n).to(dev))
        self.a = None
        return self

    def __call__(self, s, keep, sigma_k=0.0, std=40.0):
        """sigma_k: float or (B,) tensor in Kelvin."""
        out_dtype = s.dtype
        s, keep = s.double(), keep.double()
        b, k = s.shape
        r = (s - self.mu[self.idx]) * keep
        if torch.is_tensor(sigma_k):
            noise = ((sigma_k.double().view(b, 1, 1) / std) ** 2 + self.reg)
        else:
            noise = (float(sigma_k) / std) ** 2 + self.reg
        km = keep.unsqueeze(2) * keep.unsqueeze(1)
        eye = torch.eye(k, dtype=s.dtype, device=s.device).unsqueeze(0)
        A = self.c_ss.unsqueeze(0) * km + eye * (noise * keep.unsqueeze(2) + (1 - keep).unsqueeze(2))
        w = torch.linalg.solve(A, r.unsqueeze(-1)).squeeze(-1) * keep
        return (self.mu + w @ self.c_fs.T).to(out_dtype).view(-1, 1, *self.shape)


class GappyPOD(_Base):
    def __init__(self, fields, positions, rank=40, ridge=1e-3):
        super().__init__(fields, positions)
        u, sv, vt = torch.linalg.svd(self.a, full_matrices=False)
        self.phi = vt[:rank].T * (sv[:rank] / (self.a.shape[0] - 1) ** 0.5)   # modes scaled by std
        self.rank, self.ridge = rank, ridge

    def __call__(self, s, keep, sigma_k=0.0, std=40.0):
        s, keep = s.double(), keep.double()
        r = (s - self.mu[self.idx]) * keep
        p = self.phi[self.idx]                                      # (K, r)
        out = []
        noise = (float(sigma_k) / std) ** 2 + self.ridge
        for i in range(s.shape[0]):
            pk = p * keep[i].unsqueeze(1)
            A = pk.T @ pk + noise * torch.eye(self.rank, dtype=s.dtype)
            coef = torch.linalg.solve(A, pk.T @ r[i])
            out.append(self.mu + self.phi @ coef)
        return self._out(torch.stack(out))
