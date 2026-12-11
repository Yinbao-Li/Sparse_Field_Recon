"""Noise- and mask-aware coarse FNO for PhysGeo-R.

Input layout everywhere: [s ⊙ m, 1 - m, σ_K]  (2·K + 1 values), where σ_K is the
sensor noise standard deviation in Kelvin (instrument spec; 0 = clean).

`RobustCoarse` keeps the trained clean FNO exactly as it is and adds a gated
latent residual:

    filled = s with missing sensors replaced by the mean of present ones (per sample)
    z      = FNO.fc(filled)                       (frozen clean encoder, 12×12 latent)
    z'     = z + gate(σ, #missing) · h([filled, 1 - m, σ])
    gate   = 1 - exp(-(σ / 0.05 K + #missing))    exactly 0 for clean, complete inputs

so clean accuracy is preserved by construction while h learns to undo noise and
missing sensors. Why: fine-tuning the clean FNO itself, even on clean data,
raised clean MAE from 0.0036 to 0.012-0.026 K.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_input(values: torch.Tensor, keep: torch.Tensor | None = None, sigma_k=0.0) -> torch.Tensor:
    """values (B,K) normalised readings; keep (B,K) 1 = present; sigma_k float or (B,1) in K."""
    if keep is None:
        keep = torch.ones_like(values)
    if not torch.is_tensor(sigma_k):
        sigma_k = torch.full((values.shape[0], 1), float(sigma_k), device=values.device, dtype=values.dtype)
    return torch.cat([values * keep, 1.0 - keep, sigma_k.view(-1, 1).to(values.dtype)], dim=1)


class RobustCoarse(nn.Module):
    def __init__(self, fno: nn.Module, k: int, hidden: int = 256, sigma_ref: float = 0.05):
        super().__init__()
        self.fno = fno
        self.k = k
        self.sigma_ref = sigma_ref
        n_lat = fno.fc_size[0] * fno.fc_size[1]
        self.h = nn.Sequential(
            nn.Linear(2 * k + 1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_lat),
        )
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)

    def split(self, x):
        k = self.k
        vals, missing, sig = x[:, :k], x[:, k:2 * k], x[:, 2 * k:2 * k + 1]
        keep = 1.0 - missing
        mean = (vals * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1.0)
        filled = vals * keep + mean * missing
        return filled, missing, sig

    def latent(self, x):
        filled, missing, sig = self.split(x)
        z = self.fno.fc(filled)
        gate = 1.0 - torch.exp(-(sig / self.sigma_ref + missing.sum(1, keepdim=True)))
        return z + gate * self.h(torch.cat([filled, missing, sig], dim=1))

    def forward(self, x):
        f = self.fno
        n = x.shape[0]
        z = self.latent(x).reshape(n, 1, f.fc_size[0], f.fc_size[1])
        z = f.embedding(z)
        z = f.conv_smooth(F.interpolate(z, scale_factor=2))
        z = F.interpolate(z, f.out_size)
        for conv, w in ((f.conv0, f.w0), (f.conv1, f.w1), (f.conv2, f.w2)):
            z = F.gelu(conv(z) + w(z))
        z = f.conv3(z) + f.w3(z)
        z = z.permute(0, 2, 3, 1)
        z = f.fc2(F.gelu(f.fc1(z)))
        return z.permute(0, 3, 1, 2)
