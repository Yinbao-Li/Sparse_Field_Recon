"""End-to-end Sparse Field Reconstruction pipeline: Stage-A → geometry → residual FM refinement."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from sparse_field_recon.geometry import extract_geometry_channels
from .fm_denoiser import ConditionalFMNet
from .stage_a import StageANet


class SGFDiffPipeline(nn.Module):
    def __init__(
        self,
        stage_a: StageANet,
        fm: ConditionalFMNet,
        quantiles: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        sdf_scale: float = 5.0,
        use_geometry: bool = True,
        freeze_stage_a: bool = True,
        residual_mode: bool = True,
    ):
        super().__init__()
        self.stage_a = stage_a
        self.fm = fm
        self.quantiles = tuple(quantiles)
        self.sdf_scale = sdf_scale
        self.use_geometry = use_geometry
        self.residual_mode = residual_mode
        if freeze_stage_a:
            for p in self.stage_a.parameters():
                p.requires_grad = False
            self.stage_a.eval()

    @torch.no_grad()
    def coarse_and_geom(self, sensors: torch.Tensor):
        coarse = self.stage_a(sensors)
        if not self.use_geometry:
            return coarse, None
        geom = extract_geometry_channels(coarse, self.quantiles, scale=self.sdf_scale)
        return coarse, geom

    def fm_loss(
        self,
        sensors: torch.Tensor,
        target: torch.Tensor,
        field_id: torch.Tensor,
        geom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """OT-CFM over residual(target - coarse) by default."""
        b = target.shape[0]
        with torch.no_grad():
            coarse, auto_geom = self.coarse_and_geom(sensors)
        if self.use_geometry and geom is None:
            geom = auto_geom

        base = target - coarse if self.residual_mode else target
        t = torch.rand(b, device=target.device, dtype=target.dtype)
        noise = torch.randn_like(base)
        t_ = t.view(b, 1, 1, 1)
        x_t = (1.0 - t_) * base + t_ * noise
        v_target = noise - base
        v_pred = self.fm(x_t, t, sensors, field_id, geom, coarse=coarse)
        return torch.mean((v_pred - v_target) ** 2)

    @torch.no_grad()
    def sample(
        self,
        sensors: torch.Tensor,
        field_id: torch.Tensor,
        steps: int = 20,
        n_samples: int = 1,
    ):
        """Sample residual from noise, then add it back to the Stage-A coarse field."""
        coarse, geom = self.coarse_and_geom(sensors)
        b, _, h, w = coarse.shape
        outs = []
        dt = 1.0 / steps
        for _ in range(n_samples):
            x = torch.randn(b, 1, h, w, device=sensors.device, dtype=sensors.dtype)
            for i in range(steps):
                t_val = 1.0 - i * dt
                t = torch.full((b,), t_val, device=sensors.device, dtype=sensors.dtype)
                v = self.fm(x, t, sensors, field_id, geom, coarse=coarse)
                x = x - dt * v
            refined = coarse + x if self.residual_mode else x
            outs.append(refined)
        samples = torch.stack(outs, dim=1)
        mean = samples.mean(dim=1)
        std = samples.std(dim=1, unbiased=False)
        return {'samples': samples, 'mean': mean, 'std': std, 'coarse': coarse, 'geom': geom}
