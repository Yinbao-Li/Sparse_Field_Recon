"""Zero-init residual sensor denoiser placed in front of a frozen PhysGeo."""
from __future__ import annotations

import torch
import torch.nn as nn


class SensorDenoiseFrontEnd(nn.Module):
    """
    dirty sensors → cleaned sensors.
    Interprets the 25 Heat sensors as a 5×5 spatial grid and applies a small
    residual Conv stack (Laplace-smooth prior). Last layer zero-init → identity
    at start so frozen PhysGeo bifold accuracy is preserved on clean inputs.
    """

    def __init__(
        self,
        sensor_dim: int = 25,
        hidden: int = 32,
        grid: int = 5,
        residual_scale: float = 0.15,
    ):
        super().__init__()
        if sensor_dim != grid * grid:
            raise ValueError(f'sensor_dim={sensor_dim} must equal grid^2={grid * grid}')
        self.sensor_dim = sensor_dim
        self.grid = grid
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        if sensors.dim() > 2:
            sensors = sensors.reshape(sensors.shape[0], -1)
        b = sensors.shape[0]
        g = self.grid
        x = sensors.view(b, 1, g, g)
        # bounded residual: cannot leave the clean identity neighborhood too far
        delta = torch.tanh(self.net(x)).squeeze(1) * self.residual_scale
        return (sensors.view(b, g, g) + delta).reshape(b, self.sensor_dim)


class PhysGeoWithDenoise(nn.Module):
    def __init__(self, denoise: SensorDenoiseFrontEnd, physgeo: nn.Module):
        super().__init__()
        self.denoise = denoise
        self.physgeo = physgeo

    def forward(self, sensors: torch.Tensor, return_aux: bool = False):
        cleaned = self.denoise(sensors)
        out = self.physgeo(cleaned, return_aux=True)
        if return_aux:
            out = dict(out)
            out['sensors_clean_est'] = cleaned
            return out
        return out['field'] if isinstance(out, dict) else out
