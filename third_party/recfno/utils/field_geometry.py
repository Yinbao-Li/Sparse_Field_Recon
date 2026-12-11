# -*- coding: utf-8 -*-
"""Unified multi-branch level-set geometry for SGF-RecFNO.

Mathematical form (all tasks):

    G(u) = ⊕_b  SDF_{Q_b}( T_b(u) )

where T_b is a scalar transform (identity / abs / gradient / log1p∘gradient)
and SDF applies soft level-sets at data-driven quantile levels.

Task presets in :data:`GEOMETRY_PRESETS` instantiate branch lists discovered
on synthetic benchmarks (heat → cylinder → darcy) and consolidated on SST.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch

from utils.iso_geometry import (
    DEFAULT_QUANTILES,
    field_quantile_levels,
    soft_levelset_sdf,
    spatial_gradients,
)

TransformName = Literal['id', 'abs', 'grad', 'log1p_grad']
LocalScopeName = Literal['global', 'heuristic', 'learnable', 'hybrid']


@dataclass(frozen=True)
class GeometryBranch:
    """One scalar transform + multi-level soft level-set SDFs."""

    transform: TransformName
    name: str = 'field'
    lambda_sdf: float = 0.5
    fixed_levels: tuple[float, ...] = ()

    def channel_count(self, k: int, n_branches: int) -> int:
        if self.fixed_levels:
            return len(self.fixed_levels)
        if n_branches == 1:
            return k
        return k // 2


@dataclass(frozen=True)
class FieldGeometryConfig:
    """Geometry preset for a scalar reconstruction task."""

    kind: str
    label: str
    branches: tuple[GeometryBranch, ...]
    sdf_scale: float = 5.0
    lambda_grad: float = 0.1
    apply_ocean_mask: bool = False
    wake_col_start: int | None = None
    wake_field_weight: float = 1.0

    # Local / adaptive isocontour scope (mask on SDF loss + optional refine)
    # global: full-domain SDF (Heat default); heuristic / learnable / hybrid
    # for multi-scale fluids (Cylinder wake, Darcy fronts).
    local_scope: LocalScopeName = 'global'
    local_grad_quantile: float = 0.55
    local_mask_temperature: float = 0.05
    local_wake_boost: float = 1.5
    local_gate_hidden: int = 16
    local_mask_refine: bool = True
    lambda_local_coverage: float = 0.01
    local_coverage_target: float = 0.35

    # Minimal differential-geometry increment (level-set mean curvature match)
    # Default 0 keeps legacy SGF unchanged; enable via with_curvature(...) / CLI.
    lambda_curv: float = 0.0

    # --- backward-compatible aliases (legacy mode / weight names) ---

    @property
    def mode(self) -> str:
        if len(self.branches) == 1 and self.branches[0].transform == 'id':
            return 'single'
        if any(b.transform == 'abs' for b in self.branches):
            return 'wake'
        return 'dual'

    @property
    def quantiles(self) -> tuple:
        return DEFAULT_QUANTILES

    @property
    def grad_log1p(self) -> bool:
        return any(b.transform == 'log1p_grad' for b in self.branches)

    @property
    def include_zero_level(self) -> bool:
        return any(len(b.fixed_levels) > 0 for b in self.branches)

    @property
    def lambda_sdf_field(self) -> float:
        for b in self.branches:
            if b.name in ('field', 'abs'):
                return b.lambda_sdf
        return self.branches[0].lambda_sdf

    @property
    def lambda_sdf_grad(self) -> float:
        for b in self.branches:
            if b.name == 'grad':
                return b.lambda_sdf
        return 0.0

    @property
    def lambda_sdf_zero(self) -> float:
        for b in self.branches:
            if b.name == 'zero':
                return b.lambda_sdf
        return 0.0

    def num_sdf_channels(self, k: int) -> int:
        n = len(self.branches)
        return sum(b.channel_count(k, n) for b in self.branches)

    def split_quantiles(self, k: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """First/second half of K quantile levels (dual / wake layouts)."""
        q = tuple(_quantiles_for_k(k))
        half = k // 2
        return q[:half], q[half:]

    def branch_quantiles(self, branch_idx: int, k: int) -> tuple[float, ...]:
        n = len(self.branches)
        if n == 1:
            return _quantiles_for_k(k)
        q_lo, q_hi = self.split_quantiles(k)
        return q_lo if branch_idx == 0 else q_hi


def _quantiles_for_k(k: int) -> tuple[float, ...]:
    return tuple(i / (k + 1) for i in range(1, k + 1))


def with_local_scope(
    geometry: FieldGeometryConfig,
    scope: LocalScopeName,
    **overrides,
) -> FieldGeometryConfig:
    """Copy a preset with a different local-isocontour scope."""
    return replace(geometry, local_scope=scope, **overrides)


def with_curvature(
    geometry: FieldGeometryConfig,
    lambda_curv: float = 0.05,
    **overrides,
) -> FieldGeometryConfig:
    """Copy a preset with level-set mean-curvature loss weight."""
    return replace(geometry, lambda_curv=lambda_curv, **overrides)


# Exploration on synthetic tasks → unified branches on real SST
GEOMETRY_PRESETS = {
    'heat': FieldGeometryConfig(
        kind='value_levelset',
        label='Value level-sets (isotherm)',
        branches=(GeometryBranch('id', name='field', lambda_sdf=0.5),),
        local_scope='global',
    ),
    'cylinder': FieldGeometryConfig(
        kind='signed_magnitude_levelset',
        label='|ω| + |∇ω| level-sets, wake-weighted',
        branches=(
            GeometryBranch('abs', name='abs', lambda_sdf=0.1),
            GeometryBranch('grad', name='grad', lambda_sdf=0.1),
        ),
        lambda_grad=0.4,
        wake_col_start=60,
        wake_field_weight=3.0,
        local_scope='global',
        local_grad_quantile=0.50,
        local_wake_boost=1.5,
    ),
    'darcy': FieldGeometryConfig(
        kind='value_front_levelset',
        label='p + log(1+|∇p|) level-sets',
        branches=(
            GeometryBranch('id', name='field', lambda_sdf=0.15),
            GeometryBranch('log1p_grad', name='grad', lambda_sdf=0.4),
        ),
        lambda_grad=0.25,
        local_scope='global',
        local_grad_quantile=0.55,
        local_wake_boost=1.0,
    ),
    'ocean': FieldGeometryConfig(
        kind='unified_real_world',
        label='Unified value + front level-sets (SST)',
        branches=(
            GeometryBranch('id', name='field', lambda_sdf=0.2),
            GeometryBranch('log1p_grad', name='grad', lambda_sdf=0.35),
        ),
        lambda_grad=0.3,
        apply_ocean_mask=True,
    ),
    'ocean_r2': FieldGeometryConfig(
        kind='unified_real_world_r2',
        label='SST R2: lighter geometry, stronger field fit',
        branches=(
            GeometryBranch('id', name='field', lambda_sdf=0.08),
            GeometryBranch('log1p_grad', name='grad', lambda_sdf=0.18),
        ),
        lambda_grad=0.15,
        apply_ocean_mask=True,
    ),
}


def grad_magnitude(field: torch.Tensor, log1p: bool = False) -> torch.Tensor:
    gx, gy = spatial_gradients(field)
    gm = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    if log1p:
        return torch.log1p(gm)
    return gm


def apply_transform(field: torch.Tensor, transform: TransformName) -> torch.Tensor:
    if transform == 'id':
        return field
    if transform == 'abs':
        return field.abs()
    if transform == 'grad':
        return grad_magnitude(field, log1p=False)
    if transform == 'log1p_grad':
        return grad_magnitude(field, log1p=True)
    raise ValueError(f'unknown transform: {transform}')


def _fixed_level_sdf(field: torch.Tensor, level: float, scale: float) -> torch.Tensor:
    b = field.shape[0]
    levels = torch.full(
        (b, 1), level, device=field.device, dtype=field.dtype,
    )
    return soft_levelset_sdf(field, levels, scale=scale)


def _branch_sdf(
    scalar_field: torch.Tensor,
    quantiles: tuple[float, ...],
    scale: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if not quantiles:
        return scalar_field.new_zeros(scalar_field.shape[0], 0, *scalar_field.shape[-2:])
    if valid_mask is not None:
        levels = _masked_quantile_levels(scalar_field, quantiles, valid_mask)
    else:
        levels = field_quantile_levels(scalar_field, quantiles)
    return soft_levelset_sdf(scalar_field, levels, scale=scale)


def _mask_flat(valid_mask: torch.Tensor | None, batch_size: int, hw: int) -> torch.Tensor | None:
    """(B, H*W) bool mask; accepts (1,1,H,W) or (B,1,H,W)."""
    if valid_mask is None:
        return None
    if valid_mask.ndim == 4:
        if valid_mask.shape[0] == 1:
            flat = valid_mask[0, 0].reshape(-1).bool()
            return flat.unsqueeze(0).expand(batch_size, hw)
        return valid_mask.reshape(batch_size, hw).bool()
    if valid_mask.ndim == 2:
        return valid_mask.bool()
    return valid_mask.reshape(batch_size, hw).bool()


def _masked_quantile_levels(field, quantiles, valid_mask: torch.Tensor):
    """Per-sample quantiles on valid (ocean) pixels only."""
    b, _, h, w = field.shape
    flat = field.reshape(b, -1)
    mask = _mask_flat(valid_mask, b, h * w)
    q = torch.tensor(quantiles, device=field.device, dtype=field.dtype)
    levels = []
    for bi in range(b):
        vals = flat[bi, mask[bi]]
        if vals.numel() == 0:
            vals = flat[bi]
        levels.append(torch.quantile(vals, q))
    return torch.stack(levels, dim=0)


def extract_self_geometry(
    field: torch.Tensor,
    geometry: FieldGeometryConfig | None = None,
    quantiles=None,
    sdf_scale=None,
    k: int | None = None,
    valid_mask: torch.Tensor | None = None,
):
    """Build multi-level SDF maps from a predicted coarse field only."""
    geom = geometry or GEOMETRY_PRESETS['heat']
    scale = sdf_scale if sdf_scale is not None else geom.sdf_scale
    k = k or len(quantiles or geom.quantiles)
    mask = valid_mask if geom.apply_ocean_mask else None

    parts = []
    for idx, branch in enumerate(geom.branches):
        scalar = apply_transform(field, branch.transform)
        if branch.fixed_levels:
            for lv in branch.fixed_levels:
                parts.append(_fixed_level_sdf(scalar, lv, scale))
        else:
            q = tuple(quantiles) if quantiles is not None and len(geom.branches) == 1 else geom.branch_quantiles(idx, k)
            parts.append(_branch_sdf(scalar, q, scale, valid_mask=mask))

    sdf = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    levels = None
    if len(geom.branches) == 1 and not geom.branches[0].fixed_levels:
        q = tuple(quantiles) if quantiles is not None else _quantiles_for_k(k)
        levels = field_quantile_levels(field, q) if mask is None else _masked_quantile_levels(field, q, mask)
    return sdf, levels


def levelset_sdf_gt(
    target: torch.Tensor,
    geometry=None,
    quantiles=None,
    sdf_scale=None,
    k: int | None = None,
    valid_mask: torch.Tensor | None = None,
):
    """Ground-truth level-set SDF maps (SGF training loss)."""
    return extract_self_geometry(
        target,
        geometry=geometry,
        quantiles=quantiles,
        sdf_scale=sdf_scale,
        k=k,
        valid_mask=valid_mask,
    )


def sdf_channel_slices(geometry: FieldGeometryConfig, k: int) -> list[tuple[str, int, int]]:
    """Named channel ranges in the concatenated SDF tensor."""
    slices: list[tuple[str, int, int]] = []
    start = 0
    n = len(geometry.branches)
    for branch in geometry.branches:
        end = start + branch.channel_count(k, n)
        slices.append((branch.name, start, end))
        start = end
    return slices


def sdf_loss_weight(geometry: FieldGeometryConfig, branch: str) -> float:
    for b in geometry.branches:
        if b.name == branch:
            return b.lambda_sdf
    if branch == 'field' and geometry.branches:
        return geometry.branches[0].lambda_sdf
    raise KeyError(branch)
