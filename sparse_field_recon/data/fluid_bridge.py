"""Bridge onto SGF-RecFNO Cylinder / Darcy loaders (read-only data)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

from torch.utils.data import DataLoader

from .heat_bridge import FIELD_IDS, _ensure_recfno


def _set_data_env(data_cfg: dict) -> None:
    _ensure_recfno(data_cfg['recfno_repo'])
    os.environ.setdefault('RECFNO_REPO_ROOT', data_cfg['recfno_repo'])
    data_root = data_cfg.get('data_root')
    if data_root:
        os.environ['RECFNO_DATA_ROOT'] = str(Path(data_root).resolve())
        # paths.py caches DATA_ROOT at import — force refresh if already imported
        if 'data.paths' in sys.modules:
            import importlib
            importlib.reload(sys.modules['data.paths'])
            if 'data.fluid_dataset' in sys.modules:
                importlib.reload(sys.modules['data.fluid_dataset'])


def build_cylinder_loaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    data_cfg = cfg['data']
    _set_data_env(data_cfg)

    from data.fluid_dataset import (  # noqa: WPS433
        CYLINDER_TEST,
        CYLINDER_TRAIN,
        CYLINDER_VAL,
        CylinderDataset,
    )

    mean = float(data_cfg.get('mean', 0.0))
    std = float(data_cfg.get('std', 1.0))
    field_std = float(data_cfg.get('field_std', std))

    train_i = data_cfg.get('train_index')
    val_i = data_cfg.get('val_index')
    test_i = data_cfg.get('test_index')
    train_idx = list(range(train_i[0], train_i[1])) if train_i else CYLINDER_TRAIN
    val_idx = list(range(val_i[0], val_i[1])) if val_i else CYLINDER_VAL
    test_idx = list(range(test_i[0], test_i[1])) if test_i else CYLINDER_TEST

    train_ds = CylinderDataset(train_idx, mean=mean, std=std)
    val_ds = CylinderDataset(val_idx, mean=mean, std=std)
    test_ds = CylinderDataset(test_idx, mean=mean, std=std)

    bs = int(data_cfg.get('batch_size', 16))
    nw = int(data_cfg.get('num_workers', 4))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)
    meta = {
        'field': 'cylinder',
        'field_id': FIELD_IDS['cylinder'],
        'mean': mean,
        'std': field_std,
        'n_train': len(train_ds),
        'n_val': len(val_ds),
        'n_test': len(test_ds),
        'sensor_dim': int(train_ds.observe.shape[-1]),
        'grid': tuple(train_ds.data.shape[-2:]),
    }
    return train_loader, val_loader, test_loader, meta


def build_field_loaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    field = str(cfg.get('field', 'heat')).lower()
    if field == 'heat':
        from .heat_bridge import build_heat_loaders
        return build_heat_loaders(cfg)
    if field == 'cylinder':
        return build_cylinder_loaders(cfg)
    raise ValueError(f'Unsupported field for GCFI loaders: {field}')
