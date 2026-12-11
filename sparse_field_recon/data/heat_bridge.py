"""Thin bridge onto SGF-RecFNO Heat loaders (read-only data)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

from torch.utils.data import DataLoader, Subset

FIELD_IDS = {
    'heat': 0,
    'cylinder': 1,
    'darcy': 2,
    'sst': 3,
}


def _ensure_recfno(repo: str):
    root = str(Path(repo).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def build_heat_loaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    data_cfg = cfg['data']
    _ensure_recfno(data_cfg['recfno_repo'])
    # Prefer canonical data under the RecFNO tree unless user overrides.
    os.environ.setdefault('RECFNO_REPO_ROOT', data_cfg['recfno_repo'])
    if data_cfg.get('data_root'):
        os.environ.setdefault('RECFNO_DATA_ROOT', str(Path(data_cfg['data_root']).resolve()))

    from data.dataset import HeatDataset  # noqa: WPS433  (after path inject)

    mean = float(data_cfg.get('mean', 308.0))
    std = float(data_cfg.get('std', 50.0))
    tr = data_cfg['train_index']
    va = data_cfg['val_index']
    te = data_cfg['test_index']
    train_ds = HeatDataset(list(range(tr[0], tr[1])), mean=mean, std=std)
    val_ds = HeatDataset(list(range(va[0], va[1])), mean=mean, std=std)
    test_ds = HeatDataset(list(range(te[0], te[1])), mean=mean, std=std)

    bs = int(data_cfg.get('batch_size', 8))
    nw = int(data_cfg.get('num_workers', 4))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)
    meta = {
        'field': 'heat',
        'field_id': FIELD_IDS['heat'],
        'mean': mean,
        'std': std,
        'n_train': len(train_ds),
        'n_val': len(val_ds),
        'n_test': len(test_ds),
        'sensor_dim': train_ds.observe.shape[-1],
        'grid': tuple(train_ds.data.shape[-2:]),
    }
    return train_loader, val_loader, test_loader, meta


def overfit_subset_loader(loader: DataLoader, n: int, batch_size: int, num_workers: int = 0) -> DataLoader:
    """First `n` samples of an existing loader's dataset for sanity overfitting."""
    ds = loader.dataset
    n = min(n, len(ds))
    return DataLoader(Subset(ds, list(range(n))), batch_size=batch_size, shuffle=True, num_workers=num_workers)
