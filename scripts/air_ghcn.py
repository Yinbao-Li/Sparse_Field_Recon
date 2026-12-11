#!/usr/bin/env python3
"""Second real-data, unseen-layout test: global monthly near-surface air-temperature anomalies from real stations.

Truth for training: NOAA-CIRES-DOE 20th Century Reanalysis v3 monthly 2 m air temperature (1° grid). 20CRv3
assimilates surface PRESSURE only, so its temperatures are independent of thermometer readings.
Real inputs / independent scores: GHCN-Monthly v4 (QC-adjusted) station means.
Both are converted to anomalies from their own 1951-1980 monthly climatology (standard for station records,
removes elevation offsets). Splits by time: train 1850-1980, tuning 1981-1990, test 1991-2015 (modern network).

The estimators, losses and evaluation are exactly those of scripts/sst_argo.py; this module only swaps the data
(it sets that module's data globals and calls its train / tune / evaluate). Training layouts: half random, half
historical station networks of the training years (positions only; values always from the reanalysis).

  python3 scripts/air_ghcn.py prep
  python3 scripts/air_ghcn.py train --arm direct --seed 0      (same CLI as sst_argo.py)
  python3 scripts/air_ghcn.py tune
  python3 scripts/air_ghcn.py eval --arms direct direct_plain direct_oi full --seeds 0 1 2
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
RAW = data_file('airtemp_raw')
DATA = data_file('airtemp')
Y0 = 1806                                  # first month of 20CRv3 monthly file
H, W = 180, 360                            # lat -89..90 (row r <-> lat -89 + r), lon 0..359
BASE = (1951, 1981)


def m_index(year, month=1):
    return (year - Y0) * 12 + (month - 1)


def prep():
    DATA.mkdir(parents=True, exist_ok=True)
    with h5py.File(RAW / 'air.2m.mon.mean.nc', 'r') as f:
        lat = f['lat'][:]
        air = np.asarray(f['air'][:], dtype=np.float32)          # (T, 181, 360) K, lat ascending
        hours = np.asarray(f['time'][:])
    assert lat[0] == -90 and lat[-1] == 90
    air = air[:, 1:, :]                                          # drop the -90 pole row -> lat -89..90
    T = air.shape[0]
    clim = np.stack([air[m_index(BASE[0], m + 1):m_index(BASE[1]):12].mean(0) for m in range(12)])
    anom = air - clim[np.arange(T) % 12]
    days = hours / 24.0
    np.save(DATA / 'anom.npy', anom.astype(np.float32))
    np.save(DATA / 'days.npy', days)
    # ---- stations
    inv = {}
    for line in open(next((RAW / 'ghcn').glob('*/*.inv'))):
        inv[line[:11]] = (float(line[12:20]), float(line[21:30]))
    vals = {}                                                    # id -> (T,) °C, NaN missing
    for line in open(next((RAW / 'ghcn').glob('*/*.dat'))):
        sid, yr = line[:11], int(line[11:15])
        if line[15:19] != 'TAVG' or yr < Y0 or yr >= Y0 + T // 12:
            continue
        v = vals.setdefault(sid, np.full(T, np.nan, np.float32))
        for m in range(12):
            raw = int(line[19 + 8 * m:24 + 8 * m])
            qc = line[25 + 8 * m]
            if raw != -9999 and qc == ' ':
                v[m_index(yr, m + 1)] = raw / 100.0
    rows = []
    for sid, v in vals.items():
        base = v[m_index(BASE[0]):m_index(BASE[1])].reshape(-1, 12)
        ok = (~np.isnan(base)).sum(0)
        if (ok < 15).any():                                      # need a baseline for every calendar month
            continue
        a = v - np.nanmean(base, 0)[np.arange(T) % 12]
        la, lo = inv[sid]
        r = int(np.clip(np.round(la) + 89, 0, H - 1)); c = int(np.round(lo) % 360)
        t = np.flatnonzero(~np.isnan(a))
        rows.append(np.stack([t, np.full_like(t, r), np.full_like(t, c), a[t]], 1))
    p = np.concatenate(rows)
    cell = (p[:, 0].astype(np.int64) * H + p[:, 1].astype(np.int64)) * W + p[:, 2].astype(np.int64)
    u, inv_, n = np.unique(cell, return_inverse=True, return_counts=True)
    tm = np.bincount(inv_, p[:, 3]) / n
    np.savez(DATA / 'stations_monthly.npz', week=u // (H * W), row=(u // W) % H, col=u % W, temp=tm.astype(np.float32), n=n)
    per = np.bincount(u // (H * W), minlength=T)
    o = anom[u // (H * W), (u // W) % H, u % W]
    print(f'{len(rows)} stations with 1951-80 baseline; cell-months {len(u)}; cells/month median '
          f'{np.median(per[m_index(1991):]):.0f} (test), {np.median(per[m_index(1850):m_index(1981)]):.0f} (train); '
          f'station-vs-20CR anomaly MAE {np.abs(tm - o).mean():.3f} K, corr {np.corrcoef(tm, o)[0, 1]:.3f}')


def configure():
    import torch
    import sst_argo as S
    anom = np.load(DATA / 'anom.npy')
    days = np.load(DATA / 'days.npy')
    mask = np.ones((H, W), bool)
    S.H, S.W = H, W
    S.STD, S.FLOOR = 5.0, -1e9
    S.TRAIN, S.VAL, S.TEST0 = range(m_index(1850), m_index(1981)), range(m_index(1981), m_index(1991)), m_index(1991)
    S.LEVELS = (-2.0, -1.0, 0.0, 1.0, 2.0)
    S.ARGO = DATA / 'stations_monthly.npz'
    S.OUT = ROOT / 'notes/runs/airtemp' if not os.environ.get('AMP_AUG') else ROOT / f"notes/runs/airtemp_amp{os.environ['AMP_AUG']}"
    S.load_cube = lambda: (anom, mask, days)
    # historical station networks of the training years (positions only) for half of the training layouts
    d = np.load(S.ARGO)
    tr = (d['week'] >= S.TRAIN.start) & (d['week'] < S.TRAIN.stop)
    cells = d['row'][tr].astype(np.int64) * W + d['col'][tr]
    weeks = d['week'][tr]
    hist = [np.sort(cells[weeks == w]) for w in np.unique(weeks)]
    hist = [h for h in hist if len(h) >= 300]
    rand_layout = S.random_layout

    def layout(rng, ocean_idx, lat_w):
        if hist and rng.random() < 0.5:
            h = hist[int(rng.integers(len(hist)))]
            k = int(rng.integers(max(len(h) // 4, 1), len(h) // 2 + 1))
            return np.sort(rng.choice(h, size=k, replace=False))
        return rand_layout(rng, ocean_idx, lat_w)
    S.random_layout = layout
    _ = torch
    return S


if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        prep()
    else:
        S = configure()
        import runpy  # noqa: F401
        sys.argv = ['sst_argo.py'] + sys.argv[1:]
        # re-run sst_argo's CLI with the patched module state
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('mode', choices=['train', 'tune', 'eval'])
        ap.add_argument('--arm', default='direct')
        ap.add_argument('--arms', nargs='+', default=['direct', 'direct_plain', 'direct_oi', 'full'])
        ap.add_argument('--seed', type=int, default=0)
        ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
        ap.add_argument('--iters', type=int, default=15000)
        ap.add_argument('--bs', type=int, default=4)
        ap.add_argument('--lr', type=float, default=1e-3)
        ap.add_argument('--lambda-sdf', type=float, default=0.1)
        ap.add_argument('--lambda-phys', type=float, default=0.5)
        ap.add_argument('--val-every', type=int, default=500)
        ap.add_argument('--max-weeks', type=int, default=0)
        ap.add_argument('--tag', default='')
        ap.add_argument('--cpu', action='store_true')
        ap.add_argument('--in-frac', type=float, default=0.5)
        a = ap.parse_args(sys.argv[1:])
        S.IN_FRAC = a.in_frac
        {'train': S.train, 'tune': S.tune, 'eval': S.evaluate}[a.mode](a)
