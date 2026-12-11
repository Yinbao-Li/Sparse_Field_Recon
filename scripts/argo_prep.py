#!/usr/bin/env python3
"""Real-data test set: Argo near-surface temperature on the 1° weekly NOAA OISST grid.

Argo (Ifremer ERDDAP, pres <= 10 dbar, temp_qc = 1, position_qc = 1) is independent of this
OISST v2 weekly product (built from AVHRR + ships + buoys; Argo floats were only added in v2.1).
Each profile contributes its shallowest good reading; profiles are assigned to the weekly
snapshot whose 7-day window contains them and averaged per 1° ocean cell.

  python3 scripts/argo_prep.py prep    -> data/argo/argo_weekly.npz  (week, row, col, temp, n)
  python3 scripts/argo_prep.py check   -> agreement with OISST at the same cells (sanity check)
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np

RAW = data_file('argo_raw')
OUT = data_file('argo')
SST = data_file('sst', 'sst_weekly.mat')
EPOCH = np.datetime64('1800-01-01T00:00:00')


def oisst():
    with h5py.File(SST, 'r') as f:
        raw = np.asarray(f['sst'][:], dtype=np.float32)
        t = np.asarray(f['time'][0])
    cube = np.flip(raw.reshape(raw.shape[0], 360, 180).transpose(0, 2, 1), axis=1)   # row r <-> lat 89.5 - r (checked vs Argo)
    return cube, t


def prep():
    cube, tdays = oisst()
    ocean = ~np.isnan(cube[0])
    rows = []
    for f in sorted(glob.glob(str(RAW / 'argo_*.csv'))):
        a = np.genfromtxt(f, delimiter=',', skip_header=2, dtype=None, encoding='utf-8',
                          names=['plat', 'time', 'lat', 'lon', 'pres', 'temp', 'tqc', 'pqc'])
        if a.size == 0:
            continue
        a = np.atleast_1d(a)
        a = a[(a['pqc'] == 1) & np.isfinite(a['temp']) & (a['temp'] > -2.5) & (a['temp'] < 40)]
        days = (np.array([np.datetime64(s.rstrip('Z')) for s in a['time']]) - EPOCH) / np.timedelta64(1, 'D')
        # one reading per profile: the shallowest
        key = np.char.add(a['plat'].astype(str), a['time'].astype(str))
        order = np.lexsort((a['pres'], key))
        key, a, days = key[order], a[order], days[order]
        first = np.r_[True, key[1:] != key[:-1]]
        a, days = a[first], days[first]
        rows.append(np.stack([days, a['lat'], a['lon'], a['temp']], 1))
    p = np.concatenate(rows)
    w = np.searchsorted(tdays, p[:, 0])
    w = np.clip(w, 1, len(tdays) - 1)
    w = np.where(np.abs(tdays[w - 1] - p[:, 0]) <= np.abs(tdays[w] - p[:, 0]), w - 1, w)
    ok = np.abs(tdays[w] - p[:, 0]) <= 3.5
    r = (179 - np.floor(p[:, 1] + 90)).astype(int).clip(0, 179)
    c = np.floor(np.mod(p[:, 2], 360)).astype(int).clip(0, 359)
    ok &= ocean[r, c]
    w, r, c, temp = w[ok], r[ok], c[ok], p[ok, 3]
    cell = (w * 180 + r) * 360 + c
    u, inv, n = np.unique(cell, return_inverse=True, return_counts=True)
    tm = np.bincount(inv, temp) / n
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'argo_weekly.npz', week=u // (180 * 360), row=(u // 360) % 180, col=u % 360,
             temp=tm.astype(np.float32), n=n)
    wk = np.unique(u // (180 * 360))
    print(f'{len(p)} profiles -> {ok.sum()} in ocean/week windows -> {len(u)} cell-weeks over {len(wk)} weeks '
          f'(weeks {wk.min()}-{wk.max()}, median {np.median(np.bincount(u // (180 * 360))[wk]):.0f} cells/week)')


def check():
    cube, _ = oisst()
    d = np.load(OUT / 'argo_weekly.npz')
    o = cube[d['week'], d['row'], d['col']]
    e = d['temp'] - o
    res = {'n': int(len(e)), 'bias_K': float(e.mean()), 'mae_K': float(np.abs(e).mean()),
           'rmse_K': float(np.sqrt((e ** 2).mean())), 'corr': float(np.corrcoef(d['temp'], o)[0, 1])}
    # wrong-orientation control: unflipped rows should agree far worse
    o2 = cube[d['week'], 179 - d['row'], d['col']]
    res['mae_K_if_rows_flipped'] = float(np.nanmean(np.abs(d['temp'] - o2)))
    for sh in (-1, 1, 180):
        res[f'mae_K_lon_shift_{sh}'] = float(np.nanmean(np.abs(d['temp'] - cube[d['week'], d['row'], (d['col'] + sh) % 360])))
    print(json.dumps(res, indent=1))
    (OUT / 'argo_vs_oisst.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'prep': prep, 'check': check}[sys.argv[1]]()
