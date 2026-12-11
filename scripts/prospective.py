#!/usr/bin/env python3
"""Prospective test of the teacher criterion on NEW gridded products (pre-registered in
notes/prospective/PREREGISTRATION.md). For each product:

  prep       : regrid to the pipeline grid, write the cube / anomalies and the matching in-situ file
  criterion  : CPU only, no training -- tune the OI noise level on the pre-test period, then score OI and the
               sensor-corrected product at held-out sensors; append m = (OI - CORR)/OI and the frozen prediction
               to notes/prospective/predictions.json (append-only)
  train/eval : delegated to sst_argo.py's train / evaluate with the patched data globals (same as air_ghcn.py)

SST products (monthly, OISST 1-degree grid, row 0 = 89.5N, col c = c+0.5E), scored against Argo floats aggregated to
calendar months: train 1950-2009, validation 2010-2014/06 (OI noise tuned on the
first three Argo months, 2014-04..06), test 2014-07 .. 2018-06.
Air-temperature products (monthly anomalies from their own 1951-80 climatology, 20CRv3 grid of air_ghcn.py),
scored against GHCN-M v4: train 1850|1948-1980, tuning 1981-1990, test 1991-.

  python3 scripts/prospective.py prep hadisst
  python3 scripts/prospective.py criterion hadisst
  python3 scripts/prospective.py train hadisst --arm direct --seed 0
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import datetime as dt
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
RAW = data_file('prospective_raw')
DATA = data_file('prospective')
PRED = ROOT / 'notes/prospective/predictions.json'
EPOCH = dt.date(1800, 1, 1)

SST_PRODUCTS = {'hadisst': 'hadisst_sst.nc', 'cobe2': 'cobe2_sst.mon.mean.nc', 'ersst5': 'ersst5_sst.mnmean.nc',
                'oisst_monthly': None}
AIR_PRODUCTS = {'ncep1': 'ncep1_air.2m.mon.mean.nc', '20cr2c': '20cr2c_air.2m.mon.mean.nc'}
Y_SST0, Y_SST1 = 1950, 2018                  # monthly cube 1950-01 .. 2018-06
N_SST = (Y_SST1 - Y_SST0) * 12 + 6


def mi(year, month, y0=Y_SST0):
    return (year - y0) * 12 + month - 1


def mid_days(n, y0):
    return np.array([(dt.date(y0 + k // 12, k % 12 + 1, 15) - EPOCH).days for k in range(n)], np.float64)


def read_nc(path, var):
    """netCDF3 via scipy or netCDF4/HDF5 via h5py; returns dict of arrays with scale/offset/fill applied."""
    out = {}
    try:
        import h5py
        f = h5py.File(path, 'r')
        get = lambda k: f[k]
        attrs = lambda k: dict(f[k].attrs)
    except OSError:
        from scipy.io import netcdf_file
        f = netcdf_file(path, 'r', mmap=False)
        get = lambda k: f.variables[k]
        attrs = lambda k: f.variables[k]._attributes
    names = [k for k in ('lat', 'latitude') if k in (f.keys() if hasattr(f, 'keys') else f.variables)][0], \
            [k for k in ('lon', 'longitude') if k in (f.keys() if hasattr(f, 'keys') else f.variables)][0]
    for k, key in zip(('lat', 'lon', 'time', var), (*names, 'time', var)):
        a = np.asarray(get(key)[:], dtype=np.float64)
        at = attrs(key)
        fv = [at.get(x) for x in ('_FillValue', 'missing_value') if at.get(x) is not None]
        for v in fv:
            v = np.asarray(v, dtype=np.float64).ravel()[0]
            a[a == v] = np.nan
        sc, of = at.get('scale_factor'), at.get('add_offset')
        if sc is not None:
            a = a * float(np.asarray(sc).ravel()[0])
        if of is not None:
            a = a + float(np.asarray(of).ravel()[0])
        out[k] = a
    out['time_units'] = attrs('time').get('units')
    if isinstance(out['time_units'], bytes):
        out['time_units'] = out['time_units'].decode()
    return out


def times_to_ym(t, units):
    """'days|hours since YYYY-M-D ...' -> list of (year, month)."""
    unit, _, origin = units.partition(' since ')
    y, m, d = [int(float(x)) for x in origin.strip().split()[0].split('-')]
    base = dt.datetime(y, m, d)
    mul = {'days': 1.0, 'hours': 1 / 24}[unit.strip()]
    return [((base + dt.timedelta(days=float(v) * mul)).year, (base + dt.timedelta(days=float(v) * mul)).month) for v in t]


def regrid(field, lat, lon, lat_t, lon_t):
    """Bilinear on a periodic longitude; field (T, nlat, nlon) with NaN for land -> (T, len(lat_t), len(lon_t))."""
    from scipy.interpolate import RegularGridInterpolator
    if lat[0] > lat[-1]:
        lat, field = lat[::-1], field[:, ::-1]
    lon = np.mod(lon, 360); o = np.argsort(lon); lon, field = lon[o], field[:, :, o]
    lon = np.r_[lon[-1] - 360, lon, lon[0] + 360]
    field = np.concatenate([field[:, :, -1:], field, field[:, :, :1]], 2)
    LA, LO = np.meshgrid(np.clip(lat_t, lat[0], lat[-1]), np.mod(lon_t, 360), indexing='ij')
    pts = np.stack([LA.ravel(), LO.ravel()], 1)
    out = np.empty((field.shape[0], len(lat_t), len(lon_t)), np.float32)
    for k in range(field.shape[0]):
        out[k] = RegularGridInterpolator((lat, lon), field[k], bounds_error=False)(pts).reshape(LA.shape)
    return out


# ----------------------------------------------------------------------------------------------- SST
def prep_sst(name):
    import sst_argo as S
    lat_t, lon_t = np.linspace(89.5, -89.5, 180), np.arange(360) + 0.5
    _, oi_ocean, t_w = S.load_cube()
    if name == 'oisst_monthly':                       # consistency check: OISST weekly averaged to months
        c, _, _ = S.load_cube()
        ym = [((EPOCH + dt.timedelta(days=float(v))).year, (EPOCH + dt.timedelta(days=float(v))).month) for v in t_w]
        cube = np.full((N_SST, 180, 360), np.nan, np.float32)
        for k in range(N_SST):
            sel = [i for i, (y, m) in enumerate(ym) if mi(y, m) == k]
            if sel:
                cube[k] = c[sel].mean(0)
        first = np.flatnonzero(~np.isnan(cube[:, 90, 180]))[0]
        cube[:first] = np.nan                             # OISST starts 1981-11: only usable for test-period scoring
    else:
        src = RAW / SST_PRODUCTS[name]
        if src.suffix == '.gz':
            src = src.with_suffix('')
        if not src.exists() and (RAW / (src.name + '.gz')).exists():
            with gzip.open(RAW / (src.name + '.gz')) as fi, open(src, 'wb') as fo:
                shutil.copyfileobj(fi, fo)
        d = read_nc(src, 'sst')
        f = d['sst']
        f[f < -5] = -1.8                                  # HadISST sea ice (-1000) -> freezing point
        f[f > 45] = np.nan
        ym = times_to_ym(d['time'], d['time_units'])
        keep = [i for i, (y, m) in enumerate(ym) if 0 <= mi(y, m) < N_SST]
        assert len(keep) == N_SST, (name, len(keep))
        cube = regrid(f[keep], d['lat'], d['lon'], lat_t, lon_t)
    ocean = oi_ocean & np.isfinite(cube[-1]) & np.isfinite(cube[N_SST - 60])
    cube = np.where(ocean[None], np.nan_to_num(cube, nan=0.0), 0.0).astype(np.float32)
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(DATA / f'{name}_cube.npy', cube); np.save(DATA / f'{name}_ocean.npy', ocean)
    # Argo floats aggregated to calendar months (same cells, OISST grid)
    a = np.load(data_file('argo', 'argo_weekly.npz'))
    mon = np.array([mi((EPOCH + dt.timedelta(days=float(t_w[w]))).year, (EPOCH + dt.timedelta(days=float(t_w[w]))).month)
                    for w in a['week']])
    cell = a['row'] * 360 + a['col']
    ok = ocean.ravel()[cell] & (mon >= 0) & (mon < N_SST)
    key = mon[ok] * 64800 + cell[ok]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    wsum = np.bincount(inv, a['n'][ok]); tm = np.bincount(inv, a['temp'][ok] * a['n'][ok]) / wsum
    np.savez(DATA / f'{name}_argo_monthly.npz', week=u // 64800, row=(u % 64800) // 360, col=u % 360,
             temp=tm.astype(np.float32), n=wsum.astype(np.int64))
    per = np.bincount(u // 64800, minlength=N_SST)
    print(f'{name}: cube {cube.shape}, ocean cells {ocean.sum()}, Argo cell-months {len(u)}, '
          f'months with floats {np.count_nonzero(per)}, median cells/month {np.median(per[per > 0]):.0f}')


def configure_sst(name):
    import sst_argo as S
    cube = np.load(DATA / f'{name}_cube.npy'); ocean = np.load(DATA / f'{name}_ocean.npy')
    t = mid_days(N_SST, Y_SST0)
    # Argo file starts 2014-04: the first three float months tune the OI noise level, the rest are the test set
    t0 = mi(1982, 1) if name == 'oisst_monthly' else mi(1950, 1)
    S.TRAIN, S.VAL, S.TEST0 = range(t0, mi(2010, 1)), range(mi(2010, 1), mi(2014, 7)), mi(2014, 7)
    S.ARGO = DATA / f'{name}_argo_monthly.npz'
    S.OUT = ROOT / 'notes/runs/prospective' / name
    S.load_cube = lambda: (cube, ocean, t)
    return S


# ----------------------------------------------------------------------------------------------- air temperature
def prep_air(name):
    import air_ghcn as A
    d = read_nc(RAW / AIR_PRODUCTS[name], 'air')
    ym = times_to_ym(d['time'], d['time_units'])
    T20 = np.load(A.DATA / 'anom.npy', mmap_mode='r').shape[0]           # 20CRv3 timeline, months from 1806
    lat_t, lon_t = np.arange(-89, 91, dtype=np.float64), np.arange(360, dtype=np.float64)
    f = regrid(d['air'], d['lat'], d['lon'], lat_t, lon_t)
    anom = np.full((T20, 180, 360), np.nan, np.float32)
    idx = np.array([A.m_index(y, m) for y, m in ym])
    ok = (idx >= 0) & (idx < T20)
    anom[idx[ok]] = f[ok]
    base = anom[A.m_index(A.BASE[0]):A.m_index(A.BASE[1])]
    assert np.isfinite(base).all(), 'product does not cover the 1951-80 baseline'
    clim = np.stack([base[m::12].mean(0) for m in range(12)])
    anom = anom - clim[np.arange(T20) % 12]
    first = int(idx[ok].min()); last = int(idx[ok].max())
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(DATA / f'{name}_anom.npy', np.nan_to_num(anom).astype(np.float32))
    json.dump({'first': first, 'last': last}, open(DATA / f'{name}_span.json', 'w'))
    print(f'{name}: months {first}..{last} of the 20CRv3 timeline ({ym[0]}..{ym[-1]})')


def configure_air(name):
    import air_ghcn as A
    S = A.configure()
    anom = np.load(DATA / f'{name}_anom.npy'); span = json.load(open(DATA / f'{name}_span.json'))
    days = np.load(A.DATA / 'days.npy')
    S.TRAIN = range(max(A.m_index(1850), span['first']), A.m_index(1981))
    S.OUT = ROOT / 'notes/runs/prospective' / (name + ('_noisepool' if os.environ.get('NOISE_POOL') else '') + (f"_amp{os.environ['AMP_AUG']}" if os.environ.get('AMP_AUG') else ''))
    S.load_cube = lambda: (anom, np.ones((180, 360), bool), days)
    end = span['last'] + 1
    _aw = S.argo_weeks
    S.argo_weeks = lambda lo, hi: _aw(lo, min(hi, end))
    return S


def configure(name):
    return configure_sst(name) if name in SST_PRODUCTS else configure_air(name)


# ----------------------------------------------------------------------------------------------- criterion (CPU)
def criterion(name):
    import torch
    S = configure(name)
    cube, ocean_np, t = S.load_cube()
    dev = torch.device('cpu')
    prior = S.Prior(cube, ocean_np, t, dev)
    # OI noise level on the pre-test period (same grid and procedure as sst_argo.tune, on CPU)
    wk = S.argo_weeks(S.VAL.start, S.TEST0)
    scan = {}
    for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        e = []
        for w, (cells, y) in wk.items():
            a, b = S.split(w, cells)
            m, _ = prior.posterior(w, torch.from_numpy(cells[a]).long(), torch.from_numpy(y[a]), s, std=False)
            e.append(np.abs(m.view(-1).numpy()[cells[b]] - y[b]).mean())
        scan[s] = float(np.mean(e))
    sigma = min(scan, key=scan.get)
    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / 'oi_sigma.json').write_text(json.dumps({'sigma': sigma, 'scan': scan, 'weeks': sorted(wk)}, indent=1))
    # score OI, raw product and sensor-corrected product on the test period (same code as sst_teacher_resolvable)
    import sst_teacher_resolvable as R
    R.S = S
    R.main()
    res = json.loads((S.OUT / 'teacher_resolvable.json').read_text())
    m = (res['oi'] - res['product_corrected']) / res['oi']
    pred = 'learner beats OI' if m >= 0.05 else ('learner does not beat OI' if m <= 0.03 else 'no prediction')
    rec = {'product': name, 'utc': dt.datetime.utcnow().isoformat(timespec='seconds'), 'sigma': sigma,
           'oi': res['oi'], 'product_raw': res['product'], 'product_corrected': res['product_corrected'],
           'relative_margin': m, 'prediction': pred, 'n_periods': res['n_weeks'],
           'prereg_sha256': (ROOT / 'notes/prospective/PREREGISTRATION.sha256').read_text().split()[0]}
    PRED.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(PRED.read_text()) if PRED.exists() else []
    assert not any(r['product'] == name for r in log), f'{name} already predicted; predictions are append-only'
    log.append(rec)
    PRED.write_text(json.dumps(log, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    mode, name = sys.argv[1], sys.argv[2]
    _rest = sys.argv[3:]
    sys.argv = sys.argv[:1]
    if mode == 'prep':
        (prep_sst if name in SST_PRODUCTS else prep_air)(name)
    elif mode == 'criterion':
        criterion(name)
    else:                                       # train / tune / eval through sst_argo's CLI with patched globals
        S = configure(name)
        import air_ghcn  # noqa: F401  (same argument set)
        sys.argv = ['prospective.py', mode] + _rest
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('mode', choices=['train', 'tune', 'eval'])
        ap.add_argument('--arm', default='direct')
        ap.add_argument('--arms', nargs='+', default=['direct', 'direct_oi'])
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
