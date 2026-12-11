#!/usr/bin/env python3
"""Real-data, unseen-layout test: global weekly SST from real Argo floats.

Training uses only NOAA OISST weeks 0-1499 (1981-2010) with RANDOM sensor layouts; the test
inputs are real Argo near-surface readings (2014-2018) at the floats' actual, ever-changing
positions, and the score is against held-out Argo floats (independent of OISST v2) and the OISST
field. Every test layout is therefore unseen, and the input values carry real measurement and
representativeness error.

Estimators
  OI           : physics/statistics prior (Prop. 2) -- seasonal+trend climatology from training years,
                 empirical anomaly covariance of the 1500 training weeks, exact Bayes-linear update.
  PhysGeo-B    : starts from OI and learns the correction with self-geometry (soft SDF of its own
                 estimate) and the ocean diffusion operator in the loss; freezing floor and land mask hard.
  direct       : same network predicting the field from the Voronoi map, no Bayes start (learned baseline).
  nogeo/nophys : ablations of PhysGeo-B.

  python3 scripts/sst_argo.py train --arm full|direct|nogeo|nophys --seed 0
  python3 scripts/sst_argo.py tune          (OI noise level on pre-test Argo weeks, before 1700)
  python3 scripts/sst_argo.py eval --seeds 0 1 2
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(recfno_root()))
from sparse_field_recon.models.physgeo_sst import ocean_sdf  # noqa: E402
from sparse_field_recon.models.sst_robust import ResidualFNO  # noqa: E402
from sparse_field_recon.physics.sst_phys import OceanOperator  # noqa: E402

SST = data_file('sst', 'sst_weekly.mat')
ARGO = data_file('argo', 'argo_weekly.npz')
_TB, _TA = float(__import__('os').environ.get('TEACHER_BLUR', 0)), float(__import__('os').environ.get('TEACHER_BIAS', 0))
OUT = ROOT / 'notes/runs/sst/argo' / (f'teacher_blur{_TB:g}_bias{_TA:g}' if (_TB or _TA) else '')
STD, FLOOR = 40.0, -1.8
_NP = __import__('os').environ.get('NOISE_POOL')   # .npy of real sensor-minus-product values from training years
_POOL = np.load(_NP).astype(np.float32) if _NP else None
_POOL_SIG = float(np.sqrt((_POOL ** 2).mean())) if _NP else None
_AMP = float(__import__('os').environ.get('AMP_AUG', 1))      # >1: anomaly-amplitude augmentation in training
H, W = 180, 360
TRAIN, VAL, TEST0 = range(0, 1500), range(1500, 1700), 1700
Q = (0.2, 0.4, 0.6, 0.8)
LEVELS = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0)


# ---------------------------------------------------------------- data + classical prior
def load_cube():
    with h5py.File(SST, 'r') as f:
        raw = np.asarray(f['sst'][:], dtype=np.float32)
        t = np.asarray(f['time'][0], dtype=np.float64)
    cube = np.flip(raw.reshape(raw.shape[0], 360, 180).transpose(0, 2, 1), axis=1).copy()
    ocean = ~np.isnan(cube[0])
    return degrade(np.nan_to_num(cube), ocean), ocean, t


def degrade(cube, ocean):
    """Controlled teacher degradation (systematic): Gaussian blur of TEACHER_BLUR cells within the ocean, plus a
    fixed smooth bias pattern of TEACHER_BIAS K (unit-sd ocean field, 10-cell correlation, constant in time)."""
    if not (_TB or _TA):
        return cube
    from scipy.ndimage import gaussian_filter
    m = ocean.astype(np.float32)
    if _TB:
        num = gaussian_filter(cube * m, sigma=(0, _TB, _TB), mode=('nearest', 'nearest', 'wrap'))
        den = gaussian_filter(m, sigma=_TB, mode=('nearest', 'wrap'))
        cube = np.where(ocean, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    if _TA:
        b = gaussian_filter(np.random.default_rng(123).standard_normal(ocean.shape), sigma=10, mode=('nearest', 'wrap'))
        b = (b - b[ocean].mean()) / b[ocean].std()
        cube = (cube + _TA * (b * m)[None]).astype(np.float32)
    return cube


def design(t):
    """Seasonal (2 harmonics) + linear trend regressors."""
    y = (t - 66410.0) / 365.25
    w = 2 * np.pi * y
    return np.stack([np.ones_like(y), y, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1)


class Prior:
    """Climatology + empirical anomaly covariance from training weeks; exact Bayes-linear update."""

    def __init__(self, cube, ocean, t, dev):
        X = design(t[TRAIN.start:TRAIN.stop])
        Y = cube[TRAIN.start:TRAIN.stop].reshape(len(X), -1)
        self.beta = np.linalg.lstsq(X, Y, rcond=None)[0]                 # (6, HW)
        anom = Y - X @ self.beta
        anom[:, ~ocean.ravel()] = 0.0
        n = anom.shape[0]
        self.a = torch.from_numpy(anom / math.sqrt(n - 1)).float().to(dev)  # (n, HW)
        self.n, self.dev = n, dev
        self.t = t
        q90 = np.percentile(anom, 90, axis=0).astype(np.float32)          # marine-heatwave threshold anomaly
        self.q90 = torch.from_numpy(q90).view(H, W).to(dev)

    def clim(self, week):
        return torch.from_numpy((design(self.t[[week]]) @ self.beta).astype(np.float32)).view(H, W).to(self.dev)

    def posterior(self, week, idx, y, sigma, std=True):
        """idx (K,) flat cells, y (K,) °C, sigma K -> mean (H,W) °C, std (H,W) K."""
        c = self.clim(week).view(-1)
        r = y - c[idx]
        U = self.a[:, idx]                                            # (n, K)
        M = U @ U.T + sigma ** 2 * torch.eye(self.n, device=self.dev)  # (n, n)
        L = torch.linalg.cholesky(M.double()).float()
        z = torch.cholesky_solve((U @ r).unsqueeze(1).double(), L.double()).float().squeeze(1)
        mean = c + self.a.T @ z
        if not std:
            return mean.view(H, W), None
        Xs = torch.linalg.solve_triangular(L, self.a, upper=False)    # (n, HW)
        var = sigma ** 2 * (Xs ** 2).sum(0)
        return mean.view(H, W), var.clamp_min(0).sqrt().view(H, W)


def sensor_maps(idx, val, ocean):
    """Nearest-sensor value map, sensor mask and distance (cells) for one layout (CPU, numpy)."""
    m = np.zeros(H * W, bool)
    m[idx] = True
    m = m.reshape(H, W)
    d, (ri, ci) = distance_transform_edt(~m, return_indices=True)
    vmap = np.zeros(H * W, np.float32)
    vmap[idx] = val
    vmap = vmap.reshape(H, W)[ri, ci]
    return vmap, m.astype(np.float32), d.astype(np.float32)


def random_layout(rng, ocean_idx, lat_w):
    """Random training layout: 400-2500 ocean cells, uniform or latitude-weighted, sometimes with a hole."""
    k = int(rng.integers(400, 2500))
    p = None if rng.random() < 0.5 else lat_w
    idx = rng.choice(ocean_idx, size=k, replace=False, p=p)
    if rng.random() < 0.3:                                            # data void (a basin without floats)
        r0, c0 = rng.integers(0, H), rng.integers(0, W)
        rr, cc = idx // W, idx % W
        dc = np.minimum(np.abs(cc - c0), W - np.abs(cc - c0))
        keep = ~((np.abs(rr - r0) < rng.integers(10, 30)) & (dc < rng.integers(15, 45)))
        if keep.sum() > 200:
            idx = idx[keep]
    return np.sort(idx)


# ---------------------------------------------------------------- network
class Net(torch.nn.Module):
    """arm full/nogeo/nophys: u = floor(OI + Δ); arm direct: u = floor(Δ(Voronoi map))."""

    def __init__(self, arm, ocean):
        super().__init__()
        self.arm = arm
        self.direct = arm.startswith('direct')
        self.geo = not any(x in arm for x in ('nogeo', 'plain'))
        self.oi_in = arm.endswith('_oi')                     # hybrid: OI estimate as an input, not as the start
        self.register_buffer('ocean', ocean.float().view(1, 1, H, W))
        cin = 9 + (len(Q) if self.geo else 0) + (1 if self.oi_in else 0)
        self.g = ResidualFNO(cin, width=32, modes=24, layers=4)
        lat = torch.linspace(89.5, -89.5, H).view(1, 1, H, 1).expand(1, 1, H, W) / 90.0
        self.register_buffer('lat', lat)

    def forward(self, oi, oistd, clim, vres, vval, mask, dist, season):
        """All maps (B,1,H,W) in °C / K except mask, dist (cells), season (B,2)."""
        b = oi.shape[0]
        base = vval if self.direct else oi
        feats = [base / STD, oistd / 2.0, clim / STD, vres, vval / STD, mask, dist / 20.0,
                 self.ocean.expand(b, -1, -1, -1), self.lat.expand(b, -1, -1, -1)]
        if self.geo:
            feats.append(ocean_sdf(base / STD, self.ocean, Q, 5.0))
        if self.oi_in:
            feats.append(oi / STD)
        x = torch.cat(feats, 1)
        # season enters as a global bias on the lifted features
        delta = self.g(x) * STD
        if self.direct:
            u = vval + delta
        else:
            u = oi + delta
        return torch.clamp(u, min=FLOOR) * self.ocean


def make_inputs(prior, weeks, layouts, values, sigmas, dev, std=True):
    oi, sd, cl, vr, vv, mk, ds = [], [], [], [], [], [], []
    ocean = None
    for w, idx, y, s in zip(weeks, layouts, values, sigmas):
        it = torch.from_numpy(idx).long().to(dev)
        yt = torch.from_numpy(y).float().to(dev)
        m, sdv = prior.posterior(w, it, yt, s, std=std)
        oi.append(m); sd.append(sdv if sdv is not None else torch.zeros_like(m)); cl.append(prior.clim(w))
        res = (yt - m.view(-1)[it]).cpu().numpy()
        vres, mask, dist = sensor_maps(idx, res, ocean)
        vval, _, _ = sensor_maps(idx, y, ocean)
        vr.append(torch.from_numpy(vres)); vv.append(torch.from_numpy(vval)); mk.append(torch.from_numpy(mask))
        ds.append(torch.from_numpy(dist))
    st = lambda L: torch.stack([x.to(dev) for x in L]).unsqueeze(1)
    return st(oi), st(sd), st(cl), st(vr), st(vv), st(mk), st(ds)


# ---------------------------------------------------------------- training
def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(__import__('os').environ.get('SGF_DEV', 'cuda'))
    cube, ocean_np, t = load_cube()
    prior = Prior(cube, ocean_np, t, dev)
    ocean = torch.from_numpy(ocean_np).to(dev)
    om = ocean.float().view(1, 1, H, W)
    op = OceanOperator(ocean).to(dev)
    ocean_idx = np.flatnonzero(ocean_np.ravel())
    lat = np.repeat(np.linspace(89.5, -89.5, H), W)[ocean_idx]
    lat_w = np.cos(np.deg2rad(lat)) * (np.abs(lat) < 65)
    lat_w = lat_w / lat_w.sum()
    net = Net(args.arm, ocean).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
    out = OUT / f'{args.arm}_s{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    T = torch.from_numpy(cube)                      # stays on the CPU; batches are moved
    n_oc = om.sum()

    def batch(weeks, r):
        lays, vals, sig, flds = [], [], [], []
        for w in weeks:
            idx = random_layout(r, ocean_idx, lat_w)
            if _POOL is not None:                     # empirical sensor-minus-product discrepancies (training period)
                s = _POOL_SIG
                noise = r.choice(_POOL, len(idx))
            else:
                s = float(r.uniform(0.1, 0.6))
                noise = r.normal(0, s, len(idx))
            lays.append(idx); sig.append(s)
            fld = cube[w]
            if _AMP > 1:                              # amplitude augmentation: stretch the anomaly by U(1, AMP_AUG)
                cl = prior.clim(w).cpu().numpy()
                fld = (cl + float(r.uniform(1.0, _AMP)) * (fld - cl)).astype(np.float32)
            flds.append(fld)
            vals.append((fld.ravel()[idx] + noise).astype(np.float32))
        tgt = torch.from_numpy(np.stack(flds)).to(dev).unsqueeze(1)
        return make_inputs(prior, weeks, lays, vals, sig, dev), tgt * om

    vr = np.random.default_rng(7)
    vweeks = list(range(VAL.start, VAL.stop, 10))
    vset = [batch([w], vr) for w in vweeks]

    def ocean_l1(a, b):
        return ((a - b).abs() * om).sum() / (n_oc * a.shape[0])

    def validate():
        net.eval()
        e, e_oi = 0.0, 0.0
        with torch.no_grad():
            for inp, tgt in vset:
                e += ocean_l1(net(*inp, None), tgt).item()
                e_oi += ocean_l1(inp[0] * om, tgt).item()
        net.train()
        return e / len(vset), e_oi / len(vset)

    best, log, t0 = 1e9, [], time.time()
    for it in range(1, args.iters + 1):
        weeks = rng.choice(np.arange(TRAIN.start, TRAIN.stop), args.bs, replace=False)
        inp, tgt = batch(weeks, rng)
        u = net(*inp, None)
        loss = ocean_l1(u, tgt)
        if net.geo:
            loss = loss + args.lambda_sdf * STD * ocean_l1(ocean_sdf(u / STD, om, Q, 5.0), ocean_sdf(tgt / STD, om, Q, 5.0))
        if not any(x in args.arm for x in ('nophys', 'plain')):
            loss = loss + args.lambda_phys * ocean_l1(op.A(u), op.A(tgt))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % args.val_every == 0 or it == args.iters:
            v, v_oi = validate()
            log.append({'it': it, 'loss': loss.item(), 'val_mae_K': v, 'val_oi_K': v_oi})
            print(f'{args.arm} s{args.seed} it{it} loss={loss.item():.4f} val={v:.4f}K (OI {v_oi:.4f}K) '
                  f'({time.time() - t0:.0f}s)', flush=True)
            if v < best:
                best = v
                torch.save(net.state_dict(), out / 'best.pt')
            (out / 'log.json').write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------- real-data evaluation
def argo_weeks(lo, hi):
    d = np.load(ARGO)
    out = {}
    for w in np.unique(d['week']):
        if lo <= w < hi:
            s = d['week'] == w
            out[int(w)] = (d['row'][s] * W + d['col'][s], d['temp'][s])
    return out


IN_FRAC = 0.5


def split(w, cells, frac=0.5):
    """Half the floats are held out for scoring; IN_FRAC of all floats (<= frac) are given as input."""
    r = np.random.default_rng(10_000 + w)
    perm = r.permutation(len(cells))
    k = int(round(frac * len(cells)))
    k_in = int(round(min(IN_FRAC, frac) * len(cells)))
    return np.sort(perm[:k_in]), np.sort(perm[k:])


def tune(args):
    """OI noise level (representativeness + measurement) by held-out Argo on pre-test weeks only."""
    dev = torch.device('cuda')
    cube, ocean_np, t = load_cube()
    prior = Prior(cube, ocean_np, t, dev)
    wk = argo_weeks(VAL.start, TEST0)
    res = {}
    for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        e = []
        for w, (cells, y) in wk.items():
            a, b = split(w, cells)
            m, _ = prior.posterior(w, torch.from_numpy(cells[a]).long().to(dev), torch.from_numpy(y[a]).to(dev), s, std=False)
            e.append(np.abs(m.view(-1)[torch.from_numpy(cells[b]).long().to(dev)].cpu().numpy() - y[b]).mean())
        res[s] = float(np.mean(e))
        print(f'sigma {s}: held-out Argo MAE {res[s]:.4f} K over {len(e)} pre-test weeks', flush=True)
    best = min(res, key=res.get)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'oi_sigma.json').write_text(json.dumps({'sigma': best, 'scan': res, 'weeks': sorted(wk)}, indent=1))
    print('chosen sigma', best)


def edges(m, ocean):
    e = np.zeros_like(m)
    v = (m[:-1] != m[1:]) & ocean[:-1] & ocean[1:]
    e[:-1] |= v
    h = (m[:, :-1] != m[:, 1:]) & ocean[:, :-1] & ocean[:, 1:]
    e[:, :-1] |= h
    return e


def contour_disp(p, t, ocean):
    row = []
    for c in LEVELS:
        et, ep = edges(t > c, ocean), edges(p > c, ocean)
        if et.sum() < 5 or ep.sum() < 5:
            row.append(np.nan); continue
        row.append(0.5 * (distance_transform_edt(~ep)[et].mean() + distance_transform_edt(~et)[ep].mean()))
    return float(np.nanmean(row))


def evaluate(args):
    dev = torch.device('cpu' if args.cpu else 'cuda')
    cube, ocean_np, t = load_cube()
    prior = Prior(cube, ocean_np, t, dev)
    ocean = torch.from_numpy(ocean_np).to(dev)
    sigma = json.loads((OUT / 'oi_sigma.json').read_text())['sigma']
    wk = argo_weeks(TEST0, len(t))
    if args.max_weeks:
        wk = dict(list(wk.items())[:args.max_weeks])
    nets = {}
    for arm in args.arms:
        for s in args.seeds:
            p = OUT / f'{arm}_s{s}' / 'best.pt'
            if p.exists():
                n = Net(arm, ocean).to(dev)
                n.load_state_dict(torch.load(p, map_location=dev)); n.eval()
                nets[f'{arm}_s{s}'] = n
    names = ['OI', 'Product (teacher)'] + list(nets)
    per = {n: {'argo_mae': [], 'argo_rmse': [], 'argo_bias': [], 'oisst_mae': [], 'contour_px': [],
               'near': [], 'far': [], 'mhw_iou': [], 'mhw_f1': []} for n in names}
    weeks = []
    with torch.no_grad():
        for w, (cells, y) in wk.items():
            a, b = split(w, cells)
            inp = make_inputs(prior, [w], [cells[a]], [y[a]], [sigma], dev)
            preds = {'OI': inp[0] * ocean, 'Product (teacher)': torch.from_numpy(cube[w]).to(dev).view(1, 1, H, W) * ocean}
            for k, n in nets.items():
                preds[k] = n(*inp, None)
            dist = inp[6][0, 0].view(-1).cpu().numpy()[cells[b]]
            tgt = cube[w]
            for k, p in preds.items():
                pn = p[0, 0].cpu().numpy()
                e = pn.ravel()[cells[b]] - y[b]
                per[k]['argo_mae'].append(np.abs(e).mean())
                per[k]['argo_rmse'].append(np.sqrt((e ** 2).mean()))
                per[k]['argo_bias'].append(e.mean())
                per[k]['near'].append(np.abs(e[dist <= 2]).mean() if (dist <= 2).any() else np.nan)
                per[k]['far'].append(np.abs(e[dist > 2]).mean() if (dist > 2).any() else np.nan)
                per[k]['oisst_mae'].append(np.abs(pn - tgt)[ocean_np].mean())
                per[k]['contour_px'].append(contour_disp(pn, tgt, ocean_np))
                thr = (prior.clim(w) + prior.q90).cpu().numpy()
                pm, tm = (pn > thr) & ocean_np, (tgt > thr) & ocean_np
                tp, fp, fn = (pm & tm).sum(), (pm & ~tm).sum(), (~pm & tm).sum()
                per[k]['mhw_iou'].append(tp / max(tp + fp + fn, 1))
                per[k]['mhw_f1'].append(2 * tp / max(2 * tp + fp + fn, 1))
            weeks.append({'week': w, 'n_in': int(len(a)), 'n_out': int(len(b))})
    summ = {}
    for k in names:
        summ[k] = {m: float(np.nanmean(v)) for m, v in per[k].items()}
    # seed-averaged arms and paired t vs OI on held-out Argo MAE (weeks are the pairing unit)
    for arm in args.arms:
        ks = [k for k in nets if k.startswith(arm + '_s')]
        if not ks:
            continue
        avg = np.mean([per[k]['argo_mae'] for k in ks], 0)
        d = avg - np.array(per['OI']['argo_mae'])
        summ[arm + '_mean'] = {m: float(np.mean([summ[k][m] for k in ks])) for m in per['OI']}
        summ[arm + '_mean']['t_vs_OI_weeks'] = float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))
        summ[arm + '_mean']['frac_weeks_better'] = float((d < 0).mean())
        seed_means = [np.mean(per[k]['argo_mae']) - np.mean(per['OI']['argo_mae']) for k in ks]
        if len(ks) > 1:
            sm = np.array(seed_means)
            summ[arm + '_mean']['t_vs_OI_seeds'] = float(sm.mean() / (sm.std(ddof=1) / math.sqrt(len(sm))))
    res = {'sigma_oi': sigma, 'n_weeks': len(weeks), 'median_inputs': float(np.median([x['n_in'] for x in weeks])),
           'summary': summ, 'weeks': weeks, 'per_week': {k: {m: [float(x) for x in v] for m, v in per[k].items()} for k in names}}
    (OUT / f'eval{args.tag}.json').write_text(json.dumps(res, indent=1))
    for k, v in summ.items():
        print(k, {m: round(x, 4) for m, x in v.items()}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'tune', 'eval'])
    ap.add_argument('--arm', default='full', choices=['full', 'direct', 'nogeo', 'nophys', 'direct_nogeo', 'direct_nophys', 'direct_plain', 'direct_oi'])
    ap.add_argument('--arms', nargs='+', default=['full', 'direct', 'nogeo', 'nophys'])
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
    a = ap.parse_args()
    IN_FRAC = a.in_frac
    {'train': train, 'tune': tune, 'eval': evaluate}[a.mode](a)
