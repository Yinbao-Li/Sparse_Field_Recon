#!/usr/bin/env python3
"""PhysGeo-R on Darcy flow and the cylinder wake (same pipeline as Heat).

  s1         coarse RecFNO (warm, frozen) + self-geometry FiLM refine, trained with field L1 + SDF
             alignment + the field's contour law (sparse_field_recon/physics/fluid_laws.py)
  s2         gated robust latent branch (RobustCoarse) on noisy / incomplete sensors; rest frozen
  transport  contour transport on top of s2; --arm geo (alignment only) or phys (+ contour law)
  eval       MAE, contour displacement at the true field's quantile levels, law diagnostics,
             for RecFNO (mean-fill), s2, and the transport arms, under clean / noise / failures

Usage: physgeo_fluid.py --task darcy|cylinder --stage s1|s2|transport|eval [--arm geo|phys] [--seed n]
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ.setdefault('RECFNO_DATA_ROOT', str(data_root()))
ROOT = Path(__file__).resolve().parents[1]
RECFNO = recfno_root()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(RECFNO)); sys.path.insert(0, str(ROOT / 'scripts'))

from benchmark.fluid_config import TASKS  # noqa: E402
from data.fluid_dataset import (CYLINDER_SENSOR_4, DARCY_SENSOR_POS, CylinderDataset,  # noqa: E402
                                DarcyDataset)
from model.fno import FNORecon  # noqa: E402
from sparse_field_recon.geometry.levelset_sdf import extract_geometry_channels  # noqa: E402
from sparse_field_recon.models.contour_transport import ContourTransport  # noqa: E402
from sparse_field_recon.models.gcfi_hybridgeo import SpectralFiLMRefine  # noqa: E402
from sparse_field_recon.models.masked_coarse import RobustCoarse, masked_input  # noqa: E402
from sparse_field_recon.models.sst_robust import region_keep  # noqa: E402
from sparse_field_recon.physics import fluid_laws as L  # noqa: E402
from contour_metrics import contour_displacement  # noqa: E402

Q = (0.2, 0.4, 0.6, 0.8)
NS_DIR = data_file('ns2d')


class NSDataset(torch.utils.data.Dataset):
    """2-D forced turbulence (scripts/gen_ns2d.py): 64 sensors → 128×128 vorticity."""

    def __init__(self, index, mean=0.0, std=1.0):
        import h5py
        meta = json.loads((NS_DIR / 'splits.json').read_text())
        with h5py.File(NS_DIR / meta['file'], 'r') as h:
            w = torch.from_numpy(h['w'][index[0]:index[-1] + 1]).float()
        self.data = ((w - mean) / std).unsqueeze(1)
        pos = torch.tensor(meta['sensor_positions'])
        self.observe = self.data[:, 0, pos[:, 0], pos[:, 1]]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.observe[i], self.data[i]


def _ns_task():
    if not (NS_DIR / 'splits.json').exists():
        return None
    m = json.loads((NS_DIR / 'splits.json').read_text())
    return {'name': 'ns', 'train_index': list(range(*m['train'])), 'val_index': list(range(*m['val'])),
            'test_index': list(range(*m['test'])), 'mean': 0.0, 'std': m['std'], 'field_std': m['std'],
            'sensor_num': len(m['sensor_positions']), 'fc_size': (16, 16), 'out_size': (128, 128),
            'modes': 24, 'width': 32, 'pos': np.array(m['sensor_positions'])}


TFR_DIR = data_file('tfrhss')
TFR_SPLITS = (('train', 4000), ('val', 500), ('test', 500), ('test_ood', 500))
TFR_MEAN, TFR_STD = 298.0, 20.0


class TFRDataset(torch.utils.data.Dataset):
    """TFR-HSS-style layouts (scripts/gen_tfrhss.py). Global index: train 0–3999, val 4000–4499,
    test 4500–4999, test_ood 5000–5499 (heat sink moved to the left edge)."""

    def __init__(self, index, mean=TFR_MEAN, std=TFR_STD):
        import h5py
        index = list(index)
        meta = json.loads((TFR_DIR / 'meta.json').read_text())
        parts, start = [], 0
        with h5py.File(TFR_DIR / meta['file'], 'r') as h:
            for name, n in TFR_SPLITS:
                sel = [i - start for i in index if start <= i < start + n]
                if sel:
                    parts.append(torch.from_numpy(h[f'{name}/T'][sel[0]:sel[-1] + 1][np.array(sel) - sel[0]]))
                start += n
        w = torch.cat(parts).float()
        self.data = ((w - mean) / std).unsqueeze(1)
        pos = torch.tensor(meta['sensor_positions'])
        self.observe = self.data[:, 0, pos[:, 0], pos[:, 1]]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.observe[i], self.data[i]


DOOD_DIR = Path(__import__('os').environ.get('DOOD_DIR', str(data_file('darcy_ood'))))
DOOD_SPLITS = (('train', 4000), ('val', 500), ('test', 500), ('ood_forcing', 500), ('ood_bc', 500))


class DarcyOODDataset(torch.utils.data.Dataset):
    """Darcy with known forcing/BC (scripts/gen_darcy_ood.py). Global index: train 0–3999, val 4000–4499,
    test 4500–4999, ood_forcing 5000–5499, ood_bc 5500–5999. Also exposes the known conditions f, g_top."""

    def __init__(self, index, mean=0.0, std=0.01):
        import h5py
        index = list(index)
        meta = json.loads((DOOD_DIR / 'meta.json').read_text())
        U, Fs, G, start = [], [], [], 0
        with h5py.File(DOOD_DIR / meta['file'], 'r') as h:
            for name, n in DOOD_SPLITS:
                sel = np.array([i - start for i in index if start <= i < start + n], dtype=int)
                if len(sel):
                    U.append(torch.from_numpy(h[f'{name}/u'][sel.min():sel.max() + 1][sel - sel.min()]))
                    Fs.append(torch.from_numpy(h[f'{name}/f'][sel.min():sel.max() + 1][sel - sel.min()]))
                    G.append(torch.from_numpy(h[f'{name}/g_top'][sel.min():sel.max() + 1][sel - sel.min()]))
                start += n
        self.data = ((torch.cat(U).float() - mean) / std).unsqueeze(1)
        self.f, self.g_top = torch.cat(Fs).float(), torch.cat(G).float()
        pos = torch.tensor(meta['sensor_positions'])
        self.observe = self.data[:, 0, pos[:, 0], pos[:, 1]]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.observe[i], self.data[i]


def _dood_task():
    if not (DOOD_DIR / 'meta.json').exists():
        return None
    m = json.loads((DOOD_DIR / 'meta.json').read_text())
    return {'name': 'darcyood', 'train_index': list(range(0, 4000)), 'val_index': list(range(4000, 4500)),
            'test_index': list(range(4500, 5000)), 'ood_forcing_index': list(range(5000, 5500)),
            'ood_bc_index': list(range(5500, 6000)), 'mean': 0.0, 'std': 0.01, 'field_std': 0.01,
            'sensor_num': 25, 'fc_size': (16, 16), 'out_size': (128, 128), 'modes': 18, 'width': 32,
            'pos': np.array(m['sensor_positions'])}


def _tfr_task():
    if not (TFR_DIR / 'meta.json').exists():
        return None
    m = json.loads((TFR_DIR / 'meta.json').read_text())
    return {'name': 'tfrhss', 'train_index': list(range(0, 4000)), 'val_index': list(range(4000, 4500)),
            'test_index': list(range(4500, 5000)), 'ood_index': list(range(5000, 5500)),
            'mean': TFR_MEAN, 'std': TFR_STD, 'field_std': TFR_STD, 'sensor_num': len(m['sensor_positions']),
            'fc_size': (16, 16), 'out_size': (200, 200), 'modes': 24, 'width': 32,
            'pos': np.array(m['sensor_positions'])}


_TFR = _tfr_task()
if _TFR is not None:
    TASKS['tfrhss'] = _TFR
_NS = _ns_task()
if _NS is not None:
    TASKS['ns'] = _NS
_DOOD = _dood_task()
if _DOOD is not None:
    TASKS['darcyood'] = _DOOD
RUNS = ROOT / 'notes' / 'runs' / 'fluid'
VAR = ''   # run-name suffix for ablations, e.g. '_nolaw'
SPEC = {
    # sigma_max: noise std in normalised units for training; sig_test: test noise levels
    'darcy': dict(ds=DarcyDataset, pos=DARCY_SENSOR_POS, sigma_max=0.05, sig_test=(0.01, 0.03),
                  drops=(('drop 0.2', 'rand', 0.2), ('drop 0.3', 'rand', 0.3), ('region 0.2', 'region', 0.2))),
    'cylinder': dict(ds=CylinderDataset, pos=CYLINDER_SENSOR_4, sigma_max=0.2, sig_test=(0.05, 0.1),
                     drops=(('1 of 4 lost', 'one', 1),)),
}
if _TFR is not None:
    SPEC['tfrhss'] = dict(ds=TFRDataset, pos=_TFR['pos'], sigma_max=0.05, sig_test=(0.0125, 0.025),
                          drops=(('drop 0.2', 'rand', 0.2), ('drop 0.3', 'rand', 0.3), ('region 0.2', 'region', 0.2)))
if _DOOD is not None:
    SPEC['darcyood'] = dict(ds=DarcyOODDataset, pos=_DOOD['pos'], sigma_max=0.05, sig_test=(0.01, 0.03),
                            drops=(('drop 0.2', 'rand', 0.2), ('drop 0.3', 'rand', 0.3), ('region 0.2', 'region', 0.2)))
if _NS is not None:
    SPEC['ns'] = dict(ds=NSDataset, pos=_NS['pos'], sigma_max=0.2, sig_test=(0.05, 0.1),
                      drops=(('drop 0.2', 'rand', 0.2), ('drop 0.3', 'rand', 0.3), ('region 0.2', 'region', 0.2)))


def law_loss(task, u):
    if task in ('darcy', 'darcyood'):
        return L.darcy_law_loss(u)
    if task == 'tfrhss':  # no band between consecutive isotherms absorbs heat + no interior cold spot
        from sparse_field_recon.physics.contour_bands import band_sign_loss
        return band_sign_loss(u * TFR_STD + TFR_MEAN) + L.darcy_law_loss(u)
    if task == 'ns':      # periodic box: net vorticity is exactly zero (only exact contour-level law found)
        return (u.mean(dim=(1, 2, 3)) ** 2 / u.var(dim=(1, 2, 3)).detach().clamp_min(1e-6)).mean()
    sp, gr, inf = L.cylinder_law_loss(u)
    return sp + gr + inf


def law_metrics(task, u):
    if task in ('darcy', 'darcyood'):
        return {'interior_minima_per_field': float(L.darcy_minima_count(u).mean())}
    if task == 'tfrhss':
        from sparse_field_recon.physics.contour_bands import band_violation_rate
        return {'band_violation_rate': float(band_violation_rate(u * TFR_STD + TFR_MEAN)),
                'interior_minima_per_field': float(L.darcy_minima_count(u).mean())}
    if task == 'ns':
        return {'mean_over_std': float((u.mean(dim=(1, 2, 3)).abs() / u.std(dim=(1, 2, 3))).mean())}
    return L.cylinder_law_metrics(u)


def load_coarse(task, dev):
    t = TASKS[task]
    m = FNORecon(t['sensor_num'], t['fc_size'], t['out_size'], modes1=t['modes'], modes2=t['modes'], width=t['width'])
    if task in ('ns', 'tfrhss', 'darcyood'):
        m.load_state_dict(torch.load(RUNS / task / 's0_s0' / 'best.pt', map_location='cpu'))
        return m.to(dev).eval()
    ck = sorted(glob.glob(str(RECFNO / f'heat2D/logs/ckpt/fluid_{task}_recfno_300/best*.pth')))[-1]
    st = torch.load(ck, map_location='cpu', weights_only=False)['state_dict']
    m.load_state_dict({k: v for k, v in st.items() if not k.endswith('_metadata')})
    return m.to(dev).eval()


class PhysGeoFluid(nn.Module):
    """① coarse (plain or RobustCoarse) → ② self-geometry refine."""

    def __init__(self, coarse, robust=False, k=None):
        super().__init__()
        self.coarse = RobustCoarse(coarse, k) if robust else coarse
        self.robust = robust
        self.refine = SpectralFiLMRefine(sdf_ch=len(Q), width=32, modes1=16, modes2=16)

    def forward(self, x):
        c = self.coarse(x)
        return c + self.refine(c, extract_geometry_channels(c, Q, scale=5.0))


def corrupt(task, s, sigma_max, gen_dev=None):
    b, k = s.shape
    dev = s.device
    sigma = torch.rand(b, device=dev) * sigma_max * (torch.rand(b, device=dev) < 0.5).float()
    sn = s + torch.randn_like(s) * sigma.view(-1, 1)
    if task == 'cylinder':
        keep = torch.ones_like(s)
        lose = torch.rand(b, device=dev) < 0.5
        idx = torch.randint(0, k, (b,), device=dev)
        keep[lose, idx[lose]] = 0.0
    else:
        p = torch.rand(b, 1, device=dev) * 0.4
        keep = (torch.rand(b, k, device=dev) >= p).float()
        reg = torch.rand(b, device=dev) < 0.4
        if reg.any():
            keep = torch.where(reg.view(-1, 1), region_keep(SPEC[task]['pos'], torch.randint(2, 11, (b,), device=dev),
                                                            torch.randint(0, k, (b,), device=dev)), keep)
    keep[keep.sum(1) == 0, 0] = 1.0
    return sn, keep, sigma


def mean_fill(sn, keep):
    m = (sn * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
    return sn * keep + m * (1 - keep)


def loaders(task, bs):
    t = TASKS[task]
    tr = SPEC[task]['ds'](t['train_index'], t['mean'], t['std'])
    va = SPEC[task]['ds'](t['val_index'], t['mean'], t['std'])
    return DataLoader(tr, batch_size=bs, shuffle=True, drop_last=True, num_workers=2), va


def sdf_l1(u, t):
    return F.l1_loss(extract_geometry_channels(u, Q, scale=5.0), extract_geometry_channels(t, Q, scale=5.0))


def train_coarse(task, iters, lr, dev, gap=False, seed=0):
    """Stage ① for datasets without a RecFNO checkpoint (L1, same architecture/settings as RecFNO).
    gap=True: fair baseline (protocol rule 1) — same RecFNO, trained with the SAME corruption augmentation as
    PhysGeo-R (noise, random and regional sensor loss; missing sensors mean-filled). Saved as s0gap_s{seed}."""
    torch.manual_seed(seed)
    loader, va = loaders(task, 16)
    t = TASKS[task]
    m = FNORecon(t['sensor_num'], t['fc_size'], t['out_size'], modes1=t['modes'], modes2=t['modes'], width=t['width']).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    out = RUNS / task / (f's0gap_s{seed}' if gap else 's0_s0'); out.mkdir(parents=True, exist_ok=True)
    smax = SPEC[task]['sigma_max']
    best, it, t0 = 1e9, 0, time.time()
    while it < iters:
        for s_, y in loader:
            s_, y = s_.to(dev), y.to(dev)
            if gap:
                sn, keep, _ = corrupt(task, s_, smax)
                s_ = mean_fill(sn, keep)
            loss = F.l1_loss(m(s_), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); it += 1
            if it % 1000 == 0 or it == iters:
                m.eval()
                with torch.no_grad():
                    v = float(np.mean([F.l1_loss(m(va.observe[i:i + 32].to(dev)), va.data[i:i + 32].to(dev)).item()
                                       for i in range(0, len(va), 32)]))
                m.train()
                print(f'{task} s0{"gap" if gap else ""} it{it} loss={loss.item():.5f} val={v:.5f} ({time.time()-t0:.0f}s)', flush=True)
                if v < best:
                    best = v; torch.save(m.state_dict(), out / 'best.pt')
            if it >= iters:
                break


def train(task, stage, arm, seed, iters, lr, lam_law, dev):
    if stage == 's0':
        return train_coarse(task, iters, lr, dev)
    torch.manual_seed(seed)
    loader, va = loaders(task, 8)
    k = len(SPEC[task]['pos'])
    smax = SPEC[task]['sigma_max']
    out = RUNS / task / (f'{stage}_{arm}{VAR}_s{seed}' if stage == 'transport' else f'{stage}{VAR}_s{seed}')
    out.mkdir(parents=True, exist_ok=True)
    coarse = load_coarse(task, dev)
    if stage == 's1':
        net = PhysGeoFluid(coarse).to(dev)
        params = list(net.refine.parameters())
    else:
        net = PhysGeoFluid(coarse, robust=True, k=k).to(dev)
        st = torch.load(RUNS / task / f's1{VAR}_s{seed}' / 'best.pt', map_location=dev)
        net.load_state_dict({**{('coarse.fno.' + kk[len('coarse.'):] if kk.startswith('coarse.') else kk): v
                                for kk, v in st.items()}}, strict=False)
        if stage == 'transport':
            net.load_state_dict(torch.load(RUNS / task / f's2{VAR}_s{seed}' / 'best.pt', map_location=dev))
            tr_mod = ContourTransport(SPEC[task]['pos'], len(Q), *TASKS[task]['out_size'], std=1.0,
                                      sigma_ref=0.1 * smax).to(dev)
            params = list(tr_mod.parameters())
        else:
            params = list(net.coarse.h.parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)

    def forward(s, t_=None, corrupt_on=True):
        if stage == 's1':
            return net(s)
        sn, keep, sig = corrupt(task, s, smax) if corrupt_on else (s, torch.ones_like(s), torch.zeros(s.shape[0], device=dev))
        u0 = net(masked_input(sn, keep, sig.view(-1, 1) / (0.1 * smax) * 0.05))   # σ in gate units of RobustCoarse
        if stage == 's2':
            return u0
        with torch.no_grad():
            sdf0 = extract_geometry_channels(u0, Q, scale=5.0)
        u, d, _ = tr_mod(u0, sdf0, keep, sig)
        forward.d = d
        return u

    @torch.no_grad()
    def validate():
        net.eval()
        g = torch.manual_seed(1234 + seed)
        e, n = 0.0, 0
        for i in range(0, min(len(va), 400), 16):
            s, t = va.observe[i:i + 16].to(dev), va.data[i:i + 16].to(dev)
            u = forward(s, corrupt_on=(stage != 's1'))
            e += (u - t).abs().mean().item() * s.shape[0]; n += s.shape[0]
        torch.manual_seed(seed * 7919 + int(time.time()) % 1000)
        return e / n

    best, it, t0, hist = validate(), 0, time.time(), []
    print(f'{task} {stage} {arm} init val {best:.5f}', flush=True)
    torch.save({k_: v for k_, v in (net.state_dict() if stage != 'transport' else tr_mod.state_dict()).items()},
               out / 'best.pt')
    while it < iters:
        for s, t in loader:
            s, t = s.to(dev).float(), t.to(dev).float()
            u = forward(s)
            loss = F.l1_loss(u, t) + 0.5 * sdf_l1(u, t)
            if (stage == 's1' or (stage == 'transport' and arm == 'phys')) and lam_law > 0:
                loss = loss + lam_law * law_loss(task, u)
            if stage == 'transport':
                sm, fold = ContourTransport.regularisers(forward.d)
                loss = loss + 1e-3 * sm + fold
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); it += 1
            if it % 500 == 0 or it == iters:
                v = validate(); hist.append({'iter': it, 'val': v})
                print(f'{task} {stage} {arm} it{it} loss={loss.item():.5f} val={v:.5f} ({time.time()-t0:.0f}s)', flush=True)
                if v < best:
                    best = v
                    torch.save(net.state_dict() if stage != 'transport' else tr_mod.state_dict(), out / 'best.pt')
            if it >= iters:
                break
    (out / 'train.json').write_text(json.dumps({'best_val': best, 'history': hist}, indent=2))


@torch.no_grad()
def evaluate(task, seed, dev, n=200, split='test'):
    t = TASKS[task]
    ds = SPEC[task]['ds'](t[f'{split}_index'], t['mean'], t['std'])
    S, T = ds.observe[:n].float(), ds.data[:n].float()
    k = len(SPEC[task]['pos']); smax = SPEC[task]['sigma_max']
    coarse = load_coarse(task, dev)
    s2 = PhysGeoFluid(load_coarse(task, dev), robust=True, k=k).to(dev)
    s2.load_state_dict(torch.load(RUNS / task / f's2{VAR}_s{seed}' / 'best.pt', map_location=dev)); s2.eval()
    trs = {}
    for arm in ('geo', 'phys'):
        p = RUNS / task / f'transport_{arm}{VAR}_s{seed}' / 'best.pt'
        if p.exists():
            m = ContourTransport(SPEC[task]['pos'], len(Q), *t['out_size'], std=1.0, sigma_ref=0.1 * smax).to(dev)
            m.load_state_dict(torch.load(p, map_location=dev)); trs[arm] = m.eval()
    gapm = None
    gp = RUNS / task / f's0gap_s{seed}' / 'best.pt'
    if gp.exists():
        gapm = FNORecon(t['sensor_num'], t['fc_size'], t['out_size'], modes1=t['modes'], modes2=t['modes'], width=t['width'])
        gapm.load_state_dict(torch.load(gp, map_location='cpu')); gapm = gapm.to(dev).eval()
    conds = [('clean', 'none', 0)] + [(f'noise {s}', 'noise', s) for s in SPEC[task]['sig_test']] + list(SPEC[task]['drops'])
    levels = torch.quantile(T[:, 0].flatten(1).double(), torch.linspace(0.1, 0.9, 9).double(), dim=1).T
    res = {}
    for cname, mode, v in conds:
        preds = {m_: [] for m_ in ['RecFNO (mean-fill)', 'PhysGeo-R s2'] + [f'transport {a}' for a in trs]
                 + (['RecFNO gap-trained'] if gapm is not None else [])}
        for bi, i in enumerate(range(0, n, 16)):
            s = S[i:i + 16].to(dev); b = s.shape[0]
            g = torch.Generator().manual_seed(1000 + bi)
            keep = torch.ones_like(s); sig = torch.zeros(b, device=dev)
            if mode == 'noise':
                s = s + (torch.randn(s.shape, generator=g) * v).to(dev); sig[:] = v
            elif mode == 'rand':
                keep = (torch.rand(s.shape, generator=g) >= v).float().to(dev)
            elif mode == 'region':
                keep = region_keep(SPEC[task]['pos'], torch.full((b,), int(round(v * k)), device=dev),
                                   torch.randint(0, k, (b,), generator=g).to(dev))
            elif mode == 'one':
                idx = torch.randint(0, k, (b,), generator=g).to(dev); keep[torch.arange(b), idx] = 0.0
            keep[keep.sum(1) == 0, 0] = 1.0
            preds['RecFNO (mean-fill)'].append(coarse(mean_fill(s, keep)).cpu())
            if gapm is not None:
                preds['RecFNO gap-trained'].append(gapm(mean_fill(s, keep)).cpu())
            u0 = s2(masked_input(s, keep, sig.view(-1, 1) / (0.1 * smax) * 0.05))
            preds['PhysGeo-R s2'].append(u0.cpu())
            sdf0 = extract_geometry_channels(u0, Q, scale=5.0)
            for a, m in trs.items():
                preds[f'transport {a}'].append(m(u0, sdf0, keep, sig)[0].cpu())
        for mname, lst in preds.items():
            P = torch.cat(lst)
            disp = contour_displacement(P[:, 0].double(), T[:, 0].double(), levels)
            row = {'mae': float((P - T).abs().mean() * t['std']), 'contour_disp_px': float(np.nanmean(disp)),
                   **law_metrics(task, P)}
            res.setdefault(mname, {})[cname] = row
            print(task, mname, cname, json.dumps({k_: round(v_, 5) for k_, v_ in row.items()}), flush=True)
    gt = law_metrics(task, T)
    res['ground truth'] = {'laws': gt}
    sfx = '' if split == 'test' else f'_{split}'
    (RUNS / task / f'eval{VAR}{sfx}_s{seed}.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['darcy', 'cylinder', 'ns', 'tfrhss', 'darcyood'], required=True)
    ap.add_argument('--stage', choices=['s0', 's0gap', 's1', 's2', 'transport', 'eval'], required=True)
    ap.add_argument('--arm', choices=['geo', 'phys'], default='phys')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=4000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lam-law', type=float, default=0.05)
    ap.add_argument('--split', default='test', help='eval split: test or ood (tfrhss)')
    ap.add_argument('--variant', default='', help="suffix, e.g. '_nolaw' (use with --lam-law 0)")
    args = ap.parse_args()
    global VAR
    VAR = args.variant
    dev = torch.device('cuda')
    if args.stage == 'eval':
        evaluate(args.task, args.seed, dev, split=args.split)
    elif args.stage == 's0gap':
        train_coarse(args.task, args.iters, args.lr, dev, gap=True, seed=args.seed)
    else:
        train(args.task, args.stage, args.arm, args.seed, args.iters, args.lr, args.lam_law, dev)


if __name__ == '__main__':
    main()
