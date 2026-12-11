from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)
#!/usr/bin/env python3
"""Re-run Voronoi-CNN and Senseiver on their SST protocol and score them like the Bayes estimate
(scripts/audit/sst_protocol_anom.py): train weeks 0-1039 (1981-2001), test 1040-1913, relative L2 over ocean of the
raw field and of the anomaly from the training seasonal cycle, MAE in K.

Voronoi-CNN (Fukami et al. 2021; ext/authors/Voronoi-CNN/Voronoi-CNN-NOAA.py, Keras/TF1): ported to PyTorch with the
same network (7 conv layers 48x7x7 ReLU + linear 7x7 output), inputs (nearest-sensor map with land = 0, sensor mask),
loss (MSE on raw degC), optimiser (Adam, lr 1e-3), batch 32, sensor numbers [10,20,30,50,100] x placement seeds
[300,100,200,1,2] drawn with the authors' procedure, one model for all, 70/30 random train/validation split of the
1040 x 25 samples, early stopping on validation loss. Deviations (memory/compute): samples are built on the fly instead
of a 27 GB array; patience 10 epochs instead of 100, and a wall-clock cap; bf16 autocast.
Senseiver (Santos et al. 2023; ext/authors/Senseiver): the authors' Encoder/Decoder/PositionalEncoder code, data
divided by its max, loss MSE(sum), Adam lr 1e-4, batch 64 frames x 2048 pixels; sensors per batch: random count 1-100 at
random ocean cells (paper, Methods); model sizes from the README example (preproc 16, 256 latents, 16 channels).
A plain PyTorch loop replaces PyTorch Lightning; fairscale (activation checkpointing only) is stubbed.

  python3 scripts/audit/rerun_authors_sst.py voronoi --hours 6
  python3 scripts/audit/rerun_authors_sst.py senseiver --hours 4
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
AUTH = authors_root()
OUT = ROOT / 'notes/runs/audit_rerun'
dev = torch.device('cuda')
MB = int(__import__('os').environ.get('VOR_MB', 4))
PROBE = int(__import__('os').environ.get('VOR_PROBE', 0))
H, W = 180, 360

with h5py.File(str(data_file('sst', 'sst_weekly.mat')), 'r') as f:
    raw = np.asarray(f['sst'][:], np.float32)                     # (1914, 64800), F-order (lat fastest)
T = raw.shape[0]
grid = np.nan_to_num(raw).reshape(T, W, H).transpose(0, 2, 1).copy()   # == sst[t].reshape(180,360,order='F')
ocean = ~np.isnan(raw[0].reshape(W, H).T)
del raw
TR, TE = np.arange(1040), np.arange(1040, T)
t_yr = np.arange(T) * 7 / 365.25


def design(tt):
    return np.stack([np.ones_like(tt)] + [f(2 * np.pi * k * tt) for k in (1, 2) for f in (np.cos, np.sin)], 1)


beta = np.linalg.lstsq(design(t_yr[TR]), grid[TR][:, ocean].astype(np.float64), rcond=None)[0]
clim_te = (design(t_yr[TE]) @ beta).astype(np.float32)               # (nte, n_ocean)


def metrics(pred_oc):
    """pred_oc (nte, n_ocean) degC."""
    Y = grid[TE][:, ocean]
    d = np.linalg.norm(pred_oc - Y, axis=1)
    return {'rel_raw': float(np.mean(d / np.linalg.norm(Y, axis=1))),
            'rel_anom': float(np.mean(d / np.linalg.norm(Y - clim_te, axis=1))),
            'mae_K': float(np.abs(pred_oc - Y).mean())}


def authors_voronoi_layout(K, seed):
    """Voronoi-CNN-NOAA.py placement: np.random.seed(seed); randint lat, lon; land hits redrawn."""
    np.random.seed(seed)
    la = np.random.randint(H, size=K); lo = np.random.randint(W, size=K)
    loc = np.stack([la, lo], 1).astype(np.int64)
    for s in range(K):
        a, b = loc[s]
        while not ocean[a, b]:
            a = np.random.randint(H, size=1)[0]; b = np.random.randint(W, size=1)[0]
            loc[s] = (a, b)
    return loc


def new_layouts():
    """The 5 random ocean layouts per K of the Bayes audit (sst_protocol_anom.py draws flat ocean indices in the
    F-order vector; map them to (lat, lon))."""
    flat_ocean = np.flatnonzero(ocean.T.ravel())                     # ocean cells in F-order (lon*180 + lat)
    rng = np.random.default_rng(0)
    out = {}
    for K in (10, 30, 50, 100):
        out[K] = []
        for _ in range(5):
            k = flat_ocean[rng.choice(len(flat_ocean), K, replace=False)]   # F-order flat index = lon*180 + lat
            out[K].append(np.stack([k % H, k // H], 1))
    return out


def nearest_index(loc):
    """Index of the nearest sensor (grid metric, as griddata 'nearest' in lat/lon degrees on the 1-degree grid)."""
    m = np.zeros((H, W), bool); m[loc[:, 0], loc[:, 1]] = True
    _, (ri, ci) = distance_transform_edt(~m, return_indices=True)
    lut = -np.ones((H, W), np.int64); lut[loc[:, 0], loc[:, 1]] = np.arange(len(loc))
    return lut[ri, ci], m


# ------------------------------------------------------------------------------------------------- Voronoi-CNN
class VoronoiCNN(nn.Module):
    def __init__(self):
        super().__init__()
        L = [nn.Conv2d(2, 48, 7, padding=3), nn.ReLU()]
        for _ in range(6):
            L += [nn.Conv2d(48, 48, 7, padding=3), nn.ReLU()]
        L += [nn.Conv2d(48, 1, 7, padding=3)]
        self.net = nn.Sequential(*L)
        for m in self.net:                                           # Keras defaults: glorot_uniform, zero bias
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def voronoi_inputs(frames, idx_map, mask, loc, G):
    """G: (T,H,W) tensor on dev; returns (B,2,H,W)."""
    vals = G[frames][:, loc[:, 0], loc[:, 1]]                       # (B, K)
    v = vals[:, idx_map.view(-1)].view(-1, H, W) * OC
    return torch.stack([v, mask.expand_as(v)], 1)


def run_voronoi(hours):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    G = torch.from_numpy(grid).to(dev)
    global OC
    OC = torch.from_numpy(ocean).float().to(dev)
    lays = [(K, s, authors_voronoi_layout(K, s)) for K in (10, 20, 30, 50, 100) for s in (300, 100, 200, 1, 2)]
    pre = []
    for K, s, loc in lays:
        im, m = nearest_index(loc)
        pre.append((torch.from_numpy(im).to(dev), torch.from_numpy(m).float().to(dev), torch.from_numpy(loc).to(dev)))
    samples = np.array([(li, t) for li in range(len(lays)) for t in TR])
    perm = rng.permutation(len(samples)); ntr = int(0.7 * len(samples))
    tr_s, va_s = samples[perm[:ntr]], samples[perm[ntr:]]
    net = VoronoiCNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / 'voronoi_best.pt'

    def batch(S):
        xs, ys = [], []
        for li in np.unique(S[:, 0]):
            fr = torch.from_numpy(S[S[:, 0] == li, 1]).to(dev)
            im, m, loc = pre[li]
            xs.append(voronoi_inputs(fr, im, m, loc, G)); ys.append(G[fr].unsqueeze(1) * OC)
        return torch.cat(xs), torch.cat(ys)

    if PROBE:                                                        # loss trace of the first steps only
        for st in range(PROBE):
            S = tr_s[rng.integers(len(tr_s), size=32)]; opt.zero_grad(); tot = 0.0
            for j in range(0, 32, MB):
                x, y = batch(S[j:j + MB])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = F.mse_loss(net(x).float(), y)
                (loss * MB / 32).backward(); tot += loss.item() * MB / 32
            opt.step()
            if st % 25 == 0:
                print('step', st, 'mse', round(tot, 3), flush=True)
        return
    best, bad, ep, t0, log = 1e9, 0, 0, time.time(), []
    while time.time() - t0 < hours * 3600 and bad < 10:
        ep += 1; net.train(); order = rng.permutation(len(tr_s))
        for i in range(0, len(order), 32):                        # batch 32 as micro-batches of MB (shared GPU)
            S = tr_s[order[i:i + 32]]; opt.zero_grad()
            for j in range(0, len(S), MB):
                x, y = batch(S[j:j + MB])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    p = net(x)
                loss = F.mse_loss(p.float(), y)
                (loss * len(x) / len(S)).backward()
            opt.step()
        net.eval(); vl = 0.0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(va_s), 2 * MB):
                x, y = batch(va_s[i:i + 2 * MB]); vl += F.mse_loss(net(x).float(), y, reduction='sum').item()
        vl /= len(va_s) * H * W
        log.append({'epoch': ep, 'train_mse': loss.item(), 'val_mse': vl, 'min': (time.time() - t0) / 60})
        print(log[-1], flush=True)
        if vl < best:
            best, bad = vl, 0; torch.save(net.state_dict(), ck)
        else:
            bad += 1
    net.load_state_dict(torch.load(ck)); net.eval()
    res = {'log': log, 'trained_placements': {}, 'new_placements': {}}

    def score(loc):
        im, m = nearest_index(loc)
        im, m, lt = torch.from_numpy(im).to(dev), torch.from_numpy(m).float().to(dev), torch.from_numpy(loc).to(dev)
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(TE), 2 * MB):
                fr = torch.from_numpy(TE[i:i + 2 * MB]).to(dev)
                out.append((net(voronoi_inputs(fr, im, m, lt, G)).float()[:, 0] * OC).cpu().numpy()[:, ocean])
        return metrics(np.concatenate(out))

    for K in (10, 30, 50, 100):
        rows = [score(authors_voronoi_layout(K, s)) for s in (300, 100, 200, 1, 2)]
        res['trained_placements'][K] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        rows = [score(loc) for loc in new_layouts()[K]]
        res['new_placements'][K] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(K, res['trained_placements'][K], res['new_placements'][K], flush=True)
    (OUT / 'voronoi.json').write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------- Senseiver
def run_senseiver(hours):
    sys.modules['fairscale'] = types.ModuleType('fairscale')
    fn = types.ModuleType('fairscale.nn'); fn.checkpoint_wrapper = lambda m: m
    sys.modules['fairscale.nn'] = fn
    sys.path.insert(0, str(AUTH / 'Senseiver'))
    from model import Encoder, Decoder            # authors' code
    from positional import PositionalEncoder      # authors' code
    torch.manual_seed(0); rng = np.random.default_rng(0)
    scale = float(grid.max())
    G = torch.from_numpy(grid / scale).float().view(T, -1, 1).to(dev)
    bands = 32
    pe = PositionalEncoder((H, W, 1), bands).float().to(dev)       # (H*W, 2*2*bands), authors' encoding
    pch = pe.shape[-1]
    enc = Encoder(input_ch=1 + pch, preproc_ch=16, num_latents=256, num_latent_channels=16, num_layers=3,
                  num_cross_attention_heads=2, num_self_attention_heads=2, num_self_attention_layers_per_block=3,
                  dropout=0.0).to(dev)
    dec = Decoder(ff_channels=pch, preproc_ch=16, num_latent_channels=16, latent_size=1, num_output_channels=1,
                  num_cross_attention_heads=1, dropout=0.0).to(dev)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)
    oc_idx = torch.from_numpy(np.flatnonzero(ocean.ravel())).to(dev)

    def fwd(sv, coords):
        return dec(enc(sv), coords)

    t0, it, log = time.time(), 0, []
    OUT.mkdir(parents=True, exist_ok=True)
    while time.time() - t0 < hours * 3600:
        it += 1
        fr = torch.from_numpy(rng.choice(TR, 64, replace=False)).to(dev)
        K = int(rng.integers(1, 101))
        sens = oc_idx[torch.randperm(len(oc_idx), device=dev)[:K]]
        pix = oc_idx[torch.randperm(len(oc_idx), device=dev)[:2048]]
        sv = torch.cat([G[fr][:, sens], pe[sens][None].expand(64, -1, -1)], -1)
        coords = pe[pix][None].expand(64, -1, -1)
        loss = F.mse_loss(fwd(sv, coords), G[fr][:, pix], reduction='sum')
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 2000 == 0:
            log.append({'it': it, 'mse': loss.item() / (64 * 2048), 'min': (time.time() - t0) / 60}); print(log[-1], flush=True)
            torch.save({'enc': enc.state_dict(), 'dec': dec.state_dict()}, OUT / 'senseiver_last.pt')
    enc.eval(); dec.eval()
    res = {'log': log, 'iters': it, 'new_placements': {}}
    for K, lays in new_layouts().items():
        rows = []
        for loc in lays:
            sens = torch.from_numpy(loc[:, 0] * W + loc[:, 1]).to(dev)
            out = []
            with torch.no_grad():
                for i in range(0, len(TE), 16):
                    fr = torch.from_numpy(TE[i:i + 16]).to(dev)
                    sv = torch.cat([G[fr][:, sens], pe[sens][None].expand(len(fr), -1, -1)], -1)
                    lat = enc(sv)
                    pr = torch.cat([dec(lat, pe[oc_idx[j:j + 8192]][None].expand(len(fr), -1, -1))
                                    for j in range(0, len(oc_idx), 8192)], 1)
                    out.append(pr[..., 0].cpu().numpy() * scale)
            rows.append(metrics(np.concatenate(out)))
        res['new_placements'][K] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(K, res['new_placements'][K], flush=True)
    (OUT / 'senseiver.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['voronoi', 'senseiver', 'check'])
    ap.add_argument('--hours', type=float, default=4)
    a = ap.parse_args()
    if a.model == 'check':                                          # sanity: layouts and metrics of climatology
        print('ocean cells', ocean.sum(), 'clim', metrics(clim_te))
        print('authors layout K10 s300', authors_voronoi_layout(10, 300)[:3].tolist())
        print('new layouts K10', new_layouts()[10][0][:3].tolist())
    else:
        {'voronoi': run_voronoi, 'senseiver': run_senseiver}[a.model](a.hours)
