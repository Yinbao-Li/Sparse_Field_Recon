from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)
#!/usr/bin/env python3
"""S0 gate for the audit: Gaussian conditional mean (empirical mean + covariance of the TRAINING fields, sensor
noise sigma tuned on validation) on published benchmarks with their own splits and sensor layouts. CPU only.
Low-rank form: x = mu + A^T (A_s A_s^T + s^2 I)^{-1} A_s (y - mu_s),  A = (X_train - mu)/sqrt(n-1)."""
import json, pickle, sys
import numpy as np, h5py, torch
torch.set_num_threads(8)
R = str(data_root()) + '/'

def bayes(Xtr, idx, Xev, sig, ncap=None):
    mu = Xtr.mean(0); A = (Xtr - mu) / np.sqrt(len(Xtr) - 1)
    A = torch.from_numpy(A).double(); As = A[:, idx]
    Y = torch.from_numpy(Xev[:, idx] - mu[idx]).double()
    M = As @ As.T + sig ** 2 * torch.eye(len(A), dtype=torch.float64)
    Z = torch.linalg.solve(M, As @ Y.T)            # (n, B)
    return (torch.from_numpy(mu).double()[None] + (A.T @ Z).T).numpy()

def run(name, X, tr, va, te, idx, mask=None, scale=1.0):
    w = np.ones(X.shape[1], bool) if mask is None else mask
    best = None
    for s in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
        sig = s * X[tr][:, idx].std()
        P = bayes(X[tr], idx, X[va], sig)
        e = np.abs(P - X[va])[:, w].mean()
        if best is None or e < best[0]: best = (e, s, sig)
    P = bayes(X[tr], idx, X[te], best[2]); E = np.abs(P - X[te])[:, w]
    rel = np.linalg.norm((P - X[te])[:, w], axis=1) / np.linalg.norm(X[te][:, w], axis=1)
    out = {'case': name, 'sigma_rel': best[1], 'mae': float(E.mean()), 'mae_norm': float(E.mean() / scale),
           'max_ae': float(E.max(1).mean()), 'rel_l2': float(rel.mean()), 'n_sensors': len(idx)}
    print(json.dumps(out), flush=True); return out

res = []
# cylinder wake (Fukami/Taira data, RecFNO split; 4 and 8 sensors)
c = json.load(open(R + 'cylinder/splits.json'))
raw = pickle.load(open(R + 'cylinder/Cy_Taira.pickle', 'rb'))
X = np.asarray(raw, np.float32)[..., 0].reshape(len(raw), -1)
H, W = c['field_shape']
tr, va, te = [list(range(*c[k])) for k in ('train', 'val', 'test')]
for k in (4, 8):
    idx = np.array([r * W + q for r, q in c[f'sensor_positions_{k}']])
    res.append(run(f'cylinder_{k}', X, tr, va, te, idx))
# NOAA SST weekly (RecFNO split, 128 sensors)
s = json.load(open(R + 'sst/splits.json'))
with h5py.File(R + 'sst/sst_weekly.mat', 'r') as f:
    sst = np.asarray(f[s.get('field_key', 'sst')][:], np.float32)
land = np.isnan(sst[0]).reshape(360, 180).T[::-1]
cube = np.nan_to_num(sst).reshape(len(sst), 360, 180).transpose(0, 2, 1)[:, ::-1].reshape(len(sst), -1)
pos = np.array(s['sensor_positions']); idx = pos[:, 0] * 360 + pos[:, 1]
tr, va, te = [list(range(*s[k])) for k in ('train', 'val', 'test')]
res.append(run('sst_128', cube.astype(np.float32), tr, va, te, idx, mask=~land.ravel(), scale=40.0))
json.dump(res, open(str(runs_root() / 'audit_bayes_gate.json'), 'w'), indent=1)
