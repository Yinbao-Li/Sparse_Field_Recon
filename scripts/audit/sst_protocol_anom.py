from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)
#!/usr/bin/env python3
"""Audit, Voronoi-CNN / Senseiver SST protocol, with metrics that are not dominated by the mean field.
Same split, sensors and estimators as sst_voronoi_protocol.py (seasonal climatology; Bayes with seasonal mean and
anomaly covariance, sigma tuned on the last 100 training weeks; K = 10/30/50/100, 5 random ocean layouts, seed 0).
Metrics on test weeks 1040-1913 over ocean cells:
  rel_raw  : mean_t ||P-Y|| / ||Y||                     (the published metric)
  rel_anom : mean_t ||P-Y|| / ||Y - clim_seasonal||      (skill relative to the seasonal cycle; climatology = 1)
  mae_K    : mean absolute error in K
Saves predictions' per-week errors for later comparison with re-run networks. CPU, float32, ~3 GB."""
import json, numpy as np, h5py, torch
torch.set_num_threads(8)
R = str(data_file('sst')) + '/'
with h5py.File(R + 'sst_weekly.mat', 'r') as f:
    sst = np.asarray(f['sst'][:], np.float32)
ocean = ~np.isnan(sst[0]); X = np.ascontiguousarray(sst[:, ocean]); del sst
T = len(X); tr, te = np.arange(1040), np.arange(1040, T)
t = np.arange(T) * 7 / 365.25
def design(tt): return np.stack([np.ones_like(tt)] + [f(2 * np.pi * k * tt) for k in (1, 2) for f in (np.cos, np.sin)], 1)
b_tr = np.linalg.lstsq(design(t[tr]), X[tr].astype(np.float64), rcond=None)[0]
clim_te = (design(t[te]) @ b_tr).astype(np.float32)
Yte = X[te]; an_norm = np.linalg.norm(Yte - clim_te, axis=1); y_norm = np.linalg.norm(Yte, axis=1)
def metrics(P):
    d = np.linalg.norm(P - Yte, axis=1)
    return {'rel_raw': float(np.mean(d / y_norm)), 'rel_anom': float(np.mean(d / an_norm)), 'mae_K': float(np.abs(P - Yte).mean())}
out = {'climatology_seasonal': metrics(clim_te), 'climatology_mean': metrics(np.broadcast_to(X[tr].mean(0), Yte.shape))}
print(out, flush=True)
def prior(ix):
    b = np.linalg.lstsq(design(t[ix]), X[ix].astype(np.float64), rcond=None)[0]
    A = ((X[ix] - design(t[ix]) @ b) / np.sqrt(len(ix) - 1)).astype(np.float32)
    return b, torch.from_numpy(A)
def bayes(mean_ev, A, idx, Yev, sig):
    As = A[:, idx]; r = torch.from_numpy(np.ascontiguousarray(Yev[:, idx] - mean_ev[:, idx]))
    Z = torch.linalg.solve((As @ As.T).double() + sig ** 2 * torch.eye(len(A), dtype=torch.float64), (As @ r.T).double()).float()
    return mean_ev + (A.T @ Z).T.numpy()
fit, val = np.arange(940), np.arange(940, 1040)
bf, Af = prior(fit); mval = (design(t[val]) @ bf).astype(np.float32)
bt, At = prior(tr)
rng = np.random.default_rng(0)
n_oc = int(ocean.sum())
for K in (10, 30, 50, 100):
    layouts = [rng.choice(n_oc, K, replace=False) for _ in range(5)]   # draw order differs from the earlier script
    rows = []
    for idx in layouts:
        best = min((float(np.mean(np.linalg.norm(bayes(mval, Af, idx, X[val], s) - X[val], axis=1) / np.linalg.norm(X[val], axis=1))), s)
                   for s in (0.01, 0.03, 0.1, 0.3, 1.0))
        rows.append(metrics(bayes(clim_te, At, idx, Yte, best[1])) | {'sigma': best[1]})
    out[f'bayes_K{K}'] = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
    print(K, out[f'bayes_K{K}'], flush=True)
json.dump(out, open(str(runs_root() / 'audit_sst_protocol_anom.json'), 'w'), indent=1)
