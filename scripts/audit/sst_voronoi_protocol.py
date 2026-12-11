from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)
#!/usr/bin/env python3
"""Bayes estimate on the Voronoi-CNN / Senseiver SST protocol: train weeks 0-1039 (1981-2001), test 1040-1913,
raw degC fields, relative L2 over ocean, random ocean sensors (K = 10, 30, 50, 100; 5 random layouts each).
Also climatology-only baselines (training mean; training seasonal cycle by week-of-year harmonics). CPU only."""
import json, numpy as np, h5py, torch
torch.set_num_threads(8)
R = str(data_file('sst')) + '/'
with h5py.File(R + 'sst_weekly.mat', 'r') as f:
    sst = np.asarray(f['sst'][:], np.float64)
ocean = ~np.isnan(sst[0]); X = sst[:, ocean]                     # (T, n_ocean)
T = len(X); tr, te = np.arange(1040), np.arange(1040, T)
t = np.arange(T) * 7 / 365.25
def design(tt): return np.stack([np.ones_like(tt)] + [f(2 * np.pi * k * tt) for k in (1, 2) for f in (np.cos, np.sin)], 1)
def rel(P, Y): return float(np.mean(np.linalg.norm(P - Y, axis=1) / np.linalg.norm(Y, axis=1)))
out = {}
mu = X[tr].mean(0)
out['climatology_mean'] = rel(np.broadcast_to(mu, X[te].shape), X[te])
beta = np.linalg.lstsq(design(t[tr]), X[tr], rcond=None)[0]
seas = design(t) @ beta
out['climatology_seasonal'] = rel(seas[te], X[te])
print(out, flush=True)

def bayes(mean_tr, mean_ev, Atr, idx, Yev, sig):
    A = torch.from_numpy(Atr); As = A[:, idx]
    r = torch.from_numpy(Yev[:, idx] - mean_ev[:, idx])
    Z = torch.linalg.solve(As @ As.T + sig ** 2 * torch.eye(len(A), dtype=A.dtype), As @ r.T)
    return mean_ev + (A.T @ Z).T.numpy()

# two priors: (a) constant mean + full covariance, (b) seasonal mean + anomaly covariance
fit, val = np.arange(940), np.arange(940, 1040)                    # tune sigma on the last 100 training weeks
rng = np.random.default_rng(0)
for K in (10, 30, 50, 100):
    for pname in ('const', 'seasonal'):
        errs = []
        for lay in range(5):
            idx = rng.choice(ocean.sum(), K, replace=False) if pname == 'const' else layouts[K][lay]
            if pname == 'const': layouts = globals().setdefault('layouts', {}); layouts.setdefault(K, []).append(idx)
            def prior(ix):
                if pname == 'const':
                    m = X[ix].mean(0); A = (X[ix] - m) / np.sqrt(len(ix) - 1); return (lambda e: np.broadcast_to(m, (len(e), len(m)))), A
                b = np.linalg.lstsq(design(t[ix]), X[ix], rcond=None)[0]; A = (X[ix] - design(t[ix]) @ b) / np.sqrt(len(ix) - 1)
                return (lambda e: design(t[e]) @ b), A
            mf, Af = prior(fit); best = None
            for s in (0.01, 0.03, 0.1, 0.3, 1.0):
                e = rel(bayes(None, mf(val), Af, idx, X[val], s), X[val])
                if best is None or e < best[0]: best = (e, s)
            m, A = prior(tr)
            errs.append(rel(bayes(None, m(te), A, idx, X[te], best[1]), X[te]))
        out[f'bayes_{pname}_K{K}'] = (float(np.mean(errs)), float(np.std(errs)))
        print(K, pname, out[f'bayes_{pname}_K{K}'], flush=True)
json.dump(out, open(str(runs_root() / 'audit_sst_voronoi_protocol.json'), 'w'), indent=1)
