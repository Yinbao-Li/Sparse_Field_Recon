from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)
#!/usr/bin/env python3
"""Empirical sensor-minus-product discrepancies from the TRAINING years only (no test data): pool for NOISE_POOL.
  python3 scripts/audit/make_noise_pool.py ncep1 1981     -> data/prospective/ncep1_noisepool.npy (months < 1981)"""
import json, sys
import numpy as np
name, ystop = sys.argv[1], int(sys.argv[2])
D = str(data_root())
st = np.load(f'{D}/airtemp/stations_monthly.npz')
span = json.load(open(f'{D}/prospective/{name}_span.json'))
stop = (ystop - 1806) * 12
anom = np.load(f'{D}/prospective/{name}_anom.npy', mmap_mode='r')
k = (st['week'] >= span['first']) & (st['week'] < stop)
m, r, c, y = st['week'][k], st['row'][k], st['col'][k], st['temp'][k]
r_ = y - anom[m, r, c]
r_ = r_[np.isfinite(r_)]
np.save(f'{D}/prospective/{name}_noisepool.npy', r_.astype(np.float32))
q = np.percentile(r_, [1, 5, 25, 50, 75, 95, 99])
print(f'{name}: {len(r_)} station-months, mean {r_.mean():+.3f}, rms {np.sqrt((r_**2).mean()):.3f}, MAE {np.abs(r_).mean():.3f}, pct {np.round(q,2)}')
