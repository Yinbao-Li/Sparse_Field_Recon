"""Amplitude calibration fitted on the pre-test period only: pred_a = clim + a*(pred - clim), a minimising held-out MAE
on the validation period, applied unchanged to the test period, for OI and for the learner separately."""
import numpy as np, json
A = np.linspace(0.6, 1.6, 101)
res = {}
for c in ['air20cr', 'ncep1', 'hadisst', 'weekly']:
    V = dict(np.load(f'notes/runs/per_obs/{c}_val.npz')); T = dict(np.load(f'notes/runs/per_obs/{c}.npz'))
    r = {'n_val': len(V['y'])}
    for k in ('oi', 'learn'):
        pv = V['anom'] + V['e_' + k]                       # predicted anomaly
        a = A[np.argmin([np.abs(x * pv - V['anom']).mean() for x in A])]
        pt = T['anom'] + T['e_' + k]
        r[k] = {'a': float(a), 'test_raw': float(np.abs(T['e_' + k]).mean()), 'test_cal': float(np.abs(a * pt - T['anom']).mean())}
    r['gain_raw'] = r['learn']['test_raw'] - r['oi']['test_raw']; r['gain_cal'] = r['learn']['test_cal'] - r['oi']['test_cal']
    res[c] = r
    print(c, json.dumps(r))
json.dump(res, open('notes/runs/per_obs/amp_calib.json', 'w'), indent=1)
