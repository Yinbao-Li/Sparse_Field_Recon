"""Post-hoc fixes evaluated on held-out observations, using only input-side information or the pre-test period:
  gate_hard : OI wherever any input within 5 cells has an anomaly outside the training range, learner elsewhere
  gate_soft : weight of the learner = 1 - fraction of such inputs within 5 cells
  blend_d   : learner weight per distance-to-input bin, fitted on the pre-test period, applied unchanged
  blend+gate: blend_d, with the learner weight multiplied by (1 - ood fraction)"""
import numpy as np, json
B = [0, 1.5, 3, 6, 1e9]; Wg = np.linspace(0, 1, 21)
def mae(e): return float(np.abs(e).mean())
res = {}
for c in ['weekly', 'oisst_monthly', 'hadisst', 'cobe2', 'ersst5', 'air20cr', 'ncep1']:
    T = dict(np.load(f'notes/runs/per_obs/{c}.npz')); V = dict(np.load(f'notes/runs/per_obs/{c}_val.npz'))
    OT = dict(np.load(f'notes/runs/per_obs/{c}_oodin.npz'))
    eL, eO = T['e_learn'], T['e_oi']
    r = {'OI': mae(eO), 'learner': mae(eL)}
    r['gate_hard'] = mae(np.where(OT['ood_any'] > 0, eO, eL))
    w = 1 - OT['ood_local']; r['gate_soft'] = mae(w * eL + (1 - w) * eO)
    wb = []
    for lo, hi in zip(B[:-1], B[1:]):
        m = (V['dist'] >= lo) & (V['dist'] < hi)
        wb.append(float(Wg[np.argmin([mae(x * V['e_learn'][m] + (1 - x) * V['e_oi'][m]) for x in Wg])]) if m.sum() > 50 else 1.0)
    wd = np.select([(T['dist'] >= lo) & (T['dist'] < hi) for lo, hi in zip(B[:-1], B[1:])], wb)
    r['blend_d'] = mae(wd * eL + (1 - wd) * eO); r['blend_w'] = wb
    w2 = wd * (1 - OT['ood_local']); r['blend+gate'] = mae(w2 * eL + (1 - w2) * eO)
    r['frac_gated'] = float((OT['ood_any'] > 0).mean())
    res[c] = r
    print(f"{c:14s} OI {r['OI']:.4f} learn {r['learner']:.4f} | gate_hard {r['gate_hard']:.4f} gate_soft {r['gate_soft']:.4f} "
          f"blend_d {r['blend_d']:.4f} blend+gate {r['blend+gate']:.4f} | w {wb} gated {r['frac_gated']:.2f}")
json.dump(res, open('notes/runs/per_obs/fixes.json', 'w'), indent=1)
