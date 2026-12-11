#!/usr/bin/env python3
"""3-seed comparison of PhysGeo-R / PhysGeo-S with Voronoi-CNN, Senseiver and gap-trained RecFNO (paired t over seeds)."""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / 'notes/runs/fluid'
SEEDS = (0, 1, 2)
SPLITS = {'darcyood': {'test': 'eval_s{}.json', 'ood_forcing': 'eval_ood_forcing_s{}.json', 'ood_bc': 'eval_ood_bc_s{}.json'},
          'tfrhss': {'test': 'eval_s{}.json', 'ood': 'eval_ood_s{}.json'}, 'ns': {'test': 'eval_s{}.json'}}
CMAP = {'noise 0.5K': 'noise 0.025'}
L = lambda p: json.load(open(p))


def rows(task, split, seed):
    out = {}
    e = L(R / task / SPLITS[task][split].format(seed))
    for m, name in (('RecFNO gap-trained', 'RecFNO gap'), ('PhysGeo-R s2', 'PhysGeo-R')):
        out[name] = e[m]
    p = R / task / f'source_s{seed}' / 'eval.json'
    if p.exists():
        s = L(p)[split]['PhysGeo-S']
        out['PhysGeo-S'] = {CMAP.get(c, c): {'mae': r.get('mae', r.get('mae_k')), **r} for c, r in s.items()}
    for b, name in (('voronoi', 'Voronoi-CNN'), ('senseiver', 'Senseiver'), ('senseiver2', 'Senseiver (tuned)')):
        q = R / task / f'base_{b}_s{seed}' / 'eval.json'
        if q.exists() and all((R / task / f'base_{b}_s{k}' / 'eval.json').exists() for k in SEEDS):
            out[name] = L(q)[split]
    return out


def main():
    lines = ['# Baseline comparison, 3 seeds (mean MAE / contour px; ours vs best baseline, paired t, df=2)', '']
    for task, sp in SPLITS.items():
        for split in sp:
            per = [rows(task, split, s) for s in SEEDS]
            models = list(per[0]); conds = list(per[0]['Voronoi-CNN'])
            lines += [f'## {task} / {split}', '', '| model | ' + ' | '.join(conds) + ' |', '|---' * (len(conds) + 1) + '|']
            stat = {}
            for m in models:
                cells = []
                for c in conds:
                    if c not in per[0][m]:
                        cells.append('—'); continue
                    mae = np.array([p[m][c]['mae'] for p in per]); cd = np.array([p[m][c]['contour_disp_px'] for p in per])
                    lw = [p[m][c].get('interior_minima_per_field', np.nan) for p in per]
                    stat[(m, c)] = (mae, cd, np.mean(lw))
                    cells.append(f'{mae.mean():.3g} / {cd.mean():.2f}')
                lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
            lines.append('')
            ours = 'PhysGeo-S' if (('PhysGeo-S', conds[0]) in stat) else 'PhysGeo-R'
            for c in conds:
                if (ours, c) not in stat:
                    continue
                base = [m for m in ('Voronoi-CNN', 'Senseiver', 'Senseiver (tuned)', 'RecFNO gap') if (m, c) in stat]
                bb = min(base, key=lambda m: stat[(m, c)][0].mean())
                a, b = stat[(ours, c)][0], stat[(bb, c)][0]
                d = a - b; t = d.mean() / (d.std(ddof=1) / np.sqrt(3) + 1e-30)
                ac, bc = stat[(ours, c)][1].mean(), stat[(bb, c)][1].mean()
                lines.append(f'- {c}: {ours} {a.mean():.3g} vs {bb} {b.mean():.3g} → ×{b.mean()/a.mean():.2f} MAE, '
                             f'×{bc/ac:.2f} contour, t={t:.1f}; minima/field {stat[(ours,c)][2]:.2f} vs {stat[(bb,c)][2]:.2f}')
            lines.append('')
    out = R / 'baselines_3seed.md'; out.write_text('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__':
    main()
