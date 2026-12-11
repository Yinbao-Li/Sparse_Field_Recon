#!/usr/bin/env python3
"""Emit paper/tables/baselines.tex (Table 2) from the 3-seed evaluation files (mean MAE and contour px)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_baselines as A

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [('darcyood', 'test', 'Darcy, training conditions', 1e4, r'$10^{-4}$'),
          ('darcyood', 'ood_forcing', 'Darcy, unseen forcing', 1e4, r'$10^{-4}$'),
          ('darcyood', 'ood_bc', 'Darcy, unseen boundary pressure', 1e4, r'$10^{-4}$'),
          ('tfrhss', 'test', 'Heat-source layouts, training sink', 1, 'K'),
          ('tfrhss', 'ood', 'Heat-source layouts, moved sink', 1, 'K'),
          ('ns', 'test', '2D turbulence', 1, 'vorticity')]
CONDS = ['clean', 'drop 0.2', 'drop 0.3', 'region 0.2']
MODELS = ['RecFNO gap', 'Voronoi-CNN', 'Senseiver (tuned)', 'Senseiver', 'PhysGeo-R', 'PhysGeo-S']
LABEL = {'RecFNO gap': 'RecFNO (gap-trained)', 'Voronoi-CNN': 'Voronoi-CNN~\\cite{fukami2021voronoi}',
         'Senseiver (tuned)': 'Senseiver~\\cite{santos2023senseiver}', 'Senseiver': 'Senseiver~\\cite{santos2023senseiver}',
         'PhysGeo-R': '\\PGR{}', 'PhysGeo-S': '\\PGS{}'}


def main():
    L = [r'\begin{table}[t]\centering\small',
         r'\caption{Reconstruction error and contour displacement against modern baselines (mean of three seeds; '
         r'MAE / contour displacement in px; best MAE in bold). All learned models were trained under the same sensor '
         r'corruption. Senseiver on the heat-source layouts and turbulence uses the tuned learning rate (Methods). '
         r"}\label{tab:baselines}",
         r'\resizebox{\linewidth}{!}{\begin{tabular}{l' + 'c' * len(CONDS) + '}', r'\toprule',
         'Model & Intact & 20\\,\\% lost & 30\\,\\% lost & Regional outage \\\\']
    for task, split, title, sc, unit in BLOCKS:
        per = [A.rows(task, split, s) for s in A.SEEDS]
        models = [m for m in MODELS if m in per[0]]
        if 'Senseiver (tuned)' in models:
            models.remove('Senseiver')
        L += [r'\midrule', f'\\multicolumn{{{len(CONDS)+1}}}{{l}}{{\\textit{{{title}}} (MAE in {unit})}} \\\\']
        best = {c: min(np.mean([p[m][c]['mae'] for p in per]) for m in models if c in per[0][m]) for c in CONDS}
        for m in models:
            cells = []
            for c in CONDS:
                if c not in per[0][m]:
                    cells.append('--'); continue
                mae = np.mean([p[m][c]['mae'] for p in per]) * sc; cd = np.mean([p[m][c]['contour_disp_px'] for p in per])
                s = f'{mae:.2f} / {cd:.2f}' if mae < 10 else f'{mae:.1f} / {cd:.1f}'
                cells.append(f'\\textbf{{{s.split(" / ")[0]}}} / {s.split(" / ")[1]}' if abs(mae / sc - best[c]) < 1e-12 else s)
            L.append(f'{LABEL[m]} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    out = ROOT / 'paper/tables/baselines.tex'; out.write_text('\n'.join(L) + '\n'); print(out.read_text())


if __name__ == '__main__':
    main()
