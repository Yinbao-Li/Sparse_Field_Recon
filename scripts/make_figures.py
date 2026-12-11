#!/usr/bin/env python3
"""Main-text figures (paper/figures/fig{1..5}_*.pdf) from notes/runs, laid out in millimetres for a 180-mm
double-column page (Nature-family style: sans-serif 5-7 pt, bold lowercase panel letters, no overlapping labels).

  python3 scripts/make_figures.py            # all
  python3 scripts/make_figures.py 2 5        # selected figures
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'notes/runs'
FIG = ROOT / 'paper/figures'
FIG.mkdir(parents=True, exist_ok=True)

# palette: blue = learned (ours / learner), vermilion = Bayes estimate / OI, greys = other networks
BLUE, BLUE_L = '#1f5fbf', '#9dbbe6'
ORANGE, ORANGE_L = '#d9541e', '#f2b49a'
GREEN = '#1a9e6e'
INK, INK2, MUTED, GRID = '#111111', '#4a4a4a', '#8c8c8c', '#e6e6e6'
GRAY_D, GRAY_L = '#6b6b6b', '#bdbdbd'
FILL = '#f4f4f2'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'mathtext.bf': 'Liberation Sans:bold',
    'font.size': 6.5, 'axes.titlesize': 6.5, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.borderaxespad': 0.2, 'legend.handletextpad': 0.5,
    'legend.labelspacing': 0.3, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'axes.titlepad': 3,
    'errorbar.capsize': 0, 'lines.linewidth': 1.0, 'hatch.linewidth': 0.5,
})
MM = 1 / 25.4
LETTER = dict(fontsize=8, fontweight='bold', va='top', ha='left')


class Page:
    """A figure addressed in millimetres from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def letter(self, x, y, s):
        self.fig.text(x / self.w, 1 - y / self.h, s, **LETTER)

    def text(self, x, y, s, **kw):
        self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def save(self, name):
        self.fig.savefig(FIG / f'{name}.pdf')
        self.fig.savefig(FIG / f'{name}.png', dpi=300)
        plt.close(self.fig)


def title(ax, s):
    ax.set_title(s, loc='left', fontsize=6.5, color=INK)


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)


def jload(p):
    return json.loads(Path(p).read_text())


COND = ['clean', 'noise 0.01', 'noise 0.03', 'drop 0.2', 'drop 0.3', 'region 0.2']
COND_LAB = ['intact', 'noise\n0.01', 'noise\n0.03', '20 %\nlost', '30 %\nlost', 'region\nout']


# ============================================================================================ Fig. 1
def mmbox(ax, x, y, w, h, text, fc=FILL, ec=MUTED, fs=6, bold=False, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK,
            fontweight='bold' if bold else 'normal', linespacing=1.25)
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def mmarrow(ax, p, q, col=INK2, lw=0.7, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>,head_length=2.2,head_width=1.1', mutation_scale=1,
                                 color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0.4, joinstyle='miter',
                                 capstyle='butt'))


def mmpath(ax, pts, col=INK2, lw=0.7):
    """Orthogonal polyline whose last segment carries the arrow head."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=col, lw=lw, solid_capstyle='butt', solid_joinstyle='miter')
    mmarrow(ax, pts[-2], pts[-1], col, lw)


def canvas(pg, x, y, w, h):
    ax = pg.ax(x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal'); ax.axis('off')
    return ax


def fig1():
    pg = Page(180, 66)
    # (a) setting --------------------------------------------------------------------------------------
    pg.letter(0, 1.5, 'a'); pg.text(5, 1.8, 'Setting', fontsize=6.5, fontweight='bold', va='top')
    ax = canvas(pg, 0, 7, 50, 59)
    A = mmbox(ax, 0, 44, 24, 11, 'latent $\\phi$\nprior independent of $c$')
    C = mmbox(ax, 26, 44, 24, 11, 'condition $c$\nboundary, forcing, sink', fc='#fdeee6', ec=ORANGE)
    F = mmbox(ax, 6, 25, 38, 11, 'field $\\theta=G_c\\,\\phi$\nknown operator or exact solver')
    S = mmbox(ax, 6, 6, 38, 11, 'sensors $y=P\\theta+\\varepsilon$\nnoise, loss, outages')
    mmarrow(ax, (A['cx'], A['b']), (A['cx'], F['t'])); mmarrow(ax, (C['cx'], C['b']), (C['cx'], F['t']))
    mmarrow(ax, (F['cx'], F['b']), (F['cx'], S['t']))
    ax.text(25, 2.2, '$c$ is known at test time but may be unseen in training', ha='center', va='center',
            fontsize=5.5, color=INK2)
    # (b) reconstructor ---------------------------------------------------------------------------------
    pg.letter(55, 1.5, 'b'); pg.text(60, 1.8, 'Learn only the correction', fontsize=6.5, fontweight='bold', va='top')
    ax = canvas(pg, 55, 7, 66, 59)
    B = mmbox(ax, 1, 40, 27, 15, 'Bayes estimate $\\theta^{\\star}_c$\nprior pushed through $G_c$\n(kriging or ensemble OI)',
              fc='#fdeee6', ec=ORANGE)
    U = mmbox(ax, 38, 40, 27, 15, 'learned update $\\Delta_\\psi$\nzero at initialisation', fc='#e6eefa', ec=BLUE)
    X = mmbox(ax, 38, 13, 27, 15, 'exact solver $S_c$\noutput solves the PDE')
    R = mmbox(ax, 1, 13, 27, 15, 'sensor residual\nreturned through $G_c$\nor the adjoint')
    mmarrow(ax, (B['r'], B['cy']), (U['l'], U['cy']))
    mmarrow(ax, (U['cx'], U['b']), (X['cx'], X['t']))
    mmarrow(ax, (X['l'], X['cy']), (R['r'], R['cy']))
    mmpath(ax, [(R['cx'], R['t']), (R['cx'], 34), (U['l'] - 4, 34), (U['l'] - 4, U['b'] + 4), (U['l'], U['b'] + 4)])
    ax.text(U['l'] - 5, 35.5, '4 steps', ha='right', va='bottom', fontsize=5.5, color=INK2)
    ax.text(33, 4.5, '$c$ enters only through the operator: zero-shot to unseen $c$,\nevery output an exact PDE solution',
            ha='center', va='center', fontsize=5.5, color=INK2, linespacing=1.3)
    # (c) decision rule ---------------------------------------------------------------------------------
    pg.letter(126, 1.5, 'c'); pg.text(131, 1.8, 'Decision rule and outcomes', fontsize=6.5, fontweight='bold', va='top')
    ax = canvas(pg, 126, 7, 54, 59)
    Q1 = mmbox(ax, 1, 46, 52, 10, 'known operator and condition-\nindependent prior?', bold=True, fs=5.8)
    Q2 = mmbox(ax, 1, 26, 25, 11, 'prior non-Gaussian\nor operator nonlinear?', fs=5.6, bold=True)
    N = mmbox(ax, 29, 26, 24, 11, 'no exact operator:\noutcome not predictable\nin advance', fs=5.4, fc='#fdeee6', ec=ORANGE)
    Y1 = mmbox(ax, 1, 1, 12, 18, 'yes:\nlearn the\ncorrection\n\nDarcy\n+12–20 %', fs=5.3, fc='#e6eefa', ec=BLUE)
    Y0 = mmbox(ax, 14, 1, 12, 18, 'no:\nkeep the\nBayes\nestimate\n\nGaussian\n≈0 %', fs=5.3)
    M = mmbox(ax, 29, 1, 24, 18, 'combine the network\nwith OI; train on\nstretched anomalies\n\nSST: learner wins\nair: OI wins', fs=5.3, fc='#e6eefa', ec=BLUE)
    mmarrow(ax, (Q2['cx'], Q1['b']), (Q2['cx'], Q2['t'])); ax.text(Q2['cx'] + 1, 41.5, 'yes', fontsize=5.5, color=INK2, va='center')
    mmarrow(ax, (N['cx'], Q1['b']), (N['cx'], N['t'])); ax.text(N['cx'] + 1, 41.5, 'no', fontsize=5.5, color=INK2, va='center')
    mmarrow(ax, (Y1['cx'], Q2['b']), (Y1['cx'], Y1['t'])); mmarrow(ax, (Y0['cx'], Q2['b']), (Y0['cx'], Y0['t']))
    mmarrow(ax, (M['cx'], N['b']), (M['cx'], M['t']))
    pg.save('fig1_concept')


# ============================================================================================ Fig. 2
def adjoint_gains():
    out = {}
    for tag in ('r1.1', 'gauss0.05'):
        t = jload(RUNS / f'fluid/darcyood_{tag}_M4000/adjoint_baseline/eval.json')['test']
        k = [m for m in t if 'tuned' in m][0]
        out[tag] = {c: 100 * (1 - t[k][c]['mae'] / t['Ensemble OI (aware)'][c]['mae']) for c in t[k]}
    return out


def ctrl_gains():
    out = {}
    for k in (('gauss0.05', 500), ('gauss0.05', 4000), ('r1.1', 4000)):
        out[k] = {}
        for f in sorted(glob.glob(str(RUNS / f'fluid/darcyood_{k[0]}_M{k[1]}/source_bayes_s*/eval.json'))):
            t = jload(f)['test']
            out[k][f] = {c: 100 * (1 - t['PhysGeo-S_bayes'][c]['mae'] / t['Ensemble OI (aware)'][c]['mae'])
                         for c in t['PhysGeo-S_bayes']}
    return out


def fig2():
    summ = jload(RUNS / 'fluid/darcy_contrast/summary.json')
    gc = ctrl_gains(); adj = adjoint_gains()
    pg = Page(180, 114)
    # (a) gain per system ---------------------------------------------------------------------------------
    pg.letter(0, 1, 'a')
    ax = pg.ax(12, 10, 40, 34)
    heat = [(0.0944 - 0.0914) / 0.0944 * 100, (0.1980 - 0.1915) / 0.1980 * 100]
    darcy = [(1.94 - 1.55) / 1.94 * 100, (2.62 - 2.18) / 2.62 * 100]
    x = np.arange(2); w = 0.34
    ax.bar(x - w / 2 - 0.015, [heat[0], darcy[0]], w, color=[GRAY_D, BLUE])
    ax.bar(x + w / 2 + 0.015, [heat[1], darcy[1]], w, color=[GRAY_L, BLUE_L])
    for xi, v in zip(np.r_[x - w / 2 - 0.015, x + w / 2 + 0.015], [heat[0], darcy[0], heat[1], darcy[1]]):
        ax.text(xi, v + 0.4, f'{v:.1f}' if v < 5 else f'{v:.0f}', ha='center', va='bottom', fontsize=5.5, color=INK2)
    ax.set_xticks(x, ['heat sources\n(linear,\nnear-Gaussian)', 'Darcy flow\n(nonlinear,\nbinary prior)'])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Gain over Bayes estimate (%)'); ax.set_ylim(0, 24); ax.set_xlim(-0.6, 1.6); grid_y(ax)
    ax.legend(handles=[Patch(fc=GRAY_D, label='intact sensors'), Patch(fc=GRAY_L, label='30 % lost')],
              loc='upper left', bbox_to_anchor=(0.0, 1.02), handlelength=1.0)
    # (b) contrast sweep -------------------------------------------------------------------------------------
    pg.letter(64, 1, 'b')
    ax = pg.ax(76, 10, 100, 34)
    for split, col, lab, mk in (('test', BLUE, 'training condition', 'o'), ('ood_bc', ORANGE, 'unseen boundary pressure', 's')):
        rows = sorted([r for r in summ if r['split'] == split and r['cond'] == 'clean'], key=lambda r: r['eta'])
        e = [r['eta'] for r in rows]; gg = [r['gain_pct'] for r in rows]; sd = [r['gain_sd'] for r in rows]
        ax.errorbar(e, gg, yerr=sd, color=col, lw=1.0, marker=mk, ms=3.6, mec='white', mew=0.5, elinewidth=0.6, label=lab)
    gv = np.mean([gc[('gauss0.05', 4000)][s]['clean'] for s in gc[('gauss0.05', 4000)]])
    ax.plot([0.072], [gv], marker='D', ms=3.8, color=GREEN, mec='white', mew=0.5, ls='none', label='Gaussian prior, matched η')
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlabel('Operator nonlinearity η'); ax.set_ylabel('Gain over Bayes estimate (%)')
    ax.set_ylim(-4, 24); ax.set_xlim(0, 1); grid_y(ax)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.04))
    top = ax.secondary_xaxis('top')
    rows = sorted([r for r in summ if r['split'] == 'test' and r['cond'] == 'clean'], key=lambda r: r['eta'])
    top.set_xticks([r['eta'] for r in rows], [f"{r['contrast']:g}" for r in rows])
    top.tick_params(labelsize=5.5, colors=INK2, length=2)
    top.set_xlabel('contrast $r=a_{\\max}/a_{\\min}$', fontsize=6, labelpad=2, color=INK2)
    # (c) matched-nonlinearity control -----------------------------------------------------------------------
    pg.letter(0, 62, 'c')
    ax = pg.ax(12, 74, 70, 30)
    arms = ((('gauss0.05', 500), 'Gaussian, 500 members', GRAY_L), (('gauss0.05', 4000), 'Gaussian, 4,000 members', GRAY_D),
            (('r1.1', 4000), 'binary, 4,000 members', BLUE))
    x = np.arange(len(COND)); w = 0.26
    for i, (k, lab, col) in enumerate(arms):
        vals = np.array([[gc[k][s][c] for c in COND] for s in gc[k]])
        ax.bar(x + (i - 1) * (w + 0.015), vals.mean(0), w, color=col, label=lab,
               yerr=vals.std(0, ddof=1) if len(vals) > 1 else None, error_kw=dict(lw=0.5, ecolor=INK))
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks(x, COND_LAB); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Gain over Bayes estimate (%)'); ax.set_ylim(-2, 18); grid_y(ax)
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, columnspacing=1.0, handlelength=1.0)
    # (d) no-learning control -------------------------------------------------------------------------------
    pg.letter(92, 62, 'd')
    ax = pg.ax(106, 74, 70, 30)
    w = 0.19
    for i, (k, col) in enumerate(((('r1.1', 4000), BLUE), (('gauss0.05', 4000), GRAY_D))):
        lv = np.array([[gc[k][f][c] for c in COND] for f in gc[k]]).mean(0)
        ad = np.array([adj[k[0]][c] for c in COND])
        xo = x + (2 * i - 1.5) * (w + 0.012)
        ax.bar(xo, lv, w, color=col)
        ax.bar(xo + w + 0.012, ad, w, color='white', edgecolor=col, hatch='//////', lw=0.6)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks(x, COND_LAB); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Gain over Bayes estimate (%)'); ax.set_ylim(-150, 30); grid_y(ax)
    ax.legend(handles=[Patch(fc=BLUE, label='binary, learned'), Patch(fc='white', ec=BLUE, hatch='//////', lw=0.6, label='binary, descent'),
                       Patch(fc=GRAY_D, label='Gaussian, learned'), Patch(fc='white', ec=GRAY_D, hatch='//////', lw=0.6, label='Gaussian, descent')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.5, handlelength=1.0)
    pg.save('fig2_gain_follows_prior')


# ============================================================================================ Fig. 3
def darcy_rows():
    D = RUNS / 'fluid/darcyood'
    splits = ('test', 'ood_forcing', 'ood_bc')
    rows = {}
    gap = {}
    for s in splits:
        fn = 'eval_s{}.json' if s == 'test' else f'eval_{s}_s{{}}.json'
        vv = [jload(D / fn.format(i))['RecFNO gap-trained'] for i in range(3)]
        gap[s] = {c: (np.mean([v[c]['mae'] for v in vv]), np.mean([v[c].get('interior_minima_per_field', np.nan) for v in vv])) for c in vv[0]}
    rows['RecFNO, gap-trained'] = gap

    def base(name):
        vv = [jload(D / f'base_{name}_s{i}/eval.json') for i in range(3)]
        return {s: {c: (np.mean([v[s][c]['mae'] for v in vv]), np.mean([v[s][c]['interior_minima_per_field'] for v in vv]))
                    for c in vv[0][s]} for s in splits}
    rows['Senseiver'] = base('senseiver')
    rows['Voronoi-CNN'] = base('voronoi')
    vv = [jload(D / f'diffusion_s{i}/eval.json') for i in range(3)]
    rows['Diffusion, PDE-guided'] = {s: {c: (np.mean([v[s][c]['mae'] for v in vv]), np.mean([v[s][c]['interior_minima_per_field'] for v in vv]))
                                         for c in vv[0][s]} for s in splits}
    v = jload(D / 'fundps_s0/eval.json')
    rows['FunDPS'] = {s: {c: (v[s][c]['mae'], v[s][c]['interior_minima_per_field']) for c in v[s]} for s in v}
    e = jload(D / 'ensemble_oi_eval.json')
    rows['Bayes estimate'] = {s: {c: (r['mae'], r.get('interior_minima_per_field', np.nan)) for c, r in e[s]['aware'].items()} for s in splits}
    v = jload(D / 'adjoint_baseline/eval.json'); k = [m for m in v['test'] if 'tuned' in m][0]
    rows['Descent, no learning'] = {s: {c: (r['mae'], r['interior_minima_per_field']) for c, r in v[s][k].items()} for s in splits}
    vv = [jload(D / f'source_bayes_s{i}/eval.json') for i in range(3)]
    rows['Learned correction (ours)'] = {s: {c: (np.mean([v[s]['PhysGeo-S_bayes'][c]['mae'] for v in vv]),
                                                 np.mean([v[s]['PhysGeo-S_bayes'][c]['interior_minima_per_field'] for v in vv]))
                                             for c in vv[0][s]['PhysGeo-S_bayes']} for s in splits}
    return rows


FAMILY = {'RecFNO, gap-trained': GRAY_L, 'Senseiver': GRAY_L, 'Voronoi-CNN': GRAY_D, 'Diffusion, PDE-guided': GRAY_D,
          'FunDPS': GRAY_D, 'Bayes estimate': ORANGE, 'Descent, no learning': ORANGE_L, 'Learned correction (ours)': BLUE}


def hbars(ax, names, vals, xmax, fmt, log=False, xmin=None, colors=None):
    y = np.arange(len(names))[::-1]
    for i, (yi, n, v) in enumerate(zip(y, names, vals)):
        col = colors[i] if colors else FAMILY[n]
        if log and v <= 0:
            ax.text(xmin * 1.3, yi, '0', va='center', ha='left', fontsize=5.3, color=INK2)
            continue
        if log:
            ax.barh(yi, v - xmin, 0.66, color=col, left=xmin)
            ax.text(v * 1.3, yi, fmt(v), va='center', ha='left', fontsize=5.3, color=INK2)
        else:
            ax.barh(yi, v, 0.66, color=col)
            ax.text(v + xmax * 0.015, yi, fmt(v), va='center', ha='left', fontsize=5.3, color=INK2)
    ax.set_ylim(-0.6, len(names) - 0.4)
    return y


def fig3():
    rows = darcy_rows(); names = list(rows)
    pg = Page(180, 114)
    cols = (('test', 'Training condition'), ('ood_forcing', 'Unseen forcing'), ('ood_bc', 'Unseen boundary pressure'))
    x0, wp, gap = 40, 29, 6
    for j, (s, t) in enumerate(cols):
        x = x0 + j * (wp + gap)
        pg.letter(x - 4 if j else 0, 1, 'abc'[j])
        ax = pg.ax(x, 7, wp, 40)
        vals = [rows[n][s]['clean'][0] * 1e4 for n in names]
        xm = 14.5 if s == 'ood_forcing' else 11.5
        y = hbars(ax, names, vals, xm, lambda v: f'{v:.2f}')
        ax.set_yticks(y, names if j == 0 else []); ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, xm); grid_x(ax); ax.set_xlabel('MAE (×10$^{-4}$)')
        title(ax, t)
    x = x0 + 3 * (wp + gap)
    pg.letter(x - 4, 1, 'd')
    ax = pg.ax(x, 7, 177 - x, 40)
    vals = [rows[n]['ood_bc']['clean'][1] for n in names]
    ax.set_xscale('log'); ax.set_xlim(0.003, 1e4)
    y = hbars(ax, names, [v if v > 0 else 0 for v in vals], None, lambda v: f'{v:.2f}' if v < 1 else f'{v:.0f}', log=True, xmin=0.003)
    ax.set_yticks(y, []); ax.tick_params(axis='y', length=0); grid_x(ax); ax.minorticks_off()
    ax.set_xticks([1e-2, 1, 1e2], ['0.01', '1', '100']); ax.set_xlabel('interior minima per field')
    title(ax, 'Spurious minima')
    # (e) robustness under sensor failure
    pg.letter(0, 60, 'e')
    ax = pg.ax(12, 67, 100, 28)
    key = [('Voronoi-CNN', GRAY_D, 's', (0, (3, 1.5))), ('Diffusion, PDE-guided', GRAY_D, '^', (0, (1, 1.2))),
           ('Bayes estimate', ORANGE, 'D', '-'), ('Learned correction (ours)', BLUE, 'o', '-')]
    for n, col, mk, ls in key:
        vals = [rows[n]['ood_bc'][c][0] * 1e4 for c in COND]
        ax.plot(range(len(COND)), vals, color=col, marker=mk, ms=3.2, lw=1.0, ls=ls, mec='white', mew=0.4, label=n)
    ax.legend(loc='center left', bbox_to_anchor=(0.01, 0.36), ncol=2, columnspacing=1.5, handlelength=2.4)
    ax.set_xticks(range(len(COND)), COND_LAB); ax.set_xlim(-0.3, len(COND) - 0.7); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('MAE (×10$^{-4}$)'); ax.set_ylim(0, 11); grid_y(ax)
    title(ax, 'Unseen boundary pressure under sensor failures')
    # (f) heat, moved sink
    pg.letter(122, 60, 'f')
    ax = pg.ax(144, 67, 33, 28)
    tn = ['RecFNO', 'Senseiver', 'Voronoi-CNN', 'Bayes (kriging)', 'Ours']
    tv = [9.76, 7.69, 0.901, 0.0945, 0.0923]; tc = [GRAY_L, GRAY_L, GRAY_D, ORANGE, BLUE]
    ax.set_xscale('log'); ax.set_xlim(0.02, 300)
    yy = hbars(ax, tn, tv, None, lambda v: f'{v:.3g}', log=True, xmin=0.02, colors=tc)
    ax.minorticks_off(); ax.set_xticks([0.1, 1, 10], ['0.1', '1', '10'])
    ax.set_yticks(yy, tn); ax.tick_params(axis='y', length=0); grid_x(ax)
    ax.set_xlabel('MAE (K)'); title(ax, 'Heat sources, moved sink')
    pg.fig.legend(handles=[Patch(color=GRAY_L, label='network, condition-blind'), Patch(color=GRAY_D, label='network told the condition'),
                           Patch(color=ORANGE, label='Bayes estimate through the known operator'),
                           Patch(color=ORANGE_L, label='descent from it, no learning'), Patch(color=BLUE, label='learned correction from it (ours)')],
                  loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.0, columnspacing=1.5)
    pg.save('fig3_unseen_conditions')


# ============================================================================================ Fig. 4 (audit)
def fig4():
    a = jload(RUNS / 'audit_sst_protocol_anom.json')
    sv = jload(RUNS / 'audit_rerun/senseiver.json'); vr = jload(RUNS / 'audit_rerun/voronoi.json')
    K = [10, 30, 50, 100]
    ratio = 0.0389
    bayes_raw = [a[f'bayes_K{k}']['rel_raw'][0] for k in K]
    bayes_an = [a[f'bayes_K{k}']['rel_anom'][0] for k in K]
    sens_pub = [0.047, 0.041, 0.040, 0.039]
    vor_pub = [0.092, 0.062, 0.055, 0.054]
    sens_re = [sv['new_placements'][str(k)]['rel_raw'] for k in K]
    vor_re = [vr['trained_placements'][str(k)]['rel_raw'] for k in K]
    seas = a['climatology_seasonal']['rel_raw']
    pg = Page(180, 70)
    series = [('Voronoi-CNN, published', vor_pub, GRAY_D, 's', '-'), ('Voronoi-CNN, re-run', vor_re, GRAY_D, 's', (0, (2, 1.2))),
              ('Senseiver, published', sens_pub, GRAY_L, 'o', '-'), ('Senseiver, re-run', sens_re, GRAY_L, 'o', (0, (2, 1.2))),
              ('Bayes estimate', bayes_raw, ORANGE, 'D', '-')]
    for j, (lab, conv) in enumerate((('relative $L_2$ error, raw field', lambda v: v), ('error relative to the anomaly', lambda v: [x / ratio for x in v]))):
        x = 12 + j * 52
        pg.letter(x - 12, 1, 'ab'[j])
        ax = pg.ax(x, 8, 38, 38)
        for n, v, col, mk, ls in series:
            vv = conv(v) if n != 'Bayes estimate' or j == 0 else bayes_an
            ax.plot(K, vv, color=col, marker=mk, ms=3, lw=1.0, ls=ls, mec='white', mew=0.4, label=n)
        ref = seas if j == 0 else 1.0
        ax.axhline(ref, color=INK, lw=0.6, ls=(0, (4, 2)))
        ax.set_xscale('log'); ax.set_xticks(K, [str(k) for k in K]); ax.minorticks_off()
        ax.set_yscale('log')
        if j == 0:
            ax.set_ylim(0.025, 0.25); ax.set_yticks([0.03, 0.05, 0.1, 0.2], ['0.03', '0.05', '0.1', '0.2'])
        else:
            ax.set_ylim(0.7, 6.5); ax.set_yticks([0.8, 1, 2, 4], ['0.8', '1', '2', '4'])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel('number of sensors $K$'); ax.set_ylabel(lab); grid_y(ax)
        title(ax, 'Weekly SST, published protocol')
    pg.fig.legend(handles=[Line2D([], [], color=c, marker=m, ms=3, lw=1.0, ls=l, mec='white', mew=0.4, label=n) for n, _, c, m, l in series]
                  + [Line2D([], [], color=INK, lw=0.6, ls=(0, (4, 2)), label='seasonal cycle, no sensors')],
                  loc='lower left', bbox_to_anchor=(10 / 180, 0.0), ncol=3, columnspacing=1.5, handlelength=2.4)
    # (c) RecFNO protocol
    pg.letter(112, 1, 'c')
    ax = pg.ax(138, 8, 38, 46)
    names = ['POD regression (pub.)', 'RecFNO (pub.)', 'RecFNO', 'Iso-RecFNO', 'Geo-FNO', 'GINO', 'SGF-RecFNO', 'PINO', 'RecFNO + Voronoi', 'Bayes estimate']
    vals = [0.329, 0.271, 0.322, 0.322, 0.318, 0.316, 0.313, 0.268, 0.262, 0.274]
    cols = [GRAY_L, GRAY_D] + [GRAY_D] * 7 + [ORANGE]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, 0.66, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 0.003, yi, f'{v:.3f}', va='center', fontsize=5.0, color=INK2)
    ax.set_yticks(y, names, fontsize=5.5); ax.tick_params(axis='y', length=0); ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.2, 0.36); ax.set_xticks([0.2, 0.25, 0.3, 0.35]); grid_x(ax); ax.set_xlabel('MAE (K)')
    title(ax, '128 sensors, RecFNO protocol')
    pg.save('fig4_audit')


# ============================================================================================ Fig. 5 (real data)
def fig5():
    pg = Page(180, 112)
    # (a) SST weekly
    pg.letter(0, 1, 'a')
    ax = pg.ax(12, 9, 72, 36)
    ref = jload(RUNS / 'sst/argo/eval_teacher_ref.json'); allr = jload(RUNS / 'sst/argo/eval_all.json')
    oi = np.array(ref['per_week']['OI']['argo_mae'])
    learned = np.mean([allr['per_week'][f'direct_s{i}']['argo_mae'] for i in range(3)], 0)
    t = np.arange(len(oi)) / 52.18 + 2014 + 0.6
    ax.plot(t, oi, color=ORANGE, lw=0.8, label=f'OI ({oi.mean():.3f} K)')
    ax.plot(t, learned, color=BLUE, lw=0.8, label=f'learned, trained on OISST ({learned.mean():.3f} K)')
    ax.set_ylabel('MAE at held-out floats (K)'); grid_y(ax); ax.set_ylim(0.42, 0.68); ax.set_xlim(2014.55, 2018.8)
    ax.set_xticks([2015, 2016, 2017, 2018], ['2015', '2016', '2017', '2018'])
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.2)
    ax.text(1.0, 0.97, f'learner better in {int((learned < oi).sum())} of {len(oi)} weeks', transform=ax.transAxes,
            ha='right', va='top', fontsize=5.5, color=INK2)
    # (b) prospective test
    pg.letter(96, 1, 'b')
    ax = pg.ax(110, 9, 66, 36)
    fit = []
    r0 = jload(RUNS / 'sst/argo/teacher_resolvable.json')
    fit.append((r0['product_corrected'] - r0['oi'], jload(RUNS / 'sst/argo/eval_all.json')['summary']['direct_mean']['argo_mae'] - r0['oi']))
    for d in sorted(glob.glob(str(RUNS / 'sst/argo/teacher_blur*/'))):
        d = Path(d)
        if (d / 'teacher_resolvable.json').exists():
            r = jload(d / 'teacher_resolvable.json'); s = jload(sorted(d.glob('eval*.json'))[0])['summary']
            fit.append((r['product_corrected'] - r['oi'], s['direct_mean']['argo_mae'] - r['oi']))
    ra = jload(RUNS / 'airtemp/teacher_resolvable.json'); aa = jload(RUNS / 'airtemp/eval_all.json')['summary']
    fit.append((ra['product_corrected'] - ra['oi'], aa['direct_mean']['argo_mae'] - ra['oi']))
    pro = []
    for name, lab in (('oisst_monthly', 'OISST monthly'), ('hadisst', 'HadISST'), ('cobe2', 'COBE-SST2'), ('ersst5', 'ERSSTv5'), ('ncep1', 'NCEP R1 (air)')):
        r = jload(RUNS / f'prospective/{name}/teacher_resolvable.json')
        e = jload(RUNS / f'prospective/{name}/eval.json')['summary']['direct_mean']['argo_mae']
        pro.append((lab, r['product_corrected'] - r['oi'], e - r['oi']))
    ax.axhline(0, color=INK2, lw=0.5); ax.axvline(0, color=INK2, lw=0.5)
    fx = np.array([p[0] for p in fit]); fy = np.array([p[1] for p in fit])
    ax.plot(fx, fy, 'o', ms=3.4, color=GRAY_D, mec='white', mew=0.4, label='fitted cases (8)')
    ax.plot([p[1] for p in pro], [p[2] for p in pro], '*', ms=6.5, color=BLUE, mec='white', mew=0.3, label='prospective cases (5)')
    offs = {'OISST monthly': (4, 3, 'left'), 'HadISST': (-5, -2, 'right'), 'COBE-SST2': (-5, 2, 'right'),
            'ERSSTv5': (-3, 6, 'right'), 'NCEP R1 (air)': (-5, 1, 'right')}
    for lab, px, py in pro:
        dx, dy, ha = offs[lab]
        ax.annotate(lab, (px, py), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=5.3, color=BLUE,
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
    ax.set_xlim(-0.07, 0.006); ax.set_ylim(-0.065, 0.035)
    ax.set_xlabel('sensor-corrected product − OI (K)'); ax.set_ylabel('learned − OI (K)')
    ax.text(0.02, 0.97, 'OI better', transform=ax.transAxes, ha='left', va='top', fontsize=5.5, color=INK2)
    ax.text(0.98, 0.03, 'learner better', transform=ax.transAxes, ha='right', va='bottom', fontsize=5.5, color=INK2)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9))
    # (c) in-range vs out-of-range, with amplitude augmentation
    sh = {}
    for l in (RUNS / 'per_obs/shift.jsonl').read_text().splitlines():
        d = json.loads(l); sh[d['case']] = d
    pg.letter(0, 58, 'c')
    ax = pg.ax(16, 66, 78, 34)
    sysn = [('weekly', 'OISST\nweekly'), ('oisst_monthly', 'OISST\nmonthly'), ('hadisst', 'HadISST'), ('cobe2', 'COBE-\nSST2'),
            ('ersst5', 'ERSSTv5'), ('air20cr', '20CRv3\n(air)'), ('ncep1', 'NCEP R1\n(air)')]
    x = np.arange(len(sysn)); w = 0.36
    gi = [sh[k]['gain_inside'] for k, _ in sysn]; go = [sh[k]['gain_outside'] for k, _ in sysn]
    ax.bar(x - w / 2 - 0.01, gi, w, color=BLUE, label='inside training range')
    ax.bar(x + w / 2 + 0.01, go, w, color=GRAY_L, label='outside training range')
    for k, xi in (('air20cr', 5), ('ncep1', 6)):
        for off, key in ((-w / 2 - 0.01, 'gain_inside'), (w / 2 + 0.01, 'gain_outside')):
            v = sh[k + '_amp1.5'][key]
            ax.plot(xi + off, v, marker='_', ms=7, mew=1.2, color=INK, ls='none')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks(x, [s for _, s in sysn], fontsize=5.5); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('learned − OI (K)'); ax.set_ylim(-0.045, 0.14); grid_y(ax)
    ax.legend(handles=[Patch(fc=BLUE, label='inside training range'), Patch(fc=GRAY_L, label='outside training range'),
                       Line2D([], [], marker='_', ms=7, mew=1.2, color=INK, ls='none', label='after training on stretched anomalies')],
              loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=1)
    # (d) combining learner and OI
    fx_ = jload(RUNS / 'per_obs/fixes.json')
    pg.letter(104, 58, 'd')
    ax = pg.ax(124, 72, 52, 28)
    keys = [k for k, _ in sysn][::-1]; labs = [s.replace('-\n', '-').replace('\n', ' ') for _, s in sysn][::-1]
    yy = np.arange(len(keys))
    for i, k in enumerate(keys):
        o = fx_[k]['OI']
        l = 100 * (fx_[k]['learner'] / o - 1); c = 100 * (fx_[k]['blend_const'] / o - 1)
        ax.plot([l, c], [i, i], color=GRID, lw=1.6, zorder=1, solid_capstyle='butt')
        ax.plot(l, i, 'o', ms=3.6, color=BLUE, mec='white', mew=0.4, zorder=3)
        ax.plot(c, i, 'D', ms=3.4, color=INK, mec='white', mew=0.4, zorder=3)
    ax.axvline(0, color=ORANGE, lw=0.7)
    ax.set_yticks(yy, labs, fontsize=5.5); ax.tick_params(axis='y', length=0); ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xlim(-7.5, 6.5); grid_x(ax); ax.set_xlabel('error change relative to OI (%)')
    ax.legend(handles=[Line2D([], [], marker='o', ms=3.6, color=BLUE, mec='white', ls='none', label='learner'),
                       Line2D([], [], marker='D', ms=3.4, color=INK, mec='white', ls='none', label='learner + OI, fixed weight'),
                       Line2D([], [], color=ORANGE, lw=0.7, label='OI')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=1)
    pg.save('fig5_real_data')


if __name__ == '__main__':
    sel = sys.argv[1:] or ['1', '2', '3', '4', '5']
    for s in sel:
        {'1': fig1, '2': fig2, '3': fig3, '4': fig4, '5': fig5}[s]()
    print('ok', sorted(p.name for p in FIG.glob('fig*.pdf')))
