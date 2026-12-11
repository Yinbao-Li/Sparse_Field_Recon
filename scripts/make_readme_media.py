#!/usr/bin/env python3
"""Render README comparison animations from trained checkpoints and the study data.

The release copy does not ship weights or large arrays. Point the script at them:

  SFR_DATA_ROOT=/path/to/data SFR_CKPT_ROOT=/path/to/notes/runs python3 scripts/make_readme_media.py

Outputs GIF and MP4 files under docs/media/.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('SFR_DATA_ROOT', ROOT / 'data'))
CKPT = Path(os.environ.get('SFR_CKPT_ROOT', ROOT / 'notes' / 'runs'))
os.environ['SFR_DATA_ROOT'] = str(DATA)
os.environ['RECFNO_DATA_ROOT'] = str(DATA)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'third_party' / 'recfno'), str(ROOT / 'third_party' / 'pylib')]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image
import torch
import torch.nn.functional as F

OUT = ROOT / 'docs' / 'media'
OUT.mkdir(parents=True, exist_ok=True)

INK = '#1b1f24'
MUTED = '#5c6770'
PAPER = '#f7f5f1'
PANEL = '#ffffff'


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _to_image(fig) -> Image.Image:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    image = Image.fromarray(buf[:, :, :3].copy())
    plt.close(fig)
    return image


def _save_animation(frames: list[Image.Image], stem: str, duration_ms: int = 140) -> None:
    gif_path = OUT / f'{stem}.gif'
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True,
    )
    try:
        import cv2
        arrs = [np.asarray(im)[:, :, ::-1] for im in frames]
        h, w = arrs[0].shape[:2]
        w -= w % 2
        h -= h % 2
        writer = cv2.VideoWriter(str(OUT / f'{stem}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 1000 / duration_ms, (w, h))
        for arr in arrs:
            writer.write(arr[:h, :w])
        writer.release()
    except Exception as exc:  # GIF remains the README source if video encoding is unavailable
        print('mp4 skipped', stem, exc)
    print('wrote', stem, 'frames', len(frames), 'gif_mb', round(gif_path.stat().st_size / 1e6, 2))


def _panel_figure(title, subtitle, panels, cmap, vmin, vmax, sensors=None, land=None, footer=''):
    n = len(panels)
    fig_w = 2.15 * n + 0.7
    fig = plt.figure(figsize=(fig_w, 3.55), dpi=120, facecolor=PAPER)
    fig.text(0.018, 0.94, title, fontsize=12, color=INK, fontweight='medium', ha='left', va='top')
    fig.text(0.018, 0.875, subtitle, fontsize=8, color=MUTED, ha='left', va='top')
    axes = []
    left, gap = 0.018, 0.012
    width = (0.90 - gap * (n - 1)) / n
    for i, (name, field, note) in enumerate(panels):
        ax = fig.add_axes([left + i * (width + gap), 0.16, width, 0.64])
        ax.set_facecolor('#e8e4dc')
        show = np.array(field, dtype=np.float32, copy=True)
        if land is not None:
            show = np.ma.masked_where(land, show)
        im = ax.imshow(show, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', origin='upper')
        if sensors is not None:
            rr, cc = sensors
            ax.scatter(cc, rr, s=9, c='white', edgecolors=INK, linewidths=0.4, zorder=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#d5d0c8')
            sp.set_linewidth(0.6)
        ax.set_title(name, fontsize=8, color=INK, pad=4)
        if note:
            ax.set_xlabel(note, fontsize=7, color=MUTED, labelpad=3)
        axes.append(ax)
    cax = fig.add_axes([0.915, 0.22, 0.012, 0.52])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6, colors=MUTED, length=2)
    cb.outline.set_linewidth(0.4)
    if footer:
        fig.text(0.018, 0.035, footer, fontsize=7, color=MUTED, ha='left')
    return _to_image(fig)


def _mae(a, b, mask=None):
    d = np.abs(np.asarray(a) - np.asarray(b))
    if mask is not None:
        d = d[mask]
    return float(np.mean(d))


def render_cylinder():
    """Time-resolved wake: Bayes estimate versus a learned reconstructor, 4 sensors."""
    from benchmark.fluid_config import TASKS
    from model.fno import FNORecon
    import physgeo_fluid as P
    from sparse_field_recon.models.masked_coarse import masked_input

    raw = np.asarray(pickle.load(open(DATA / 'cylinder' / 'Cy_Taira.pickle', 'rb')), np.float32)[..., 0]
    split = json.loads((DATA / 'cylinder' / 'splits.json').read_text())
    h, w = split['field_shape']
    pos = np.asarray(split['sensor_positions_4'])
    idx = pos[:, 0] * w + pos[:, 1]
    flat = raw.reshape(len(raw), -1)
    tr = list(range(*split['train']))
    va = list(range(*split['val']))
    Xtr = flat[tr]

    def bayes(Xev, sig):
        mu = Xtr.mean(0)
        A = (Xtr - mu) / np.sqrt(len(Xtr) - 1)
        At = torch.from_numpy(A).double()
        As = At[:, idx]
        Y = torch.from_numpy(Xev[:, idx] - mu[idx]).double()
        M = As @ As.T + sig ** 2 * torch.eye(len(At), dtype=torch.float64)
        Z = torch.linalg.solve(M, As @ Y.T)
        return (torch.from_numpy(mu).double()[None] + (At.T @ Z).T).numpy()

    best = None
    for s in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
        sig = s * Xtr[:, idx].std()
        pred = bayes(flat[va], sig)
        err = np.abs(pred - flat[va]).mean()
        if best is None or err < best[0]:
            best = (err, sig)
    frames_id = list(range(split['test'][0], split['test'][0] + 96, 2))
    bayes_pred = bayes(flat[frames_id], best[1]).reshape(-1, h, w)

    dev = _device()
    task = TASKS['cylinder']
    coarse = FNORecon(task['sensor_num'], task['fc_size'], task['out_size'], modes1=task['modes'], modes2=task['modes'], width=task['width'])
    net = P.PhysGeoFluid(coarse, robust=True, k=4).to(dev)
    net.load_state_dict(torch.load(CKPT / 'fluid' / 'cylinder' / 's2_s0' / 'best.pt', map_location=dev))
    net.eval()
    obs = torch.from_numpy(flat[frames_id][:, idx]).float()
    learned = []
    with torch.no_grad():
        for i in range(0, len(obs), 16):
            s = obs[i:i + 16].to(dev)
            keep = torch.ones_like(s)
            sig = torch.zeros(len(s), device=dev)
            learned.append(net(masked_input(s, keep, sig.view(-1, 1) / (0.1 * 0.2) * 0.05)).cpu().numpy()[:, 0])
    learned = np.concatenate(learned)

    truth = raw[frames_id]
    vmin, vmax = np.percentile(truth, [1, 99])
    images = []
    for k, t0 in enumerate(frames_id):
        panels = [
            ('Truth', truth[k], f'frame {t0}'),
            ('Bayes estimate', bayes_pred[k], f'MAE { _mae(bayes_pred[k], truth[k]):.3f}'),
            ('Learned reconstructor', learned[k], f'MAE { _mae(learned[k], truth[k]):.3f}'),
            ('|Bayes − truth|', np.abs(bayes_pred[k] - truth[k]), ''),
            ('|Learned − truth|', np.abs(learned[k] - truth[k]), ''),
        ]
        # error panels share the field scale poorly; draw them on the same figure with a second pass is unnecessary
        images.append(_panel_figure(
            'Cylinder wake from 4 sensors',
            'Held-out snapshots. White marks are the sensors. The wake is a low-dimensional limit cycle.',
            panels[:3],
            'RdBu_r', vmin, vmax,
            sensors=(pos[:, 0], pos[:, 1]),
            footer='Left to right: reference vorticity, training-covariance Bayes estimate, learned reconstruction.',
        ))
    # Rebuild with error maps using a dedicated layout so the comparison stays readable.
    images = []
    err_max = float(np.percentile(np.abs(bayes_pred - truth), 98))
    for k, t0 in enumerate(frames_id):
        fig = plt.figure(figsize=(11.4, 3.7), dpi=120, facecolor=PAPER)
        fig.text(0.02, 0.94, 'Cylinder wake reconstructed from 4 sensors', fontsize=12, color=INK, ha='left', va='top')
        fig.text(0.02, 0.875, f'Held-out frame {t0}    ·    vortex shedding on the published wake benchmark', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[k], 'RdBu_r', vmin, vmax, f''),
            ('Bayes estimate', bayes_pred[k], 'RdBu_r', vmin, vmax, f'MAE {_mae(bayes_pred[k], truth[k]):.4f}'),
            ('Learned reconstructor', learned[k], 'RdBu_r', vmin, vmax, f'MAE {_mae(learned[k], truth[k]):.4f}'),
            ('Bayes error', np.abs(bayes_pred[k] - truth[k]), 'magma', 0, err_max, ''),
            ('Learned error', np.abs(learned[k] - truth[k]), 'magma', 0, err_max, ''),
        ]
        for i, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.02 + i * 0.192, 0.16, 0.178, 0.64])
            ax.imshow(field, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            if i < 3:
                ax.scatter(pos[:, 1], pos[:, 0], s=10, c='white', edgecolors=INK, linewidths=0.4)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#d5d0c8'); sp.set_linewidth(0.6)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=7, color=MUTED, labelpad=2)
        fig.text(0.02, 0.04, 'Error maps share one scale. Networks recover the shedding wake; the Bayes estimate keeps the training covariance and misses the phase.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'cylinder_wake', duration_ms=110)
    images[len(images) // 2].save(OUT / 'cylinder_wake.png')


def render_sst():
    """Weekly global SST from real Argo floats: OI versus the learned reconstructor."""
    import sst_argo as S

    dev = _device()
    cube, ocean, t = S.load_cube()
    prior = S.Prior(cube, ocean, t, dev)
    ocean_t = torch.from_numpy(ocean).to(dev)
    net = S.Net('direct', ocean_t).to(dev)
    net.load_state_dict(torch.load(CKPT / 'sst' / 'argo' / 'direct_s0' / 'best.pt', map_location=dev))
    net.eval()
    sigma = json.loads((ROOT / 'notes' / 'runs' / 'sst' / 'argo' / 'oi_sigma.json').read_text())['sigma']
    weeks = S.argo_weeks(S.TEST0, S.TEST0 + 48)
    land = ~ocean
    images = []
    shown = []
    with torch.no_grad():
        for w, (cells, y) in weeks.items():
            a, b = S.split(w, cells)
            inp = S.make_inputs(prior, [w], [cells[a]], [y[a]], [sigma], dev)
            oi = (inp[0] * ocean_t)[0, 0].cpu().numpy()
            pred = net(*inp, None)[0, 0].cpu().numpy()
            truth = cube[w]
            rows, cols = np.divmod(cells[a], S.W)
            shown.append((w, truth, oi, pred, rows, cols, ocean))
    vmin, vmax = -2.0, 32.0
    err_max = 1.6
    for w, truth, oi, pred, rows, cols, ocean in shown:
        fig = plt.figure(figsize=(11.6, 4.15), dpi=120, facecolor=PAPER)
        fig.text(0.02, 0.945, 'Weekly sea-surface temperature from Argo floats', fontsize=12, color=INK, ha='left', va='top')
        fig.text(0.02, 0.885, f'Week index {w}    ·    half of that week\'s floats are the input; land is blank', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('OISST field', truth, 'RdYlBu_r', vmin, vmax, True, ''),
            ('OI estimate', oi, 'RdYlBu_r', vmin, vmax, True, f'ocean MAE {_mae(oi, truth, ocean):.3f} K'),
            ('Learned reconstructor', pred, 'RdYlBu_r', vmin, vmax, True, f'ocean MAE {_mae(pred, truth, ocean):.3f} K'),
            ('|OI − field|', np.abs(oi - truth), 'magma', 0, err_max, False, ''),
            ('|Learned − field|', np.abs(pred - truth), 'magma', 0, err_max, False, ''),
        ]
        for i, (name, field, cmap, lo, hi, marks, note) in enumerate(fields):
            ax = fig.add_axes([0.02 + i * 0.192, 0.18, 0.178, 0.62])
            show = np.ma.masked_where(land, field)
            ax.set_facecolor('#e6e2da')
            ax.imshow(show, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            if marks:
                ax.scatter(cols, rows, s=2.5, c='#111111', linewidths=0, alpha=0.55)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#d5d0c8'); sp.set_linewidth(0.6)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=7, color=MUTED, labelpad=2)
        fig.text(0.02, 0.045, 'Black points are the input floats. Scores in the paper are taken at the held-out floats, not on the gridded field.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'sst_argo', duration_ms=180)
    images[min(8, len(images) - 1)].save(OUT / 'sst_argo.png')


def render_darcy():
    """Darcy pressure under an unseen boundary profile."""
    import darcy_source as D
    import physgeo_fluid as P
    import baselines_sparse as B

    dev = _device()
    n = 16
    ds = P.DarcyOODDataset(list(range(5500, 5500 + n)))
    pos = np.asarray(P.TASKS['darcyood']['pos'])
    model = D.PhysGeoSDarcy(bayes=True).to(dev)
    model.load_state_dict(torch.load(CKPT / 'fluid' / 'darcyood' / 'source_bayes_s0' / 'best.pt', map_location=dev))
    model.eval()
    sense = B.build('senseiver', 'darcyood').to(dev)
    sense.load_state_dict(torch.load(CKPT / 'fluid' / 'darcyood' / 'base_senseiver_s0' / 'best.pt', map_location=dev))
    sense.eval()
    vor = B.build('voronoi', 'darcyood').to(dev)
    vor.load_state_dict(torch.load(CKPT / 'fluid' / 'darcyood' / 'base_voronoi_s0' / 'best.pt', map_location=dev))
    vor.eval()
    A_ens, _ = D.ens_members(dev)

    truth, bayes_u, learned, sense_u, vor_u = [], [], [], [], []
    with torch.no_grad():
        for i in range(n):
            s, y, f, g = D.batches(ds, torch.tensor([i]), dev)
            keep = torch.ones_like(s)
            sig = torch.zeros(1, device=dev)
            ens = D.EnsPrior.from_condition(A_ens, f[0], g[0], dev)
            pri = D.batch_prior(ens, s, keep, sig)
            bayes_u.append((pri[0][0] ).detach().cpu().numpy())
            learned.append((model(s, keep, sig, f, g, prior=pri)[0][-1][0, 0] * D.STD).cpu().numpy())
            sense_u.append((sense(s, keep)[0, 0] * D.STD).cpu().numpy())
            cond = B.conditions('darcyood', ds, torch.tensor([i]), 'ood_bc', dev)
            vor_u.append((vor(s, keep, cond)[0, 0] * D.STD).cpu().numpy())
            truth.append(y[0, 0].cpu().numpy() * D.STD)
            print('darcy', i, flush=True)
    truth = np.stack(truth)
    bayes_u = np.stack(bayes_u)
    learned = np.stack(learned)
    sense_u = np.stack(sense_u)
    vor_u = np.stack(vor_u)
    vmin, vmax = np.percentile(truth, [1, 99])
    err_max = float(np.percentile(np.abs(sense_u - truth), 98))
    images = []
    for i in range(n):
        fig = plt.figure(figsize=(12.2, 3.85), dpi=120, facecolor=PAPER)
        fig.text(0.018, 0.94, 'Darcy pressure under an unseen boundary profile', fontsize=12, color=INK, ha='left', va='top')
        fig.text(0.018, 0.875, f'Test field {i + 1} of {n}    ·    25 pressure sensors, training condition not used', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[i], 'cividis', vmin, vmax, ''),
            ('Bayes estimate', bayes_u[i], 'cividis', vmin, vmax, f'MAE {_mae(bayes_u[i], truth[i]):.4f}'),
            ('Learned correction', learned[i], 'cividis', vmin, vmax, f'MAE {_mae(learned[i], truth[i]):.4f}'),
            ('Voronoi-CNN', vor_u[i], 'cividis', vmin, vmax, f'MAE {_mae(vor_u[i], truth[i]):.4f}'),
            ('Senseiver', sense_u[i], 'cividis', vmin, vmax, f'MAE {_mae(sense_u[i], truth[i]):.4f}'),
            ('Correction error', np.abs(learned[i] - truth[i]), 'magma', 0, err_max, ''),
        ]
        for k, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.015 + k * 0.162, 0.17, 0.150, 0.62])
            ax.imshow(field, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            if k < 5:
                ax.scatter(pos[:, 1], pos[:, 0], s=7, facecolors='none', edgecolors='white', linewidths=0.45)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#d5d0c8'); sp.set_linewidth(0.6)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.5, color=MUTED, labelpad=2)
        fig.text(0.018, 0.04, 'The correction starts from the Bayes estimate built with the known boundary pressure. Circles mark the sensors.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'darcy_unseen_boundary', duration_ms=420)
    images[0].save(OUT / 'darcy_unseen_boundary.png')


def render_heat():
    """Heat-source layouts after the sink is moved to an unseen edge."""
    import tfrhss_source as T
    import physgeo_fluid as P
    import baselines_sparse as B

    dev = _device()
    n = 14
    ds = P.TFRDataset(list(range(5000, 5000 + n)))
    pos = np.asarray(P.TASKS['tfrhss']['pos'])
    model = T.PhysGeoS(bayes=True).to(dev)
    model.load_state_dict(torch.load(CKPT / 'fluid' / 'tfrhss' / 'source_bayes_s0' / 'best.pt', map_location=dev))
    model.eval()
    sense = B.build('senseiver', 'tfrhss').to(dev)
    sense.load_state_dict(torch.load(CKPT / 'fluid' / 'tfrhss' / 'base_senseiver_s0' / 'best.pt', map_location=dev))
    sense.eval()
    ops_left = T.BCOps('left', P.TASKS['tfrhss']['pos']).to(dev)
    ops_top = T.BCOps('top', P.TASKS['tfrhss']['pos']).to(dev)

    truth, aware, blind, learned, sense_u = [], [], [], [], []
    with torch.no_grad():
        for i in range(n):
            s = ds.observe[i:i + 1].to(dev)
            y = ds.data[i:i + 1].to(dev)
            keep = torch.ones_like(s)
            sig = torch.zeros(1, device=dev)
            d = s * T.STD
            phi_a = model.init_phi_bayes(ops_left, d, keep, sig * T.STD)
            phi_b = model.init_phi_bayes(ops_top, d, keep, sig * T.STD)
            aware.append((ops_left.solve(phi_a)[0] + T.MEAN).cpu().numpy())
            blind.append((ops_top.solve(phi_b)[0] + T.MEAN).cpu().numpy())
            out, _ = model(ops_left, s, keep, sig)
            learned.append((out[-1][0, 0] * T.STD + T.MEAN).cpu().numpy())
            sense_u.append((sense(s, keep)[0, 0] * T.STD + T.MEAN).cpu().numpy())
            truth.append((y[0, 0] * T.STD + T.MEAN).cpu().numpy())
            print('heat', i, flush=True)
    truth = np.stack(truth)
    aware = np.stack(aware)
    blind = np.stack(blind)
    learned = np.stack(learned)
    sense_u = np.stack(sense_u)
    vmin = float(np.percentile(truth, 1))
    vmax = float(np.percentile(truth, 99.5))
    images = []
    for i in range(n):
        fig = plt.figure(figsize=(12.2, 3.85), dpi=120, facecolor=PAPER)
        fig.text(0.018, 0.94, 'Heat-source layout after the sink moves to an unseen edge', fontsize=12, color=INK, ha='left', va='top')
        fig.text(0.018, 0.875, f'Layout {i + 1} of {n}    ·    25 temperature sensors, sink on the left edge', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[i], 'inferno', vmin, vmax, ''),
            ('Bayes, moved sink', aware[i], 'inferno', vmin, vmax, f'MAE {_mae(aware[i], truth[i]):.3f} K'),
            ('Learned correction', learned[i], 'inferno', vmin, vmax, f'MAE {_mae(learned[i], truth[i]):.3f} K'),
            ('Bayes, training sink', blind[i], 'inferno', vmin, vmax, f'MAE {_mae(blind[i], truth[i]):.3f} K'),
            ('Senseiver', sense_u[i], 'inferno', vmin, vmax, f'MAE {_mae(sense_u[i], truth[i]):.3f} K'),
            ('Correction error', np.abs(learned[i] - truth[i]), 'magma', 0, max(0.4, float(np.percentile(np.abs(learned - truth), 98))), ''),
        ]
        for k, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.015 + k * 0.162, 0.17, 0.150, 0.62])
            ax.imshow(field, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            if k < 5:
                ax.scatter(pos[:, 1], pos[:, 0], s=6, facecolors='none', edgecolors='white', linewidths=0.4)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#d5d0c8'); sp.set_linewidth(0.6)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.5, color=MUTED, labelpad=2)
        fig.text(0.018, 0.04, 'Keeping the moved sink inside the operator preserves the estimate. The training-sink operator and the condition-blind network do not.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'heat_moved_sink', duration_ms=480)
    images[0].save(OUT / 'heat_moved_sink.png')


def main():
    torch.set_grad_enabled(True)
    print('device', _device(), 'data', DATA, 'ckpt', CKPT)
    which = sys.argv[1:] or ['cylinder', 'heat', 'darcy', 'sst']
    if 'cylinder' in which:
        render_cylinder()
    if 'heat' in which:
        render_heat()
    if 'darcy' in which:
        render_darcy()
    if 'sst' in which:
        render_sst()


if __name__ == '__main__':
    main()
