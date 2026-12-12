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
from matplotlib import font_manager
from PIL import Image
import torch

OUT = ROOT / 'docs' / 'media'
OUT.mkdir(parents=True, exist_ok=True)

INK = '#1b1f24'
MUTED = '#5c6770'
PAPER = '#f4f1eb'
LINE = '#d8d2c8'
ACCENT = '#c45c26'
BAYES = '#2f5d73'

for _fp in (
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams['font.family'] = 'Liberation Sans'
        break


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


def _hold(frames, image, n):
    frames.extend([image] * n)
    return image


def _crossfade(frames, left: Image.Image, right: Image.Image, n: int = 4):
    for i in range(1, n + 1):
        frames.append(Image.blend(left, right, i / (n + 1)))


def _mae(a, b, mask=None):
    d = np.abs(np.asarray(a) - np.asarray(b))
    if mask is not None:
        d = d[mask]
    return float(np.mean(d))


def _style_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(0.7)


def _draw_field(ax, field, cmap, vmin, vmax, land=None, interp='nearest'):
    show = np.array(field, dtype=np.float32, copy=True)
    if land is not None:
        show = np.ma.masked_where(land, show)
        ax.set_facecolor('#e7e2d8')
    return ax.imshow(show, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interp, origin='upper')


def _colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    cb.outline.set_linewidth(0.4)
    return cb


def _cylinder_fields():
    """Held-out wake frames: truth, training-covariance Bayes estimate, learned reconstruction."""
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
    return frames_id, pos, truth, bayes_pred, learned


def render_hero(bundle=None):
    """Opening wipe: the same four sensors, Bayes estimate against the learned wake."""
    frames_id, pos, truth, bayes_pred, learned = bundle or _cylinder_fields()
    vmin, vmax = np.percentile(truth, [1, 99])
    mae_b = np.array([_mae(bayes_pred[k], truth[k]) for k in range(len(truth))])
    mae_l = np.array([_mae(learned[k], truth[k]) for k in range(len(truth))])
    images = []
    n = len(frames_id)
    for k, t0 in enumerate(frames_id):
        phase = k / max(n - 1, 1)
        wipe = 0.18 + 0.64 * (0.5 - 0.5 * np.cos(2 * np.pi * phase))
        fig = plt.figure(figsize=(11.6, 4.35), dpi=120, facecolor=PAPER)
        fig.text(0.028, 0.93, 'Four sensors, one shedding wake', fontsize=15, color=INK, ha='left', va='top')
        fig.text(0.028, 0.855, f'Held-out frame {t0}    ·    the wipe moves from the Bayes estimate into the learned reconstruction', fontsize=8.5, color=MUTED, ha='left', va='top')

        ax = fig.add_axes([0.03, 0.20, 0.62, 0.58])
        h, w = truth[k].shape
        cut = int(round(wipe * w))
        shown = np.array(bayes_pred[k], copy=True)
        shown[:, cut:] = learned[k][:, cut:]
        im = ax.imshow(shown, cmap='RdBu_r', vmin=vmin, vmax=vmax, interpolation='bilinear')
        ax.axvline(cut - 0.5, color='white', lw=1.4, alpha=0.9)
        ax.scatter(pos[:, 1], pos[:, 0], s=16, c='white', edgecolors=INK, linewidths=0.5, zorder=4)
        _style_ax(ax)
        ax.text(0.02, 0.06, 'Bayes estimate', transform=ax.transAxes, color='white', fontsize=8,
                bbox=dict(facecolor=BAYES, edgecolor='none', pad=2.2, alpha=0.88))
        ax.text(0.98, 0.06, 'Learned', transform=ax.transAxes, color='white', fontsize=8, ha='right',
                bbox=dict(facecolor=ACCENT, edgecolor='none', pad=2.2, alpha=0.88))

        ax2 = fig.add_axes([0.70, 0.20, 0.26, 0.58])
        ax2.set_facecolor('#efebe3')
        xs = np.arange(n)
        ax2.plot(xs, mae_b, color=BAYES, lw=1.6, label='Bayes')
        ax2.plot(xs, mae_l, color=ACCENT, lw=1.6, label='Learned')
        ax2.axvline(k, color=INK, lw=0.7, alpha=0.45)
        ax2.scatter([k], [mae_b[k]], s=18, color=BAYES, zorder=3)
        ax2.scatter([k], [mae_l[k]], s=18, color=ACCENT, zorder=3)
        ax2.set_xlim(0, n - 1)
        ax2.set_ylim(0, max(mae_b.max(), mae_l.max()) * 1.15)
        ax2.tick_params(labelsize=7, colors=MUTED, length=2)
        for sp in ax2.spines.values():
            sp.set_color(LINE)
        ax2.set_title('Frame MAE', fontsize=8.5, color=INK, pad=6)
        ax2.legend(frameon=False, fontsize=7, loc='upper right')
        ax2.set_xlabel('held-out frame', fontsize=7, color=MUTED)
        fig.text(0.03, 0.055, f'Current MAE    Bayes {mae_b[k]:.4f}    learned {mae_l[k]:.4f}    ·    white marks are the four sensors', fontsize=7.5, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'hero_wake', duration_ms=110)
    images[len(images) // 2].save(OUT / 'hero_wake.png')
    return frames_id, pos, truth, bayes_pred, learned


def render_cylinder(bundle=None):
    """Time-resolved wake: Bayes estimate versus a learned reconstructor, 4 sensors."""
    frames_id, pos, truth, bayes_pred, learned = bundle or _cylinder_fields()
    vmin, vmax = np.percentile(truth, [1, 99])
    err_b = np.abs(bayes_pred - truth)
    err_l = np.abs(learned - truth)
    images = []
    for k, t0 in enumerate(frames_id):
        fig = plt.figure(figsize=(11.8, 4.05), dpi=118, facecolor=PAPER)
        fig.text(0.02, 0.935, 'Cylinder wake reconstructed from 4 sensors', fontsize=13, color=INK, ha='left', va='top')
        fig.text(0.02, 0.865, f'Held-out frame {t0}    ·    vortex shedding on the published wake benchmark', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[k], 'RdBu_r', vmin, vmax, ''),
            ('Bayes estimate', bayes_pred[k], 'RdBu_r', vmin, vmax, f'MAE {_mae(bayes_pred[k], truth[k]):.4f}'),
            ('Learned reconstructor', learned[k], 'RdBu_r', vmin, vmax, f'MAE {_mae(learned[k], truth[k]):.4f}'),
            ('Bayes error', err_b[k], 'magma', 0, float(np.percentile(err_b[k], 99)), f'scale to {np.percentile(err_b[k], 99):.3f}'),
            ('Learned error', err_l[k], 'magma', 0, max(float(np.percentile(err_l[k], 99)), 1e-6), f'scale to {np.percentile(err_l[k], 99):.4f}'),
        ]
        last = None
        for i, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.02 + i * 0.188, 0.18, 0.172, 0.60])
            last = _draw_field(ax, field, cmap, lo, hi, interp='bilinear')
            if i < 3:
                ax.scatter(pos[:, 1], pos[:, 0], s=11, c='white', edgecolors=INK, linewidths=0.4)
            _style_ax(ax)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=7, color=MUTED, labelpad=2)
        fig.text(0.02, 0.045, 'Each error map uses its own scale, printed under the panel. The MAE values compare the two reconstructors.', fontsize=7, color=MUTED)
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
    shown = []
    with torch.no_grad():
        for w, (cells, y) in weeks.items():
            a, b = S.split(w, cells)
            inp = S.make_inputs(prior, [w], [cells[a]], [y[a]], [sigma], dev)
            oi = (inp[0] * ocean_t)[0, 0].cpu().numpy()
            pred = net(*inp, None)[0, 0].cpu().numpy()
            truth = cube[w]
            held_oi = float(np.abs(oi.ravel()[cells[b]] - y[b]).mean())
            held_pr = float(np.abs(pred.ravel()[cells[b]] - y[b]).mean())
            rows, cols = np.divmod(cells[a], S.W)
            shown.append((w, truth, oi, pred, rows, cols, held_oi, held_pr))
    vmin, vmax = -2.0, 32.0
    err_oi = np.stack([np.abs(oi - truth) for _, truth, oi, _, _, _, _, _ in shown])
    err_max = max(2.4, float(np.percentile(err_oi[:, ocean], 99.5)))
    images = []
    for w, truth, oi, pred, rows, cols, held_oi, held_pr in shown:
        fig = plt.figure(figsize=(11.8, 4.35), dpi=118, facecolor=PAPER)
        fig.text(0.02, 0.94, 'Weekly sea-surface temperature from Argo floats', fontsize=13, color=INK, ha='left', va='top')
        fig.text(0.02, 0.875, f'Week index {w}    ·    held-out float MAE    OI {held_oi:.3f} K    learned {held_pr:.3f} K', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('OISST field', truth, 'RdYlBu_r', vmin, vmax, True, ''),
            ('OI estimate', oi, 'RdYlBu_r', vmin, vmax, True, f'field MAE {_mae(oi, truth, ocean):.3f} K'),
            ('Learned reconstructor', pred, 'RdYlBu_r', vmin, vmax, True, f'field MAE {_mae(pred, truth, ocean):.3f} K'),
            ('|OI − field|', np.abs(oi - truth), 'magma', 0, err_max, False, ''),
            ('|Learned − field|', np.abs(pred - truth), 'magma', 0, err_max, False, ''),
        ]
        im = err_im = None
        for i, (name, field, cmap, lo, hi, marks, note) in enumerate(fields):
            ax = fig.add_axes([0.018 + i * 0.188, 0.20, 0.174, 0.58])
            drawn = _draw_field(ax, field, cmap, lo, hi, land=land, interp='nearest')
            if i < 3:
                im = drawn
                ax.scatter(cols, rows, s=2.2, c='#111111', linewidths=0, alpha=0.5)
            else:
                err_im = drawn
            _style_ax(ax)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.6, color=MUTED, labelpad=2)
        fig.text(0.02, 0.05, f'Black points are the input floats. Paper scores are the held-out float errors above. Error maps share the scale 0–{err_max:.1f} K.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'sst_argo', duration_ms=180)
    images[min(8, len(images) - 1)].save(OUT / 'sst_argo.png')


def render_air():
    """Monthly near-surface air-temperature anomalies from real GHCN stations."""
    import air_ghcn as A

    S = A.configure()
    dev = _device()
    cube, mask, t = S.load_cube()
    prior = S.Prior(cube, mask, t, dev)
    ocean_t = torch.from_numpy(mask).to(dev)
    net = S.Net('direct', ocean_t).to(dev)
    net.load_state_dict(torch.load(CKPT / 'airtemp' / 'direct_s0' / 'best.pt', map_location=dev))
    net.eval()
    sigma = json.loads((ROOT / 'notes' / 'runs' / 'airtemp' / 'oi_sigma.json').read_text())['sigma']
    months = S.argo_weeks(S.TEST0, S.TEST0 + 24)
    shown = []
    with torch.no_grad():
        for w, (cells, y) in months.items():
            a, b = S.split(w, cells)
            inp = S.make_inputs(prior, [w], [cells[a]], [y[a]], [sigma], dev)
            oi = (inp[0] * ocean_t)[0, 0].cpu().numpy()
            pred = net(*inp, None)[0, 0].cpu().numpy()
            truth = cube[w]
            held_oi = float(np.abs(oi.ravel()[cells[b]] - y[b]).mean())
            held_pr = float(np.abs(pred.ravel()[cells[b]] - y[b]).mean())
            rows, cols = np.divmod(cells[a], S.W)
            shown.append((w, truth, oi, pred, rows, cols, held_oi, held_pr))
            print('air', w, flush=True)
    lim = float(np.percentile(np.abs(np.stack([x[1] for x in shown])), 98))
    err_max = float(np.percentile(np.abs(np.stack([x[2] - x[1] for x in shown])), 98))
    images = []
    for w, truth, oi, pred, rows, cols, held_oi, held_pr in shown:
        year = 1806 + w // 12
        month = w % 12 + 1
        fig = plt.figure(figsize=(11.8, 4.35), dpi=118, facecolor=PAPER)
        fig.text(0.02, 0.94, 'Monthly air-temperature anomalies from station readings', fontsize=13, color=INK, ha='left', va='top')
        fig.text(0.02, 0.875, f'{year}-{month:02d}    ·    held-out station MAE    OI {held_oi:.3f} K    learned {held_pr:.3f} K', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('20CRv3 anomaly', truth, 'RdBu_r', -lim, lim, ''),
            ('OI estimate', oi, 'RdBu_r', -lim, lim, f'field MAE {_mae(oi, truth):.3f} K'),
            ('Learned reconstructor', pred, 'RdBu_r', -lim, lim, f'field MAE {_mae(pred, truth):.3f} K'),
            ('|OI − field|', np.abs(oi - truth), 'magma', 0, err_max, ''),
            ('|Learned − field|', np.abs(pred - truth), 'magma', 0, err_max, ''),
        ]
        im = None
        for i, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.018 + i * 0.188, 0.20, 0.174, 0.58])
            drawn = _draw_field(ax, field, cmap, lo, hi, interp='nearest')
            if i < 3:
                im = drawn
                ax.scatter(cols, rows, s=1.6, c='#111111', linewidths=0, alpha=0.35)
            _style_ax(ax)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.6, color=MUTED, labelpad=2)
        fig.text(0.02, 0.05, 'Black points are the input stations. On this product the paper score at held-out stations favours OI; the maps show the reconstructed anomaly. Error maps share one scale.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'air_stations', duration_ms=220)
    images[min(6, len(images) - 1)].save(OUT / 'air_stations.png')


def _bind_darcy(case_dir: Path, mens: int):
    import darcy_source as D

    meta = json.loads((case_dir / 'meta.json').read_text())
    D.H5 = str(case_dir / 'darcy_ood.h5')
    D.A_LO = float(meta['a_lo'])
    D.A_HI = float(meta['a_hi'])
    D.A_MID = (D.A_LO + D.A_HI) / 2
    D.A_HALF = (D.A_HI - D.A_LO) / 2
    D.M_ENS = int(mens)
    D._ENS.clear()
    return D, meta


def _load_test_fields(case_dir: Path, local_ids):
    import h5py

    meta = json.loads((case_dir / 'meta.json').read_text())
    pos = np.asarray(meta['sensor_positions'])
    with h5py.File(case_dir / 'darcy_ood.h5') as h:
        u = np.asarray(h['test/u'][local_ids], np.float32)
        f = np.asarray(h['test/f'][local_ids], np.float32)
        g = np.asarray(h['test/g_top'][local_ids], np.float32)
        a = np.asarray(h['test/a'][local_ids], np.float32)
    s = u[:, pos[:, 0], pos[:, 1]] / float(meta.get('std', 0.01))
    return pos, s, u, f, g, a


def render_contrast():
    """Binary-permeability contrast sweep, then the Gaussian-prior control."""
    rows = json.loads((ROOT / 'notes' / 'runs' / 'fluid' / 'darcy_contrast' / 'summary.json').read_text())
    gains = {float(r['contrast']): r['gain_pct'] for r in rows if r['split'] == 'test' and r['cond'] == 'clean'}
    gauss_maes = []
    for seed in (0, 1):
        ev = json.loads((CKPT / 'fluid' / 'darcyood_gauss0.05_M4000' / f'source_bayes_s{seed}' / 'eval.json').read_text())
        ours = ev['test']['PhysGeo-S_bayes']['clean']['mae']
        ens = ev['test']['Ensemble OI (aware)']['clean']['mae']
        gauss_maes.append(100 * (1 - ours / ens))
    gauss_gain = float(np.mean(gauss_maes))

    cases = [
        ('1.1', DATA / 'darcy_contrast' / 'r1.1', CKPT / 'fluid' / 'darcyood_r1.1' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 1.1', gains[1.1]),
        ('1.5', DATA / 'darcy_contrast' / 'r1.5', CKPT / 'fluid' / 'darcyood_r1.5' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 1.5', gains[1.5]),
        ('2', DATA / 'darcy_contrast' / 'r2', CKPT / 'fluid' / 'darcyood_r2' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 2', gains[2.0]),
        ('4', DATA / 'darcy_contrast' / 'r4', CKPT / 'fluid' / 'darcyood_r4' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 4', gains[4.0]),
        ('8', DATA / 'darcy_contrast' / 'r8', CKPT / 'fluid' / 'darcyood_r8' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 8', gains[8.0]),
        ('16', DATA / 'darcy_contrast' / 'r16', CKPT / 'fluid' / 'darcyood_r16' / 'source_bayes_s0' / 'best.pt', 500, 'Binary prior, contrast 16', gains[16.0]),
        ('gauss', DATA / 'darcy_contrast' / 'gauss0.05', CKPT / 'fluid' / 'darcyood_gauss0.05_M4000' / 'source_bayes_s0' / 'best.pt', 4000, 'Gaussian prior, matched contrast', gauss_gain),
    ]
    local_ids = [0, 1, 2, 3]
    dev = _device()
    rendered = []
    bar_labels = ['1.1', '1.5', '2', '4', '8', '16', 'Gauss']
    bar_vals = [gains[1.1], gains[1.5], gains[2.0], gains[4.0], gains[8.0], gains[16.0], gauss_gain]

    for ci, (key, case_dir, ckpt, mens, title, gain) in enumerate(cases):
        D, meta = _bind_darcy(case_dir, mens)
        pos, s_np, u, f_np, g_np, a = _load_test_fields(case_dir, local_ids)
        model = D.PhysGeoSDarcy(bayes=True).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        A_ens, _ = D.ens_members(dev)
        ens = D.EnsPrior(*D.ens_members(dev), dev)
        frames = []
        with torch.no_grad():
            for j in range(len(local_ids)):
                s = torch.from_numpy(s_np[j:j + 1]).to(dev)
                y = torch.from_numpy(u[j:j + 1]).to(dev)
                f = torch.from_numpy(f_np[j:j + 1]).to(dev)
                g = torch.from_numpy(g_np[j:j + 1]).to(dev)
                keep = torch.ones_like(s)
                sig = torch.zeros(1, device=dev)
                pri = D.batch_prior(ens, s, keep, sig)
                bayes_u = pri[0][0].detach().cpu().numpy()
                learned = (model(s, keep, sig, f, g, prior=pri)[0][-1][0, 0] * D.STD).cpu().numpy()
                truth = y[0].cpu().numpy()
                frames.append((truth, bayes_u, learned, a[j]))
                print('contrast', key, j, flush=True)
        rendered.append((title, gain, pos, frames, meta))

    images = []
    prev = None
    for ci, (title, gain, pos, frames, meta) in enumerate(rendered):
        case_images = []
        for j, (truth, bayes_u, learned, perm) in enumerate(frames):
            pmin, pmax = np.percentile(truth, [1, 99])
            amin, amax = float(perm.min()), float(perm.max())
            if amax - amin < 1e-6:
                amax = amin + 1e-3
            fig = plt.figure(figsize=(12.0, 4.45), dpi=118, facecolor=PAPER)
            fig.text(0.02, 0.935, 'When the learned correction helps', fontsize=13.5, color=INK, ha='left', va='top')
            fig.text(0.02, 0.865, f'{title}    ·    test field {j + 1} of {len(frames)}    ·    25 pressure sensors', fontsize=8, color=MUTED, ha='left', va='top')
            panels = [
                ('Permeability', perm, 'cividis', amin, amax, 'nearest', ''),
                ('Truth pressure', truth, 'cividis', pmin, pmax, 'bilinear', ''),
                ('Bayes estimate', bayes_u, 'cividis', pmin, pmax, 'bilinear', f'MAE {_mae(bayes_u, truth):.2e}'),
                ('Learned correction', learned, 'cividis', pmin, pmax, 'bilinear', f'MAE {_mae(learned, truth):.2e}'),
            ]
            for i, (name, field, cmap, lo, hi, interp, note) in enumerate(panels):
                ax = fig.add_axes([0.018 + i * 0.168, 0.20, 0.156, 0.56])
                _draw_field(ax, field, cmap, lo, hi, interp=interp)
                if i > 0:
                    ax.scatter(pos[:, 1], pos[:, 0], s=7, facecolors='none', edgecolors='white', linewidths=0.45)
                _style_ax(ax)
                ax.set_title(name, fontsize=8, color=INK, pad=4)
                if note:
                    ax.set_xlabel(note, fontsize=6.5, color=MUTED, labelpad=2)
            axb = fig.add_axes([0.71, 0.22, 0.25, 0.50])
            axb.set_facecolor('#efebe3')
            colors = [ACCENT if i == ci and ci < 6 else (BAYES if i == ci else '#c9c2b6') for i in range(7)]
            axb.bar(range(7), bar_vals, color=colors, width=0.72)
            axb.axhline(0, color=INK, lw=0.6)
            axb.set_xticks(range(7))
            axb.set_xticklabels(bar_labels, fontsize=7, color=MUTED)
            axb.set_ylabel('gain over Bayes, %', fontsize=7, color=MUTED)
            axb.tick_params(labelsize=7, colors=MUTED, length=2)
            axb.set_ylim(min(-2, min(bar_vals) - 2), max(bar_vals) + 6)
            for sp in axb.spines.values():
                sp.set_color(LINE)
            axb.set_title(f'This case  {gain:+.1f}%', fontsize=8.5, color=INK, pad=6)
            fig.text(0.02, 0.055, 'Bars are the recorded two-seed test gains. Binary permeability keeps a 15–20% gain; the Gaussian prior removes it.', fontsize=7, color=MUTED)
            case_images.append(_to_image(fig))
        if prev is not None:
            _crossfade(images, prev, case_images[0], n=5)
        for im in case_images:
            _hold(images, im, 3)
        prev = case_images[-1]
    _hold(images, images[-1], 6)
    _save_animation(images, 'prior_gain', duration_ms=160)
    images[min(20, len(images) - 1)].save(OUT / 'prior_gain.png')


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
            bayes_u.append((pri[0][0]).detach().cpu().numpy())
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
        fig = plt.figure(figsize=(12.2, 4.05), dpi=118, facecolor=PAPER)
        fig.text(0.018, 0.935, 'Darcy pressure under an unseen boundary profile', fontsize=13, color=INK, ha='left', va='top')
        fig.text(0.018, 0.865, f'Test field {i + 1} of {n}    ·    25 pressure sensors, training condition not used', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[i], 'cividis', vmin, vmax, ''),
            ('Bayes estimate', bayes_u[i], 'cividis', vmin, vmax, f'MAE {_mae(bayes_u[i], truth[i]):.4f}'),
            ('Learned correction', learned[i], 'cividis', vmin, vmax, f'MAE {_mae(learned[i], truth[i]):.4f}'),
            ('Voronoi-CNN', vor_u[i], 'cividis', vmin, vmax, f'MAE {_mae(vor_u[i], truth[i]):.4f}'),
            ('Senseiver', sense_u[i], 'cividis', vmin, vmax, f'MAE {_mae(sense_u[i], truth[i]):.4f}'),
            ('Senseiver error', np.abs(sense_u[i] - truth[i]), 'magma', 0, err_max, ''),
        ]
        for k, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.015 + k * 0.162, 0.18, 0.150, 0.58])
            _draw_field(ax, field, cmap, lo, hi, interp='bilinear' if k < 5 else 'nearest')
            if k < 5:
                ax.scatter(pos[:, 1], pos[:, 0], s=7, facecolors='none', edgecolors='white', linewidths=0.45)
            _style_ax(ax)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.5, color=MUTED, labelpad=2)
        fig.text(0.018, 0.045, 'The correction starts from the Bayes estimate built with the known boundary pressure. The last panel is Senseiver error.', fontsize=7, color=MUTED)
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
    err_max = float(np.percentile(np.abs(blind - truth), 98))
    images = []
    for i in range(n):
        fig = plt.figure(figsize=(12.2, 4.05), dpi=118, facecolor=PAPER)
        fig.text(0.018, 0.935, 'Heat-source layout after the sink moves to an unseen edge', fontsize=13, color=INK, ha='left', va='top')
        fig.text(0.018, 0.865, f'Layout {i + 1} of {n}    ·    25 temperature sensors, sink on the left edge', fontsize=8, color=MUTED, ha='left', va='top')
        fields = [
            ('Truth', truth[i], 'inferno', vmin, vmax, ''),
            ('Bayes, moved sink', aware[i], 'inferno', vmin, vmax, f'MAE {_mae(aware[i], truth[i]):.3f} K'),
            ('Learned correction', learned[i], 'inferno', vmin, vmax, f'MAE {_mae(learned[i], truth[i]):.3f} K'),
            ('Bayes, training sink', blind[i], 'inferno', vmin, vmax, f'MAE {_mae(blind[i], truth[i]):.3f} K'),
            ('Senseiver', sense_u[i], 'inferno', vmin, vmax, f'MAE {_mae(sense_u[i], truth[i]):.3f} K'),
            ('Training-sink error', np.abs(blind[i] - truth[i]), 'magma', 0, err_max, ''),
        ]
        for k, (name, field, cmap, lo, hi, note) in enumerate(fields):
            ax = fig.add_axes([0.015 + k * 0.162, 0.18, 0.150, 0.58])
            _draw_field(ax, field, cmap, lo, hi, interp='bilinear' if k < 5 else 'nearest')
            if k < 5:
                ax.scatter(pos[:, 1], pos[:, 0], s=6, facecolors='none', edgecolors='white', linewidths=0.4)
            _style_ax(ax)
            ax.set_title(name, fontsize=8, color=INK, pad=4)
            if note:
                ax.set_xlabel(note, fontsize=6.5, color=MUTED, labelpad=2)
        fig.text(0.018, 0.045, 'Keeping the moved sink inside the operator preserves the estimate. The last panel is the error of the training-sink Bayes estimate.', fontsize=7, color=MUTED)
        images.append(_to_image(fig))
    _save_animation(images, 'heat_moved_sink', duration_ms=480)
    images[0].save(OUT / 'heat_moved_sink.png')


def main():
    torch.set_grad_enabled(True)
    print('device', _device(), 'data', DATA, 'ckpt', CKPT)
    which = sys.argv[1:] or ['hero', 'cylinder', 'prior', 'heat', 'darcy', 'sst', 'air']
    bundle = None
    if 'hero' in which or 'cylinder' in which:
        bundle = _cylinder_fields()
    if 'hero' in which:
        render_hero(bundle)
    if 'cylinder' in which:
        render_cylinder(bundle)
    if 'prior' in which:
        render_contrast()
    if 'heat' in which:
        render_heat()
    if 'darcy' in which:
        render_darcy()
    if 'sst' in which:
        render_sst()
    if 'air' in which:
        render_air()


if __name__ == '__main__':
    main()
