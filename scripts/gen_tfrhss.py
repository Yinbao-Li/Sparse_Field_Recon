#!/usr/bin/env python3
"""TFR-HSS-style heat-source layouts, solved with our own finite-volume solver (no FEniCS).

Follows the TFR-HSS benchmark settings (Chen et al. 2021, config A component set):
  board 0.1 m × 0.1 m, 200 × 200 cells, conductivity k = 1 W/(m·K), sink temperature u_D = 298 K,
  10 components (5 rectangles, 5 capsules; config-A footprints) at RANDOM non-overlapping positions,
  power density U(0, 30000) W/m² each, insulated walls except a Dirichlet heat-sink segment.
Splits: train 4000 / val 500 / test 500 with the sink on the top edge at x ∈ [0.045, 0.055] (as config A);
plus test_ood 500 with the sink moved to the left edge at y ∈ [0.045, 0.055] (unseen boundary condition).
Cell-centred FV, 5-point; Dirichlet segment imposed on boundary faces (flux 2k(T−u_D)/h); one sparse LU
per boundary condition, then batched solves.
"""
from __future__ import annotations
from sparse_field_recon.paths import (  # noqa: E402
    authors_root, data_file, data_root, fundps_root, recfno_root, runs_root,
)

import json
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

OUT = data_file('tfrhss')
N, L, K, UD = 200, 0.1, 1.0, 298.0
H = L / N
UNITS = [(0.012, 0.012), (0.016, 0.03), (0.015, 0.015), (0.03, 0.03), (0.02, 0.02),
         (0.03, 0.015), (0.02, 0.04), (0.015, 0.03), (0.02, 0.03), (0.03, 0.02)]
SHAPES = ['rect'] * 5 + ['capsule'] * 5


def sink_faces(where):
    """Boundary cells whose outer face is the sink: list of flat indices."""
    lo, hi = int(round(0.045 / H)), int(round(0.055 / H))
    if where == 'top':        # row N-1 (y = 0.1), columns lo..hi-1
        return [(N - 1) * N + j for j in range(lo, hi)]
    if where == 'left':       # column 0 (x = 0), rows lo..hi-1
        return [i * N for i in range(lo, hi)]
    raise ValueError(where)


def build_matrix(where):
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    diag = np.zeros(N * N)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = idx[max(0, -di):N - max(0, di), max(0, -dj):N - max(0, dj)].ravel()
        b = idx[max(0, di):N - max(0, -di) or None, max(0, dj):N - max(0, -dj) or None].ravel()
        rows += list(a); cols += list(b); vals += [-K / H ** 2] * len(a)
        np.add.at(diag, a, K / H ** 2)
    sf = sink_faces(where)
    diag[sf] += 2 * K / H ** 2
    A = sp.csc_matrix((np.r_[vals, diag], (np.r_[rows, np.arange(N * N)], np.r_[cols, np.arange(N * N)])),
                      shape=(N * N, N * N))
    return spla.splu(A), sf


def layout(rng):
    """Random non-overlapping placement of the 10 components; returns power-density map (W/m²)."""
    F = np.zeros((N, N))
    occ = np.zeros((N, N), bool)
    yy, xx = np.mgrid[0:N, 0:N]
    for (w, h), shape in zip(UNITS, SHAPES):
        cw, ch = int(round(w / H)), int(round(h / H))
        for _ in range(500):
            r0, c0 = rng.integers(0, N - ch + 1), rng.integers(0, N - cw + 1)
            m = np.zeros((N, N), bool)
            if shape == 'rect':
                m[r0:r0 + ch, c0:c0 + cw] = True
            else:   # capsule: rectangle with semicircular ends along its long side
                rad = min(cw, ch) / 2.0
                cy, cx = r0 + ch / 2.0 - 0.5, c0 + cw / 2.0 - 0.5
                if cw >= ch:
                    seg = max(cw / 2.0 - rad, 0)
                    dx = np.clip(np.abs(xx - cx) - seg, 0, None); dy = yy - cy
                else:
                    seg = max(ch / 2.0 - rad, 0)
                    dy = np.clip(np.abs(yy - cy) - seg, 0, None); dx = xx - cx
                m = dx ** 2 + dy ** 2 <= rad ** 2
            if not (m & occ).any():
                occ |= m
                F[m] = rng.uniform(0, 30000)
                break
    return F


def solve(lu, sf, Fs):
    rhs = Fs.reshape(len(Fs), -1).T.copy()
    rhs[sf] += 2 * K / H ** 2 * UD
    T = lu.solve(rhs)
    return T.T.reshape(len(Fs), N, N)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    lu_top, sf_top = build_matrix('top')
    lu_left, sf_left = build_matrix('left')
    sizes = {'train': 4000, 'val': 500, 'test': 500, 'test_ood': 500}
    with h5py.File(OUT / 'tfrhss_a_random.h5', 'w') as hf:
        for split, n in sizes.items():
            Fs = np.stack([layout(rng) for _ in range(n)])
            lu, sf = (lu_left, sf_left) if split == 'test_ood' else (lu_top, sf_top)
            T = np.concatenate([solve(lu, sf, Fs[i:i + 250]) for i in range(0, n, 250)])
            hf[f'{split}/T'] = T.astype(np.float32)
            hf[f'{split}/F'] = Fs.astype(np.float32)
            # check: discrete energy balance (power in = heat out through the sink)
            p_in = Fs.sum(axis=(1, 2)) * H ** 2
            flat = T.reshape(n, -1)
            p_out = (2 * K * (flat[:, sf] - UD)).sum(1)      # per unit depth: flux × face length (h) / h²·h²
            print(split, T.shape, 'T range', float(T.min()), float(T.max()),
                  'energy balance rel err', float(np.abs(p_out - p_in).max() / p_in.max()), flush=True)
    g = (np.arange(5) * 40 + 20)
    meta = {'file': 'tfrhss_a_random.h5', 'sizes': sizes, 'sensor_positions': [[int(r), int(c)] for r in g for c in g],
            'sink_top_cells': sf_top, 'sink_left_cells': sf_left, 'u_D': UD, 'h': H, 'k': K}
    (OUT / 'meta.json').write_text(json.dumps(meta))


if __name__ == '__main__':
    main()
