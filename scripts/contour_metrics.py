"""Contour displacement used by the reconstruction evaluations."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def contour_displacement(P, T, levels):
    """Mean symmetric distance (px) between contours of P and T at each level. (B,L)"""
    B, L = levels.shape
    out = np.zeros((B, L))
    for b in range(B):
        for k in range(L):
            c = float(levels[b, k])
            mt, mp = (T[b] > c).numpy(), (P[b] > c).numpy()

            def edge(m):
                e = np.zeros_like(m)
                e[:-1] |= m[:-1] != m[1:]
                e[:, :-1] |= m[:, :-1] != m[:, 1:]
                return e

            et, ep = edge(mt), edge(mp)
            if et.sum() == 0 or ep.sum() == 0:
                out[b, k] = np.nan
                continue
            dt_p = distance_transform_edt(~ep)
            dt_t = distance_transform_edt(~et)
            out[b, k] = 0.5 * (dt_p[et].mean() + dt_t[ep].mean())
    return out
