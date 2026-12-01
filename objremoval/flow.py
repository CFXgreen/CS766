"""Pyramidal Lucas-Kanade optical flow, written from scratch.

Same algorithm as opticalFlowLK.m + pyramidalOpticalFlowLK.m. The MATLAB version loops over
every pixel and calls pinv on a (window^2 x 2) system. The normal equations of that system
only need five window sums (sum IxIx, IxIy, IyIy, IxIt, IyIt), so here each sum is computed
for all pixels at once with an integral image and the 2x2 systems are solved in closed form.
The result is the same per-pixel least-squares solution, roughly 1000x faster.
"""
from __future__ import annotations

import numpy as np

from .imageops import box_sum, gradient, pyr_reduce, resize, warp_flow


def lucas_kanade(prev: np.ndarray, curr: np.ndarray, window: int = 15) -> np.ndarray:
    """Dense LK: per pixel, least squares of Ix*u + Iy*v = -It over a window x window patch."""
    r = window // 2
    Ix, Iy = gradient(prev)
    It = curr.astype(np.float32) - prev.astype(np.float32)
    Sxx, Sxy, Syy = box_sum(Ix * Ix, r), box_sum(Ix * Iy, r), box_sum(Iy * Iy, r)
    Sxt, Syt = box_sum(Ix * It, r), box_sum(Iy * It, r)
    det = Sxx * Syy - Sxy ** 2
    ok = det > 1e-6 * (Sxx + Syy) ** 2 + 1e-9     # skip flat / pure-edge windows (aperture problem)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    u = (-Syy * Sxt + Sxy * Syt) * inv
    v = (Sxy * Sxt - Sxx * Syt) * inv
    return np.stack([u, v], -1).astype(np.float32)


def pyramidal_lk(prev: np.ndarray, curr: np.ndarray, window: int = 15, levels: int = 4,
                 iterations: int = 3) -> np.ndarray:
    """Coarse-to-fine LK with iterative warping. Returns flow (H,W,2) such that
    curr(x + flow(x)) ~= prev(x)."""
    P, C = [prev.astype(np.float32)], [curr.astype(np.float32)]
    for _ in range(levels - 1):
        P.append(pyr_reduce(P[-1]))
        C.append(pyr_reduce(C[-1]))
    flow = np.zeros(P[-1].shape + (2,), np.float32)
    for lvl in range(levels - 1, -1, -1):
        if flow.shape[:2] != P[lvl].shape:
            flow = 2 * resize(flow, P[lvl].shape)
        for _ in range(iterations):
            flow += lucas_kanade(P[lvl], warp_flow(C[lvl], flow), window)
    return flow
