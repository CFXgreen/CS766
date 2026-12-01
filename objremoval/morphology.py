"""Binary morphology written from scratch (MATLAB strel/imopen/imclose/imfill equivalents)."""
from __future__ import annotations

import numpy as np

SQUARE3 = np.ones((3, 3), bool)
CROSS3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x ** 2 + y ** 2 <= r ** 2 + r  # "+r" gives the rounder MATLAB-like disk


def _apply(mask: np.ndarray, se: np.ndarray, dilate: bool) -> np.ndarray:
    r = se.shape[0] // 2
    h, w = mask.shape
    p = np.pad(mask, r, constant_values=not dilate)  # erosion pads with True, like MATLAB
    out = np.zeros_like(mask) if dilate else np.ones_like(mask)
    for dy, dx in zip(*np.nonzero(se)):
        win = p[dy:dy + h, dx:dx + w]
        out = (out | win) if dilate else (out & win)
    return out


def dilate(mask, se):
    return _apply(mask.astype(bool), se, True)


def erode(mask, se):
    return _apply(mask.astype(bool), se, False)


def opening(mask, se):
    return dilate(erode(mask, se), se)


def closing(mask, se):
    return erode(dilate(mask, se), se)


def dilate_radius(mask: np.ndarray, r: int) -> np.ndarray:
    """Large dilation by r repeated 3x3 steps (alternating square/cross = octagon)."""
    m = mask.astype(bool)
    for i in range(r):
        m = dilate(m, SQUARE3 if i % 2 == 0 else CROSS3)
    return m


def boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    return m & ~erode(m, SQUARE3)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """imfill(mask, 'holes'): background not 4-connected to the border becomes foreground.

    Breadth-first flood fill from the border, processed one whole frontier at a time.
    """
    m = mask.astype(bool)
    h, w = m.shape
    bg = ~m.ravel()
    reached = np.zeros(h * w, bool)
    border = np.concatenate([np.arange(w), (h - 1) * w + np.arange(w),
                             np.arange(h) * w, np.arange(h) * w + w - 1])
    frontier = np.unique(border[bg[border]])
    reached[frontier] = True
    while frontier.size:
        r, c = np.divmod(frontier, w)
        cand = np.concatenate([frontier[c > 0] - 1, frontier[c < w - 1] + 1,
                               frontier[r > 0] - w, frontier[r < h - 1] + w])
        cand = np.unique(cand[bg[cand] & ~reached[cand]])
        reached[cand] = True
        frontier = cand
    return m | ~reached.reshape(h, w)
