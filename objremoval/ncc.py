"""Normalised cross-correlation (MATLAB normxcorr2), written from scratch.

The numerator (a correlation) is computed with the FFT convolution theorem, and the
local image energy in the denominator with integral images, as in Lewis (1995)
"Fast Normalized Cross-Correlation", the method MATLAB's normxcorr2 uses.
"""
from __future__ import annotations

import numpy as np


def normxcorr2_valid(template: np.ndarray, image: np.ndarray) -> np.ndarray:
    """NCC score for every placement of ``template`` fully inside ``image``.

    Output shape: (H - th + 1, W - tw + 1); values in [-1, 1].
    """
    t = template.astype(np.float64)
    I = image.astype(np.float64)
    th, tw = t.shape
    H, W = I.shape
    t = t - t.mean()
    tnorm = np.sqrt((t * t).sum())

    # numerator: sum_ij t(i,j) * I(y+i, x+j), via FFT of the flipped template
    F = np.fft.rfft2(I)
    G = np.fft.rfft2(t[::-1, ::-1], s=(H, W))
    num = np.fft.irfft2(F * G, s=(H, W))[th - 1:, tw - 1:]

    # denominator: sqrt( sum (I - mean_window)^2 ) * ||t||, via integral images
    def win_sum(a):
        c = np.zeros((H + 1, W + 1))
        c[1:, 1:] = a.cumsum(0).cumsum(1)
        return c[th:, tw:] - c[:-th, tw:] - c[th:, :-tw] + c[:-th, :-tw]

    s1, s2 = win_sum(I), win_sum(I * I)
    var = np.maximum(s2 - s1 ** 2 / t.size, 0)
    den = np.sqrt(var) * tnorm
    return np.where(den > 1e-6 * tnorm, num / np.where(den > 0, den, 1), 0)


def estimate_shift(ref: np.ndarray, cur: np.ndarray, crop: float = 0.8):
    """Translation (dx, dy) such that cur(x + dx, y + dy) ~= ref(x, y).

    A central crop of ``ref`` is the template, so the search range is +-(1-crop)/2 of the
    image size, enough for camera shake.
    """
    h, w = ref.shape
    my, mx = int(h * (1 - crop) / 2), int(w * (1 - crop) / 2)
    c = normxcorr2_valid(ref[my:h - my, mx:w - mx], cur)
    py, px = np.unravel_index(np.argmax(c), c.shape)
    return int(px - mx), int(py - my), float(c[py, px])
