"""SIFT keypoints + descriptors and descriptor matching, written from scratch.

The MATLAB version called VLFeat's vl_sift / vl_ubcmatch. This module implements the
same pipeline (Lowe, IJCV 2004) in NumPy:

1. Gaussian scale space, ``layers`` intervals per octave, difference-of-Gaussians (DoG)
2. 3x3x3 extrema in the DoG stack, one quadratic sub-pixel/sub-scale refinement step,
   rejection of low-contrast points and edge-like points (Hessian ratio test)
3. dominant orientation(s) from a 36-bin gradient histogram
4. 4x4 cells x 8 orientation bins = 128-D descriptor on a rotated grid,
   normalised, clipped at 0.2, renormalised
5. nearest-neighbour matching with Lowe's ratio test (like vl_ubcmatch)

Simplifications compared with full SIFT: no initial 2x upsampling, a single refinement
step, and hard spatial binning of the descriptor (orientation bins are still soft).
"""
from __future__ import annotations

import numpy as np

from .imageops import gaussian_blur, gradient, bilinear_sample


def _neigh(fn, A):
    """fn over each pixel's 3x3 neighbourhood for every layer of A (S,h,w) -> (S,h-2,w-2)."""
    _, h, w = A.shape
    out = A[:, 1:h - 1, 1:w - 1]
    for dy in range(3):
        for dx in range(3):
            out = fn(out, A[:, dy:dy + h - 2, dx:dx + w - 2])
    return out


def _extrema(D, layers, sigma, contrast, edge):
    """Locate and refine DoG extrema. D: (layers+2, h, w)."""
    c = D[1:-1, 1:-1, 1:-1]
    mx, mn = _neigh(np.maximum, D), _neigh(np.minimum, D)
    mx3 = np.maximum(np.maximum(mx[:-2], mx[1:-1]), mx[2:])
    mn3 = np.minimum(np.minimum(mn[:-2], mn[1:-1]), mn[2:])
    thr = 0.5 * contrast / layers
    cand = (np.abs(c) > thr) & (((c >= mx3) & (c > 0)) | ((c <= mn3) & (c < 0)))
    s, y, x = np.nonzero(cand)
    s, y, x = s + 1, y + 1, x + 1

    # one Newton step on the 3-D quadratic fit of D around each candidate
    v = D[s, y, x]
    g = np.stack([(D[s, y, x + 1] - D[s, y, x - 1]) / 2,
                  (D[s, y + 1, x] - D[s, y - 1, x]) / 2,
                  (D[s + 1, y, x] - D[s - 1, y, x]) / 2], 1)
    dxx = D[s, y, x + 1] + D[s, y, x - 1] - 2 * v
    dyy = D[s, y + 1, x] + D[s, y - 1, x] - 2 * v
    dss = D[s + 1, y, x] + D[s - 1, y, x] - 2 * v
    dxy = (D[s, y + 1, x + 1] - D[s, y + 1, x - 1] - D[s, y - 1, x + 1] + D[s, y - 1, x - 1]) / 4
    dxs = (D[s + 1, y, x + 1] - D[s + 1, y, x - 1] - D[s - 1, y, x + 1] + D[s - 1, y, x - 1]) / 4
    dys = (D[s + 1, y + 1, x] - D[s + 1, y - 1, x] - D[s - 1, y + 1, x] + D[s - 1, y - 1, x]) / 4
    Hm = np.stack([np.stack([dxx, dxy, dxs], 1),
                   np.stack([dxy, dyy, dys], 1),
                   np.stack([dxs, dys, dss], 1)], 1).astype(np.float64)
    ok = np.abs(np.linalg.det(Hm)) > 1e-12
    off = np.zeros((len(s), 3))
    if ok.any():
        off[ok] = -np.linalg.solve(Hm[ok], g[ok][..., None].astype(np.float64))[..., 0]
    ok &= np.all(np.abs(off) < 1.0, axis=1)
    val = v + 0.5 * (g * off).sum(1)
    ok &= np.abs(val) * layers >= contrast              # low contrast
    tr, det = dxx + dyy, dxx * dyy - dxy ** 2
    ok &= (det > 0) & (tr ** 2 * edge < (edge + 1) ** 2 * det)  # edge response
    return (x[ok] + off[ok, 0], y[ok] + off[ok, 1], s[ok],
            sigma * 2 ** ((s[ok] + off[ok, 2]) / layers), np.abs(val[ok]))


def _orientations(x, y, sig, mag, ang):
    """Dominant gradient directions of one keypoint (36-bin histogram, peaks >= 80%)."""
    h, w = mag.shape
    sw = 1.5 * sig
    r = int(round(3 * sw))
    xi, yi = int(round(x)), int(round(y))
    y0, y1, x0, x1 = max(yi - r, 0), min(yi + r + 1, h), max(xi - r, 0), min(xi + r + 1, w)
    if y1 <= y0 or x1 <= x0:
        return []
    Y, X = np.mgrid[y0:y1, x0:x1]
    wgt = np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * sw ** 2)) * mag[y0:y1, x0:x1]
    b = np.round(ang[y0:y1, x0:x1] * 36 / (2 * np.pi)).astype(int) % 36
    hist = np.bincount(b.ravel(), wgt.ravel(), 36)
    hist = (np.roll(hist, 2) + np.roll(hist, -2) + 4 * (np.roll(hist, 1) + np.roll(hist, -1))
            + 6 * hist) / 16
    l, rr = np.roll(hist, 1), np.roll(hist, -1)
    peaks = np.nonzero((hist > l) & (hist > rr) & (hist >= 0.8 * hist.max()))[0]
    out = []
    for p in peaks:  # parabolic interpolation of the peak position
        den = l[p] - 2 * hist[p] + rr[p]
        db = 0.5 * (l[p] - rr[p]) / den if den != 0 else 0.0
        out.append(((p + db) % 36) * 2 * np.pi / 36)
    return out


_T = (np.arange(16) + 0.5) / 4 - 2           # 16 sample positions per axis, in cell units
_U, _V = [a.ravel() for a in np.meshgrid(_T, _T)]
_CELL = (np.floor(_V + 2) * 4 + np.floor(_U + 2)).astype(int)
_GW = np.exp(-(_U ** 2 + _V ** 2) / (2 * 2.0 ** 2))  # Gaussian weight, sigma = half the window


def _descriptors(x, y, sig, theta, mag, ang):
    """128-D descriptors for keypoints sharing one scale-space layer (vectorised)."""
    n = len(x)
    hw = 3 * sig                              # cell width in pixels
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    px = x[:, None] + (c * _U - s * _V) * hw[:, None]
    py = y[:, None] + (s * _U + c * _V) * hw[:, None]
    m = bilinear_sample(mag, px, py) * _GW
    h, w = ang.shape
    a = ang[np.clip(np.round(py).astype(int), 0, h - 1), np.clip(np.round(px).astype(int), 0, w - 1)]
    ob = ((a - theta[:, None]) % (2 * np.pi)) * 8 / (2 * np.pi)
    o0 = np.floor(ob).astype(int)
    frac = ob - o0
    base = np.arange(n)[:, None] * 128 + _CELL * 8
    desc = (np.bincount((base + o0 % 8).ravel(), (m * (1 - frac)).ravel(), n * 128)
            + np.bincount((base + (o0 + 1) % 8).ravel(), (m * frac).ravel(), n * 128))
    desc = desc.reshape(n, 128)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    desc = np.minimum(desc, 0.2)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    return desc.astype(np.float32)


def sift(gray: np.ndarray, layers: int = 3, sigma: float = 1.6, contrast: float = 0.04,
         edge: float = 10.0, max_keypoints: int = 4000):
    """Detect and describe keypoints.

    Returns ``(xy, desc)``: (N,2) keypoint positions in image pixels and (N,128) descriptors.
    """
    img = gray.astype(np.float32) / 255.0
    base = gaussian_blur(img, np.sqrt(sigma ** 2 - 0.5 ** 2))   # input assumed blurred by 0.5
    n_oct = max(1, int(np.log2(min(img.shape))) - 3)
    k = 2 ** (1 / layers)
    sigs = [sigma * k ** i for i in range(layers + 3)]
    inc = [np.sqrt(sigs[i] ** 2 - sigs[i - 1] ** 2) for i in range(1, layers + 3)]

    pyramid, found = [], []
    for o in range(n_oct):
        G = [base]
        for s in inc:
            G.append(gaussian_blur(G[-1], s))
        G = np.stack(G)
        pyramid.append(G)
        kx, ky, ks, ksig, resp = _extrema(G[1:] - G[:-1], layers, sigma, contrast, edge)
        found += [(o, *t) for t in zip(kx, ky, ks, ksig, resp)]
        base = G[layers][::2, ::2]
        if min(base.shape) < 16:
            break

    found.sort(key=lambda t: -t[-1])
    found = found[:max_keypoints]

    # orientation assignment (a keypoint may get several orientations)
    grads, oriented = {}, []
    for o, x, y, s, sg, _ in found:
        if (o, s) not in grads:
            gx, gy = gradient(pyramid[o][s])
            grads[(o, s)] = (np.hypot(gx, gy), np.arctan2(gy, gx) % (2 * np.pi))
        for th in _orientations(x, y, sg, *grads[(o, s)]):
            oriented.append((o, s, x, y, sg, th))
    if not oriented:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)

    # descriptors, grouped by scale-space layer
    arr = np.array(oriented)
    xy, desc = [], []
    for (o, s) in grads:
        sel = (arr[:, 0] == o) & (arr[:, 1] == s)
        if not sel.any():
            continue
        _, _, x, y, sg, th = arr[sel].T
        desc.append(_descriptors(x, y, sg, th, *grads[(o, s)]))
        xy.append(np.stack([x, y], 1) * 2 ** o)    # back to full-image coordinates
    return np.concatenate(xy), np.concatenate(desc)


def match(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float = 0.8) -> np.ndarray:
    """Nearest neighbour in ``desc_b`` for each row of ``desc_a``, kept only if clearly
    better than the second-nearest (Lowe ratio test). Returns (M,2) index pairs."""
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), int)
    d2 = ((desc_a ** 2).sum(1)[:, None] + (desc_b ** 2).sum(1)[None]
          - 2 * desc_a @ desc_b.T)
    nn = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(len(desc_a))
    a, b = d2[rows, nn[:, 0]], d2[rows, nn[:, 1]]
    best = np.where(a <= b, nn[:, 0], nn[:, 1])
    d1, d2nd = np.minimum(a, b), np.maximum(a, b)
    keep = np.sqrt(np.maximum(d1, 0)) < ratio * np.sqrt(np.maximum(d2nd, 0))
    return np.stack([rows[keep], best[keep]], 1)
