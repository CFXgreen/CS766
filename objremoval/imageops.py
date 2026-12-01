"""Low-level image operations written from scratch with NumPy.

Pillow is used only to decode/encode image files; every filter, resampling step and
warp below is our own code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


# ------------------------------------------------------------------------- file I/O
def imread(path) -> np.ndarray:
    """Read an image file as an RGB uint8 array (H, W, 3)."""
    return np.asarray(Image.open(path).convert("RGB"))


def imwrite(path, img: np.ndarray) -> None:
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    path = Path(path)
    kw = {"quality": 92} if path.suffix.lower() in (".jpg", ".jpeg") else {}
    Image.fromarray(np.ascontiguousarray(img)).save(path, **kw)


# ---------------------------------------------------------------------- colour
def rgb2gray(img: np.ndarray) -> np.ndarray:
    """Same weights as MATLAB rgb2gray (ITU-R BT.601). Returns float32 in [0, 255]."""
    img = img.astype(np.float32)
    return 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]


def histeq(gray: np.ndarray) -> np.ndarray:
    """Histogram equalisation (MATLAB histeq) via the cumulative histogram."""
    g = np.clip(gray, 0, 255).astype(np.uint8)
    cdf = np.cumsum(np.bincount(g.ravel(), minlength=256)).astype(np.float64)
    cdf = (cdf - cdf.min()) / max(cdf[-1] - cdf.min(), 1) * 255
    return cdf[g].astype(np.float32)


# ------------------------------------------------------------------- filtering
def conv1d(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve along one axis with a symmetric 1-D kernel (reflect padding)."""
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img.astype(np.float32, copy=False), pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros(img.shape, np.float32)
    sl = [slice(None)] * img.ndim
    for i, w in enumerate(kernel):
        sl[axis] = slice(i, i + n)
        out += np.float32(w) * p[tuple(sl)]
    return out


def gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img: np.ndarray, sigma: float, sigma_x: float | None = None) -> np.ndarray:
    """Separable Gaussian blur over the first two axes (works on (H,W) and (H,W,C))."""
    sigma_x = sigma if sigma_x is None else sigma_x
    out = img.astype(np.float32)
    if sigma > 0:
        out = conv1d(out, gaussian_kernel(sigma), 0)
    if sigma_x > 0:
        out = conv1d(out, gaussian_kernel(sigma_x), 1)
    return out


def box_sum(img: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1)x(2r+1) window around every pixel, using an integral image."""
    p = np.pad(img.astype(np.float64), r, mode="reflect")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]).astype(np.float32)


def gradient(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences, one-sided at the borders (same as MATLAB gradient)."""
    img = img.astype(np.float32)
    gx = np.empty_like(img)
    gy = np.empty_like(img)
    gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1] = (img[2:] - img[:-2]) * 0.5
    gy[0] = img[1] - img[0]
    gy[-1] = img[-1] - img[-2]
    return gx, gy


# ---------------------------------------------------------------- resampling
def bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample ``img`` at real-valued (x, y); coordinates outside are clamped (replicate)."""
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1).astype(np.float32)
    y = np.clip(y, 0, h - 1).astype(np.float32)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    if img.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    img = img.astype(np.float32, copy=False)
    top = img[y0, x0] * (1 - wx) + img[y0, x1] * wx
    bot = img[y1, x0] * (1 - wx) + img[y1, x1] * wx
    return top * (1 - wy) + bot * wy


def resize(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Anti-aliased bilinear resize to ``shape`` = (h, w). Returns float32."""
    H, W = img.shape[:2]
    h, w = shape
    sy, sx = h / H, w / W
    out = img.astype(np.float32)
    if sy < 1 or sx < 1:  # low-pass before shrinking to avoid aliasing
        out = gaussian_blur(out, np.sqrt(max(1 / sy ** 2 - 1, 0)) / 2,
                            np.sqrt(max(1 / sx ** 2 - 1, 0)) / 2)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / sx - 0.5
    ys = (np.arange(h, dtype=np.float32) + 0.5) / sy - 0.5
    X, Y = np.meshgrid(xs, ys)
    return bilinear_sample(out, X, Y)


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink so the longest side is ``max_side``: integer block-averaging, then resize."""
    H, W = img.shape[:2]
    s = max_side / max(H, W)
    if s >= 1:
        return img
    f = int(1 / s)
    out = img.astype(np.float32)
    if f >= 2:  # cheap exact box-average by an integer factor first
        h2, w2 = H // f, W // f
        out = out[:h2 * f, :w2 * f].reshape(h2, f, w2, f, -1).mean((1, 3)).squeeze()
    out = resize(out, (round(H * s), round(W * s)))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def pyr_reduce(img: np.ndarray) -> np.ndarray:
    """One pyramid level down: [1 4 6 4 1]/16 filter then subsample (MATLAB impyramid)."""
    k = np.array([1, 4, 6, 4, 1], np.float32) / 16
    return conv1d(conv1d(img, k, 0), k, 1)[::2, ::2]


def warp_homography(img: np.ndarray, H: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Inverse-map warp: output pixel p takes img at H^-1 p (H maps img -> output)."""
    h, w = out_shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    Hi = np.linalg.inv(H)
    d = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
    xs = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / d
    ys = (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / d
    out = bilinear_sample(img, xs, ys)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8) if img.dtype == np.uint8 else out


def warp_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """out(x) = img(x + flow(x))  (warpImageWithFlow.m)."""
    h, w = flow.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = bilinear_sample(img, X + flow[..., 0], Y + flow[..., 1])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8) if img.dtype == np.uint8 else out
