"""Sanity checks: each from-scratch method recovers a known answer on synthetic data.

Run with:  python -m pytest tests
"""
import numpy as np

from objremoval import morphology as morph
from objremoval.core import ensure_dataset, load_frames
from objremoval.flow import pyramidal_lk
from objremoval.geometry import apply_homography, fit_homography, ransac_homography
from objremoval.imageops import gaussian_blur, rgb2gray, warp_homography
from objremoval.ncc import estimate_shift
from objremoval.sift import match, sift

H_TRUE = np.array([[1.02, 0.03, 12.0], [-0.02, 0.99, -7.0], [1e-5, -2e-5, 1.0]])


def texture(h=240, w=320, seed=0):
    rng = np.random.default_rng(seed)
    return gaussian_blur(rng.random((h, w)).astype(np.float32) * 255, 2.0)


def test_dlt_exact():
    src = np.random.default_rng(1).random((10, 2)) * 500
    H = fit_homography(src, apply_homography(H_TRUE, src))
    assert np.allclose(H, H_TRUE, atol=1e-6)


def test_ransac_with_outliers():
    rng = np.random.default_rng(2)
    src = rng.random((200, 2)) * 800
    dst = apply_homography(H_TRUE, src) + rng.normal(0, 0.5, (200, 2))
    dst[:60] = rng.random((60, 2)) * 800            # 30 % outliers
    H, inl = ransac_homography(src, dst, eps=2.0)
    assert inl[60:].mean() > 0.95 and inl[:60].mean() < 0.05
    assert np.abs(apply_homography(H, src[60:]) - apply_homography(H_TRUE, src[60:])).max() < 1.5


def test_ncc_shift():
    img = texture()
    shifted = np.roll(img, (5, -9), axis=(0, 1))     # content moves down 5, left 9
    dx, dy, score = estimate_shift(img, shifted)
    assert (dx, dy) == (-9, 5) and score > 0.99


def test_lucas_kanade_translation():
    img = texture(seed=3)
    moved = np.roll(img, (2, 3), axis=(0, 1))       # curr(x+3, y+2) = prev(x, y)
    flow = pyramidal_lk(img, moved, window=15, levels=3, iterations=3)
    c = flow[40:-40, 40:-40]
    assert abs(np.median(c[..., 0]) - 3) < 0.1 and abs(np.median(c[..., 1]) - 2) < 0.1


def test_fill_holes_and_morphology():
    m = np.zeros((50, 50), bool)
    m[10:40, 10:40] = True
    m[20:30, 20:30] = False                          # a hole
    assert morph.fill_holes(m)[25, 25]
    assert not morph.fill_holes(m)[5, 5]
    speck = np.zeros((30, 30), bool)
    speck[15, 15] = True
    assert not morph.opening(speck, morph.disk(2)).any()


def test_sift_recovers_homography_on_real_image():
    img = load_frames(ensure_dataset("ams"))[0]
    warped = warp_homography(img, H_TRUE, img.shape[:2])
    xa, da = sift(rgb2gray(img))
    xb, db = sift(rgb2gray(warped))
    pairs = match(da, db)
    H, inl = ransac_homography(xa[pairs[:, 0]], xb[pairs[:, 1]], eps=2.0)
    grid = np.array([[100, 100], [900, 100], [100, 700], [900, 700]], float)
    err = np.abs(apply_homography(H, grid) - apply_homography(H_TRUE, grid)).max()
    assert inl.sum() > 100 and err < 2.0
