"""Homography estimation (DLT) and RANSAC, written from scratch.

Python port of computeHomography.m / applyHomography.m / runRANSAC.m, with two upgrades:
Hartley point normalisation for numerical stability, and many RANSAC hypotheses being
scored at once with array operations instead of a per-point loop.
"""
from __future__ import annotations

import numpy as np


def _normalise(pts: np.ndarray):
    """Translate to the centroid and scale so the mean distance is sqrt(2). pts: (B, n, 2)."""
    m = pts.mean(1, keepdims=True)
    d = np.sqrt(((pts - m) ** 2).sum(-1)).mean(1)
    s = np.sqrt(2) / np.maximum(d, 1e-12)
    T = np.zeros((len(pts), 3, 3))
    T[:, 0, 0] = T[:, 1, 1] = s
    T[:, 0, 2] = -s * m[:, 0, 0]
    T[:, 1, 2] = -s * m[:, 0, 1]
    T[:, 2, 2] = 1
    return T, (pts - m) * s[:, None, None]


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform: H with dst ~ H @ src.

    Builds the same 2n x 9 matrix A as computeHomography.m and takes the null vector of A
    (the last right-singular vector, which equals the smallest eigenvector of A'A).
    Accepts (n,2) inputs -> (3,3), or batched (B,n,2) -> (B,3,3).
    """
    single = src.ndim == 2
    src = np.asarray(src, np.float64).reshape(-1, src.shape[-2], 2)
    dst = np.asarray(dst, np.float64).reshape(-1, dst.shape[-2], 2)
    Ts, s = _normalise(src)
    Td, d = _normalise(dst)
    x, y, u, v = s[..., 0], s[..., 1], d[..., 0], d[..., 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([x, y, o, z, z, z, -x * u, -y * u, -u], -1)
    r2 = np.stack([z, z, z, x, y, o, -x * v, -y * v, -v], -1)
    A = np.concatenate([r1, r2], 1)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[:, -1].reshape(-1, 3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    with np.errstate(divide="ignore", invalid="ignore"):
        H = H / H[:, 2:3, 2:3]
    return H[0] if single else H


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(applyHomography.m) Map (n,2) points; H may be (3,3) or batched (B,3,3)."""
    ph = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    p = ph @ np.swapaxes(H, -1, -2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[..., :2] / p[..., 2:3]


def ransac_homography(src, dst, n_iter: int = 1000, eps: float = 2.0, seed: int = 0,
                      chunk: int = 250):
    """runRANSAC.m: minimal 4-point samples, keep the hypothesis with most inliers
    (transfer error <= eps px), then re-fit on all inliers."""
    n = len(src)
    if n < 4:
        raise ValueError("RANSAC needs at least 4 matches")
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(n, 4, replace=False) for _ in range(n_iter)])
    best = np.zeros(n, bool)
    for c in range(0, n_iter, chunk):
        S = samples[c:c + chunk]
        Hs = fit_homography(src[S], dst[S])
        err = np.linalg.norm(apply_homography(Hs, src) - dst, axis=-1)
        inl = np.nan_to_num(err, nan=np.inf) <= eps
        k = inl.sum(1).argmax()
        if inl[k].sum() > best.sum():
            best = inl[k]
    H = fit_homography(src[best], dst[best])
    for _ in range(2):  # re-fit on the enlarged consensus set
        err = np.linalg.norm(apply_homography(H, src) - dst, axis=-1)
        inl = np.nan_to_num(err, nan=np.inf) <= eps
        if inl.sum() < 4:
            break
        best = inl
        H = fit_homography(src[best], dst[best])
    return H, best
