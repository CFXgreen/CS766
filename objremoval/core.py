"""Pipeline building blocks: data loading, frame alignment, background models, masks.

Python port of the MATLAB code in ../matlab. All vision algorithms are our own
implementations (see imageops, morphology, geometry, sift, flow, ncc). No computer-vision
library is used: NumPy provides arrays and linear algebra (SVD, FFT, median), and Pillow
only reads and writes image files.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

from . import morphology as morph
from .flow import pyramidal_lk
from .geometry import ransac_homography
from .imageops import (downscale, gaussian_blur, histeq, imread, rgb2gray,
                       warp_flow, warp_homography)
from .ncc import estimate_shift
from .sift import match, sift

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


# --------------------------------------------------------------------------- I/O
def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def ensure_dataset(name: str) -> Path:
    """Return data/<name>/, extracting data/<name>.zip on first use."""
    folder = DATA_DIR / name
    if folder.is_dir() and any(folder.glob("*.jpg")):
        return folder
    archive = DATA_DIR / f"{name}.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Neither {folder} nor {archive} exists")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_DIR)
    return folder


def load_frames(folder: Path, max_side: int | None = None) -> list[np.ndarray]:
    """All *.jpg in natural order (0,1,2,...,10, not 0,1,10,...) as RGB uint8."""
    files = sorted(Path(folder).glob("*.jpg"), key=_natural_key)
    if not files:
        raise FileNotFoundError(f"No .jpg images in {folder}")
    frames = [imread(f) for f in files]
    return [downscale(f, max_side) for f in frames] if max_side else frames


# --------------------------------------------------------------------- alignment
def make_aligner(name: str, ref: np.ndarray):
    """Return ``align(cur) -> (cur warped onto ref, stats)``.

    Anything that only depends on the reference (its SIFT features, its equalised gray
    image, its template) is computed once, here.
    """
    if name == "none":
        return lambda cur: (cur, {})

    if name == "sift":   # Img_align_obj_remove.m: SIFT matches -> RANSAC homography -> warp
        ref_xy, ref_desc = sift(rgb2gray(ref))

        def align(cur):
            xy, desc = sift(rgb2gray(cur))
            pairs = match(desc, ref_desc)
            H, inl = ransac_homography(xy[pairs[:, 0]], ref_xy[pairs[:, 1]],
                                       n_iter=1000, eps=2.0)
            return warp_homography(cur, H, ref.shape[:2]), {
                "keypoints": len(xy), "matches": len(pairs), "inliers": int(inl.sum())}
        return align

    if name == "flow":   # OpFlow_LK.m: histeq -> pyramidal LK -> smooth flow -> warp
        g_ref = histeq(rgb2gray(ref))

        def align(cur):
            flow = pyramidal_lk(g_ref, histeq(rgb2gray(cur)), window=15, levels=4, iterations=3)
            flow = gaussian_blur(flow, 1.0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            return warp_flow(cur, flow), {"mean_flow_px": round(float(mag.mean()), 2),
                                          "max_flow_px": round(float(mag.max()), 2)}
        return align

    if name == "crossnorm":   # Op_crossnorm.m: normxcorr2 peak -> translate
        g_ref = rgb2gray(ref)

        def align(cur):
            dx, dy, score = estimate_shift(g_ref, rgb2gray(cur))
            T = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]], float)
            return warp_homography(cur, T, ref.shape[:2]), {"shift_xy": [dx, dy],
                                                            "ncc": round(score, 3)}
        return align

    raise ValueError(f"unknown aligner {name!r}")


ALIGNERS = ("none", "sift", "flow", "crossnorm")


# ------------------------------------------------------------- background models
def running_average(frames: list[np.ndarray], alpha: float = 0.01) -> np.ndarray:
    """bg = alpha*I + (1-alpha)*bg  (background_subtraction.m)."""
    bg = frames[0].astype(np.float32)
    for f in frames[1:]:
        bg = alpha * f.astype(np.float32) + (1 - alpha) * bg
    return np.clip(bg + 0.5, 0, 255).astype(np.uint8)


def temporal_median(frames: list[np.ndarray], window: int | None = None) -> np.ndarray:
    """Per-pixel median over the frame stack (or over the last ``window`` frames)."""
    stack = np.stack(frames[-window:] if window else frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


# --------------------------------------------------------------- foreground mask
def foreground_mask(frame: np.ndarray, bg: np.ndarray, threshold: int = 30,
                    disk: int = 2) -> np.ndarray:
    """|frame-bg| -> gray -> threshold -> imopen/imclose with a disk -> imfill holes."""
    diff = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).astype(np.uint8)
    mask = rgb2gray(diff) > threshold
    se = morph.disk(disk)
    mask = morph.closing(morph.opening(mask, se), se)
    return morph.fill_holes(mask)


def overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Outline the foreground in red on the frame (like visboundaries)."""
    out = frame.copy()
    edge = morph.dilate_radius(morph.boundary(mask), max(1, frame.shape[1] // 600))
    out[edge] = (255, 0, 0)
    return out


def remove_objects(frame: np.ndarray, bg: np.ndarray, mask: np.ndarray,
                   feather: int = 7) -> np.ndarray:
    """Replace masked pixels of ``frame`` with the background (soft-edged blend)."""
    m = morph.dilate_radius(mask, 3 * feather).astype(np.float32)  # blur stays outside objects
    m = gaussian_blur(m, feather)[..., None]
    return np.clip(m * bg + (1 - m) * frame + 0.5, 0, 255).astype(np.uint8)
