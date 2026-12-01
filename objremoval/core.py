"""Core building blocks: image loading, frame alignment, background models, foreground masks.

Python/OpenCV port of the original MATLAB code in ../matlab. Every algorithm keeps the
same idea as the MATLAB version, but the hot loops are replaced by vectorised NumPy or
OpenCV calls so the whole pipeline runs in seconds on a CPU-only cloud runner.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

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
    """Load all *.jpg in natural order (0,1,2,...,10 not 0,1,10,...) as BGR uint8.

    ``max_side`` downsizes large photos (dam-shaky is 4640x2610) to keep RAM/CPU low.
    """
    files = sorted(Path(folder).glob("*.jpg"), key=_natural_key)
    if not files:
        raise FileNotFoundError(f"No .jpg images in {folder}")
    frames = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if max_side and max(img.shape[:2]) > max_side:
            s = max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(img)
    return frames


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------- alignment
def align_sift_ransac(ref: np.ndarray, cur: np.ndarray, ransac_eps: float = 2.0,
                      ransac_iters: int = 2000, ratio: float = 0.75) -> tuple[np.ndarray, dict]:
    """Warp ``cur`` onto ``ref`` with a SIFT + RANSAC homography.

    Mirrors genSIFTMatches.m + runRANSAC.m + imwarp in Img_align_obj_remove.m.
    """
    sift = cv2.SIFT_create()
    ks, ds = sift.detectAndCompute(gray(cur), None)
    kd, dd = sift.detectAndCompute(gray(ref), None)
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ds, dd, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return cur.copy(), {"matches": len(good), "inliers": 0}
    src = np.float32([ks[m.queryIdx].pt for m in good])
    dst = np.float32([kd[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_eps, maxIters=ransac_iters)
    h, w = ref.shape[:2]
    warped = cv2.warpPerspective(cur, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, {"matches": len(good), "inliers": int(inl.sum())}


def align_optical_flow(ref: np.ndarray, cur: np.ndarray, levels: int = 5,
                       winsize: int = 15, iterations: int = 3) -> tuple[np.ndarray, dict]:
    """Warp ``cur`` onto ``ref`` with dense pyramidal optical flow.

    The MATLAB version (pyramidalOpticalFlowLK.m) solves a 2x2 Lucas-Kanade system per
    pixel inside nested for-loops; here OpenCV's pyramidal Farneback dense flow does the
    same coarse-to-fine job in C++. Histogram equalisation + Gaussian smoothing of the flow
    are kept from OpFlow_LK.m.
    """
    g0 = cv2.equalizeHist(gray(ref))
    g1 = cv2.equalizeHist(gray(cur))
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, pyr_scale=0.5, levels=levels,
                                        winsize=winsize, iterations=iterations,
                                        poly_n=7, poly_sigma=1.5, flags=0)
    flow = cv2.GaussianBlur(flow, (0, 0), 1)
    h, w = g0.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(cur, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    mag = np.linalg.norm(flow, axis=2)
    return warped, {"mean_flow_px": float(mag.mean()), "max_flow_px": float(mag.max())}


def align_crossnorm(ref: np.ndarray, cur: np.ndarray, crop: float = 0.8) -> tuple[np.ndarray, dict]:
    """Translate ``cur`` onto ``ref`` using normalised cross-correlation.

    Op_crossnorm.m runs normxcorr2 of the *whole* reference against the *whole* current
    frame (a 9280x5220 correlation surface on dam-shaky). Here a central crop of the
    reference is used as template, which gives the same peak at a fraction of the cost.
    """
    g0, g1 = gray(ref), gray(cur)
    h, w = g0.shape
    my, mx = int(h * (1 - crop) / 2), int(w * (1 - crop) / 2)
    tmpl = g0[my:h - my, mx:w - mx]
    res = cv2.matchTemplate(g1, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(res)
    dx, dy = px - mx, py - my                      # where the template landed in cur
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    warped = cv2.warpAffine(cur, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return warped, {"shift_xy": [int(dx), int(dy)], "ncc": float(score)}


ALIGNERS = {
    "none": lambda ref, cur: (cur, {}),
    "sift": align_sift_ransac,
    "flow": align_optical_flow,
    "crossnorm": align_crossnorm,
}


# ------------------------------------------------------------- background models
def running_average(frames: list[np.ndarray], alpha: float = 0.01) -> np.ndarray:
    """bg = alpha*I + (1-alpha)*bg  (background_subtraction.m)."""
    bg = frames[0].astype(np.float32)
    for f in frames[1:]:
        bg = alpha * f.astype(np.float32) + (1 - alpha) * bg
    return np.clip(bg, 0, 255).astype(np.uint8)


def temporal_median(frames: list[np.ndarray], window: int | None = None) -> np.ndarray:
    """Per-pixel median over the stack (or over the last ``window`` frames)."""
    stack = np.stack(frames[-window:] if window else frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


# --------------------------------------------------------------- foreground mask
def foreground_mask(frame: np.ndarray, bg: np.ndarray, threshold: int = 30,
                    disk: int = 2) -> np.ndarray:
    """|frame-bg| -> gray -> threshold -> open/close with a disk -> fill holes."""
    diff = gray(cv2.absdiff(frame, bg))
    mask = (diff > threshold).astype(np.uint8) * 255
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * disk + 1, 2 * disk + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    return fill_holes(mask)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Equivalent of MATLAB imfill(mask, 'holes')."""
    h, w = mask.shape
    flood = np.pad(mask, 1).copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    return cv2.bitwise_or(mask, holes)


def overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw the foreground outline in red on top of the frame (like visboundaries)."""
    out = frame.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), max(2, frame.shape[1] // 400))
    return out


def remove_objects(frame: np.ndarray, bg: np.ndarray, mask: np.ndarray,
                   feather: int = 7) -> np.ndarray:
    """Replace masked pixels of ``frame`` with the background (soft-edged blend)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * feather + 1, 6 * feather + 1))
    m = cv2.dilate(mask, k).astype(np.float32) / 255.0   # grow so the blur stays outside the object
    m = cv2.GaussianBlur(m, (0, 0), feather)[..., None]
    return (m * bg + (1 - m) * frame).astype(np.uint8)
