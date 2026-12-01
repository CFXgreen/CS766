"""End-to-end pipeline + command-line interface.

    python -m objremoval.pipeline --dataset ams --method sift
    python -m objremoval.pipeline --all          # every dataset x method, plus montages
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import core

# method -> (aligner, background model)
METHODS = {
    "average":   ("none", "average"),    # background_subtraction.m
    "median":    ("none", "median"),     # median_filter.m ("Median filtering 2.0")
    "sift":      ("sift", "median"),     # Median_filter/Img_align_obj_remove.m
    "flow":      ("flow", "median"),     # OpticalFlow/OpFlow_LK.m
    "crossnorm": ("crossnorm", "median"),  # Crossnorm/Op_crossnorm.m
}

# Per-dataset defaults (thresholds taken from the comments in the MATLAB scripts).
DATASETS = {
    "ams":       {"threshold": 30, "max_side": None},   # 1024x768, static-ish camera
    "dam-shaky": {"threshold": 20, "max_side": 1600},   # 4640x2610, hand-held
}


def run(dataset: str, method: str, out_dir: Path, threshold: int | None = None,
        max_side: int | None = -1, window: int | None = None, ref: int = 0,
        alpha: float = 0.01) -> dict:
    cfg = DATASETS.get(dataset, {"threshold": 30, "max_side": 1600})
    threshold = cfg["threshold"] if threshold is None else threshold
    max_side = cfg["max_side"] if max_side == -1 else max_side
    aligner_name, model = METHODS[method]

    t0 = time.perf_counter()
    frames = core.load_frames(core.ensure_dataset(dataset), max_side=max_side)
    t_load = time.perf_counter() - t0

    reference = frames[ref]
    t1 = time.perf_counter()
    aligner = core.ALIGNERS[aligner_name]
    aligned, stats = [], []
    for i, f in enumerate(frames):
        if i == ref:
            aligned.append(f)
            continue
        w, s = aligner(reference, f)
        aligned.append(w)
        stats.append({"frame": i, **s})
    t_align = time.perf_counter() - t1

    t2 = time.perf_counter()
    if model == "average":
        bg = core.running_average(aligned, alpha=alpha)
        reference = aligned[-1]          # MATLAB script compares with the last frame
    else:
        bg = core.temporal_median(aligned, window=window)
    mask = core.foreground_mask(reference, bg, threshold=threshold)
    removed = core.remove_objects(reference, bg, mask)
    t_model = time.perf_counter() - t2

    out = Path(out_dir) / dataset / method
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "background.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "foreground_mask.png"), mask)
    cv2.imwrite(str(out / "overlay.jpg"), core.overlay(reference, mask), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "objects_removed.jpg"), removed, [cv2.IMWRITE_JPEG_QUALITY, 92])

    report = {
        "dataset": dataset, "method": method, "frames": len(frames),
        "resolution": f"{reference.shape[1]}x{reference.shape[0]}",
        "threshold": threshold, "window": window,
        "foreground_pct": round(100 * float((mask > 0).mean()), 2),
        "seconds": {"load": round(t_load, 2), "align": round(t_align, 2),
                    "model": round(t_model, 2),
                    "total": round(t_load + t_align + t_model, 2)},
        "alignment": stats,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def montage(results_dir: Path, dataset: str, methods: list[str], width: int = 1600) -> Path:
    """One row per method: overlay | background | objects removed."""
    rows = []
    for m in methods:
        d = Path(results_dir) / dataset / m
        tiles = [cv2.imread(str(d / n)) for n in ("overlay.jpg", "background.jpg", "objects_removed.jpg")]
        row = np.hstack(tiles)
        label_h = max(28, row.shape[0] // 14)
        bar = np.full((label_h, row.shape[1], 3), 255, np.uint8)
        fs = label_h / 32
        for k, t in enumerate([f"{m}: detected objects", "background model", "objects removed"]):
            cv2.putText(bar, t, (k * row.shape[1] // 3 + 10, int(label_h * 0.75)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, int(fs * 2)), cv2.LINE_AA)
        rows.append(np.vstack([bar, row]))
    img = np.vstack(rows)
    s = width / img.shape[1]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    path = Path(results_dir) / f"{dataset}_comparison.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ams", help="folder/zip name under data/ (ams, dam-shaky, or your own)")
    p.add_argument("--method", default="sift", choices=METHODS)
    p.add_argument("--all", action="store_true", help="run every built-in dataset x method")
    p.add_argument("--out", default="results", type=Path)
    p.add_argument("--threshold", type=int, help="foreground threshold on |frame-bg| (0-255)")
    p.add_argument("--max-side", type=int, default=-1,
                   help="downscale so the longest side is at most N px (0 = full size)")
    p.add_argument("--window", type=int, help="use only the last N aligned frames for the median")
    p.add_argument("--ref", type=int, default=0, help="index of the reference frame")
    a = p.parse_args(argv)

    max_side = None if a.max_side == 0 else a.max_side
    jobs = [(d, m) for d in DATASETS for m in METHODS] if a.all else [(a.dataset, a.method)]
    summary = []
    for d, m in jobs:
        r = run(d, m, a.out, threshold=a.threshold, max_side=max_side, window=a.window, ref=a.ref)
        summary.append({k: r[k] for k in ("dataset", "method", "resolution", "foreground_pct")}
                       | {"seconds": r["seconds"]["total"]})
        print(f"{d:10s} {m:10s} {r['resolution']:>10s}  fg={r['foreground_pct']:5.1f}%  "
              f"{r['seconds']['total']:6.1f}s  -> {a.out / d / m}")
    if a.all:
        for d in DATASETS:
            print("montage:", montage(a.out, d, list(METHODS)))
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
