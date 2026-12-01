# Removing Moving Objects from Photo Bursts

**CS766 Computer Vision: final project**

Take several photos of a busy landmark and get back one clean photo with the tourists gone.
The project builds a **background model** from a short burst of images, **detects** the moving
objects (people) by comparing each frame with that model, and **removes** them by filling those
pixels from the background. Hand-held bursts are first **aligned** to a reference frame, using one
of three registration methods: SIFT + RANSAC, optical flow or cross-correlation.

<p align="center">
  <img src="docs/img/dam-shaky_before_after.jpg" width="900"><br>
  <em>Hand-held "dam-shaky" burst, 7 photos. Left: people detected in the reference frame (red).
  Right: the same frame with them removed (SIFT + RANSAC alignment, median background).</em>
</p>

<p align="center">
  <img src="docs/img/ams_before_after.jpg" width="900"><br>
  <em>"ams" sequence, 21 frames from a fixed camera.</em>
</p>

---

## Quick start

Everything runs on a CPU. You don't need MATLAB or a GPU.

```bash
pip install -r requirements.txt
python -m objremoval.pipeline --all                         # every dataset x method (about 25 s)
python -m objremoval.pipeline --dataset dam-shaky --method sift
```

The datasets ship as `data/*.zip` and are unpacked automatically on first use. Results are
written to `results/<dataset>/<method>/`:

| file | contents |
|---|---|
| `background.jpg` | the estimated clean background |
| `foreground_mask.png` | binary mask of moving objects in the reference frame |
| `overlay.jpg` | reference frame with the detected objects outlined in red |
| `objects_removed.jpg` | reference frame with masked pixels replaced by the background |
| `report.json` | parameters, timings, alignment statistics (inliers, shifts, flow magnitude) |

`--all` also writes the side-by-side `results/<dataset>_comparison.jpg`.

### Run it in the cloud

* **GitHub Actions:** `.github/workflows/run-pipeline.yml` runs the full pipeline on every push
  and pull request. It posts a summary table on the run page and uploads `results/` as a
  downloadable artifact. To run a single dataset or method on demand, open **Actions → Run
  object-removal pipeline → Run workflow**. A full run takes about a minute on a standard
  `ubuntu-latest` runner.
* **GitHub Codespaces:** open the repository in a Codespace. The `.devcontainer` installs the
  dependencies, so you can start running commands right away.
* **Any other machine:** you only need Python 3.9+ with NumPy and OpenCV (headless).

### Options

```
--dataset    ams | dam-shaky | <your folder or zip under data/>
--method     average | median | sift | flow | crossnorm
--threshold  foreground threshold on |frame - background|, 0-255 (default: 30 for ams, 20 for dam-shaky)
--max-side   downscale so the longest side is <= N px; 0 = full resolution (default: 1600 for dam-shaky)
--window     build the median from only the last N aligned frames
--ref        index of the reference frame (default 0)
```

To use your own burst, put the `.jpg` files in `data/<name>/` (or zip them as `data/<name>.zip`)
and run with `--dataset <name>`.

---

## Method

```
frames ──► align to reference ──► per-pixel temporal median ──► |ref − bg| ──► threshold ──► morphology ──► mask
                (optional)                (background)                                       open/close/fill     │
                                                                                                                  ▼
                                                                         reference ⊕ background (feathered) ──► objects removed
```

### 1. Background models

* **Running average** (`average`): `bg = α·I + (1−α)·bg`, with α = 0.01. This is simple, but a
  person who stands still keeps getting averaged in, and with only about 20 frames the model barely
  moves away from frame 0. In the comparison image below, the people are still in the background.
* **Temporal median** (`median`): each pixel takes the median of its values across all frames.
  This works as long as each pixel shows the background in more than half of the frames, which is
  the key assumption behind the approach. It is robust to transient objects, but it only works when
  the camera is still.

### 2. Alignment for hand-held bursts

A median of misaligned frames blurs edges and produces false detections all along the scene
(see the `median` row for dam-shaky). Before the median, each frame is therefore warped onto the
reference frame with one of three methods:

| method | model | idea |
|---|---|---|
| `sift` | homography | SIFT keypoints, ratio-test matching, RANSAC homography (ε = 2 px), then a perspective warp |
| `flow` | dense per-pixel field | pyramidal dense optical flow, with histogram equalisation and Gaussian-smoothed flow |
| `crossnorm` | translation only | normalised cross-correlation of the reference (central crop) within the current frame; the peak gives the shift |

### 3. Foreground mask and removal

`|reference − background|` is converted to grayscale and thresholded. A disk-shaped open removes
speckle, a close fills gaps, and `imfill`-style hole filling completes the mask. To remove the
objects, the mask is dilated and feathered, and the background is blended in so no seams show.

---

## Results

Timings are from a 4-vCPU cloud container. Foreground % is the share of the reference frame
flagged as moving. On the dam-shaky set, lower means fewer false detections from misalignment.

| dataset | resolution | average | median | **sift** | flow | crossnorm |
|---|---|---|---|---|---|---|
| ams (21 frames, fixed camera) | 1024×768 | 8.4 % · 0.4 s | 7.8 % · 1.2 s | 7.8 % · 4.5 s | 7.1 % · 6.9 s | 7.8 % · 1.3 s |
| dam-shaky (7 frames, hand-held) | 1600×900 | 54.5 % · 0.6 s | 21.3 % · 0.8 s | **10.1 % · 3.7 s** | 6.9 % · 3.5 s | 17.8 % · 0.9 s |

<details>
<summary><b>dam-shaky: all methods</b> (detected objects | background | objects removed)</summary>
<img src="docs/img/dam-shaky_comparison.jpg">
</details>

<details>
<summary><b>ams: all methods</b></summary>
<img src="docs/img/ams_comparison.jpg">
</details>

**Observations**

* **SIFT + RANSAC gives the best overall result.** A homography explains most of the hand-held
  motion for a distant, roughly planar scene, and RANSAC ignores the matches that land on people.
* **Cross-correlation** recovers only a translation. On dam-shaky the frames also rotate and
  change scale slightly, so edges far from the centre still don't line up.
* **Dense optical flow** gives the smallest mask, but for the wrong reason: the flow also tracks
  the *people*, so it partly warps them out of view instead of exposing them. The result is
  smeared, ghost-like backgrounds (see the `flow` row for ams). Flow needs to be restricted to the
  background, or replaced by a global motion model, before it is useful here.
* On the fixed-camera ams set, alignment doesn't help, so plain `median` is just as good and
  three times faster.
* The approach fails wherever a person stays in the same spot in more than half of the frames.
  The median then treats them as background.

---

## Compute cost: original MATLAB vs. this port

The original MATLAB code was **too compute-heavy to run in a cloud/CI environment**, mainly for
three reasons:

| original script | problem | cost on dam-shaky (4640×2610, 7 frames) |
|---|---|---|
| `OpticalFlow/opticalFlowLK.m` | an interpreted `for y / for x` loop that calls `pinv` on a 225×2 system **for every pixel**, × 4 pyramid levels × 3 iterations × 6 frames | ≈ 290 M per-pixel solves, so expect **hours** of MATLAB time (estimate) |
| `Crossnorm/Op_crossnorm.m` | `normxcorr2` of the *whole* 12 MP frame against another 12 MP frame | the correlation surface is 9279×5219; the FFT buffers alone take several GB of RAM |
| all scripts | full-resolution `double` frame buffers (`zeros([size(I), N])`) | about 290 MB per buffered frame |

The Python port keeps the same algorithms but uses OpenCV's compiled implementations:
Farneback dense flow replaces the per-pixel LK loop, and template matching on a central crop
replaces full `normxcorr2`. By default it also downsamples the 12 MP images to 1600 px. Measured
on 4 vCPUs:

| dam-shaky | 1600 px (default) | full 4640 px (`--max-side 0`) |
|---|---|---|
| sift | 3.7 s | 72 s, 3.3 GB peak RAM |
| flow | 3.5 s | 33 s, 1.4 GB |
| crossnorm | 0.9 s | 5.4 s, 1.3 GB |

The full `--all` run takes about 25 s and stays under 1 GB of RAM, so it fits in the free GitHub
Actions runner.

---

## Repository layout

```
objremoval/          Python implementation
  core.py            I/O, alignment (SIFT/flow/crossnorm), background models, masks, removal
  pipeline.py        CLI, per-run reports, comparison montages
data/                ams.zip, dam-shaky.zip (unpacked on first run)
docs/img/            figures used in this README
matlab/              original MATLAB code (paths made relative to data/)
  background_subtraction.m   running-average model
  median_filter.m            median model: image sequence, video, adaptive-threshold variants
  median_sift/               SIFT + RANSAC alignment (own homography + RANSAC implementation)
  optical_flow/              hand-written pyramidal Lucas-Kanade
  crossnorm/                 normxcorr2 translation alignment
  CS766_inpaint1.m           inpainting experiment (incomplete; see below)
.github/workflows/   CI: runs the pipeline and uploads results
.devcontainer/       Codespaces setup
```

### Notes on the original MATLAB code

The MATLAB scripts are kept for reference. To run them you need MATLAB with the Image Processing
Toolbox, launched from the script's own folder after unzipping the `data/*.zip` files. Known
issues:

* The hard-coded `C:\Users\...` dataset paths have been replaced by relative paths to `data/`.
  The `rembrant-shaky` set used in `Op_crossnorm.m` was never committed, so that script now points
  at dam-shaky.
* `genSIFTMatches.m` expects the VLFeat `sift_lib/` MEX files, which are not in the repository.
  Either install VLFeat or call it with `'MATLAB'`, which needs the Computer Vision Toolbox,
  R2021b or newer.
* In `median_filter.m`, the first section uses `foreground` before it is defined. The video
  section needs `rolling_tape_2.mp4`, which is not included. The update
  `bgModel = median(cat(4, bgModel, I), 4)` takes the median of only **two** images, which is
  their mean, so it is actually a 50/50 running average and not a temporal median. The Python
  `median` method takes a true median over all frames.
* `CS766_inpaint1.m` calls an `Inpainting()` function and reads `ams_1.jpg`…`ams_3.jpg`. Neither
  is in the repository. The Python port does object removal directly: it fills the mask from the
  aligned median background.
* MATLAB's `dir` lists `10.jpg` before `2.jpg`. The Python loader uses natural sort order.

### Parameters (MATLAB names)

* `numFrames`: size of the ring buffer of stabilised frames used for the median.
* `threshold`: foreground threshold on the difference image (30 by default, 15–20 for dam-shaky).
* `windowSize`: sliding-window length for the background model. A smaller window adapts faster
  to camera shake but is noisier; a larger one is more stable but slower to adapt.
