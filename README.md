# Removing Moving Objects from Photo Bursts

**CS766 Computer Vision: final project**

> **About this project.** This was a group project for CS766 by a team of three. We chose
> **object removal from images**: removing people and other moving objects from a set of photos
> of the same scene. Each of us explored the problem with our own approach and implementation.
> **This repository contains my implementation.**

Take several photos of a busy landmark and get back one clean photo with the tourists gone.
The project builds a **background model** from a short burst of images, **detects** the moving
objects (people) by comparing each frame with that model, and **removes** them by filling those
pixels from the background. Hand-held bursts are first **aligned** to a reference frame, using one
of three registration methods: SIFT + RANSAC, optical flow or cross-correlation.

**Every computer-vision algorithm is implemented from scratch.** That includes SIFT, the
DLT homography, RANSAC, pyramidal Lucas-Kanade, normalised cross-correlation, Gaussian
filtering, warping and morphology. No OpenCV, scikit-image, MATLAB toolbox or VLFeat is used.
The only libraries are NumPy (arrays and basic linear algebra: SVD, FFT, median) and Pillow,
which only reads and writes JPEG/PNG files.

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

Everything runs on a CPU. You only need Python with NumPy and Pillow; no MATLAB or GPU.

```bash
pip install -r requirements.txt
python -m objremoval.pipeline --all                         # every dataset x method (about 2 min)
python -m objremoval.pipeline --dataset dam-shaky --method sift
python -m pytest tests                                      # checks every algorithm against a known answer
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

* **GitHub Actions:** `.github/workflows/run-pipeline.yml` runs the unit tests and then the full
  pipeline on every push and pull request. It posts a summary table on the run page and uploads `results/` as a
  downloadable artifact. To run a single dataset or method on demand, open **Actions → Run
  object-removal pipeline → Run workflow**. A full run takes a few minutes on a standard
  `ubuntu-latest` runner.
* **GitHub Codespaces:** open the repository in a Codespace. The `.devcontainer` installs the
  dependencies, so you can start running commands right away.
* **Any other machine:** you only need Python 3.9+ with NumPy and Pillow.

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

| method | model | our implementation |
|---|---|---|
| `sift` | homography | **SIFT** (`sift.py`): Gaussian scale space and difference-of-Gaussians, 3×3×3 extrema with sub-pixel refinement, contrast and edge rejection, 36-bin orientation histogram, 4×4×8 = 128-D descriptor, ratio-test matching. **DLT** (`geometry.py`): the 2n×9 system from `computeHomography.m`, solved by SVD with Hartley normalisation. **RANSAC**: 4-point samples, transfer error ≤ 2 px, re-fit on all inliers. **Warp** (`imageops.py`): inverse mapping with bilinear interpolation. |
| `flow` | dense per-pixel field | **Pyramidal Lucas-Kanade** (`flow.py`): the same per-pixel least-squares problem as `opticalFlowLK.m`. The window sums of IxIx, IxIy, IyIy, IxIt and IyIt come from integral images, and each 2×2 system is solved in closed form, so all pixels are processed together instead of in a loop. Uses a [1 4 6 4 1] pyramid, 4 levels × 3 warp iterations, and histogram equalisation. |
| `crossnorm` | translation only | **Normalised cross-correlation** (`ncc.py`): `normxcorr2` done as in Lewis (1995). The numerator uses the FFT convolution theorem and the local energy uses integral images. A central crop of the reference is searched for in each frame; the peak gives the shift. |

### 3. Foreground mask and removal

`|reference − background|` is converted to grayscale and thresholded. A disk-shaped opening removes
speckle, a closing fills gaps, and hole filling completes the mask. All three steps are our own
code in `morphology.py`; hole filling is a breadth-first flood fill from the image border. To remove the
objects, the mask is dilated and feathered, and the background is blended in so no seams show.

---

## Results

Timings are from a 4-vCPU cloud container and include loading and downscaling the photos.
Foreground % is the share of the reference frame flagged as moving. On the dam-shaky set, lower
means fewer false detections from misalignment.

| dataset | resolution | average | median | **sift** | flow | crossnorm |
|---|---|---|---|---|---|---|
| ams (21 frames, fixed camera) | 1024×768 | 8.5 % · 0.5 s | 7.8 % · 1.0 s | 7.8 % · 15 s | 6.6 % · 21 s | 7.8 % · 5.5 s |
| dam-shaky (7 frames, hand-held) | 1600×900 | 53.5 % · 8 s | 22.0 % · 9 s | **9.1 % · 17 s** | 10.4 % · 19 s | 19.5 % · 11 s |

On dam-shaky, our SIFT finds about 1500–2000 keypoints per frame. Of those, 450–700 pass the
ratio test and 250–540 are RANSAC inliers (see `report.json`).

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
* **Dense optical flow** lines up the background well, but it also tracks the *people*. It warps
  pieces of them, and of whatever they cover, into other positions, which leaves blotchy patches
  in the background (see the `flow` rows). LK also gives no answer in flat regions such as the
  white letters and the sky (the aperture problem). Flow needs to be restricted to the background,
  or replaced by a global motion model, before it is useful here.
* On the fixed-camera ams set, alignment doesn't help, so plain `median` is just as good and
  more than ten times faster.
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

The Python port keeps the **same algorithms, still written by us**, but restructures the slow
parts:

* **Lucas-Kanade:** the per-pixel loop that calls `pinv` is replaced by five integral-image window
  sums and a closed-form 2×2 solve. This gives the same least-squares solution at every pixel and
  processes the whole image at once.
* **Cross-correlation:** `normxcorr2` uses FFTs and integral images, and only a central crop of
  the reference is searched for, so the correlation surface is small.
* **RANSAC:** 250 hypotheses are scored at once with array operations instead of a per-point
  `for` loop.
* **Input size:** the 12 MP dam-shaky photos are downscaled to 1600 px by default.

Measured on 4 vCPUs:

| dam-shaky (7 frames) | 1600 px (default) | full 4640×2610 (`--max-side 0`) |
|---|---|---|
| sift | 17 s | 96 s, 2.7 GB peak RAM |
| flow | 19 s | 136 s, 2.4 GB |
| crossnorm | 11 s | 36 s, 2.7 GB |

`--all` (both datasets × all 5 methods) takes about 2 minutes and peaks at 1.6 GB of RAM, so it
fits in a free GitHub Actions runner.

---

## Repository layout

```
objremoval/          Python implementation (all vision code written from scratch)
  imageops.py        gray, histeq, Gaussian blur, integral-image box sums, gradients,
                     bilinear sampling, resize, pyramid, homography/flow warps
  morphology.py      disk, erode/dilate/open/close, boundary, hole filling
  sift.py            SIFT detector + descriptor, ratio-test matching
  geometry.py        DLT homography, RANSAC
  flow.py            pyramidal Lucas-Kanade
  ncc.py             normalised cross-correlation, shift estimation
  core.py            alignment wrappers, background models, mask, object removal
  pipeline.py        CLI, per-run reports, comparison montages
tests/               checks each algorithm against a known answer (synthetic data + a real photo)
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
  R2021b or newer. The Python port has its own SIFT, so it needs neither.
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
