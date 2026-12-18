# Real-Time Object Color Identifier for Colorblind Individuals: v2 (YOLOv8 Object Detection + Color Identification)

<!--
Skeleton written in Step D2; assembled in Step D3 (owner Dev D).
Rules for D3:
  * Every "FILL" block names its source file. Copy or quote from that file; do not write new numbers here.
  * Every metric must equal its value in results/ (ai/CLAUDE.md §0 Global rules). Never fabricate.
  * Images are referenced by repo-relative path; copy the final figures into docs/assets/.
  * Target length: ≤ 12 pages including figures.
-->

**Course:** CSC 126 – Computer Vision, Final Project (Option 1: improve the midterm project)
**Repository:** https://github.com/jerlynmaki/color-identifier-cv
**Video (YouTube, Unlisted/Public):** _FILL (D4): YouTube link_
**Submission date:** _FILL (D5)_

## 1. Group members and roles

| Member | Role | Stream / responsibilities |
|---|---|---|
| Lhyzl Jhyn Dooma | Dev A – Dataset | Dataset selection, Roboflow version (preprocessing + augmentation), YOLOv8 export, dataset statistics (Part 1) |
| Zym Makinano | Dev B – Training | YOLOv8 variant choice, training, validation metrics, training graphs (Part 2a) |
| Jerlyn T. Makiling | Dev C – Inference + Color + Testing | Color pipeline improvements, `inference.py`, unseen test set, error analysis (Part 2b) |
| Krischelle Ann M. Mernilo | Dev D – Integration, Docs, Video | Repo, CI, documentation, video script and editing, submission |


## 2. Midterm recap and Option 1 rationale

**Midterm (v1, frozen baseline: `color.py`, `web.py`).** A Python + OpenCV webcam app (and a Flask web version on
Render, https://color-identifier-cv.onrender.com/) that names the colors of the object held inside a fixed, centered
*Sampling Zone*. Pipeline: BGR→HSV/LAB, 64 px resize, median + Gaussian blur, optional gray-world white balance,
glare removal, background subtraction (absdiff, threshold 28), morphological open/close, K-Means in LAB, a
77-shade palette mapped to 13 simple color names, and a moving average (α = 0.25).

**Midterm result:** 5 of 6 trials correct (83%): desktop 4/4, web 1/2 (source: midterm report).

**Midterm failures that drive v2:**

| # | Failure | Likely cause |
|---|---|---|
| 1 | Orange vitamin box read as Khaki 36.5% | Warm light / webcam color cast |
| 2 | Dark blue read as Black / Dark Gray | Low LAB L* collapses dark chromatic colors |
| 3 | Navy logo split into Purple 37% + Blue 16% | Shaded folds split one color into clusters |
| 4 | Glass bottle read as Cyan 71% + Blue 29% | Transparency, background bleed |
| 5 | Minor colors dropped | Palette too coarse; 8% share cutoff |

**Why Option 1.** The midterm did color naming only; it had no object detector and no labeled dataset. The final
rubric requires a YOLOv8 detector. v2 trains one on a public bounding-box dataset, uses each detected box in place of
the manual Sampling Zone and the background subtraction, and runs an improved color pipeline on each box.

## 3. Midterm → final improvements

| Area | Midterm (v1) | Final (v2) | Evidence |
|---|---|---|---|
| Object localization | Fixed centered Sampling Zone + background subtraction | YOLOv8s bounding boxes (one ROI per object, multiple objects) | `weights/best.pt`, `results/metrics/metrics_test.json` |
| Dataset | None | Public bbox dataset, Roboflow version `colorid-objects` v1 | `data/DATASET_CARD.md`, `results/dataset/stats.json` |
| White balance | Optional gray-world on the whole frame | Gray-world / white-patch on each ROI (failure 1) | `results/color/regression.csv` |
| Dark colors | Low L* → Black | Chroma-aware dark handling (failure 2) | `results/color/regression.csv` |
| Shaded objects | Shares per cluster | Shares aggregated by color family (failure 3) | `results/color/regression.csv` |
| Transparent / reflective | Background bleed | Specular + low-saturation masking, 10% inner-crop margin (failure 4) | `results/color/regression.csv` |
| Palette / cutoff | 77 shades, 8% cutoff | Expanded palette with sources, adaptive K (2–5), 5% cutoff (failure 5) | `colorid/palettes/colors.csv` |
| Stability | Moving average on one zone | EMA (α = 0.25) per tracked object | `colorid/smoothing.py` |
| Evaluation | 6 manual trials | ≥ 30 unseen images + ≥ 2 videos, scored against a manifest | `results/unseen/summary.json` |

<!-- FILL (D3): check each row against what C2/C3 actually shipped; drop or reword rows that were not implemented.
     Add a "Fixed?" column from results/color/regression.csv (fixed = yes/no per failure case). -->

**Before/after figure:** `results/color/before_after.png` _FILL (D3): copy to docs/assets/ and caption_

### 3.1 UI redesign

<!-- Owner Dev D. FILL (D3): screenshots go in docs/assets/; describe only what inference.py (C3) and web_final.py (C6, optional) actually ship. -->

**Design reference:** [Color Identifier v2 – Camera-First UI (Figma)](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1&t=rjSD9d3peG4xuLx6-1)

| | Midterm UI (v1) | v2 UI (Figma, camera-first) |
|---|---|---|
| Where the object goes | User holds it inside a fixed, centered Sampling Zone | Anywhere in view; YOLOv8 finds it |
| Overlay | Zone rectangle, dominant label, side panel | Yellow box per object, label `<class> <conf> · <Family> <pct>%` (e.g., `box 0.91 · Orange 62%`), HEX swatch, toolbar |
| Objects per frame | One | Several, each with its own label |
| Web demo | Midterm Flask app on Render | Optional `web_final.py`: Camera, Upload, Learn screens (C6) |

_FILL (D3): before/after screenshots: midterm `color.py` window vs a v2 frame from `results/unseen/annotated/`, plus 1–2 Figma frames (export to `docs/assets/figma_*.png`)._

_FILL (D3): 2–3 sentences on what changed for a colorblind user (no aiming at a zone, a readable color name and share next to every object, stable names thanks to per-object smoothing)._

## 4. Dataset (Part 1)

<!-- FILL (D3) from docs/sections/01_dataset.md (Dev A, Step A5). Keep these sub-headings. -->

### 4.1 Source, license and credit
_FILL from `data/DATASET_CARD.md`: name, URL, license (quoted), why this dataset fits the colorblind use case._

### 4.2 Dataset version: preprocessing and augmentation
_FILL from `docs/sections/01_dataset.md`: version recipe table (step | setting | reason tied to a midterm failure).
State that augmentation affects detector training only; the color pipeline reads the original pixels._
Screenshots: `results/dataset/roboflow_*.png`

### 4.3 YOLOv8 export and folder structure
_FILL: `results/dataset/tree.txt`; line-by-line explanation of `data/data.yaml`._

### 4.4 Splits and class distribution
_FILL from `results/dataset/stats.json`: images and instances per split, instances per class, label errors._
Figures: `results/dataset/class_distribution.png`, `results/dataset/bbox_size_hist.png`

### 4.5 Sample annotations
Figures: `results/dataset/samples_train.png`, `samples_valid.png`, `samples_test.png`

## 5. Model and training (Part 2a)

<!-- FILL (D3) from docs/sections/02_training.md (Dev B, Step B5). -->

### 5.1 Variant choice
_FILL: variant comparison table (YOLOv8n / s / m) and why YOLOv8s._

### 5.2 Environment and configuration
_FILL: GPU (from `results/metrics/metrics_val.json` → `device`), ultralytics version, and the exact command:_

```bash
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0
```

_FILL: key hyperparameters from `results/training/args.yaml` (epochs, imgsz, batch, optimizer, lr0, patience, seed)._

### 5.3 Training curves
Figures: `results/training/curves_labeled.png`, `results/training/results.png`
_FILL: 1–2 sentence interpretation per figure (plateau, over/underfitting)._

## 6. Evaluation metrics (Part 2a)

<!-- FILL (D3) from results/metrics/metrics_val.json and metrics_test.json. Numbers must match exactly. -->

| Split | Precision | Recall | mAP50 | mAP50-95 | Inference (ms/img) |
|---|---|---|---|---|---|
| val | _FILL_ | _FILL_ | _FILL_ | _FILL_ | _FILL_ |
| test | _FILL_ | _FILL_ | _FILL_ | _FILL_ | _FILL_ |

_FILL: per-class table (from `per_class`), interpretation (P vs R for a colorblind user, mAP50 vs mAP50-95 gap,
weakest classes)._
Figures: `results/training/confusion_matrix_normalized.png`, `results/training/PR_curve.png`,
`results/metrics/*_console.png`

## 7. Testing on unseen data (Part 2b)

<!-- FILL (D3) from docs/sections/03_testing.md (Dev C, Step C5). Uses weights/best.pt only, never yolov8s.pt. -->

### 7.1 Unseen test set
_FILL from `test_media/unseen/manifest.csv`: counts of images/videos, lighting mix, capture device(s);
disjointness result from `results/unseen/disjoint_check.txt`._

### 7.2 Results
_FILL from `results/unseen/summary.json`:_

| Metric | Value |
|---|---|
| Detection recall (unseen) | _FILL_ |
| False positives | _FILL_ |
| Mean confidence | _FILL_ |
| Color top-1 accuracy | _FILL_ |
| Color top-2 accuracy | _FILL_ |
| Midterm baseline accuracy | 0.83 |
| CPU ms/frame | _FILL_ |

Figures: sample annotated outputs from `results/unseen/annotated/`, `results/unseen/confidence_hist.png`

### 7.3 Error analysis
_FILL: every wrong or missed detection with a likely cause (occlusion, small object, out-of-distribution class,
motion blur, low light)._
Figure: `results/unseen/failure_gallery.png`

### 7.4 Comparison with the midterm
_FILL: v2 color accuracy vs the midterm's 83%, with numbers; regression results per midterm failure from
`results/color/regression.csv`._

## 8. Limitations and future work

<!-- FILL (D3) from docs/sections/03_testing.md. -->
_FILL: closed class set; color depends on illumination; transparent and reflective objects; no ground-truth
colorimeter; future work._

## 9. Code and how to run

| File | Purpose | Owner |
|---|---|---|
| `train.py` | YOLOv8 training entry point | Dev B |
| `evaluate.py` | Val/test metrics → JSON | Dev B |
| `inference.py` | YOLOv8 detection + color identification (image, folder, video, webcam) | Dev C |
| `colorid/` | Color pipeline package (`analyze_roi`, white balance, palette, smoothing) | Dev C |
| `scripts/` | Dataset, plotting, scoring and contract-check utilities | all |
| `color.py`, `web.py` | Midterm baseline (frozen) | — |

```bash
pip install -r requirements-final.txt
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0
python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split test
python inference.py --weights weights/best.pt --source 0 --show --track
```

<!-- FILL (D3): check the commands against each script's final --help. -->

## 10. References and dataset credit

1. _FILL from `data/DATASET_CARD.md`: dataset name, authors/owner, URL, license._
2. Ultralytics YOLOv8 documentation, https://docs.ultralytics.com/
3. Roboflow, https://roboflow.com/ (dataset versioning and export)
4. OpenCV documentation, https://docs.opencv.org/
5. _FILL: palette sources from the `source` column of `colorid/palettes/colors.csv` (e.g., CSS named colors, XKCD color survey)._
6. Midterm project: CSC 126 Midterm, "Real-Time Object Color Identifier for Colorblind Individuals" (this repository, `color.py`).
