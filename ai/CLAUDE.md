# CLAUDE.md — Final Project Work Plan (CSC 126, Option 1)

> Project: **Real-Time Object Color Identifier for Colorblind Individuals → v2: YOLOv8 Object Detection + Color Identification**
> Repo: https://github.com/jerlynmaki/color-identifier-cv · Midterm web demo: https://color-identifier-cv.onrender.com/
> Group: Jerlyn T. Makiling, Krischelle Ann M. Mernilo, Lhyzl Jhyn Dooma, Zym Makinano
> Dev A = Lhyzl Jhyn Dooma · Dev B = Zym Makinano · Dev C = Jerlyn T. Makiling · Dev D = Krischelle Ann M. Mernilo
> Platform: [Google Colab (T4 GPU) / local GPU]: training runs there; everything else runs anywhere
> **Deadline: December 20, 2026, 11:59 PM** (YouTube link goes in the class Google Sheet)

---

## 0. How Claude Must Operate in This Repo (READ FIRST)

When the user says **"I'm Dev X, proceed with Step N"**:

1. **Identify the developer and step.** Look up Step X-N in §5. If it doesn't exist, say so and list the valid steps.
2. **Branch.** Switch to (or create) that dev's branch (§7): `git fetch origin && git switch dev-x/<stream> || git switch -c dev-x/<stream> origin/main`, then `git rebase origin/main`.
3. **Check prerequisites.** Check every "Requires" item for the step (§6). If one is missing, **STOP**. Report what blocks the step and which dev/step produces it. Use a fallback only where the step names one (e.g., C3 may use `yolov8s.pt` before `weights/best.pt` exists).
4. **Stay in your lane.** Create or edit **only** the files the step lists, and only inside that dev's ownership (§2). If the step needs a change to another dev's file or to a shared contract (§4), append a request to the bottom of your own handoff file `docs/handoff/<X>.md` and do not edit that file.
5. **Never edit the frozen midterm baseline:** `color.py`, `web.py`, `requirements.txt`, `requirements-render.txt`, and any midterm `templates/`/`static/`. They stay as the "before" in every before/after comparison.
6. **Run the step's commands.** GPU-only commands (training, full validation) and commands that need the webcam or a Roboflow login run in Colab or on the dev's laptop, not in this terminal. For those, write the exact notebook cell or command, tell the user to run it, and check the produced artifacts once they are synced back (committed, or copied into `results/`).
7. **Check the Definition of Done** item by item and report each one as ✅ or ❌ with evidence: a file path, command output or metric value.
8. **Log progress.** Update **only that step's row** in `docs/PROGRESS.md` (status, date, short note).
9. **Commit** with the message `[Dev X][Step N] <summary>` (no AI attribution trailers; see Global rules) and push with `git push -u origin dev-x/<stream>`. **Do not open a PR unless the user asks.** If asked, fill `.github/pull_request_template.md`.
10. **End your reply** with "Feeds into: …" and the next suggested prompt.

Global rules:
- **AI instructions live in `ai/`** (`ai/CLAUDE.md`, `ai/PROMPTS.md`, `ai/AI_NOTES.md`). The root `CLAUDE.md` is a one-line `@ai/CLAUDE.md` import so Claude Code still loads this plan.
- **Commits and PRs stay AI-free.** Never add `Co-authored-by:` lines naming an AI, `Generated with Claude Code` lines, or similar AI attribution to commit messages or PR bodies. `.githooks/commit-msg` (enable once per clone: `git config core.hooksPath .githooks`) and the CI job `ai-attribution` reject them, both via `.github/scripts/check_ai_attribution.py`.
- **No secrets in git.** The Roboflow key comes only from the env var `ROBOFLOW_API_KEY` or Colab Secrets.
- **No absolute paths in committed code.** Every script takes `argparse` args with repo-relative defaults and has `--help`, docstrings and type hints.
- **Never fabricate metrics, screenshots or results.** Every number in the docs must come from a file in `results/`.
- Do not commit `datasets/`, `runs/`, or any video over 25 MB. Put large media in Google Drive and link it from the manifest or README.
- Python ≥ 3.10. Use `ultralytics` YOLOv8 weights only (`yolov8n/s/m/l/x.pt`); do not use YOLO11 or other model families.

---

## 1. Project Overview

### 1.1 Midterm summary (baseline, frozen)
- Python + OpenCV webcam app (`color.py`) and Flask web version (`web.py`, on Render). It names the colors of the object inside a fixed, centered **Sampling Zone**.
- Pipeline: BGR→HSV/LAB, 64 px resize, median + Gaussian blur, optional white balance, glare removal, background subtraction (absdiff, threshold 28), morphological open/close, K-Means in LAB, 77-shade palette mapped to 13 simple names, moving average (α = 0.25), error handling.
- Results: 5/6 trials correct (83%): desktop 4/4, web 1/2.
- Known failures that drive the improvements:
  1. Orange vitamin box read as Khaki 36.5% (warm light / webcam color cast).
  2. Dark blue read as Black/Dark Gray (low LAB L*).
  3. Navy logo split into Purple 37% + Blue 16% (shaded folds).
  4. Glass bottle read as Cyan 71% + Blue 29% (transparency/background bleed).
  5. Palette too coarse; the 8% cutoff drops minor colors.

### 1.2 Final-project goal
The midterm did **color naming only**; it had no detector and no labeled dataset. The final rubric **requires a YOLOv8 object detector**. v2 therefore:
1. Trains a **YOLOv8 detector** on a public, bounding-box-annotated dataset of everyday handheld or colored objects. The detected bounding box **replaces** the manual Sampling Zone and the background subtraction.
2. Runs an **improved color pipeline** on each detected box's ROI and reports the dominant and secondary colors, % share, RGB and HEX.
3. Tests the system on **student-captured unseen** images and videos, including re-shoots of the midterm failure objects, and compares the results against the midterm's 83%.

These are the "additional work and improvements" Option 1 requires: the dataset, the detector, ROI-based color analysis, white-balance and palette fixes, and a quantitative before/after.

**v2 UI reference (Figma):** [Color Identifier v2 – Camera-First UI](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1&t=rjSD9d3peG4xuLx6-1). It is the design source for the on-screen overlay in `inference.py` (C3) and the optional web demo screens Camera, Upload and Learn (C6). The documentation and video present it in a short "UI redesign" part owned by Dev D (D2, D4).

### 1.3 Rubric point mapping (100 pts)
| Part | Criterion | Instruction | Pts | Owner |
|---|---|---|---|---|
| 1 | Dataset Version Creation (preprocessing + augmentation, documented) | #3 | 20 | Dev A |
| 1 | Dataset Download & Structure Exploration (YOLOv8 folders, data.yaml, classes, splits, sample annotations) | #4 | 20 | Dev A |
| 2 | Model Training Using YOLOv8 Variant (justified variant, training demo, P/R/mAP50/speed, labeled graphs) | #5–#6 | 30 | Dev B |
| 2 | Testing the Trained Model on New Data (best.pt, student-captured media, confidences, errors, limitations) | #7 | 30 | Dev C |
| — | Gate deliverables: Short Documentation, ≤20-min YouTube video (Public/Unlisted), Python code (train + inference), all members named | #1, #8 | gate | Dev D |

### 1.4 Hard constraints
- **Variant:** YOLOv8 n/s/m/l/x. Plan: **YOLOv8s**; see B1 for the justification.
- **Epochs:** 20–50. Plan: **40**, with `patience=50` so early stopping cannot end the run below 20 epochs.
- **Dataset:** public, educational-use license, **bounding boxes**, **~300–5,000 images total** (counting augmented copies), exported in YOLOv8 format, with source, link and license credited.
- **Test media:** captured by the group and **disjoint** from the training data; `scripts/check_unseen_disjoint.py` must pass.
- **Video:** ≤ 20:00, on YouTube as Public or Unlisted. Long training and uploads may be fast-forwarded. Every member is identified on screen.
- **Deadline:** Dec 20, 2026, 11:59 PM. Internal target: video uploaded by **Dec 20, 8:00 PM**.

### 1.5 Compressed timeline (from Dec 18)
| When | Dev A | Dev B | Dev C | Dev D |
|---|---|---|---|---|
| Dec 18 AM | A1 | B1 | C1 | **D1 first** (scaffold, ~30 min) |
| Dec 18 PM | A2 → hand off export | B2 starts training (Colab, ~1 h) | C2 | D2 |
| Dec 18 night | A3 | B2 finishes | C3 (with `yolov8s.pt`) | — |
| Dec 19 | A4, A5 | B3, B4, B5 | C4 (capture), C5 | D3 (partial merge) |
| Dec 20 | record segment A | record segment B | C6 (opt.), record segment C | D3 final, D4, record intro/outro, edit, upload, D5 |

---

## 2. Developer Ownership

| Dev | Owns (create/edit freely) | Must NOT touch | Hands off |
|---|---|---|---|
| **Dev A: Dataset** | `docs/handoff/A.md` (append-only), `scripts/download_dataset.py`, `scripts/build_coco_subset.py`, `scripts/fix_data_yaml.py`, `scripts/dataset_stats.py`, `scripts/visualize_labels.py`, `notebooks/01_dataset_colab.ipynb`, `data/` (all), `datasets/` (local, gitignored), `results/dataset/`, `docs/sections/01_dataset.md`, `docs/video/segment_A_dataset.md` | `train.py`, `evaluate.py`, `inference.py`, `colorid/`, `weights/`, other `results/*`, other docs sections, CI, README, frozen midterm files | YOLOv8 export at `datasets/colorid-objects-v1/` (shared via Drive zip or Roboflow API), `data/data.yaml`, `data/DATASET_CARD.md`, class list → B and C |
| **Dev B: Training** | `docs/handoff/B.md` (append-only), `train.py`, `evaluate.py`, `scripts/plot_training_curves.py`, `scripts/collect_training_artifacts.py`, `notebooks/02_train_colab.ipynb`, `weights/best.pt`, `results/training/`, `results/metrics/`, `docs/sections/02_training.md`, `docs/video/segment_B_training.md` | `data/`, `datasets/` (read-only), `colorid/`, `inference.py`, `test_media/`, other docs sections, CI, README | `weights/best.pt`, `results/metrics/metrics_{val,test}.json` → C and D |
| **Dev C: Inference + Color + Testing** | `docs/handoff/C.md` (append-only), `colorid/` (all), `inference.py`, `scripts/color_regression.py`, `scripts/check_unseen_disjoint.py`, `scripts/score_unseen.py`, `notebooks/03_inference_colab.ipynb`, `test_media/`, `results/color/`, `results/unseen/`, `tests/test_color_pipeline.py`, `tests/test_inference_smoke.py`, `docs/sections/03_testing.md`, `docs/video/segment_C_testing.md`, optional `web_final.py` + `templates_final/` | `data/`, `train.py`, `evaluate.py`, `weights/` (read-only), frozen midterm files (read/import only), CI, README | `results/unseen/summary.json`, annotated outputs, failure gallery, limitations → D |
| **Dev D: Integration, Docs, Video, Repo** | `ai/` (all: `CLAUDE.md`, `PROMPTS.md`, `AI_NOTES.md`), root `CLAUDE.md` import stub, `README.md`, `.gitignore`, `.gitattributes`, `.githooks/`, `ruff.toml`, `requirements-final.txt`, `.github/` (all), `scripts/verify_contracts.py`, `tests/test_contracts.py`, `tests/test_ai_attribution.py`, `docs/FINAL_DOCUMENTATION.md` (+ `.pdf`/`.docx`), `docs/RUBRIC_SELF_CHECK.md`, `docs/video/STORYBOARD.md`, `docs/video/SCRIPT.md`, `docs/assets/`, `docs/handoff/D.md` (append-only), `docs/HANDOFF.md` (index + risk register), and creation of the `docs/PROGRESS.md` and `docs/handoff/` templates | Any other dev's code, data or results (read-only; D **copies/quotes** them into the final doc) | Merged `main`, final documentation, video script, YouTube link, tag `v2.0-final` |

Shared files:
- `docs/PROGRESS.md`: each dev edits **only their own rows**.
- **Handoff log, one file per dev:** `docs/handoff/A.md`, `B.md`, `C.md`, `D.md`. Each dev edits **only their own file**, and only by **appending a line at the bottom**; never edit, reorder or delete an existing line. Each entry: `YYYY-MM-DD HH:MM | from Dev X → Dev Y | request | status`, where X is the file's letter. To reply or change a status, the answering dev appends to *their own* file a line whose request starts `re: <date time> Dev <X>`; the latest reply gives the status. `docs/HANDOFF.md` is only the index (links, rules, risk register) and holds no entries; only Dev D edits it. Because no two devs write to the same handoff file, it cannot cause rebase conflicts. `verify_contracts.py` checks the format, the sender letter, time order and append-only (vs `origin/main`).
- `requirements-final.txt`: owned by Dev D. Other devs request dependencies through their own `docs/handoff/<X>.md`.

---

## 3. Repo Directory Structure

```
color-identifier-cv/
├── CLAUDE.md                          [D]  one-line stub: @ai/CLAUDE.md (so Claude Code auto-loads the plan)
├── ai/                                [D]  all AI/Claude instructions
│   ├── CLAUDE.md                      this work plan
│   ├── PROMPTS.md                     one-line terminal prompts
│   └── AI_NOTES.md                    AI-usage policy and notes
├── .githooks/commit-msg               [D]  rejects AI attribution lines
├── .gitattributes                     [D]  LF endings for hooks
├── ruff.toml                          [D]  lint config (excludes frozen midterm files)
├── README.md                          [D]  v2 overview, quick start, links (YouTube, Render, dataset)
├── .gitignore                         [D]  datasets/, runs/, *.mp4 > 25MB, .env, __pycache__/
├── requirements.txt                   [FROZEN midterm]
├── requirements-render.txt            [FROZEN midterm]
├── requirements-final.txt             [D]  ultralytics, opencv-python, numpy, scikit-learn, pandas, matplotlib, roboflow, imagehash, pytest, ruff
├── color.py                           [FROZEN midterm baseline desktop app]
├── web.py                             [FROZEN midterm baseline Flask app]
├── train.py                           [B]  YOLOv8 training entry point (rubric "training code")
├── evaluate.py                        [B]  val/test metrics → JSON
├── inference.py                       [C]  YOLOv8 + color pipeline (rubric "inference code")
├── web_final.py                       [C]  OPTIONAL v2 web demo
├── colorid/                           [C]
│   ├── __init__.py
│   ├── types.py                       ColorShare, ColorResult, Detection dataclasses
│   ├── color_pipeline.py              analyze_roi()  (refactored + improved midterm pipeline)
│   ├── white_balance.py               gray-world / white-patch WB
│   ├── palette.py                     load_palette(), nearest_color()
│   ├── smoothing.py                   EMASmoother (α = 0.25, per track id)
│   └── palettes/colors.csv            expanded named-color DB
├── scripts/
│   ├── download_dataset.py            [A]
│   ├── build_coco_subset.py           [A]  fallback dataset builder
│   ├── fix_data_yaml.py               [A]
│   ├── dataset_stats.py               [A]
│   ├── visualize_labels.py            [A]
│   ├── plot_training_curves.py        [B]
│   ├── collect_training_artifacts.py  [B]
│   ├── color_regression.py            [C]
│   ├── check_unseen_disjoint.py       [C]
│   ├── score_unseen.py                [C]
│   └── verify_contracts.py            [D]
├── notebooks/
│   ├── 01_dataset_colab.ipynb         [A]
│   ├── 02_train_colab.ipynb           [B]
│   └── 03_inference_colab.ipynb       [C]
├── data/                              [A]
│   ├── data.yaml                      committed, portable copy (path: .)
│   └── DATASET_CARD.md                source, link, license, classes, counts, version recipe
├── datasets/                          [A]  GITIGNORED
│   └── colorid-objects-v1/
│       ├── data.yaml                  runtime copy, absolute `path:` (written by fix_data_yaml.py)
│       ├── train/{images,labels}/
│       ├── valid/{images,labels}/
│       └── test/{images,labels}/
├── weights/
│   └── best.pt                        [B]  copied from runs/detect/train/weights/best.pt
├── runs/                              GITIGNORED (Ultralytics output)
├── test_media/unseen/                 [C]
│   ├── images/                        ≥ 30 student-captured photos
│   ├── videos/                        2–3 short clips (≤ 25 MB each, else Drive link)
│   └── manifest.csv                   ground truth for scoring
├── results/
│   ├── dataset/                       [A]
│   ├── training/                      [B]
│   ├── metrics/                       [B]
│   ├── color/                         [C]
│   └── unseen/                        [C]
├── tests/
│   ├── test_color_pipeline.py         [C]
│   ├── test_inference_smoke.py        [C]
│   └── test_contracts.py              [D]
├── docs/
│   ├── PROGRESS.md                    [shared: own rows only]
│   ├── HANDOFF.md                     [D]  index: links, rules, risk register (no entries)
│   ├── handoff/                       one append-only file per dev
│   │   ├── A.md                       [A]
│   │   ├── B.md                       [B]
│   │   ├── C.md                       [C]
│   │   └── D.md                       [D]
│   ├── sections/
│   │   ├── 01_dataset.md              [A]
│   │   ├── 02_training.md             [B]
│   │   └── 03_testing.md              [C]
│   ├── FINAL_DOCUMENTATION.md         [D]  (+ .pdf / .docx export)
│   ├── RUBRIC_SELF_CHECK.md           [D]
│   ├── assets/                        [D]  screenshots copied for the doc
│   └── video/
│       ├── STORYBOARD.md              [D]
│       ├── SCRIPT.md                  [D]
│       ├── segment_A_dataset.md       [A]
│       ├── segment_B_training.md      [B]
│       └── segment_C_testing.md       [C]
└── .github/
    ├── pull_request_template.md       [D]
    ├── scripts/check_ai_attribution.py [D] commit-msg / PR-body AI-attribution checker
    └── workflows/ci.yml               [D]  ruff + pytest + verify_contracts + ai-attribution (CPU only, no dataset, no training)
```

---

## 4. Shared Contracts / Interfaces (do NOT change without a handoff entry (`docs/handoff/<X>.md`) approved by Dev D)

### 4.1 Dataset
- Roboflow project/version name: `colorid-objects`, **version 1** → local folder `datasets/colorid-objects-v1/`.
- Split folder names: `train/`, `valid/`, `test/`, each with `images/` and `labels/`. This is Roboflow's YOLOv8 export layout.
- Labels: YOLO txt, `class x_center y_center width height`, all values normalized to 0–1.
- Split ratio target: 70 / 20 / 10. Total images, augmented copies included, between 300 and 5,000.
- **Runtime** `datasets/colorid-objects-v1/data.yaml`:
```yaml
path: /content/color-identifier-cv/datasets/colorid-objects-v1   # absolute; rewritten by scripts/fix_data_yaml.py
train: train/images
val: valid/images
test: test/images
nc: <int>
names: [<class_0>, <class_1>, ...]   # order is frozen after A2; class ids never change
```
- **Committed** `data/data.yaml`: identical except `path: .`. It is for documentation and the video. Training always uses the runtime copy.

### 4.2 Weights and run paths
- Training output: `runs/detect/train/` (always `project=runs/detect name=train exist_ok=True`).
- Best weights: `runs/detect/train/weights/best.pt` → copied to **`weights/best.pt`**, the only weights path other devs may use.
- Pre-training fallback for Dev C development: `yolov8s.pt` (COCO pretrained). It must **never** appear in the final results.

### 4.3 Python interfaces (`colorid/`)
```python
# colorid/types.py
from dataclasses import dataclass, field
from typing import Optional

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) absolute pixels, xyxy

@dataclass
class ColorShare:
    shade: str          # fine name from palettes/colors.csv, e.g. "Burnt Orange"
    family: str         # one of the 13 midterm simple names, e.g. "Orange"
    percent: float      # 0–100, share of ROI foreground pixels
    rgb: tuple[int, int, int]
    hex: str            # "#RRGGBB"

@dataclass
class ColorResult:
    dominant: ColorShare
    secondary: list[ColorShare] = field(default_factory=list)  # sorted by percent desc
    k_used: int = 0
    white_balance: str = "none"   # "none" | "grayworld" | "whitepatch"
    roi_pixels: int = 0

@dataclass
class Detection:
    class_id: int
    class_name: str
    conf: float                 # 0–1
    bbox: BBox
    track_id: Optional[int] = None
    color: Optional[ColorResult] = None
```
```python
# colorid/color_pipeline.py
def analyze_roi(frame: "np.ndarray", bbox: BBox | None = None, *,
                white_balance: str = "grayworld", k: int | str = "auto",
                min_share: float = 0.05) -> ColorResult: ...
# bbox=None → whole frame. Never raises on empty/tiny ROI → returns ColorResult with family "Unknown".

# colorid/palette.py
def load_palette(csv_path: str = "colorid/palettes/colors.csv") -> "Palette": ...
def nearest_color(lab: tuple[float, float, float], palette: "Palette") -> tuple[str, str]: ...  # (shade, family)

# colorid/smoothing.py
class EMASmoother:
    def __init__(self, alpha: float = 0.25): ...
    def update(self, key: int, result: ColorResult) -> ColorResult: ...

# inference.py
def load_model(weights: str = "weights/best.pt") -> "ultralytics.YOLO": ...
def detect(model, frame, conf: float = 0.25, iou: float = 0.5, track: bool = False) -> list[Detection]: ...
def annotate(frame, detections: list[Detection]) -> "np.ndarray": ...  # label: "<class> 0.87 · Orange 62%" (Figma, see C3)
```

### 4.4 CLI contracts
```bash
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0
python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split val   # and --split test
python inference.py --weights weights/best.pt --source <image|dir|video|0> --conf 0.25 --save-dir results/unseen [--csv] [--show] [--track]
```

### 4.5 File schemas
- `colorid/palettes/colors.csv`: `name,family,r,g,b,hex,source`. `family` must be one of the 13 midterm simple names, read from `color.py`.
- `results/dataset/stats.json`: `{"dataset":"colorid-objects-v1","source_url":str,"license":str,"classes":[...],"splits":{"train":{"images":int,"instances":int},"valid":{...},"test":{...}},"instances_per_class":{cls:int},"bbox_area_pct":{"p10":f,"p50":f,"p90":f},"label_errors":int}`
- `results/metrics/metrics_{val,test}.json`: `{"model":"yolov8s","weights":"weights/best.pt","split":"val","epochs":int,"imgsz":int,"batch":int,"device":str,"precision":f,"recall":f,"mAP50":f,"mAP50_95":f,"per_class":{cls:{"P":f,"R":f,"mAP50":f,"mAP50_95":f}},"speed_ms":{"preprocess":f,"inference":f,"postprocess":f}}`
- `test_media/unseen/manifest.csv`: `file,media_type,lighting,expected_class,expected_color_family,is_midterm_failure_case,notes`. `lighting` ∈ {daylight, warm_indoor, dim, mixed}.
- `results/unseen/predictions.csv`: `file,frame,det_id,track_id,class_name,conf,x1,y1,x2,y2,dominant_family,dominant_shade,dominant_pct,dominant_hex,secondary,wb`. `secondary` holds `Family:pct;Family:pct`.
- `results/unseen/summary.json`: `{"weights":"weights/best.pt","n_images":int,"n_videos":int,"n_gt_objects":int,"det_recall":f,"false_positives":int,"mean_conf":f,"color_top1_acc":f,"color_top2_acc":f,"midterm_baseline_acc":0.83,"cpu_ms_per_frame":f,"device":str}`
- `results/color/regression.csv`: `case,expected_family,midterm_family,midterm_pct,v2_family,v2_pct,fixed`

### 4.6 Output filenames (exact)
- `results/dataset/`: `stats.json`, `class_distribution.png`, `bbox_size_hist.png`, `samples_train.png`, `samples_valid.png`, `samples_test.png`, `tree.txt`
- `results/training/`: `results.png`, `results.csv`, `args.yaml`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, `PR_curve.png`, `P_curve.png`, `R_curve.png`, `F1_curve.png`, `labels.jpg`, `val_batch0_labels.jpg`, `val_batch0_pred.jpg`, `curves_labeled.png`, `train_console.txt`
- `results/metrics/`: `metrics_val.json`, `metrics_test.json`, `val_console.txt`, `test_console.txt`
- `results/color/`: `regression.csv`, `before_after.png`
- `results/unseen/`: `annotated/` (images + videos), `predictions.csv`, `summary.json`, `failure_gallery.png`, `confidence_hist.png`

---

## 5. Work Streams & Numbered Steps

### Dev A: Dataset (Part 1, 40 pts)

#### A1: Dataset selection + license check
- **Goal:** Pick one public bounding-box dataset of everyday colored objects that fits the colorblind use case and the 300–5,000 image limit, and record its source and license.
- **Selection procedure (≤ 45 min):**
  1. Search Roboflow Universe for terms such as "household objects", "everyday objects", "bottles cups", "grocery products", "packaged products", "clothing detection". Score up to 3 candidates on: bbox annotations (yes/no), image count, license (CC BY 4.0 / public domain / MIT preferred), class relevance (handheld objects whose color a user would ask about), and label quality from spot-checking 20 images.
  2. **Fallback (guaranteed to exist):** a **COCO-2017 subset** with the classes `bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear` and about 1,500 images, built with `scripts/build_coco_subset.py` (FiftyOne zoo → YOLO export). Annotations are CC BY 4.0; images follow the Flickr terms of use. Credit the dataset as "COCO 2017, cocodataset.org".
  3. Option 1 note: the midterm had no labeled dataset, so this dataset is the first one. Dev D raises this with the instructor and adds the dataset to the class Google Sheet (see the D1 risk register).
- **Files:** `data/DATASET_CARD.md` (candidates table, the choice and why, name, URL, license, classes, raw counts, bbox confirmation), `scripts/build_coco_subset.py` (only if the fallback is chosen).
- **Commands:**
```bash
python scripts/build_coco_subset.py --classes bottle cup book "cell phone" backpack handbag umbrella "teddy bear" --max-samples 1500 --out datasets/coco-subset-raw   # fallback only, run in Colab
```
- **DoD:** ☐ chosen dataset has bboxes ☐ 300 ≤ images ≤ 5,000 after planned augmentation ☐ license allows educational use and is quoted ☐ final class list written (frozen after A2) ☐ DATASET_CARD.md committed
- **Feeds into:** A2; B1 (class count and image size); C4 (what objects to photograph)
- **Rubric:** Instr #3 (part of the 20 pts: dataset choice and justification), the documentation's credit requirement

#### A2: Create dataset version (preprocess + augment) + YOLOv8 export
- **Goal:** Build `colorid-objects` **v1** in Roboflow (fork, or upload the COCO subset) with documented preprocessing and augmentation, then export it in YOLOv8 format.
- **Preprocessing:** auto-orient; resize to 640×640 (fit/letterbox, so color is not distorted by stretching); filter or remap classes to the frozen list; drop images without annotations and boxes smaller than 0.5% of the image; split 70/20/10.
- **Augmentation (train only, ×2 outputs).** Each choice ties to a midterm failure:
  - brightness ±25% and exposure ±15%: warm and dim rooms (failure 1, failure 2)
  - hue ±15° and saturation ±25%: the **detector** should find objects whatever their color, since color naming is the pipeline's job (failures 1 and 4)
  - blur ≤ 1.5 px and noise ≤ 2%: webcam softness and sensor noise
  - horizontal flip and rotation ±10°: handheld poses
  - In the docs, state that augmentation affects **detector training only**. The color pipeline always reads the original, un-augmented pixels.
- **Files:** `scripts/download_dataset.py` (Roboflow API with `ROBOFLOW_API_KEY`), `scripts/fix_data_yaml.py`, `notebooks/01_dataset_colab.ipynb`, `data/data.yaml`, an appended "Version recipe" section in `data/DATASET_CARD.md`, Roboflow screenshots in `results/dataset/roboflow_*.png`
- **Commands:**
```bash
python scripts/download_dataset.py --workspace <ws> --project colorid-objects --version 1 --format yolov8 --out datasets/colorid-objects-v1
python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1   # writes absolute path:, also writes data/data.yaml with path: .
```
- **DoD:** ☐ `datasets/colorid-objects-v1/{train,valid,test}/{images,labels}` exist ☐ data.yaml has the correct `nc`/`names` ☐ total images within 300–5,000 ☐ preprocessing and augmentation table written with a reason per row ☐ Roboflow version screenshots saved ☐ dataset zip on the team Drive, link in `docs/handoff/A.md`
- **Feeds into:** A3, A4, **B2 (hard blocker)**, C4 (disjointness check)
- **Rubric:** Instr #3 (20 pts core), Instr #4 (download/export)

#### A3: Structure exploration + dataset statistics
- **Goal:** Verify the labels and produce the numbers and plots that explain the dataset.
- **Files:** `scripts/dataset_stats.py`, `results/dataset/stats.json`, `class_distribution.png`, `bbox_size_hist.png`, `tree.txt`
- **Commands:**
```bash
python scripts/dataset_stats.py --dataset datasets/colorid-objects-v1 --out results/dataset
```
- **DoD:** ☐ per-split image and instance counts ☐ per-class instance bar chart with a title, axis labels and counts ☐ bbox-size histogram ☐ `label_errors == 0`, or the bad files are listed and fixed ☐ `tree.txt` shows the folder layout (≤ 3 files per folder)
- **Feeds into:** A5, D3; B5 (class imbalance discussion)
- **Rubric:** Instr #4 (20 pts: structure, splits, class names)

#### A4: Representative images + annotations
- **Goal:** Show ground-truth boxes on sample images from every split, with class names.
- **Files:** `scripts/visualize_labels.py`, `results/dataset/samples_{train,valid,test}.png` (3×3 grid each, every class shown at least once)
- **Commands:**
```bash
python scripts/visualize_labels.py --dataset datasets/colorid-objects-v1 --split train valid test --grid 3 --seed 0 --out results/dataset
```
- **DoD:** ☐ 3 grids readable at 1080p ☐ boxes match objects on spot-check ☐ one augmented train image shown next to its source (if Roboflow exposes it)
- **Feeds into:** A5, D4 (video B-roll)
- **Rubric:** Instr #4 ("show representative images and annotations")

#### A5: Dataset documentation section + video segment notes
- **Goal:** Write the Part 1 content that Dev D will paste into the final document and that Dev A will narrate.
- **Files:** `docs/sections/01_dataset.md` covering: source and credit, why this dataset, the v1 version recipe, a preprocessing/augmentation table with reasons, the YOLOv8 folder tree, a line-by-line data.yaml explanation, split counts, class distribution, sample grids, and **what is new vs the midterm**. Also `docs/video/segment_A_dataset.md` (about 4.5 min: shot list with screen actions in Roboflow, Colab and the file tree, plus talking points).
- **Commands:** none (writing); `python scripts/verify_contracts.py --stream A`
- **DoD:** ☐ every number traces to `results/dataset/stats.json` ☐ all images referenced by relative path ☐ segment script ≤ 4:30 when read aloud ☐ contracts check passes for stream A
- **Feeds into:** D3, D4
- **Rubric:** Instr #3 + #4 explanation quality (the jump from 15 to 20 pts)

---

### Dev B: Training & Evaluation (Part 2a, 30 pts)

#### B1: Variant selection + `train.py` + smoke test
- **Goal:** Justify **YOLOv8s** and write a clean, documented training script.
- **Justification to record:** v8n (3.2M params, fastest, weakest on small objects), **v8s (11.2M params, about +7 mAP over n on COCO, trains comfortably on a T4 in about 1 h for 40 epochs on ≤5k images, and stays CPU-viable for the real-time webcam use case)**, v8m+ (too slow for live webcam on student laptops and risky in the Colab time budget). C5 measures CPU latency to confirm the real-time claim.
- **Files:** `train.py` (argparse; wraps `YOLO(model).train(...)` with `project=runs/detect name=train exist_ok=True seed=0 plots=True`; prints and saves the config), `notebooks/02_train_colab.ipynb` (clone, install, mount Drive, unzip dataset, fix yaml, train, copy artifacts to Drive)
- **Commands:**
```bash
pip install -r requirements-final.txt
python train.py --data coco8.yaml --model yolov8s.pt --epochs 1 --imgsz 320 --batch 8   # smoke test, no team dataset needed
```
- **DoD:** ☐ smoke test finishes and writes `runs/detect/train/weights/best.pt` ☐ `python train.py --help` documents every argument ☐ variant comparison table drafted in `docs/sections/02_training.md`
- **Feeds into:** B2
- **Rubric:** Instr #5 (variant selection and justification), the deliverable "training code"

#### B2: Full training run (Colab GPU)
- **Requires:** A2 (dataset export + data.yaml), B1
- **Goal:** Train YOLOv8s for 40 epochs and keep every artifact.
- **Commands (Colab cells):**
```bash
!git clone https://github.com/jerlynmaki/color-identifier-cv.git && cd color-identifier-cv && pip install -r requirements-final.txt
!python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1
!python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0 2>&1 | tee results/training/train_console.txt
# equivalent CLI shown in the video:
!yolo detect train data=datasets/colorid-objects-v1/data.yaml model=yolov8s.pt epochs=40 imgsz=640 batch=16 patience=50 seed=0 project=runs/detect name=train exist_ok=True
!mkdir -p weights && cp runs/detect/train/weights/best.pt weights/best.pt
```
- **DoD:** ☐ 40 epochs completed (or any deviation from 20–50 explained in the docs) ☐ `weights/best.pt` committed ☐ `runs/detect/train/` zipped to Drive ☐ screen-recorded clip of the start and the end of training (for the video, fast-forwarded) ☐ `train_console.txt` saved
- **Feeds into:** B3, B4, **C5 (hard blocker)**
- **Rubric:** Instr #5 (20–50 epochs, training command and config shown)

#### B3: Validation + metrics export
- **Goal:** Get precision, recall, mAP50, mAP50-95 and speed on the val **and** test splits, saved both as machine-readable files and as screenshots.
- **Files:** `evaluate.py` (runs `model.val(split=...)` and writes the metrics JSON per §4.5, including per-class rows and `speed_ms`), `results/metrics/metrics_val.json`, `metrics_test.json`, `val_console.txt`, `test_console.txt`, plus screenshots of the console table showing the Box(P) R mAP50 mAP50-95 columns and the "Speed: … inference" line, saved to `results/metrics/*_console.png`
- **Commands:**
```bash
!python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split val  2>&1 | tee results/metrics/val_console.txt
!python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split test 2>&1 | tee results/metrics/test_console.txt
!yolo detect val model=weights/best.pt data=datasets/colorid-objects-v1/data.yaml split=test   # CLI version for the video
```
- **DoD:** ☐ both JSONs match the schema ☐ console screenshots readable ☐ GPU type recorded in `device`
- **Feeds into:** B5, C5 (detector baseline), D3
- **Rubric:** Instr #6 (P, R, mAP50, inference speed, readable screenshots)

#### B4: Training graphs (properly labeled)
- **Goal:** Collect the Ultralytics plots and add a re-plotted, fully labeled curve figure.
- **Files:** `scripts/collect_training_artifacts.py` (copies the §4.6 files from `runs/detect/train/` to `results/training/`), `scripts/plot_training_curves.py` (reads `results.csv` and writes `curves_labeled.png`: a 2×3 panel of train/val box_loss, cls_loss, dfl_loss, precision, recall, mAP50/mAP50-95 vs epoch, with titles, axis labels, legend and the best epoch marked)
- **Commands:**
```bash
python scripts/collect_training_artifacts.py --run runs/detect/train --out results/training
python scripts/plot_training_curves.py --csv results/training/results.csv --out results/training/curves_labeled.png
```
- **DoD:** ☐ every §4.6 training file present ☐ `curves_labeled.png` has a title, axis labels and legend on every panel ☐ normalized confusion matrix present
- **Feeds into:** B5, D3, D4
- **Rubric:** Instr #6 ("properly labeled training/validation graphs")

#### B5: Training documentation section + video segment notes
- **Goal:** Write an interpretation that earns full marks, not just the numbers.
- **Files:** `docs/sections/02_training.md`. It covers: variant table and choice; environment (GPU, ultralytics version); the exact command and key hyperparameters (epochs, imgsz, batch, optimizer=auto, lr0, patience, seed, built-in HSV/mosaic aug); a metrics table (val and test); **interpretation** (what P vs R means for a colorblind user, where loss curves plateau, over/underfitting signs, weakest classes from the confusion matrix and why, mAP50 vs mAP50-95 gap = localization tightness); inference speed (ms/img on GPU, and the implied FPS). Also `docs/video/segment_B_training.md` (about 5 min).
- **Commands:** `python scripts/verify_contracts.py --stream B`
- **DoD:** ☐ every number from `results/metrics/*.json` ☐ each graph has a 1–2 sentence interpretation ☐ segment ≤ 5:00
- **Feeds into:** D3, D4
- **Rubric:** Instr #6 (30 pts: "accurately explained")

---

### Dev C: Color Pipeline, Inference & Unseen Testing (Part 2b, 30 pts + Option 1 improvements)

#### C1: Refactor the midterm pipeline into `colorid/` (no behavior change)
- **Goal:** Move the color logic out of `color.py` into importable modules behind the §4.3 contract, keeping the midterm behavior so it can serve as the baseline. `color.py` itself stays untouched.
- **Files:** `colorid/__init__.py`, `types.py`, `color_pipeline.py` (`analyze_roi` with `white_balance="none", k=<midterm K>` reproducing the midterm), `palette.py`, `smoothing.py`, `palettes/colors.csv` (seeded with the midterm's 77 shades → 13 families), `tests/test_color_pipeline.py` (synthetic solid and two-tone patches, an empty ROI, a tiny ROI)
- **Commands:**
```bash
pytest -q tests/test_color_pipeline.py
```
- **DoD:** ☐ `analyze_roi` matches the §4.3 signature ☐ on synthetic patches its names equal the midterm's ☐ never raises on bad ROIs ☐ tests pass
- **Feeds into:** C2, C3
- **Rubric:** supports Instr #7 and the Option 1 "additional work" requirement

#### C2: Color improvements targeting the midterm failures + regression benchmark
- **Goal:** Fix failures 1–5 measurably and keep a before/after table.
- **Changes:**
  - gray-world / white-patch white balance on the ROI, default `grayworld` (failure 1)
  - chroma-aware dark handling: if L* is low but chroma C* is above a threshold, keep the hue family instead of Black (failure 2)
  - aggregate shares **by family** before ranking, so shaded folds merge (failure 3)
  - specular and low-saturation masking plus an inner-crop margin (10% of the box) to reduce background bleed through transparent objects (failure 4)
  - expanded palette: add a vetted subset of CSS/XKCD names, each mapped to a midterm family, with `source` filled in
  - adaptive K ∈ {2..5} by silhouette score
  - `min_share` 8% → 5% (failure 5)
- **Files:** `colorid/white_balance.py`, `colorid/color_pipeline.py`, `colorid/palettes/colors.csv`, `scripts/color_regression.py`, `results/color/regression.csv`, `results/color/before_after.png`, `test_media/unseen/regression/` (re-shoots of the midterm failure objects, or the midterm screenshots if those objects are unavailable)
- **Commands:**
```bash
python scripts/color_regression.py --cases test_media/unseen/regression --out results/color
pytest -q tests/test_color_pipeline.py
```
- **DoD:** ☐ regression.csv lists every midterm failure case with midterm vs v2 results ☐ the number of fixed cases is reported honestly, unfixed ones included ☐ tests still pass
- **Feeds into:** C3, C5, D3 (the improvements table)
- **Rubric:** Option 1 "clearly demonstrate additional work and improvements"; Instr #7 limitations material

#### C3: `inference.py`: YOLOv8 + color integration
- **Goal:** One script that detects objects, runs `analyze_roi` per box, annotates the output and logs CSV/JSON, for images, folders, videos and the webcam.
- **Behavior:** `--source 0 --show --track` gives a live webcam view where the detector replaces the Sampling Zone. Per-track `EMASmoother(α=0.25)` keeps names stable. Labels read `"<class> <conf> · <Family> <pct>%"` (e.g., `box 0.91 · Orange 62%`) with a HEX swatch. There is a side panel of top-3 colors for the most confident box, and an FPS counter.
- **UI (Figma, §1.2):** match the Figma on-screen labels and layout: label text and placement as above, **yellow** bounding boxes, and the toolbar. Where the Figma and OpenCV drawing differ, keep the Figma's layout and colors and note the difference in `docs/sections/03_testing.md`. It writes `predictions.csv` per §4.5. **Fallback:** use `--weights yolov8s.pt` until `weights/best.pt` exists.
- **Files:** `inference.py`, `notebooks/03_inference_colab.ipynb`, `tests/test_inference_smoke.py` (runs on a bundled sample image with `yolov8n.pt`; skips if offline)
- **Commands:**
```bash
python inference.py --weights yolov8s.pt --source test_media/unseen/images --conf 0.25 --save-dir results/unseen/_dev --csv   # dev fallback
python inference.py --weights weights/best.pt --source 0 --show --track                                                     # live demo (laptop)
pytest -q tests/test_inference_smoke.py
```
- **DoD:** ☐ image, folder, video and webcam modes work ☐ CSV matches the schema ☐ annotated frames readable ☐ `--help` complete ☐ a missing weights file gives a clear error message ☐ overlay matches the Figma (label format, yellow boxes, toolbar)
- **Feeds into:** C5, D4 (live demo shot)
- **Rubric:** Instr #7; the deliverable "inference/application code"

#### C4: Capture the unseen test set + disjointness check
- **Goal:** Group-captured media that never appears in training, labeled in `manifest.csv`.
- **Capture plan (humans do this; Claude writes the template and the checker):** ≥ 30 photos and 2–3 videos of 10–30 s each, covering every class at least 3 times; lighting spread over daylight, warm indoor and dim; include **all midterm failure objects** (orange vitamin box, dark blue item, navy logo shirt, glass bottle), plus negatives (scenes with no target class) and multi-object scenes.
- **Files:** `test_media/unseen/manifest.csv` (filled), `scripts/check_unseen_disjoint.py` (perceptual hash vs every image in `datasets/colorid-objects-v1/*/images`; fails if Hamming distance ≤ 5)
- **Commands:**
```bash
python scripts/check_unseen_disjoint.py --unseen test_media/unseen --dataset datasets/colorid-objects-v1
```
- **DoD:** ☐ ≥ 30 images and ≥ 2 videos ☐ manifest has every column filled ☐ disjointness check passes, output saved to `results/unseen/disjoint_check.txt` ☐ capture device(s) noted
- **Feeds into:** C5
- **Rubric:** Instr #7 ("new images or videos captured by the student/group … separate from training")

#### C5: Run unseen testing + error analysis + limitations
- **Requires:** B2 (`weights/best.pt`), C3, C4
- **Goal:** Final testing with best.pt, with numbers, confidences, misses, false positives and limitations.
- **Files:** `scripts/score_unseen.py` (matches predictions to the manifest and writes `summary.json`, `confidence_hist.png`, `failure_gallery.png`), all of `results/unseen/`, `docs/sections/03_testing.md`, `docs/video/segment_C_testing.md` (about 6 min, including a live webcam demo)
- **Commands:**
```bash
python inference.py --weights weights/best.pt --source test_media/unseen/images --conf 0.25 --save-dir results/unseen --csv
python inference.py --weights weights/best.pt --source test_media/unseen/videos --conf 0.25 --save-dir results/unseen --csv --track
python scripts/score_unseen.py --pred results/unseen/predictions.csv --manifest test_media/unseen/manifest.csv --out results/unseen
```
- **Section must cover:** a per-image table (detected class, confidence, color result vs expected); detection recall on unseen data; false positives; mean confidence and its spread; **every** wrong or missed detection with a likely cause (occlusion, small object, out-of-distribution class, motion blur, low light); color top-1/top-2 accuracy vs the midterm's 83%; CPU ms/frame for the real-time claim; limitations (closed class set, color depends on illumination, transparent and reflective objects, no ground-truth colorimeter); future work.
- **DoD:** ☐ uses **weights/best.pt**, not yolov8s.pt ☐ summary.json matches the schema ☐ ≥ 3 failures explained with images ☐ comparison with the midterm stated with numbers
- **Feeds into:** D3, D4
- **Rubric:** Instr #7 (30 pts)

#### C6 (OPTIONAL, only if C5 is done by Dec 20 noon): v2 web demo
- **Goal:** `web_final.py` (Flask) for local runs or the video, built from the Figma screens (§1.2): **Camera** (live view with the C3 overlay), **Upload** (image upload → annotated result + color table) and **Learn** (how the detector and color naming work). Still optional: start only after C5 is done, and never let it delay a graded step. If time is short, Upload alone is enough. Do **not** redeploy over the midterm Render service. The free Render tier may run out of memory with torch; record that in the README instead.
- **Files:** `web_final.py`, `templates_final/`
- **Commands:** `python web_final.py --weights weights/best.pt --port 5000`
- **DoD:** ☐ runs locally ☐ screens follow the Figma (Camera, Upload, Learn, or the subset built) ☐ shown for ≤ 30 s in the video
- **Feeds into:** D4
- **Rubric:** bonus polish for Instr #7 and "improvements"

---

### Dev D: Integration, Repo, Documentation, Video

#### D1: Repo scaffold, CI, contracts checker (BLOCKS EVERYONE; do first)
- **Goal:** Create the §3 tree (empty files with docstring headers), `.gitignore`, `requirements-final.txt`, the PR template, CI, the `PROGRESS.md` and `HANDOFF.md` templates, the contract checker, and the four dev branches.
- **Also (AI-free repo):** move all AI instructions into `ai/` (`ai/CLAUDE.md`, `ai/PROMPTS.md`, `ai/AI_NOTES.md`) with a one-line root `CLAUDE.md` import; add `.githooks/commit-msg` + `.github/scripts/check_ai_attribution.py` and a CI job that rejects AI attribution lines in commit messages and PR bodies; no existing commit may carry such a line.
- **Files:** `ai/CLAUDE.md`, `ai/PROMPTS.md`, `ai/AI_NOTES.md`, `CLAUDE.md` (stub), `.gitignore`, `.gitattributes`, `.githooks/commit-msg`, `ruff.toml`, `requirements-final.txt`, `.github/pull_request_template.md`, `.github/scripts/check_ai_attribution.py`, `tests/test_ai_attribution.py`, `.github/workflows/ci.yml` (Python 3.11, `pip install -r requirements-final.txt`, `ruff check .`, `pytest -q`, `verify_contracts.py --stream all`, AI-attribution check), `scripts/verify_contracts.py` (checks §4 paths, JSON/CSV schemas and the data.yaml keys; `--stream A|B|C|D|all`; missing-but-not-yet-due artifacts count as WARN, not FAIL), `tests/test_contracts.py`, `docs/PROGRESS.md` (one row per step), `docs/HANDOFF.md` (with a risk register: *confirm with the instructor that Option 1 + a newly added public dataset is acceptable; add the dataset to the class Google Sheet*), `README.md` v2 skeleton
- **Commands:**
```bash
git switch -c dev-d/docs
git config core.hooksPath .githooks          # every dev runs this once per clone
python .github/scripts/check_ai_attribution.py --range origin/main..HEAD
python scripts/verify_contracts.py --stream all
for b in dev-a/dataset dev-b/training dev-c/inference; do git branch $b main && git push -u origin $b; done
```
- **DoD:** ☐ tree matches §3 ☐ CI green on main ☐ `verify_contracts.py` runs with WARN-only output ☐ branches pushed ☐ frozen files unchanged (`git diff --stat main -- color.py web.py requirements.txt requirements-render.txt` is empty) ☐ AI instructions only under `ai/` (plus the root import stub) ☐ commit-msg hook rejects an AI `Co-authored-by` line ☐ no commit in history carries AI attribution
- **Feeds into:** A1, B1, C1, D2
- **Rubric:** gate (Python code quality: "clean and well-documented")

#### D2: Documentation skeleton + video storyboard
- **Goal:** The shell of the final report and a minute-by-minute storyboard that respects the 20-minute limit.
- **Files:** `docs/FINAL_DOCUMENTATION.md` sections:
  1. Title, course, **all members and roles**
  2. Midterm recap and Option 1 rationale
  3. Midterm → final improvements table
     - 3.1 **UI redesign** (← D): the Figma link, before (midterm Sampling Zone UI) vs after (Figma camera-first UI) screenshots, and what changed for a colorblind user
  4. Dataset (← A)
  5. Model and training (← B)
  6. Evaluation metrics (← B)
  7. Unseen testing (← C)
  8. Limitations and future work (← C)
  9. Code listing and how to run
  10. References and dataset credit

  Plus `docs/video/STORYBOARD.md`:

  | Time | Segment | Owner |
  |---|---|---|
  | 0:00–1:30 | intro, members on camera/slide, midterm recap + failures | D |
  | 1:30–6:00 | dataset version, Roboflow, YOLOv8 export, folder tree, data.yaml, samples | A |
  | 6:00–11:00 | variant choice, train command, fast-forwarded training, metrics, graphs | B |
  | 11:00–17:30 | inference.py walkthrough, unseen images/videos, confidences, failures, live webcam, before/after color fixes | C |
  | 17:30–18:00 | UI redesign: midterm UI vs the Figma camera-first UI (Figma frames + live overlay) | D |
  | 18:00–19:00 | limitations, conclusion | C/D |
  | 19:00–19:30 | buffer | — |
- **Commands:** none
- **DoD:** ☐ every section has a placeholder that names its source file ☐ storyboard total ≤ 19:30 ☐ members listed (fill the `[name]` placeholders) ☐ "UI redesign" subsection (3.1) and storyboard beat (17:30–18:00) present, owner Dev D
- **Feeds into:** D3, D4; segment notes A5, B5, C5
- **Rubric:** gate (Short Documentation, Video, member identification)

#### D3: Merge streams + assemble the final documentation
- **Requires:** A5, B5, C5 (merge each as it lands; final assembly needs all three)
- **Goal:** Merge PRs in order (§7), copy section content and figures into `FINAL_DOCUMENTATION.md`, and export it.
- **Files:** `docs/FINAL_DOCUMENTATION.md`, `docs/FINAL_DOCUMENTATION.pdf` (or `.docx`), `docs/assets/`, `README.md` (quick start, results table, links)
- **Commands:**
```bash
python scripts/verify_contracts.py --stream all
pytest -q
pandoc docs/FINAL_DOCUMENTATION.md -o docs/FINAL_DOCUMENTATION.pdf --resource-path=docs:. --pdf-engine=xelatex   # or -o .docx if no LaTeX
```
- **DoD:** ☐ zero FAIL in `verify_contracts` ☐ every metric in the doc equals its JSON source ☐ the doc is concise (aim ≤ 12 pages including figures) ☐ dataset credit with name, link and license ☐ PDF renders with readable figures
- **Feeds into:** D4, D5
- **Rubric:** Short Documentation deliverable; supports the explanation quality of every rubric row

#### D4: Full video script + recording/upload checklist
- **Goal:** Merge the segment notes into one timed script and run the recording.
- **Files:** `docs/video/SCRIPT.md` (time code | speaker | screen | narration | rubric item hit), with an upload checklist: ≤ 20:00, YouTube **Unlisted** or Public, title "CSC 126 Final – YOLOv8 Object Color Identifier – <group>", description with the repo and dataset links, check access from a logged-out browser, paste the link into the class Google Sheet. The script includes the **UI redesign** beat (17:30–18:00, Dev D): Figma frames side by side with the midterm UI and the live C3 overlay.
- **Commands:** none (humans record). Optional: `ffprobe -v error -show_entries format=duration -of csv=p=0 final.mp4` to confirm the length.
- **DoD:** ☐ script total ≤ 19:30 ☐ UI redesign beat scripted ☐ every rubric row hit at a stated time code ☐ fast-forwarded parts labeled on screen ☐ upload done, link tested logged-out
- **Feeds into:** D5
- **Rubric:** Video deliverable; on-screen demonstration for all 100 pts

#### D5: Rubric self-check + release
- **Goal:** Grade the project against the rubric, fix gaps, and tag the release.
- **Files:** `docs/RUBRIC_SELF_CHECK.md` (each rubric row → evidence: doc section, video time code, file path → self-score → gap and fix), `README.md` (YouTube link, final metrics)
- **Commands:**
```bash
python scripts/verify_contracts.py --stream all && pytest -q
git tag -a v2.0-final -m "CSC 126 final submission" && git push origin v2.0-final
```
- **DoD:** ☐ every row has self-score evidence ☐ no row below the top band without a written reason ☐ tag pushed ☐ Google Sheet updated before Dec 20, 11:59 PM
- **Feeds into:** submission
- **Rubric:** protects all 100 pts

---

## 6. Dependency Graph

```
D1 ──┬──> A1 ──> A2 ──┬──> A3 ──> A4 ──> A5 ─────────────────────┐
     │                ├──────────────> B2 ──> B3 ──> B4 ──> B5 ───┤
     ├──> B1 ─────────┘                 │                         │
     ├──> C1 ──> C2 ──> C3 ─────────────┤                         │
     │                  A2 ──> C4 ──────┴──> C5 ──(opt)──> C6     │
     │                                   └───────────────────────>┤
     └──> D2 ───────────────────────────────────────────────────> D3 ──> D4 ──> D5
```

| Step | Hard requires | Soft (can stub) |
|---|---|---|
| A1, B1, C1, D2 | D1 | — |
| A2 | A1 | — |
| A3, A4 | A2 | — |
| A5 | A3, A4 | — |
| B2 | **A2**, B1 | — |
| B3, B4 | B2 | — |
| B5 | B3, B4 | A3 (class imbalance) |
| C2 | C1 | regression photos (C4 may supply them) |
| C3 | C1 | B2 (use `yolov8s.pt` until then) |
| C4 | A2 (for the disjoint check) | — |
| C5 | **B2**, C3, C4 | C2 |
| C6 | C5 | — |
| D3 | A5, B5, C5 | — |
| D4 | D2, D3 | — |
| D5 | D3, D4 | — |

Critical path: **D1 → A1 → A2 → B2 → C5 → D3 → D4 → D5.** Any slip on A2 or B2 delays everything after it.

---

## 7. Branching / PR Workflow

- `main` is always runnable, and only Dev D merges into it.
- Branches: `dev-a/dataset`, `dev-b/training`, `dev-c/inference`, `dev-d/docs`. Rebase on `origin/main` before each push. Open one PR per completed step or pair of steps (small PRs).
- **Merge order:** D1 → (A1, A2) → C1/C2 → B1/B2 (with `weights/best.pt`) → A3–A5 → B3–B5 → C3–C5 → C6 → D3 → D4 → D5.
- Conflicts: only `PROGRESS.md` rows can still conflict; resolve by keeping both sides. Handoff entries cannot conflict, because each dev appends only to their own `docs/handoff/<X>.md`.
- One-time migration (the split of `docs/HANDOFF.md`): if your branch still appended to the old `docs/HANDOFF.md`, take `main`'s version of that file during the rebase (`git checkout --ours docs/HANDOFF.md` while rebasing), then check your entries are in `docs/handoff/<X>.md` and append any that are missing.
- Commit message: `[Dev X][Step N] <imperative summary>`.
- **PR checklist** (`.github/pull_request_template.md`):
  - [ ] Step ID(s): …
  - [ ] Only files owned by my stream changed (`git diff --name-only origin/main`)
  - [ ] Frozen midterm files untouched
  - [ ] `ruff check .` and `pytest -q` pass
  - [ ] `python scripts/verify_contracts.py --stream <X>` has no FAIL
  - [ ] DoD items ticked in `docs/PROGRESS.md`
  - [ ] No secrets, no `datasets/`/`runs/`, no media over 25 MB
  - [ ] No AI attribution lines in commit messages or this PR body
  - [ ] Numbers in docs trace to `results/` files

---

## 8. Definition of Done per Stream

- **Stream A (Part 1, 40 pts):** dataset v1 with documented preprocessing and augmentation (reasons tied to the midterm failures); YOLOv8 export; data.yaml explained line by line; split and class stats; sample annotation grids; source and license credited; 4.5-min video segment. Both Part 1 rows reach the 20-pt band ("thoroughly explained each component").
- **Stream B (Part 2a, 30 pts):** YOLOv8s justified against n/m; 40 epochs in range; training command and config shown; P, R, mAP50, mAP50-95 and speed on val and test with readable screenshots; complete, labeled graphs, each interpreted; `weights/best.pt` committed.
- **Stream C (Part 2b, 30 pts):** best.pt tested on ≥ 30 disjoint group-captured images and ≥ 2 videos; annotated outputs with class, confidence and color; every error and miss explained; limitations; measured before/after against the midterm's 83%; clean `inference.py`.
- **Stream D (gates):** final documentation PDF with all members named; ≤ 20-min YouTube video (Unlisted/Public) linked in the Google Sheet; README; CI green; rubric self-check; tag `v2.0-final`.

---

## 9. Rubric Coverage Map

| Rubric item | Pts | Owner | Steps | Evidence |
|---|---|---|---|---|
| Dataset Version Creation (Instr #3) | 20 | A | A1, A2, A5 | `data/DATASET_CARD.md`, `01_dataset.md`, Roboflow screenshots, video 1:30–4:00 |
| Dataset Download & Structure (Instr #4) | 20 | A | A2, A3, A4, A5 | `tree.txt`, `data/data.yaml`, `stats.json`, sample grids, video 4:00–6:00 |
| Model Training, YOLOv8 variant (Instr #5–#6) | 30 | B | B1–B5 | `train.py`, `metrics_*.json`, console screenshots, `results/training/*`, video 6:00–11:00 |
| Testing on New Data (Instr #7) | 30 | C | C3, C4, C5 (C2, C6 support) | `inference.py`, `results/unseen/*`, `03_testing.md`, video 11:00–17:30 |
| Option 1 "additional work" | gate | C, A, D | C2, A2, D2, D3 | improvements table, `regression.csv`, `before_after.png` |
| Short Documentation | gate | D | D2, D3 | `docs/FINAL_DOCUMENTATION.pdf` |
| Video ≤ 20 min, YouTube | gate | D (+ all) | D2, D4, D5 | YouTube link, `SCRIPT.md` |
| Python code (training + inference) | gate | B, C, D | B1, C3, D1 | `train.py`, `inference.py`, CI |
| Members identified | gate | D | D2, D4 | doc title page, video intro |
| **Total** | **100** | | | |

---

## 10. Terminal Quick-Reference

Step prompts (each runs exactly one step, per §0):
```
I'm Dev A, proceed with Step 1   # Dataset selection + license check
I'm Dev A, proceed with Step 2   # Roboflow version (preprocess/augment) + YOLOv8 export
I'm Dev A, proceed with Step 3   # Structure exploration + dataset statistics
I'm Dev A, proceed with Step 4   # Representative images + annotation grids
I'm Dev A, proceed with Step 5   # Dataset doc section + video segment A

I'm Dev B, proceed with Step 1   # Variant selection + train.py + smoke test
I'm Dev B, proceed with Step 2   # Full YOLOv8s training run (Colab, 40 epochs)
I'm Dev B, proceed with Step 3   # Validation + metrics JSON + console screenshots
I'm Dev B, proceed with Step 4   # Training graphs (collect + labeled re-plot)
I'm Dev B, proceed with Step 5   # Training doc section + video segment B

I'm Dev C, proceed with Step 1   # Refactor midterm color pipeline into colorid/
I'm Dev C, proceed with Step 2   # Color fixes for midterm failures + regression benchmark
I'm Dev C, proceed with Step 3   # inference.py: YOLOv8 + color integration
I'm Dev C, proceed with Step 4   # Capture unseen test set + disjointness check
I'm Dev C, proceed with Step 5   # Unseen testing + error analysis + limitations
I'm Dev C, proceed with Step 6   # (Optional) v2 web demo

I'm Dev D, proceed with Step 1   # Repo scaffold, CI, contracts checker, branches
I'm Dev D, proceed with Step 2   # Documentation skeleton + video storyboard
I'm Dev D, proceed with Step 3   # Merge streams + assemble/export final documentation
I'm Dev D, proceed with Step 4   # Full video script + recording/upload checklist
I'm Dev D, proceed with Step 5   # Rubric self-check + release tag
```

Utility prompts (read-only unless stated otherwise):
```
status                                   # table of all steps from docs/PROGRESS.md + blockers
what's next for Dev <A|B|C|D>            # next unblocked step for that dev and its prerequisites
show blockers                            # steps waiting on unmet hard requirements (§6)
verify contracts                         # run scripts/verify_contracts.py --stream all and explain each FAIL/WARN
verify contracts for Dev <X>             # same, for one stream
rubric check                             # map current evidence to §9, estimate band per row
explain Step <X-N>                       # show the step spec without executing it
I'm Dev <X>, prepare PR for Step <N>     # fill the PR template from the diff (opens PR only if told to)
I'm Dev <X>, sync with main              # fetch + rebase own branch on origin/main
I'm Dev <X>, request contract change: <description>   # append to docs/handoff/<X>.md; edits nothing else
time check                               # remaining time to Dec 20, 2026, 11:59 PM vs the critical path
```
