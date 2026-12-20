# Real-Time Object Color Identifier for Colorblind Individuals: v2 (YOLOv8 Object Detection + Color Identification)

<!--
Assembled in Step D3 (owner Dev D) from docs/sections/01_dataset.md (A5), 02_training.md (B5), 03_testing.md (C5).
Every number is copied from a file in results/ (named next to it); none is new. Figures are copies in docs/assets/.
Video link, date, Figma frame and midterm UI screenshot (§3.1) filled in Step D5.
-->

**Course:** CSC 126 – Computer Vision, Final Project (Option 1: improve the midterm project)
**Repository:** https://github.com/jerlynmaki/color-identifier-cv
**Video (YouTube, Unlisted):** https://youtu.be/W-J3-hKznVU
**Submission date:** December 20, 2026

## 1. Group members and roles

| Member | Role | Stream / responsibilities |
|---|---|---|
| Lhyzl Jhyn Dooma | Dev A – Dataset | Dataset selection, Roboflow version (preprocessing + augmentation), YOLOv8 export, dataset statistics (Part 1) |
| Zym Makinano | Dev B – Training | YOLOv8 variant choice, training, validation metrics, training graphs (Part 2a) |
| Jerlyn T. Makiling | Dev C – Inference + Color + Testing | Color pipeline improvements, `inference.py`, unseen test set, error analysis (Part 2b) |
| Krischelle Ann M. Mernilo | Dev D – Integration, Docs, Video | Repo, CI, documentation, UI redesign, video script and editing, submission |

## 2. Midterm recap and Option 1 rationale

**Midterm (v1, frozen baseline: `color.py`, `web.py`).** A Python + OpenCV webcam app (and a Flask web version on
Render, https://color-identifier-cv.onrender.com/) that names the colors of the object held inside a fixed, centered
*Sampling Zone*. Pipeline: BGR→HSV/LAB, 64 px resize, median + Gaussian blur, optional gray-world white balance,
glare removal, background subtraction (absdiff, threshold 28), morphological open/close, K-Means in LAB, a
77-shade palette mapped to 13 simple color names, and a moving average (α = 0.25).

**Midterm result:** 5 of 6 trials correct (83%): desktop 4/4, web 1/2 (source: midterm report, `docs/report/midterm_report.pdf`, Table 1).

| # | Midterm failure | Likely cause |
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

| Area | Midterm (v1) | Final (v2) | Fixed? (`results/color/regression.csv`) |
|---|---|---|---|
| Object localization | Fixed centered Sampling Zone + background subtraction | YOLOv8s boxes, one ROI per object, several objects per frame | new: unseen recall 0.59 (§7) |
| Dataset | None | COCO 2017 8-class subset, Roboflow version `colorid-objects` v1 (1,591 images) | new (§4) |
| White balance (failure 1) | Optional gray-world on the whole frame | Gray-world / white-patch on each ROI, plus "Calibrate white" in the live app | synthetic F1: **yes**; real stand-in (orange vase): **no** (Brown 100%) |
| Dark colors (failure 2) | Low L* → Black | Chroma-aware dark rescue: keep the hue family when chroma is high | synthetic F2: **yes** |
| Shaded objects (failure 3) | Shares per cluster | Shares merged by color family before ranking | synthetic F3: **yes**; real navy jacket: midterm code already right (kept) |
| Transparent objects (failure 4) | Background bleed | Glare + low-saturation masking, 10% inner crop, background-bleed suppression | synthetic F4: **no**; real Garnier bottle: **no** (Cyan 57.9%) |
| Palette / cutoff (failure 5) | 77 shades, 8% cutoff | 145 shades (77 midterm + 68 CSS named colors), adaptive K (2–5, silhouette), 5% cutoff | synthetic F5: **yes** (Yellow 7.8% now reported) |
| Stability | Moving average on one zone | EMA (α = 0.25) per ByteTrack object id | – |
| Evaluation | 6 manual trials | 34 photos + 3 videos, 39 objects, scored against a manifest | §7 |

Controls: 8 of 8 synthetic objects the midterm got right are still right (0 regressed). The synthetic scenes were
also used to tune v2, so their fix rate (4 of 5) is optimistic; the real stand-in photos (2 not fixed, 2 kept) are
the honest test (`results/color/regression.csv`).

![Before/after on the regression cases](assets/before_after.png){width=19%}

*Figure 3.1. Midterm code vs v2 on each regression case (`results/color/before_after.png`).*

### 3.1 UI redesign

**Design reference:** [Color Identifier v2 – Camera-First UI (Figma)](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1&t=rjSD9d3peG4xuLx6-1),
frame "A1 · Daylight (Light)". `inference.py` (Step C3) draws this camera view with OpenCV.

| | Midterm UI (v1) | v2 UI (Figma, camera-first, in `inference.py`) |
|---|---|---|
| Where the object goes | User holds it inside a fixed, centered Sampling Zone | Anywhere in view; YOLOv8 finds it |
| Overlay | Zone rectangle, dominant label, side panel | Yellow (#FACC15) rounded box per object, label chip `<class> <conf> · <Family> <pct>%` with a dot in the dominant color |
| Status and controls | – | Status pill `Live · <fps> FPS · <n> objects`; toolbar: Freeze, Calibrate white, Switch camera, Mirror, Save (or keys F, C, S, M, P) |
| Details | Color list for the zone | "Selected object" panel: class + confidence, color share bar, top-3 colors (swatch, family, shade · HEX, %), "In this frame" list |
| Objects per frame | One | Several, each with its own label |

Where OpenCV differs from the Figma: the top bar with Camera/Upload/Learn tabs belongs to the optional web demo (C6,
`web_final.py`); the object title is the class name, since the detector knows only class names; "Speak color" and
"Copy HEX" are not drawn, because OpenCV has neither text-to-speech nor a clipboard (the HEX is printed instead); and
the Inter font is replaced by Segoe UI / Arial / DejaVu Sans.

![Midterm color.py window](assets/midterm_ui.png){width=44%}

*Figure 3.2. Before: the midterm `color.py` window (midterm report Fig. 1, `docs/report/midterm_report.pdf`). The
user must hold the object inside the fixed, centered Sampling Zone; one zone, one color list.*

![Figma camera-first design](assets/figma_camera.png){width=50%}

*Figure 3.3. After (design): Figma frame "A1 · Daylight (Light)". This is a design mockup; its objects, confidences
and 24 FPS are illustrative, not measured results.*

![v2 overlay on an unseen photo](assets/unseen_img_032.jpg){width=26%}

*Figure 3.4. After (built): v2 output on unseen photo `img_032` (`results/unseen/annotated/img_032.jpg`): three objects, each with
its own yellow box and color label, without aiming at a zone.*

**What changed for a colorblind user.** The user no longer has to aim an object at a zone. They hold it up anywhere
and every recognized object gets its own color name, share and HEX next to it. Per-object smoothing keeps the name
from flickering as the object moves, and "Freeze" and "Calibrate white" let the user hold a reading and correct a
warm or dim room.

## 4. Dataset (Part 1)

### 4.1 Source, license and credit

| Field | Value |
|---|---|
| Dataset | `colorid-objects` v1 (Roboflow project), built from **COCO 2017** `train2017` |
| Link | https://cocodataset.org |
| License | Annotations **CC BY 4.0**; images **Flickr terms of use**. "The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License." (cocodataset.org, Terms of Use) |
| Citation | Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context." ECCV 2014. arXiv:1405.0312 |
| Classes (8, frozen) | 0 bottle, 1 cup, 2 book, 3 cell phone, 4 backpack, 5 handbag, 6 umbrella, 7 teddy bear |

**Why this dataset.** Of three candidates (`data/DATASET_CARD.md` §2), Roboflow "Household" (933 images) was rejected
because half its 20 classes are appliances nobody holds up to a camera, and "Bottles and cups detection" (816 images)
because 2 classes are too narrow. The COCO subset has only handheld or carried objects whose color a user would ask
about, a known license, consistent published annotation guidelines, and a controllable size. The glass bottle of
failure 4 is a `bottle`, and the vitamin box is close in shape to a `book`. `scripts/build_coco_subset.py`
(`--max-samples 1500 --min-box-area 0.005 --seed 0`) produced **936 source images with 1,960 instances**.

### 4.2 Dataset version: preprocessing and augmentation

Version 1 was generated in the Roboflow UI (screens `results/dataset/roboflow_*.png`). Source split **70/20/10** →
655 / 187 / 94 images.

| Step | Setting | Reason |
|---|---|---|
| Drop small boxes | < 0.5% of image area (in `build_coco_subset.py`) | a 20 px object is neither held up to a webcam nor big enough for color analysis |
| Filter Null | every image keeps ≥ 1 box | empty cluttered scenes only teach "nothing here" |
| Auto-Orient | on | pixels and boxes agree after EXIF rotation |
| Modify Classes | keep the 8 frozen classes | guard against stray labels (0 remapped, 0 dropped) |
| Resize | Fit (black edges) in 640×640 | YOLOv8's input size; letterboxing does not stretch the object |

| Augmentation (train only, ×2) | Setting | Midterm failure it targets |
|---|---|---|
| Brightness / Exposure | ±25% / ±15% | failures 1, 2: find objects in warm-lit and dim rooms |
| Hue / Saturation | ±15° / ±25% | failures 1, 4: find a box or bottle *whatever its color*; naming the color is the pipeline's job |
| Blur / Noise | ≤ 1.5 px / ≤ 2% | webcam softness, sensor noise in dim rooms |
| Flip / Rotation | horizontal / ±10° | objects held in either hand, slightly tilted |

> **Augmentation affects detector training only.** The color pipeline (`colorid/`) always reads the original,
> un-augmented camera pixels inside each detected box.

### 4.3 YOLOv8 export and folder structure

Downloaded in YOLOv8 format with `scripts/download_dataset.py` (key from `ROBOFLOW_API_KEY` only). Layout from
`results/dataset/tree.txt`:

```text
colorid-objects-v1/
├── train/{images,labels}/   1,310 .jpg + 1,310 .txt
├── valid/{images,labels}/     187 .jpg +   187 .txt
├── test/{images,labels}/       94 .jpg +    94 .txt
└── data.yaml
```

Each image has a same-name `.txt` label in the sibling `labels/` folder. Each line is one box:
`class x_center y_center width height`, normalized to 0–1, e.g. `7 0.434375 0.184375 0.0953125 0.10625` is a teddy
bear centered at 43% across, 18% down. Roboflow writes classes alphabetically, so `scripts/fix_data_yaml.py`
rewrites every label id back to the frozen order and writes the runtime and committed `data.yaml`.

| `data/data.yaml` line | Meaning |
|---|---|
| `path: .` | dataset root (the runtime copy has the absolute folder and is the one training uses) |
| `train: train/images` | training images; YOLOv8 finds labels by replacing `images` with `labels` |
| `val: valid/images` | validation images, scored after every epoch and used to pick `best.pt` |
| `test: test/images` | held-out images, used once for the final metrics |
| `nc: 8` | number of classes, equal to the length of `names` |
| `names: [bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear]` | class names by id; frozen, `weights/best.pt` depends on it |

### 4.4 Splits and class distribution

From `results/dataset/stats.json`:

| Split | Images | Instances | | Class | train | valid | test | Total |
|---|---|---|---|---|---|---|---|---|
| train | 1,310 | 2,731 | | bottle | 252 | 23 | 25 | 300 |
| valid | 187 | 422 | | cup | 280 | 48 | 29 | 357 |
| test | 94 | 172 | | book | 449 | 108 | 29 | 586 |
| **total** | **1,591** | **3,325** | | cell phone | 180 | 26 | 11 | 217 |
| | | | | backpack | 272 | 29 | 15 | 316 |
| | | | | handbag | 298 | 31 | 9 | 338 |
| | | | | umbrella | 458 | 75 | 28 | 561 |
| | | | | teddy bear | 542 | 82 | 26 | 650 |

Total 1,591 = 655 × 2 (augmented train) + 187 + 94, inside the 300–5,000 limit. **`label_errors = 0`**: every image has a
label, every line has 5 values, class ids are 0–7, all values are in 0–1 and no box leaves the image. Classes are
imbalanced about 3 to 1 (teddy bear 650, cell phone 217), and per-class test counts are small (handbag 9, cell phone 11).

![Instances per class](assets/class_distribution.png){width=52%}

*Figure 4.1. Instances per class and split (`results/dataset/class_distribution.png`).*

![Box size distribution](assets/bbox_size_hist.png){width=45%}

*Figure 4.2. Box area as a share of the image (`results/dataset/bbox_size_hist.png`). Median 1.70% (p10 0.51%,
p90 15.62%): COCO objects are small and far away, while our users hold objects close. This predicts a gap between
mAP50 and mAP50-95, and it is why the group-captured test (§7) matters.*

### 4.5 Sample annotations

`scripts/visualize_labels.py --seed 0` draws the ground-truth boxes on a 3×3 sample per split, with every class at
least once, and a class name on every box. Spot-check: boxes match the objects; one COCO label-noise case was found
(image `000000447170`: a glass boxed as both `bottle` and `cup`). Valid and test grids:
`results/dataset/samples_valid.png`, `samples_test.png`; two augmented copies of one source: `samples_train_aug_pair.png`.

![Train samples](assets/samples_train.png){width=38%}

*Figure 4.3. Train split (`results/dataset/samples_train.png`): augmented outputs (rotation, noise, exposure) with
letterbox bars.*

## 5. Model and training (Part 2a)

### 5.1 Variant choice

| Variant | Params (M) | FLOPs @640 (B) | COCO mAP50-95 | Verdict |
|---|---|---|---|---|
| YOLOv8n | 3.2 | 8.7 | 37.3 | least accurate; our boxes are small (median 1.7%) |
| **YOLOv8s** | **11.2** | **28.6** | **44.9** | **chosen**: +7.6 mAP over n |
| YOLOv8m | 25.9 | 78.9 | 50.2 | +5.3 mAP for 2.8× the compute per webcam frame |
| YOLOv8l / x | 43.7 / 68.2 | 165.2 / 257.8 | 52.9 / 53.9 | far too heavy for a laptop |

Params, FLOPs and COCO mAP are official Ultralytics figures; only v8s was trained here.

### 5.2 Environment and configuration

Google Colab, **Tesla T4**; Python 3.13.18, ultralytics 8.3.253, torch 2.14.1+cu130; 40 epochs in 0.249 h
(`results/training/train_config.json`, `train_console.txt`).

```bash
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0 --optimizer AdamW --lr0 0.0001 --freeze 10
```

| Setting (`results/training/args.yaml`) | Value | Why |
|---|---|---|
| model | `yolov8s.pt` | COCO-pretrained start; 1,310 images are too few from scratch |
| epochs / patience | 40 / 50 | inside 20–50; early stopping cannot cut the run short |
| imgsz / batch | 640 / 16 | export size; fits T4 memory |
| optimizer, lr0 | AdamW, 0.0001 | about 8× below the automatic 0.000833, which damaged the pretrained features (§5.3) |
| freeze | 10 | keeps the backbone pretrained |
| seed | 0 | repeatable |
| built-in aug | mosaic 1.0 (off last 10 epochs), HSV 0.015/0.7/0.4, scale 0.5, fliplr 0.5 | Ultralytics defaults, on top of §4.2 |

### 5.3 Training runs and curves

Three 40-epoch runs, same data, model and seed:

| Run | lr0 | Frozen | Best epoch | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|
| 1. First run | 0.000833 (auto) | none | 1 | 0.317 | 0.201 | 0.367 | 0.228 |
| 2. Lower lr | 0.0001 | none | 2 | 0.539 | 0.381 | 0.504 | 0.358 |
| **3. Final** | **0.0001** | **first 10** | **10** | **0.577** | **0.416** | **0.540** | **0.377** |

In run 1, val mAP50 fell from 0.317 to 0.094 by epoch 4, and *training* box loss rose (1.43 → 1.66) while the
learning rate warmed up. Overfitting cannot explain that; a learning rate too high for fine-tuning can. Lowering it
(run 2) gave most of the gain, and freezing the backbone (run 3) added a smaller gain and steadier training.

![Validation mAP50 per run](assets/runs_compared.png){width=48%}

*Figure 5.1. Validation mAP50 per epoch, three runs (`results/training/runs_compared.png`).*

![Labeled training curves](assets/curves_labeled.png){width=72%}

*Figure 5.2. Final run, train vs val losses, precision, recall, mAP (`results/training/curves_labeled.png`).* The
best epoch is 10. Val mAP50 levels off from epoch 2 (0.54–0.59). After epoch 10, training box loss keeps falling
(1.38 → 0.85) while val box loss rises (1.07 → about 1.2) and val cls loss drifts from 1.43 to 1.56: **mild
overfitting**, which `best.pt` avoids by keeping epoch 10. The drop in training loss at epoch 31 is mosaic being
switched off, not a real gain. Precision (0.49–0.64) and recall (0.50–0.63) move with no clear trend.

## 6. Evaluation metrics (Part 2a)

From `results/metrics/metrics_val.json` and `metrics_test.json` (`weights/best.pt`, Tesla T4, batch 16):

| Split | Precision | Recall | mAP50 | mAP50-95 | Inference (ms/img) |
|---|---|---|---|---|---|
| val | 0.602 | 0.577 | 0.577 | 0.416 | 10.0 |
| test | 0.599 | 0.579 | 0.540 | 0.377 | 10.1 |

![Validation console](assets/val_console.png){width=70%}

![Test console](assets/test_console.png){width=70%}

*Figure 6.1. Console output of `evaluate.py` on val and test (`results/metrics/*_console.png`).*

**For a colorblind user:** precision is how often a named object is real (low precision = the color of something
that is not the claimed object); recall is how often a held-up object gets an answer at all. About 6 in 10 reported
detections are correct, and the model finds a little under 6 in 10 objects; val and test agree, so the model does not
depend on the images used to choose it. **mAP50-95 is 70–72% of mAP50** (62–63% in run 1): some boxes are loose,
and a loose box lets background into the color reading. **Speed:** 5.4 + 10.0 + 1.9 = 17.2 ms per image on val
(about 58 images/s) on a GPU, in batches; laptop CPU speed is in §7.2.

| Class | Train boxes | Val P | Val R | Val mAP50 | Test mAP50 |
|---|---|---|---|---|---|
| teddy bear | 542 | 0.747 | 0.805 | **0.840** | **0.956** |
| umbrella | 458 | 0.822 | 0.640 | 0.744 | 0.687 |
| cell phone | 180 | 0.746 | 0.692 | 0.727 | 0.804 |
| cup | 280 | 0.567 | 0.750 | 0.583 | 0.758 |
| bottle | 252 | 0.414 | 0.783 | 0.567 | 0.403 |
| backpack | 272 | 0.573 | 0.310 | 0.458 | 0.265 |
| handbag | 298 | 0.417 | 0.355 | **0.365** | **0.147** |
| book | 449 | 0.529 | 0.280 | **0.330** | 0.302 |

**Weakest classes.** Book has the third-most boxes but the lowest val score: COCO books are thin spines on shelves,
and the model boxes a whole shelf as one book (`val_batch0_pred.jpg`). Handbags and backpacks vary in shape and are
often hidden by their carrier. Bottle is found often (R 0.783) with many false alarms (P 0.414).

![Normalized confusion matrix](assets/confusion_matrix_normalized.png){width=44%}

*Figure 6.2. Normalized confusion matrix (`results/training/confusion_matrix_normalized.png`).* Of 422 val objects,
250 are found with the right class (59%), 7 with a wrong class (2%) and 165 are missed (39%, 72 of them books);
192 detections match no label (424 in run 1). **The model rarely confuses classes; its problem is object vs
background.** Teddy bear is found most often (83%), backpack least (31%).

![PR curve](assets/PR_curve.png){width=44%}

*Figure 6.3. Precision–recall per class (`results/training/PR_curve.png`).* Teddy bear, umbrella and cell phone stay
high; book and handbag fall early. The F1 curve peaks at 0.57 at confidence 0.325 and is nearly flat from 0.2 to 0.4,
so the app's 0.25 default costs little (`F1_curve.png`).

**How far to trust these numbers.** Our val/test images come from COCO `train2017`, which the pretrained YOLOv8s had
already seen, so they may be optimistic, and in a local check the untouched pretrained weights scored higher on them.
These results therefore do not show a gain from fine-tuning; they show that the training settings mattered. The
fairest test is the group's own media (§7).

## 7. Testing on unseen data (Part 2b)

All tests use **`weights/best.pt`**, never `yolov8s.pt`, on a laptop CPU (AMD Ryzen 5 7535HS), `--conf 0.25
--iou 0.5 --imgsz 640`, gray-world white balance.

### 7.1 Unseen test set

| Item | Value (source) |
|---|---|
| Photos | 34, shot at 3072×4096, committed at 1600 px (`test_media/unseen/images/`) |
| Videos | 3 clips, 1280×720 at 30 fps: 620, 470, 481 frames (`results/unseen/run_videos.json`) |
| Ground-truth objects | 39 (32 in photos, 7 in videos), every class ≥ 3 times (`test_media/unseen/manifest.csv`) |
| Other scenes | 3 negatives (`img_029`–`031`), 3 out-of-distribution objects (`img_025`, `027`, `028`) |
| Lighting (photos) | 8 daylight, 12 warm indoor, 8 dim, 6 mixed |
| Device | VIVO V50 5G Lite rear camera |
| Disjoint from training | **PASS**: 0 of 88 unseen items within pHash distance 5 of any training image; closest 12, median 18 (`results/unseen/disjoint_check.txt`) |

The original midterm failure objects were no longer available, so stand-ins were shot: an orange vase (vitamin box),
a navy jacket with a logo (navy logo, dark blue), a clear Garnier bottle (glass bottle) and a black mouse (a midterm
success). Without boxes in the manifest, `scripts/score_unseen.py` counts a prediction as a hit if its class is in the
file (one box per object, the most confident); in videos a class must appear in ≥ 15 frames. Color top-1 = the
dominant family is the expected one; top-2 also accepts the second.

### 7.2 Results

| Metric (`results/unseen/summary.json`) | Value |
|---|---|
| Detection recall (unseen) | **0.590** (23 of 39; photos 18/32, videos 5/7) |
| False positives | **13** (6 boxes in photos, 7 tracks in videos) |
| Mean confidence | **0.688** (SD 0.203, range 0.268–0.965); false positives average 0.397 |
| Color top-1 accuracy | **0.478** (11 of 23 detected objects) |
| Color top-2 accuracy | **0.565** (13 of 23) |
| Midterm baseline accuracy | 0.83 (5 of 6 trials) |
| CPU ms/frame | **292.8** (≈ 3.4 FPS): 208 ms photos, 295 ms videos with tracking, 179 ms (≈ 5.6 FPS) live webcam |

| Class | Unseen found | Color top-1 | Test-split recall | Reading |
|---|---|---|---|---|
| bottle | 6/6 | 4/6 | 0.64 | reliable |
| cup | 5/5 | 0/5 | 0.72 | detector fine; two-tone mug confuses the color |
| teddy bear | 5/5 | 3/5 | 0.92 | best class in both |
| backpack | 4/5 | 2/4 | 0.40 | better than on the test split |
| handbag | 2/5 | 2/2 | 0.22 | weak in both |
| umbrella | 1/5 | 0/1 | 0.71 | much worse: ours is folded |
| book | 0/5 | – | 0.28 | ours is held alone, not on a shelf |
| cell phone | 0/3 | – | 0.73 | much worse: ours shows the back with a floral case |

By lighting, recall is 4/8 daylight, 8/16 warm, 4/8 dim and 7/7 mixed: low light hurts the **color** more than the
detector. Hits cluster at confidence 0.80–0.95 and wrong-class boxes at 0.25–0.65; only one false positive is above
0.60. Raising `--conf` to about 0.45 would remove most false positives but lose about 4 of 23 hits; for a colorblind
user no answer is safer than a wrong one, so 0.45 suits the live app, while 0.25 is kept for scoring. The full
per-object table is in `docs/sections/03_testing.md` §7.2 and `results/unseen/per_object.csv`.

![Confidence histogram](assets/confidence_hist.png){width=44%}

*Figure 7.1. Confidence of correct-class vs wrong-class detections (`results/unseen/confidence_hist.png`).*

![Annotated unseen photo](assets/unseen_img_013.jpg){width=24%}

*Figure 7.2. `img_013` (warm indoor): backpack 0.55, Black 100% (`results/unseen/annotated/img_013.jpg`).*

### 7.3 Error analysis

![Failure gallery](assets/failure_gallery.png){width=62%}

*Figure 7.3. 4 misses, 4 false positives and 4 color errors (`results/unseen/failure_gallery.png`).*

| Error | Files | Likely cause |
|---|---|---|
| Missed book, 5/5 | `img_003`, `011`, `019`, `033`, `vid_03` | **Out-of-distribution pose**: COCO books stand in shelf rows; ours is held alone. In `img_033` it overlaps the handbag |
| Missed cell phone, 3/3 | `img_004`, `012`, `020` | **Out-of-distribution view**: back with a teal floral case that hides the outline; `img_020` is also dim |
| Missed umbrella, 4/5 | `img_015`, `023`, `034`, `vid_02` | **Out-of-distribution shape**: folded, a red cylinder; in `img_034`/`vid_02` **occluded / merged** with the backpack |
| Missed handbag, 3/5 | `img_006`, `022`, `033` | weakest class; our mini backpack-like bag is ambiguous; `img_022` dim, `img_033` occluded |
| Missed backpack, 1/5 | `img_005` | bag fills the frame and its top is cut off |
| FP teddy bear ×2 | `img_020` | printed fruit on a poster, dim light |
| FP bottle | `img_025` | the orange vase (out-of-distribution, bottle-shaped) |
| FP backpack 0.82, bottle 0.25 | `img_034` | carved chair back, turned chair spindle |
| FP backpack 0.38 | `img_034` | duplicate box on the backpack (the 0.89 box over the umbrella took the match) |
| FP book ×2 | `vid_01` | magenta flower print on the tablecloth at the frame edge |
| FP bottle, handbag | `vid_02` | chair spindle; the hand holding the umbrella |
| FP teddy bear ×3 | `vid_02` | **one** crocheted ornament; the tracker re-assigned its ID three times |
| Color: mug → Brown / Black / Gray | `img_002`, `010`, `018`, `032`, `vid_01` | **two-tone object**: brown glaze covers about half; in dim light cream reads Black |
| Color: lavender bottle → Blue | `img_017` (dim), `img_032` | **low light / color cast** pushes pale purple toward blue; Purple in daylight and warm light |
| Color: doll → Blue / Gray | `img_008`, `vid_01` | very dark navy dress; black hair is small; Black is 2nd in `vid_01` |
| Color: umbrella → Gray, backpack → Brown / Gray | `img_007`, `img_034`, `vid_02` | **loose box** reads the table; charcoal bag under a warm lamp |

A busy background (carved chairs, printed cloth, posters) causes most false positives. No negative scene and no other
out-of-distribution object (jacket, mouse) produced a box.

### 7.4 Comparison with the midterm

| | Midterm (`color.py`) | v2 (`inference.py` + `weights/best.pt`) |
|---|---|---|
| Test | 6 hand-placed trials in a fixed Sampling Zone | 34 photos + 3 videos, 4 lighting types; detector picks the object |
| Detector | none | YOLOv8s, recall 0.59 on unseen media |
| Color top-1 | **0.83** (5/6) | **0.48** (11/23); top-2 0.57 |
| End to end (found *and* color right) | – | 11 of 39 (0.28) |

**v2 does not beat the midterm's 83% on this test.** The numbers come from different tests: 6 hand-placed trials vs
23 detector-chosen objects in four kinds of light, each scored against one strict color. Five of the 12 color errors
are the two-tone mug; accepting Brown for it (as the manifest notes suggest) gives 14 of 23 (0.61). Without a manual
Sampling Zone, the color is only as good as the box. On the midterm-failure stand-ins (§3,
`results/color/regression.csv`): orange vase Gray 39% → Brown 100% (not fixed), Garnier bottle Gray 58% → Cyan 57.9%
(not fixed for strict Blue), navy jacket Blue 60% → Blue 93.6% (the midterm code was already right, so this photo
cannot show a fix), black mouse Black 45% → Black 78.2% (kept). The fixes work on the synthetic simulations (4/5) but
not yet on the real stand-ins.

## 8. Limitations and future work

**Limitations**

- **Closed class set:** only 8 COCO classes; a vase, jacket or mouse gets no answer, or a wrong class (`img_025`).
- **Training data unlike our objects:** folded umbrellas, phone backs and single held-up books are rare in COCO, so
  recall collapses for these three classes.
- **Color depends on the light:** dim light turns cream into Black and lavender into Blue; warm light turns orange
  into Brown, on top of the phone camera's own auto white balance.
- **Transparent and reflective objects:** the clear bottle's color comes from its cap, label and background.
- **Multicolor objects get one answer** in the score, though the app shows secondary colors.
- **The color is only as good as the box:** loose or wrong boxes make the pipeline read the background.
- **No ground-truth colorimeter:** expected colors were judged by eye.
- **Speed:** about 5 FPS on a laptop CPU, fine for pointing at one object, not smooth video.
- **Small test set:** 39 objects from 8 physical items, one camera, one home; one object moves color accuracy ~4 points.
- **Scoring without boxes:** matching by class can count a box on the wrong object as a hit (`img_034`).

**Future work:** fine-tune on our own photos of folded umbrellas, phone backs and single books (kept apart from the
unseen set); use confidence 0.45 and require a track to persist before speaking a color; draw ground-truth boxes for
IoU-based scoring; use YOLOv8-seg so color is read from object pixels only; measure how much "Calibrate white" helps
under warm and dim light; report the top two colors by default; test with colorblind users.

## 9. Code and how to run

| File | Purpose | Owner |
|---|---|---|
| `train.py` | YOLOv8 training entry point (`--help` documents every argument) | Dev B |
| `evaluate.py` | Val/test metrics → `results/metrics/metrics_<split>.json` | Dev B |
| `inference.py` | Detection + color identification for image, folder, video, webcam; `predictions.csv` | Dev C |
| `colorid/` | Color pipeline (`analyze_roi`, white balance, palette, EMA smoothing) | Dev C |
| `scripts/` | Dataset build/stats/plots, training artifacts, color regression, unseen scoring, contract checks | all |
| `notebooks/01–03_*.ipynb` | Colab notebooks for dataset, training, inference | A, B, C |
| `color.py`, `web.py` | Midterm baseline (frozen) | – |

```bash
pip install -r requirements-final.txt
python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0 --optimizer AdamW --lr0 0.0001 --freeze 10
python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split test
python inference.py --weights weights/best.pt --source test_media/unseen/images --conf 0.25 --save-dir results/unseen --csv
python inference.py --weights weights/best.pt --source 0 --show --track      # live webcam (keys F, C, S, M, P, Q)
python scripts/score_unseen.py --pred results/unseen/predictions.csv --manifest test_media/unseen/manifest.csv --out results/unseen
```

## 10. References and dataset credit

1. Lin, T.-Y., Maire, M., Belongie, S., et al. "Microsoft COCO: Common Objects in Context." ECCV 2014, arXiv:1405.0312.
   COCO 2017, https://cocodataset.org. Annotations © COCO Consortium, CC BY 4.0; images under the Flickr Terms of Use.
   Versioned as Roboflow project `colorid-objects` v1.
2. Ultralytics YOLOv8 documentation, https://docs.ultralytics.com/ (model figures in §5.1).
3. Roboflow, https://roboflow.com/ (dataset versioning and export).
4. OpenCV documentation, https://docs.opencv.org/
5. W3C, CSS Color Module Level 4, named colors, https://www.w3.org/TR/css-color-4/ (68 palette entries in
   `colorid/palettes/colors.csv`); the other 77 come from the midterm `color.py` palette.
6. Figma design: "Color Identifier v2 – Camera-First UI" (§3.1 link).
7. Midterm project: CSC 126 Midterm, "Real-Time Object Color Identifier for Colorblind Individuals" (this repository, `color.py`; report: `docs/report/midterm_report.pdf`).
