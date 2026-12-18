# Part 1: Dataset

Owner: Dev A (Lhyzl Jhyn Dooma). Steps A1 to A5. Dev D copies this section into `docs/FINAL_DOCUMENTATION.md` §4 (D3); the sub-headings below match §4.1 to §4.5 there.

**Sources for every number in this section.** Split, class and box statistics come from `results/dataset/stats.json` (A3, computed from the exported v1 folder). The raw-subset counts before Roboflow (936 source images, 1,960 instances, the 655 / 187 / 94 source split) come from `data/DATASET_CARD.md` §4 and §6.5, which records the Colab `build_summary.json` and the Roboflow screens `results/dataset/roboflow_*.png`. No number here is estimated.

## What is new compared with the midterm

The midterm app (`color.py`, `web.py`) used **no labeled data at all**. The user had to hold the object inside a fixed, centered Sampling Zone, and background subtraction separated the object from the scene. Several midterm failures came from that: the zone picked up background through the glass bottle (failure 4), and nothing told the app *what* object it was looking at.

v2 adds the project's **first dataset**, `colorid-objects` v1, to train a YOLOv8 detector. The detected box replaces the Sampling Zone and the background subtraction, and the color pipeline then reads only the pixels inside that box. The dataset work is therefore new in four ways:

1. a public, bounding-box-annotated source with a documented license (§4.1);
2. a versioned Roboflow dataset with preprocessing and augmentation, each setting tied to a midterm failure (§4.2);
3. a YOLOv8 export with a portable `data.yaml` and a fixed class order (§4.3);
4. measured split, class and box-size statistics and annotation checks (§4.4, §4.5).

## 4.1 Source, license and credit

| Field | Value |
|---|---|
| Dataset | `colorid-objects` v1 (Roboflow project), built from **COCO 2017** (Common Objects in Context), `train2017` split |
| Link | https://cocodataset.org |
| License | Annotations: **Creative Commons Attribution 4.0 (CC BY 4.0)**. Images: **Flickr terms of use** |
| Quoted terms | "The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License." "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use." (cocodataset.org, Terms of Use) |
| Citation | Lin, T.-Y., Maire, M., Belongie, S., et al. "Microsoft COCO: Common Objects in Context." ECCV 2014. arXiv:1405.0312 |
| Annotation type | Axis-aligned bounding boxes (COCO `instances`), exported as YOLO txt |
| Classes (8, frozen) | 0 bottle, 1 cup, 2 book, 3 cell phone, 4 backpack, 5 handbag, 6 umbrella, 7 teddy bear |

**Why this dataset.** We compared three candidates (full table: `data/DATASET_CARD.md` §2):

| Candidate | Classes | Verdict |
|---|---|---|
| Roboflow "Household" (933 images, CC BY 4.0) | 20, half of them appliances (oven, fridge) nobody holds up to a camera; class names merged in the listing | rejected |
| Roboflow "Bottles and cups detection" (816 images, CC BY 4.0) | only 2 | rejected, too narrow |
| **COCO 2017, 8-class subset** | bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear | **chosen** |

- **It fits the colorblind use case.** All 8 classes are handheld or carried objects whose color a user would ask about ("is this bag navy or black?"). Two midterm failure objects fall in these classes: the glass bottle (failure 4) is a `bottle`, and the vitamin box is close in shape to a `book`.
- **The license is known and allows educational use** with attribution. The two Roboflow candidates' licenses are self-declared by their uploaders.
- **The labels are consistent.** COCO follows published annotation guidelines.
- **The size is controllable.** A per-class quota keeps rare classes represented and the total inside the 300 to 5,000 limit.

The subset is built in Colab with `scripts/build_coco_subset.py` (FiftyOne dataset zoo → YOLO txt), using `--max-samples 1500 --min-box-area 0.005 --seed 0`. It produced **936 images with 1,960 instances**: fewer than the 1,500 target, because an image picked for two classes is kept only once and images left with no box after the size filter are dropped.

## 4.2 Dataset version: preprocessing and augmentation

The raw subset was uploaded to Roboflow as project `colorid-objects`. **Version 1** was generated in the Roboflow web UI with the settings below (screens: `results/dataset/roboflow_split.png`, `roboflow_preprocessing.png`, `roboflow_augmentation.png`, `roboflow_version.png`). The whole procedure is in `notebooks/01_dataset_colab.ipynb`.

> **Augmentation affects detector training only.** The color pipeline (`colorid/`) always reads the original, un-augmented camera pixels inside each detected box. A hue shift teaches the detector to *find* a bottle of any color; it never changes the color the user is told.

### Split

| Setting | Value | Reason |
|---|---|---|
| Train / valid / test | **70 / 20 / 10** of the 936 source images → 655 / 187 / 94 | Project contract (§4.1 of the plan). 20% validation gives a usable per-class mAP for 8 classes; the 10% test split stays untouched until the final metrics (B3) |

### Preprocessing (all splits)

| Step | Setting | Reason |
|---|---|---|
| Drop small boxes | boxes < 0.5% of the image area removed (in `build_coco_subset.py`, since Roboflow has no box-size filter) | COCO has many tiny background objects. Nobody holds a 20 px bottle up to a webcam, and a tiny box holds too few pixels for color analysis |
| Filter Null | every image keeps at least one box | images emptied by the class and size filters would only teach "nothing here" from cluttered scenes |
| Auto-Orient | on | strips EXIF rotation so pixels and boxes agree |
| Modify Classes | keep the 8 frozen classes | guard against stray labels; Roboflow reported 0 remapped, 0 dropped |
| Resize | **Fit (black edges) in 640×640** | YOLOv8's native input size. Letterboxing keeps the aspect ratio, so a bottle or book is not stretched into a shape that does not exist (the black bars are visible in the sample grids, §4.5) |

### Augmentation (train split only, 2 outputs per training image)

| Augmentation | Setting | Midterm failure it targets / reason |
|---|---|---|
| Brightness | −25% to +25% | **Failure 2** (dark blue read as Black): the detector must still find objects in dim rooms, at low L* |
| Exposure | −15% to +15% | **Failures 1 and 2**: webcam auto-exposure swings between warm-lit and dim scenes |
| Hue | −15° to +15° | **Failures 1 and 4**: the detector must find a box or bottle *whatever its color*. Naming the color is the color pipeline's job, so the detector must not learn "orange means box" |
| Saturation | −25% to +25% | **Failure 1** (a warm cast desaturated orange to Khaki) and **failure 4** (low-saturation transparent glass) |
| Blur | up to 1.5 px | webcam softness and slight motion of a handheld object |
| Noise | up to 2% of pixels | sensor noise in dim rooms (failure 2). Roboflow flags this setting with a warning icon; we kept it because 2% is mild |
| Flip | horizontal | objects are held in either hand. No vertical flip: upside-down cups are rare |
| Rotation | −10° to +10° | objects are held slightly tilted. Larger angles would loosen the axis-aligned boxes |

During training, Ultralytics adds its own on-the-fly augmentation (HSV jitter, mosaic, translate, scale). Part 2 (`docs/sections/02_training.md`) documents those.

**Size check.** With N source images, a 70/20/10 split and ×2 augmentation on train only, the total is 0.7N × 2 + 0.3N = 1.7N. For N = 936 that is 1,591 images, inside the 300 to 5,000 limit, and it is exactly the exported total (§4.4).

## 4.3 YOLOv8 export and folder structure

Version 1 is downloaded in **YOLOv8 format** with `scripts/download_dataset.py` (Roboflow API; the key comes only from the `ROBOFLOW_API_KEY` environment variable or Colab Secrets). A zip of the export is on the team Drive for Dev B and Dev C (link in `docs/handoff/A.md`). The layout (`results/dataset/tree.txt`, 3 files shown per folder):

```text
colorid-objects-v1/
├── test/
│   ├── images/   94 .jpg
│   └── labels/   94 .txt
├── train/
│   ├── images/   1,310 .jpg
│   └── labels/   1,310 .txt
├── valid/
│   ├── images/   187 .jpg
│   └── labels/   187 .txt
├── data.yaml
├── README.dataset.txt
└── README.roboflow.txt
```

- Every image has a label file with the **same name** and `.txt` extension, in the sibling `labels/` folder. That is how YOLOv8 pairs them.
- File names keep the COCO image id, e.g. `000000000643_jpg.rf.0d048adc….jpg`. The `.rf.<hash>` suffix is added by Roboflow; the two augmented copies of one train image share the COCO id but have different hashes.
- Each label line is one box: `class x_center y_center width height`, all normalized to 0 to 1 of the 640×640 image. Example from a train label file: `7 0.434375 0.184375 0.0953125 0.10625` is a teddy bear (class 7) centered at 43% across and 18% down, 9.5% wide and 10.6% tall.

**Class order fix.** Roboflow writes class names in alphabetical order, which would change the frozen ids above (backpack would become 0). `scripts/fix_data_yaml.py` rewrites the class id in every label file back to the frozen order, then writes two `data.yaml` copies: the runtime one inside the dataset folder, with an absolute `path:`, and the committed `data/data.yaml`, with `path: .`. Running it twice changes nothing.

### `data/data.yaml`, line by line

```yaml
# colorid-objects v1: COCO 2017 subset (annotations CC BY 4.0, images Flickr terms of use).
# Written by scripts/fix_data_yaml.py. Class ids are frozen (data/DATASET_CARD.md).
path: .
train: train/images
val: valid/images
test: test/images
nc: 8
names: [bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear]
```

| Line | Meaning |
|---|---|
| `# …` | provenance and license, so the file is self-describing when it is shown on its own |
| `path: .` | dataset root. The committed copy uses `.` so it is portable; the runtime copy in `datasets/colorid-objects-v1/` has the absolute folder (e.g. `/content/color-identifier-cv/datasets/colorid-objects-v1` in Colab) and is the one training uses |
| `train: train/images` | training images, relative to `path`. YOLOv8 finds the labels by replacing `images` with `labels` |
| `val: valid/images` | validation images, used after every epoch for P, R and mAP and to pick `best.pt` |
| `test: test/images` | held-out test images, used only once for the final metrics (`evaluate.py --split test`) |
| `nc: 8` | number of classes; must equal the length of `names` |
| `names: […]` | class names by id: position 0 is `bottle`, 7 is `teddy bear`. This order is frozen; every label file and `weights/best.pt` depend on it |

## 4.4 Splits and class distribution

All numbers from `results/dataset/stats.json` (`python scripts/dataset_stats.py --dataset datasets/colorid-objects-v1 --out results/dataset`).

| Split | Images | Instances (boxes) | Share of images |
|---|---|---|---|
| train | 1,310 (655 sources × 2) | 2,731 | 82.3% |
| valid | 187 | 422 | 11.8% |
| test | 94 | 172 | 5.9% |
| **total** | **1,591** | **3,325** | within 300 to 5,000 ✅ |

The image shares differ from 70 / 20 / 10 because only train is doubled by augmentation; the source images were split 70 / 20 / 10 (§4.2).

**Label check: `label_errors = 0`.** `dataset_stats.py` checks every label file: each image has a label and each label an image, no file is empty, every line has exactly 5 numbers (`class xc yc w h`, so no polygon labels), the class id is in 0 to 7, every value is in 0 to 1, width and height are positive, and no box sticks out of the image. No file failed.

| id | Class | train | valid | test | Total |
|---|---|---|---|---|---|
| 0 | bottle | 252 | 23 | 25 | 300 |
| 1 | cup | 280 | 48 | 29 | 357 |
| 2 | book | 449 | 108 | 29 | 586 |
| 3 | cell phone | 180 | 26 | 11 | 217 |
| 4 | backpack | 272 | 29 | 15 | 316 |
| 5 | handbag | 298 | 31 | 9 | 338 |
| 6 | umbrella | 458 | 75 | 28 | 561 |
| 7 | teddy bear | 542 | 82 | 26 | 650 |

![Instances per class and split](../../results/dataset/class_distribution.png)

*Figure 4.1. Instances per class, by split (`results/dataset/class_distribution.png`).* The classes are **imbalanced about 3 to 1**: teddy bear has 650 boxes and cell phone 217. Book and umbrella images often hold several objects (shelves, crowds), while phones are often too small to pass the 0.5% box filter. The validation and test sets are small per class (test: handbag 9, cell phone 11), so per-class test AP will be noisy; Part 2 takes this into account when it discusses the weakest classes.

![Bounding-box size distribution](../../results/dataset/bbox_size_hist.png)

*Figure 4.2. Box area as a share of the 640×640 image, log scale (`results/dataset/bbox_size_hist.png`).* The median box covers **1.70%** of the image (p10 = 0.51%, p90 = 15.62%). Most COCO objects are small and far away, while in our use case the user holds the object close to the camera (a large box). Two consequences: we expect a clear gap between mAP50 and the stricter mAP50-95, since small boxes are hard to localize tightly; and the group-captured unseen test set (Part 3) checks the close-up domain the training data covers less. p10 sits right at the 0.5% filter cutoff because the filter ran on the original image, and letterboxing to 640×640 then shrank every box a little, so some ended up just under 0.5%.

## 4.5 Sample annotations

`python scripts/visualize_labels.py --dataset datasets/colorid-objects-v1 --split train valid test --grid 3 --seed 0 --out results/dataset` draws the ground-truth boxes on a random 3×3 sample per split (seed 0), chosen so that **every class appears at least once** in each grid. Each box carries its class name, each tile its COCO id and classes, and a legend gives the color for each class id.

![Train samples](../../results/dataset/samples_train.png)

*Figure 4.3. Train split (`results/dataset/samples_train.png`).* These are augmented outputs: note the rotated frames, the speckle noise and the darkened exposure, next to the black letterbox bars.

![Validation samples](../../results/dataset/samples_valid.png)

*Figure 4.4. Validation split (`results/dataset/samples_valid.png`).* Un-augmented, letterboxed only.

![Test samples](../../results/dataset/samples_test.png)

*Figure 4.5. Test split (`results/dataset/samples_test.png`).* Un-augmented, letterboxed only.

![Two augmented outputs of one source image](../../results/dataset/samples_train_aug_pair.png)

*Figure 4.6. The two augmented train outputs of one source image (`results/dataset/samples_train_aug_pair.png`).* Roboflow's train export holds only augmented outputs, not the un-augmented source, so the figure shows both copies of source `000000447170` side by side. Output 1 is rotated and noisy; output 2 is mirrored (the glass moves from the left edge to the right) and brighter. In both, the boxes move with the image.

**Spot-check.** The boxes match the objects in every tile we inspected. One case of COCO label noise was found: in image `000000447170` a drinking glass is boxed as both `bottle` and `cup`. We kept COCO's labels unchanged (they are the published ground truth), and note the case as a source of bottle/cup confusion.

## Summary for Part 1

| Rubric requirement | Where |
|---|---|
| Dataset choice, source, link, license | §4.1, `data/DATASET_CARD.md` |
| Version with documented preprocessing and augmentation, with reasons | §4.2, `results/dataset/roboflow_*.png` |
| YOLOv8 export, folder structure, `data.yaml` explained | §4.3, `results/dataset/tree.txt`, `data/data.yaml` |
| Class names, splits, counts | §4.4, `results/dataset/stats.json`, `class_distribution.png`, `bbox_size_hist.png` |
| Representative images with annotations | §4.5, `results/dataset/samples_*.png` |
