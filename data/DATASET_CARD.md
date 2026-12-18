# Dataset card: `colorid-objects`

Owner: Dev A (Lhyzl Jhyn Dooma). Written in Step A1 (selection and license). Step A2 appends the version recipe; Step A3 fills in the final counts.

## 1. Requirements

- Public dataset with **bounding-box** annotations that can be exported in YOLOv8 format
- 300 to 5,000 images in total, **counting augmented copies**
- License that allows educational use, with source and credit recorded
- Classes are **handheld, colored everyday objects**, the kind a colorblind user would hold up to the camera and ask "what color is this?". This is the midterm use case, now with a detector in place of the fixed Sampling Zone.

This is the project's first dataset. The midterm was color naming only and used no labeled data. Dev D tracks instructor approval as risk R1 in `docs/HANDOFF.md`.

## 2. Candidates

| # | Candidate | Link | BBoxes | Images | License | Class relevance | Label quality | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Household (Roboflow user "Yolov5") | https://universe.roboflow.com/yolov5-epx0y/household-uhdlf | yes | 933 | CC BY 4.0 (listing) | Medium: 20 classes, some handheld (bottle, cup, phone, pen, scissor) and some appliances (oven, microwave, fridge) that nobody holds up to a camera | Not spot-checked. The listing shows class names joined together ("bottle cup"), so the labels may be inconsistent | Rejected |
| 2 | Bottles and cups detection (Roboflow "AI Object Detection") | https://universe.roboflow.com/ai-object-detection/bottles-and-cups-detection | yes | 816 | CC BY 4.0 (listing) | Low: only 2 classes, too narrow for the use case | Not spot-checked | Rejected |
| 3 | **COCO 2017 subset, 8 classes** (plan fallback) | https://cocodataset.org | yes | about 1,500 sampled (target) | Annotations CC BY 4.0; images under the Flickr terms of use | High: all 8 classes are handheld or carried, colored objects | Widely used benchmark, consistent label definitions | **Chosen** |

Search terms used on Roboflow Universe: "household objects", "everyday objects", "bottle cup". Image counts and licenses for candidates 1 and 2 were taken from the Universe listing pages. The 20-image spot-check was not done for those two because both were already rejected on class relevance.

## 3. Choice and rationale

**Chosen: a class-balanced COCO-2017 subset**, built with `scripts/build_coco_subset.py` and uploaded to Roboflow as project `colorid-objects` (version 1 is created in A2).

- **Fits the use case.** Bottles, cups, books, phones, bags, umbrellas and plush toys are the objects people ask the color of. Two midterm failure cases fall in these classes: the glass bottle (failure 4) is a `bottle`, and the vitamin box is close in shape to `book`.
- **Known license and credit.** COCO annotations are CC BY 4.0, which allows educational use with attribution. The Roboflow candidates' licenses are self-declared by the uploaders.
- **Label quality.** COCO's labeling guidelines are published and its boxes are consistent. The Roboflow candidates showed signs of inconsistent labels (candidate 1) or covered only 2 classes (candidate 2).
- **Size control.** A per-class quota (`--max-samples 1500`, about 187 images per class before deduplication) keeps rare classes such as teddy bear and umbrella represented and keeps the total inside the limit (§4).
- **Known weakness, and how we handle it.** Many COCO images are cluttered scenes where the object is small. `--min-box-area 0.005` drops boxes smaller than 0.5% of the image, as A2's preprocessing plan requires. Unseen testing (C5) covers the close-up, handheld domain.

## 4. Dataset summary

| Field | Value |
|---|---|
| Name | `colorid-objects` (Roboflow project), version 1 → `datasets/colorid-objects-v1/` |
| Source | COCO 2017 (Common Objects in Context), `train2017` split, via the FiftyOne dataset zoo |
| URL | https://cocodataset.org |
| License | Annotations: Creative Commons Attribution 4.0 (CC BY 4.0). Images: Flickr terms of use (see https://cocodataset.org/#termsofuse) |
| Quoted terms | "The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License." "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use." (cocodataset.org, Terms of Use; wording checked against the copy in the Hugging Face `shunk031/MSCOCO` README because the official page could not be fetched; re-check on the official page before submission) |
| Citation | Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context." ECCV 2014. arXiv:1405.0312 |
| Annotation type | Axis-aligned **bounding boxes** (COCO `instances` detections), exported as YOLO txt (`class xc yc w h`, normalized) |
| Raw counts | **936 images, 1,960 instances** (`build_summary.json` from the Colab build run, 2026-12-18, `--max-samples 1500 --min-box-area 0.005 --seed 0`). Fewer than the 1,500 target because images picked for two classes are merged into one, and images left with no box after the 0.5% size filter are dropped. Per class in §6.5 |

### Class list (frozen after A2; ids never change)

| id | class |
|---|---|
| 0 | bottle |
| 1 | cup |
| 2 | book |
| 3 | cell phone |
| 4 | backpack |
| 5 | handbag |
| 6 | umbrella |
| 7 | teddy bear |

`nc: 8`

### Planned size (300 to 5,000 check)

With N source images, a 70/20/10 split and ×2 augmentation applied to train only, the total is 0.7N × 2 + 0.3N = **1.7N**.
For N ≈ 1,500 that gives about **2,550** images, inside 300 to 5,000. The limit holds for any N between 177 and 2,941.

## 5. Build command (Colab)

```bash
pip install fiftyone
python scripts/build_coco_subset.py --classes bottle cup book "cell phone" backpack handbag umbrella "teddy bear" \
    --max-samples 1500 --out datasets/coco-subset-raw
```

Next (A2): upload `datasets/coco-subset-raw/` to Roboflow as `colorid-objects`, then apply preprocessing, augmentation and the split, and export v1 in YOLOv8 format.

## 6. Version recipe: `colorid-objects` v1 (Step A2)

The raw COCO subset (section 5) is uploaded to Roboflow as project `colorid-objects`. Version 1 is generated in the Roboflow web UI with the settings below and downloaded in YOLOv8 format with `scripts/download_dataset.py`. Every step runs in `notebooks/01_dataset_colab.ipynb`. Screenshots of each Roboflow screen: `results/dataset/roboflow_{split,preprocessing,augmentation,version}.png`.

**Augmentation affects detector training only.** The color pipeline (`colorid/`) always reads the original, un-augmented camera pixels inside each detected box. Augmentation teaches the detector to *find* an object under shifted light and color. It never changes the color the user is told.

### 6.1 Split

| Setting | Value | Reason |
|---|---|---|
| Train / valid / test | **70 / 20 / 10** (Roboflow "Rebalance") | §4.1 contract. 20% valid gives stable per-class mAP for 8 classes. The 10% test split is held out for B3's final metrics |

### 6.2 Preprocessing (applied to all splits)

| Step | Setting | Reason |
|---|---|---|
| Drop small boxes | boxes < 0.5% of image area removed, done in `build_coco_subset.py --min-box-area 0.005` (Roboflow has no box-size filter) | COCO has many tiny background objects. Nobody holds a 20 px bottle up to a webcam, and tiny boxes hold too few pixels for color analysis |
| Filter Null | every image must keep at least one annotation | images emptied by the class and size filters would only teach "nothing here" from cluttered COCO scenes |
| Auto-Orient | on | strips EXIF rotation so the pixels and the boxes agree |
| Modify Classes | keep the 8 frozen classes | the builder already keeps only these. The step guards against stray labels |
| Resize | **Fit (black edges) in 640×640** | YOLOv8's native input size. Letterboxing keeps the aspect ratio, so objects are not stretched. A stretched bottle or book would teach the detector shapes that do not exist |

### 6.3 Augmentation (train split only, **2 outputs per training example**)

| Augmentation | Setting | Midterm failure it targets / reason |
|---|---|---|
| Brightness | −25% to +25% | Failure 2 (dark blue read as black) and dim rooms: the detector must still find objects at low L* |
| Exposure | −15% to +15% | Failures 1 and 2: webcam auto-exposure swings between warm-lit and dim scenes |
| Hue | −15° to +15° | Failures 1 and 4: the detector must find a bottle or box **whatever its color**. Naming the color is the color pipeline's job, so the detector must not learn "orange = box" |
| Saturation | −25% to +25% | Failure 1 (warm cast desaturating orange toward khaki) and failure 4 (low-saturation transparent glass) |
| Blur | up to 1.5 px | webcam softness and slight motion when an object is handheld |
| Noise | up to 2% of pixels | sensor noise in dim rooms (failure 2) |
| Flip | horizontal | handheld objects appear in either hand. No vertical flip: upside-down bottles and cups are rare |
| Rotation | −10° to +10° | objects are held slightly tilted. Larger angles would loosen the axis-aligned boxes |

Ultralytics also applies its own on-the-fly augmentation during training (HSV jitter, mosaic, translate, scale). Dev B documents those in `docs/sections/02_training.md`.

### 6.4 Export and class order

- Export format: **YOLOv8** (`train/ valid/ test/`, each with `images/` + `labels/`, plus `data.yaml`), downloaded to `datasets/colorid-objects-v1/` (gitignored). A zip of the same folder is on the team Drive as `colorid/colorid-objects-v1.zip`, with the link in `docs/handoff/A.md`.
- Roboflow writes class names in **alphabetical** order. That would change the ids frozen in section 4. `scripts/fix_data_yaml.py` rewrites the class id in every label file back to the frozen order (0 bottle … 7 teddy bear). It then writes the runtime `data.yaml` with an absolute `path:` and the committed `data/data.yaml` with `path: .`. Running it twice changes nothing.

### 6.5 Version 1 counts

Sources: the console output of notebook 01 (cell 3, `build_summary.json`; cells 6 and 7) and `results/dataset/roboflow_split.png` and `roboflow_version.png` from the Colab + Roboflow run on 2026-12-18. Step A3 recomputes the counts from the export into `results/dataset/stats.json`.

**Source images (before augmentation), split 70 / 20 / 10:**

| Split | Source images | Share |
|---|---|---|
| train | 655 | 70% |
| valid | 187 | 20% |
| test | 94 | 10% |
| **total** | **936** | 100% |

**Version 1 export (train ×2 augmented):**

| Split | Images | Share |
|---|---|---|
| train | 1,310 (655 × 2) | 82.3% |
| valid | 187 | 11.8% |
| test | 94 | 5.9% |
| **total** | **1,591** | within 300 to 5,000 ✅ |

The total matches the 1.7 × N plan of section 4 (1.7 × 936 = 1,591). The export holds 3,325 boxes, because train boxes are duplicated by augmentation. No label file is empty (Filter Null).

**Instances per class in the raw subset (1,960 in total):**

| id | class | instances |
|---|---|---|
| 0 | bottle | 174 |
| 1 | cup | 217 |
| 2 | book | 362 |
| 3 | cell phone | 127 |
| 4 | backpack | 180 |
| 5 | handbag | 189 |
| 6 | umbrella | 332 |
| 7 | teddy bear | 379 |

Imbalance: teddy bear has about 3× the instances of cell phone. Book and umbrella images often contain several objects, and cell phones are often too small to pass the 0.5% box filter. Dev B (B5) uses this table to discuss per-class AP.

**Notes from the Roboflow run.** Modify Classes reported "0 remapped, 0 dropped", so the 8 classes arrived intact. Roboflow shows a warning icon next to Noise (up to 2% of pixels). The setting was kept because it is mild and targets dim-room sensor noise (failure 2).
