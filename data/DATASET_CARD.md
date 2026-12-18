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
| Raw counts | **Pending.** They are written to `datasets/coco-subset-raw/build_summary.json` when the builder runs in Colab, and copied here in A2. Target: about 1,500 images |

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
