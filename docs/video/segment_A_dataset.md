# Video segment A: Dataset (1:30–6:00, 4:30)

Speaker: **Dev A, Lhyzl Jhyn Dooma**. Rubric: Instr #3 Dataset Version Creation (20 pts), Instr #4 Dataset Download & Structure (20 pts).
Content source: `docs/sections/01_dataset.md`. Dev D merges this into `docs/video/SCRIPT.md` (D4).

Narration below is **532 words**; at a normal 130 to 140 words per minute it reads in 3:48 to 4:06, which leaves about 25 s for screen changes and pauses inside the 4:30 slot. Read the narration aloud once with a timer before recording.

**Change from the storyboard.** The storyboard's first beat shows "the Roboflow Universe page of the source dataset". Our source is COCO 2017, not a Universe dataset, so that beat shows cocodataset.org and the candidates table instead. The Roboflow screens come in the second beat as planned.

## Before recording (prep checklist)

- [ ] Browser tabs open: https://cocodataset.org (home, then Terms of Use); Roboflow project `colorid-objects` → Versions → v1; `data/DATASET_CARD.md` §2 rendered on GitHub
- [ ] Colab: `notebooks/01_dataset_colab.ipynb` with the outputs of cells 6 and 7 visible (download + `fix_data_yaml`, split check). Do not show the cell that reads `ROBOFLOW_API_KEY` with output expanded, and never show the key
- [ ] Editor or terminal: `data/data.yaml`, `results/dataset/tree.txt`
- [ ] Image viewer: `results/dataset/roboflow_{split,preprocessing,augmentation,version}.png` (fallback if the live Roboflow UI is slow), `class_distribution.png`, `bbox_size_hist.png`, `samples_train.png`, `samples_valid.png`, `samples_train_aug_pair.png`
- [ ] Screen at 1080p, browser zoom so table text is readable; name tag "Lhyzl Jhyn Dooma, Dev A: Dataset" on screen at 1:30

## Shot list and narration

| Time | Screen | Narration | Rubric hit |
|---|---|---|---|
| 1:30–1:45 | Name tag over the title "Part 1: Dataset". Then `color.py` Sampling Zone still (1 s) | "I'm Lhyzl Jhyn Dooma, and I built the dataset. Our midterm used no labeled data: the user had to hold an object inside a fixed box. For the final, a YOLOv8 detector finds the object instead, and a detector needs a labeled dataset." | Members identified; new vs midterm |
| 1:45–2:15 | `DATASET_CARD.md` §2 candidates table, then cocodataset.org | "We compared three public datasets. Two Roboflow sets were rejected: one was half kitchen appliances, the other had only two classes. We chose a subset of COCO 2017 with eight handheld classes: bottle, cup, book, cell phone, backpack, handbag, umbrella and teddy bear. These are things a colorblind user would hold up and ask, 'what color is this?'" | Instr #3: choice + justification |
| 2:15–2:30 | cocodataset.org Terms of Use, license sentence highlighted | "COCO annotations are licensed CC BY 4.0, and the images follow the Flickr terms of use, so educational use with credit is allowed. Our builder script sampled 936 images with 1,960 boxes." | Instr #3: source, license, credit |
| 2:30–2:50 | Roboflow v1 → Split screen (`roboflow_split.png`) | "We uploaded the subset to Roboflow as project colorid-objects and generated version 1. The split is 70, 20, 10: 655 training, 187 validation and 94 test images." | Instr #3: version, split |
| 2:50–3:20 | Preprocessing screen (`roboflow_preprocessing.png`) | "Preprocessing: auto-orient; keep only our eight classes; drop empty images; and resize to 640 by 640 with black edges. Letterboxing keeps the aspect ratio, so a bottle is never stretched. We also dropped boxes under half a percent of the image: nobody holds a tiny bottle up to a webcam." | Instr #3: preprocessing + reasons |
| 3:20–4:15 | Augmentation screen (`roboflow_augmentation.png`); point at each row while naming it | "Augmentation is on the training split only, two outputs per image, and each setting targets a midterm failure. Brightness plus or minus 25 percent and exposure plus or minus 15 cover dim and warm rooms, where the midterm read dark blue as black. Hue and saturation shifts make the detector find a box or bottle whatever its color. Blur and noise imitate a webcam, and flips and small rotations imitate an object held in either hand. One important point: augmentation only trains the detector. The color pipeline always reads the original camera pixels, so it never changes the color we tell the user." | Instr #3: augmentation + reasons (the 20-pt band) |
| 4:15–4:30 | Version screen (`roboflow_version.png`) | "Version 1 has 1,591 images: 1,310 training images after doubling, 187 validation and 94 test, well inside the 300 to 5,000 limit." | Instr #3: final size |
| 4:30–4:55 | Colab, cells 6 and 7: `download_dataset.py` and `fix_data_yaml.py` output | "We download version 1 in YOLOv8 format with our script; the API key comes from Colab Secrets, never from the code. Roboflow sorts class names alphabetically, so fix_data_yaml puts every label back in our frozen class order." | Instr #4: download/export |
| 4:55–5:15 | `results/dataset/tree.txt`, then open one label `.txt` file | "This is the YOLOv8 layout: train, valid and test, each with images and labels. Every image has a text file of the same name. Each line is one box: class id, then center x, center y, width and height, all normalized from zero to one." | Instr #4: folder structure, annotation format |
| 5:15–5:35 | `data/data.yaml`, cursor on each line | "data.yaml ties it together. path is the dataset root. train, val and test point to the image folders. nc is 8 classes, and names lists them by id: zero is bottle, seven is teddy bear. That order is frozen, because the trained weights depend on it." | Instr #4: data.yaml explained |
| 5:35–5:50 | `class_distribution.png`, then `bbox_size_hist.png` | "Across the splits there are 3,325 boxes and zero label errors. The classes are imbalanced: 650 teddy bears against 217 phones. And the median box covers only 1.7 percent of the image, so most COCO objects are small. Our own test photos check the close-up case." | Instr #4: classes, splits, statistics |
| 5:50–6:00 | `samples_train.png`, then `samples_valid.png` (2 s each), ending on `samples_train_aug_pair.png` | "Here are ground-truth boxes from each split, with every class shown. The training images are the augmented copies: rotated, noisier, brighter or darker." | Instr #4: representative images + annotations |

## Notes for the editor (Dev D)

- No fast-forwarding is needed in this segment: the Colab download takes under a minute and can be cut to its output, labeled "output only".
- If the segment runs long, shorten the 2:15–2:30 beat (keep the license sentence on screen and cut the counts) before touching the augmentation beat, which carries the 20-pt explanation.
- Every number spoken is in `docs/sections/01_dataset.md` with its source file (`results/dataset/stats.json` or `data/DATASET_CARD.md`).
