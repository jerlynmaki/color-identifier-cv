# Real-Time Object Color Identifier for Colorblind Individuals — v2

CSC 126 Final Project (Option 1): **YOLOv8 object detection + color identification**.

v2 trains a YOLOv8s detector on a public bounding-box dataset; each detected box replaces the midterm's fixed
Sampling Zone, and an improved color pipeline names the dominant and secondary colors of the object (share %,
RGB, HEX). The midterm app (`color.py`, `web.py`) is kept unchanged as the baseline.

| | Link |
|---|---|
| Video (YouTube) | https://youtu.be/W-J3-hKznVU (Unlisted) |
| Midterm web demo | https://color-identifier-cv.onrender.com/ |
| Dataset | `colorid-objects` v1: COCO 2017 8-class subset, https://cocodataset.org (annotations CC BY 4.0, images Flickr terms of use); see `data/DATASET_CARD.md` |
| Final documentation | [`docs/FINAL_DOCUMENTATION.md`](docs/FINAL_DOCUMENTATION.md) · [PDF](docs/FINAL_DOCUMENTATION.pdf) |

## Team

| Member | Role |
|---|---|
| Lhyzl Jhyn Dooma | Dev A – Dataset |
| Zym Makinano | Dev B – Training |
| Jerlyn T. Makiling | Dev C – Inference, color pipeline, testing |
| Krischelle Ann M. Mernilo | Dev D – Integration, docs, video |

## Quick start (v2)

```bash
pip install -r requirements-final.txt
git config core.hooksPath .githooks          # once per clone: blocks AI attribution lines in commits

# live webcam: YOLOv8 boxes + color names (keys: F freeze, C calibrate white, S switch camera, M mirror, P save, Q quit)
python inference.py --weights weights/best.pt --source 0 --show --track

# photos / folders / videos -> annotated outputs + predictions.csv
python inference.py --weights weights/best.pt --source test_media/unseen/images --conf 0.25 --save-dir results/unseen --csv

# training and evaluation (Colab T4; dataset from the Drive zip or Roboflow, see data/DATASET_CARD.md)
python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0 --optimizer AdamW --lr0 0.0001 --freeze 10
python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split test
```

Optional v2 web demo (Camera, Upload and Learn screens from the Figma design, Step C6):

```bash
python web_final.py --weights weights/best.pt --port 5000   # then open http://127.0.0.1:5000 (the webcam needs localhost)
```

It is not deployed: the free Render tier runs out of memory with torch. The midterm Render service stays as it is.

## Results (v2)

Detector (`weights/best.pt`, YOLOv8s, 40 epochs, Colab Tesla T4), from `results/metrics/metrics_{val,test}.json`:

| Split | Precision | Recall | mAP50 | mAP50-95 | Inference (ms/img, T4) |
|---|---|---|---|---|---|
| val | 0.602 | 0.577 | 0.577 | 0.416 | 10.0 |
| test | 0.599 | 0.579 | 0.540 | 0.377 | 10.1 |

Unseen group-captured media (34 photos + 3 videos, 39 objects, laptop CPU), from `results/unseen/summary.json`:

| Detection recall | False positives | Mean confidence | Color top-1 | Color top-2 | Midterm baseline | CPU ms/frame |
|---|---|---|---|---|---|---|
| 0.590 | 13 | 0.688 | 0.478 | 0.565 | 0.83 | 292.8 |

The midterm's 0.83 comes from 6 hand-placed trials, so the two color numbers are not from the same test; see
`docs/FINAL_DOCUMENTATION.md` §7.4 for the comparison and §8 for limitations.

## Repository layout

See `ai/CLAUDE.md` §3. Checks: `ruff check .`, `pytest -q`, `python scripts/verify_contracts.py --stream all`.
Rubric self-check: [`docs/RUBRIC_SELF_CHECK.md`](docs/RUBRIC_SELF_CHECK.md). Release tag: `v2.0-final`.

---

## Midterm baseline (v1, frozen)

CSC 126 - Computer Vision - Midterm Project

A Python + OpenCV desktop app that reads your laptop webcam, samples a
**Sampling Zone** in the centre of the frame, and tells you in plain words which
colours are on the object inside it - for example *"Navy Blue 62%, Red 25%,
White 13%"* - together with each colour's RGB and HEX value.

It is designed as an assistive tool for people with colour vision deficiency
(e.g. red-green colour blindness) who need a reliable colour name rather than a
guess.

### Features

- Live webcam loop with a clearly marked centre Sampling Zone
- Detects the **dominant colour and all secondary colours** in the zone
- Exact **percentage distribution** of each colour (always sums to 100%)
- Colour **name + RGB + HEX** for each colour, in a side analytics panel
- Perceptual colour matching in CIE-LAB against a 37-colour named lookup table
- Optional **object isolation** via background subtraction (segmentation mask)
- Optional gray-world **white balance** and **glare filtering** for tricky lighting
- Temporal smoothing so labels do not flicker
- Screenshot + CSV result logging for testing and the report
- Survives camera hiccups and processing errors without crashing

### Computer Vision techniques (midterm topics)

| Topic | Where it is used |
|-------|------------------|
| a. Image operations | BGR to HSV and BGR to LAB conversion, median + Gaussian blur, white balance |
| b. Image segmentation | Centre ROI crop, HSV glare threshold, background subtraction + morphology |
| d. Image analysis and transformation | K-Means clustering in LAB, Euclidean colour distance to a named palette, live bounding overlay and text labels |

### Requirements

- Python 3.9 or newer
- A working webcam (built-in laptop camera is fine)
- Windows, macOS, or Linux

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/colorblind-color-identifier.git
cd colorblind-color-identifier

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### How to run

```bash
python color_identifier.py
```

Hold an object so it fills the yellow-cornered **Sampling Zone**. The name and
share of the dominant colour appear under the box; the full breakdown appears in
the right-hand panel.

Optional arguments:

| Argument | Default | Meaning |
|----------|---------|---------|
| `--source FILE` | none | Use an image (`.png/.jpg`) or recorded video instead of the webcam (backup for demos) |
| `--camera N` | 0 | Camera index (try 1 if you have an external webcam) |
| `--width / --height` | 960 / 540 | Requested capture resolution |
| `--k N` | 4 | Number of K-Means clusters (2-6) |
| `--zone F` | 0.30 | Sampling Zone size as a fraction of the frame |
| `--every N` | 2 | Analyse every Nth frame (raise to speed up slow laptops) |
| `--alpha F` | 0.25 | Smoothing strength (lower = steadier) |
| `--no-mirror` | off | Disable the mirrored preview |

Example: `python color_identifier.py --camera 1 --k 5 --every 3`

No webcam, or want a repeatable test? Run it on the sample inputs:

```bash
python color_identifier.py --source samples/sample_red_white_blue.png
python color_identifier.py --source samples/sample_olive_navy.png
```

The same keys work (`b`, `w`, `k`, `s`, ...). Put the object in the middle of
the picture so it falls inside the Sampling Zone.

### Keyboard controls

| Key | Action |
|-----|--------|
| `q` or `ESC` | Quit |
| `SPACE` | Freeze / unfreeze the frame (good for screenshots) |
| `s` | Save a screenshot to `screenshots/` and log the result to `results_log.csv` |
| `b` | Capture the empty background (turns object isolation ON) |
| `c` | Clear the background (analyse the whole zone again) |
| `w` | Toggle gray-world white balance |
| `g` | Toggle glare filtering |
| `k` | Cycle the number of K-Means clusters (2-6) |
| `[` / `]` | Shrink / grow the Sampling Zone |
| `h` | Show / hide the on-screen key help |

### Tip: isolating an object from a busy background

1. Point the camera at the scene **without** the object in the zone.
2. Press `b` to capture the background.
3. Place the object in the zone. Only pixels that changed are analysed; the
   "Segmentation mask" thumbnail shows exactly what is being counted.
4. Keep the camera still after pressing `b`.

### Project structure

```
colorblind-color-identifier/
|-- color_identifier.py      # main application
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- samples/                 # sample input images (add your own photos/videos)
|-- docs/
|   |-- PROJECT_GUIDE.md     # team plan, rubric mapping, report template
|   `-- report/              # final report PDF goes here
`-- screenshots/             # test captures + results_log.csv
```

### Known limitations

- Colour names depend on lighting: warm or dim light shifts results (use `w`).
- Shiny or glossy surfaces create glare that looks white (use `g`).
- Webcams apply auto white balance and auto exposure, which can drift colours.
- The named palette has 37 colours; unusual shades snap to the nearest name.
- The tool reports colours on an object, not colour-vision-corrected images.

### Team

| Member | Role |
|--------|------|
| Member 1 | Core algorithm and processing engineer |
| Member 2 | Integration and UI/UX engineer |
| Member 3 | DevOps, documentation and QA specialist |

### License

Academic project for CSC 126. Add a license here if you plan to publish it.
