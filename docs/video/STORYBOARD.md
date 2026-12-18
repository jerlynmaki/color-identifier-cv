# Video storyboard

Limit: **≤ 20:00** on YouTube (Unlisted or Public). Planned total: **19:30**, leaving a 0:30 buffer.
Long training runs and uploads are fast-forwarded and labeled "fast-forwarded" on screen.
Detailed narration lives in `docs/video/segment_{A,B,C}_*.md` (A5, B5, C5) and is merged into `SCRIPT.md` in D4.

## Overview

| Time | Length | Segment | Owner | Rubric item |
|---|---|---|---|---|
| 0:00–1:30 | 1:30 | Intro, members, midterm recap + failures | D | Members identified; Option 1 rationale |
| 1:30–6:00 | 4:30 | Dataset: version, Roboflow, YOLOv8 export, folder tree, data.yaml, samples | A | Instr #3 (20), Instr #4 (20) |
| 6:00–11:00 | 5:00 | Training: variant choice, train command, fast-forwarded training, metrics, graphs | B | Instr #5–#6 (30) |
| 11:00–17:30 | 6:30 | Testing: inference.py, unseen images/videos, confidences, failures, live webcam, before/after color fixes | C | Instr #7 (30); Option 1 improvements |
| 17:30–18:00 | 0:30 | UI redesign: midterm UI vs the Figma camera-first UI | D | Option 1 improvements |
| 18:00–19:00 | 1:00 | Limitations, conclusion | C/D | Instr #7 limitations; wrap-up |
| 19:00–19:30 | 0:30 | Buffer | — | — |
| **Total** | **19:30** | | | |

## Shot list

### 0:00–1:30 Intro (Dev D)
| Time | Screen | Talking points |
|---|---|---|
| 0:00–0:20 | Title slide: project title, CSC 126 Final, Option 1 | Project name and goal |
| 0:20–0:45 | Members slide (names + roles) or each member on camera | **Every member identified**, with their role |
| 0:45–1:15 | Midterm app (`color.py`) running with the Sampling Zone | What the midterm did; 5/6 trials correct (83%) |
| 1:15–1:30 | Slide: the 5 midterm failures → v2 plan (YOLOv8 + improved color) | Why Option 1; what is new |

### 1:30–6:00 Dataset (Dev A)
| Time | Screen | Talking points |
|---|---|---|
| 1:30–2:15 | Roboflow Universe page of the source dataset | Source, license, why it fits the use case |
| 2:15–4:00 | Roboflow version `colorid-objects` v1: preprocessing and augmentation settings | Each setting and its reason (tied to midterm failures); augmentation affects the detector only |
| 4:00–4:45 | Colab: `download_dataset.py`, then the folder tree (`tree.txt`) | YOLOv8 export layout: train/valid/test, images/labels |
| 4:45–5:20 | `data/data.yaml`, line by line | path, train/val/test, nc, names |
| 5:20–6:00 | `class_distribution.png`, `samples_*.png` grids | Split counts, class balance, sample annotations |

### 6:00–11:00 Training (Dev B)
| Time | Screen | Talking points |
|---|---|---|
| 6:00–6:45 | Variant table (n / s / m) | Why YOLOv8s |
| 6:45–7:30 | Colab: `train.py` command and config | Epochs 40, imgsz 640, batch 16, patience 50, seed 0 |
| 7:30–8:15 | Training console, **fast-forwarded** (labeled), start and end | Epoch progress, final epoch |
| 8:15–9:30 | `evaluate.py` console tables (val, test) | P, R, mAP50, mAP50-95, inference speed |
| 9:30–11:00 | `curves_labeled.png`, confusion matrix, PR curve | Interpretation: plateaus, over/underfitting, weakest classes |

### 11:00–17:30 Testing (Dev C)
| Time | Screen | Talking points |
|---|---|---|
| 11:00–12:00 | `inference.py` walkthrough (detect → `analyze_roi` → annotate) | Box replaces the Sampling Zone; label format |
| 12:00–13:30 | Annotated unseen images (`results/unseen/annotated/`) | Group-captured, disjoint from training; class, confidence, color |
| 13:30–14:15 | Annotated unseen video | Tracking + per-object EMA smoothing |
| 14:15–15:15 | `failure_gallery.png`, `confidence_hist.png` | Misses, false positives, likely causes |
| 15:15–16:30 | Live webcam demo (`--source 0 --show --track`) | Real-time behavior, FPS |
| 16:30–17:30 | `before_after.png`, `regression.csv` | Midterm failures fixed or not; v2 accuracy vs 83% |

### 17:30–18:00 UI redesign (Dev D)
| Time | Screen | Talking points |
|---|---|---|
| 17:30–17:45 | Midterm `color.py` window next to the Figma frames ([Figma](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1&t=rjSD9d3peG4xuLx6-1)) | Sampling Zone vs camera-first design |
| 17:45–18:00 | Live `inference.py` overlay (yellow boxes, `box 0.91 · Orange 62%` labels, toolbar); C6 screens if built | What changed for a colorblind user |

### 18:00–19:00 Limitations and conclusion (Dev C / Dev D)
| Time | Screen | Talking points |
|---|---|---|
| 18:00–18:40 | Limitations slide | Closed class set, illumination, transparent/reflective objects, no colorimeter |
| 18:40–19:00 | Closing slide: repo link, members | Summary of improvements; thanks |

## Recording notes
- Record at 1080p; enlarge terminal and notebook fonts so console tables are readable.
- Every number spoken on screen must come from a file in `results/`.
- Mark fast-forwarded parts with an on-screen label.
- Each owner records their segment; Dev D edits and checks the total length with
  `ffprobe -v error -show_entries format=duration -of csv=p=0 final.mp4`.
