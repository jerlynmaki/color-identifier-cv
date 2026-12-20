# Rubric self-check

Owner: **Dev D (Krischelle Ann M. Mernilo)**, Step D5, 2026-12-20.
Video: https://youtu.be/W-J3-hKznVU (Unlisted; it opens without signing in, title checked on 2026-12-20).

Each rubric row is mapped to its evidence: a documentation section in `docs/FINAL_DOCUMENTATION.md` (PDF:
`docs/FINAL_DOCUMENTATION.pdf`), a video time code and the files behind it. Every number below comes from a file
in `results/`. Time codes are the planned ones from `docs/video/SCRIPT.md`; the uploaded cut follows that script.

## Graded rows (100 pts)

| Rubric row | Pts | Doc section | Video | Files | Self-score | Gap → fix |
|---|---|---|---|---|---|---|
| Dataset Version Creation (Instr #3): preprocessing + augmentation, documented | 20 | §4.1–4.2 | 1:45–4:30 (augmentation reasons 3:20–4:15) | `data/DATASET_CARD.md` (candidates, license, version recipe), `results/dataset/roboflow_{version,preprocessing,augmentation,split}.png`, `results/dataset/samples_train_aug_pair.png` | 20 (top band) | None. Each preprocessing and augmentation step has a reason tied to a midterm failure; the doc states that augmentation trains the detector only. |
| Dataset Download & Structure Exploration (Instr #4): YOLOv8 folders, data.yaml, classes, splits, sample annotations | 20 | §4.3–4.5 | 4:30–6:00 | `data/data.yaml`, `results/dataset/tree.txt`, `stats.json` (1,591 images: train 1,310 / valid 187 / test 94; 3,325 boxes; `label_errors` 0), `class_distribution.png`, `bbox_size_hist.png`, `samples_{train,valid,test}.png` | 20 (top band) | None. data.yaml is explained line by line; every class appears in each sample grid. |
| Model Training Using a YOLOv8 Variant (Instr #5–#6): justified variant, training demo, P/R/mAP50/speed, labeled graphs | 30 | §5.1–5.3, §6 | 6:10–8:50 (fast-forwarded clips 7:25–7:55, labeled "First run" + "Fast-forwarded"), 8:50–11:00 | `train.py`, `evaluate.py`, `notebooks/02_train_colab.ipynb`, `results/training/` (`args.yaml`, `curves_labeled.png`, `runs_compared.png`, confusion matrices, PR curve), `results/metrics/metrics_{val,test}.json` + console screenshots | 30 (top band) | Recorded clips show the first run, not the final one; they are labeled on screen and the doc (§5.3) explains the three runs. Test mAP50 0.540 is modest; §6 explains why (small objects, book/handbag/backpack, mAP50 vs mAP50-95 gap). |
| Testing the Trained Model on New Data (Instr #7): best.pt, group-captured media, confidences, errors, limitations | 30 | §7.1–7.4, §8 | 11:10–17:30 (live webcam 15:45–16:45), limitations 18:00–18:35 | `inference.py`, `test_media/unseen/manifest.csv`, `results/unseen/summary.json` (34 photos + 3 videos, 39 objects, recall 0.590, 13 FP, mean conf 0.688), `disjoint_check.txt` (PASS), `annotated/`, `failure_gallery.png`, `confidence_hist.png` | 30 (top band) | Uses `weights/best.pt` only. Every miss and false positive has a likely cause (§7.3). Color top-1 0.478 is below the midterm's 0.83; §7.4 says the two tests differ (6 hand-placed trials vs 39 detected objects) instead of hiding it. |

## Gate deliverables

| Gate | Evidence | Status |
|---|---|---|
| Short documentation | `docs/FINAL_DOCUMENTATION.md` + `.pdf` (12 pages; members, dataset credit, metrics, testing, limitations, code) | ✅ |
| Video ≤ 20 min on YouTube (Public/Unlisted) | https://youtu.be/W-J3-hKznVU, Unlisted, opens logged-out; script plans 19:00 + 0:30 buffer | ✅ (length: the edited file was cut to the script; confirm the YouTube length reads under 20:00 once processing ends) |
| Python code: training + inference, clean and documented | `train.py`, `evaluate.py`, `inference.py`, `colorid/`; `--help` on every script; `ruff check .` and `pytest -q` pass; CI (`.github/workflows/ci.yml`) | ✅ |
| All members identified | Doc §1 (names + roles), video 0:20–0:45, name tags at 1:30 / 6:00 / 11:00, closing slide 18:35–19:00, YouTube title | ✅ |
| Option 1: additional work and improvements | Doc §3 (improvements table), §3.1 (UI redesign), `results/color/regression.csv` (4 of 5 synthetic failure cases fixed, 8 of 8 controls kept; real stand-ins: 2 of 4 kept, 2 not fixed), `before_after.png`; optional web demo `web_final.py` (C6) | ✅ |
| Dataset credit | Doc §4.1 and §10, README: COCO 2017, https://cocodataset.org, annotations CC BY 4.0, images Flickr terms of use | ✅ |
| Link in the class Google Sheet before Dec 20, 2026, 11:59 PM | — | ☐ humans: paste https://youtu.be/W-J3-hKznVU into the sheet |

## Known gaps (not below the top band, but written down)

1. **Figma frame image in §3.1.** The doc links the Figma file and compares the two UIs in a table, and Figure 3.2
   shows the v2 overlay on a real photo. The exported Figma frame (`docs/assets/figma_camera.png`) and a midterm UI
   screenshot are not in the doc: the Figma export hit the Starter-plan limit and the midterm report is not in the
   repo. Fix: export frame "A1 · Daylight (Light)" as PNG 2x, add it under §3.1, re-export the PDF.
2. **Midterm report PDF** (`docs/report/`) is not committed (Dev C's request, open in `docs/handoff/D.md`). The
   midterm numbers in `scripts/color_regression.py` cite it. Fix: whoever has the PDF commits it.
3. **ultralytics version.** Training ran on 8.3.253 (Colab) and local inference and tests on 8.4.249. Both are inside
   `ultralytics>=8.3.0,<9`, so the range is kept rather than pinned to `<8.4`.
