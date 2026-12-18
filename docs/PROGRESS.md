# Progress

Each dev edits **only their own rows** (ai/CLAUDE.md §2). Status: `todo` | `in progress` | `blocked` | `done`.

| Step | Owner | Title | Status | Date | Notes |
|---|---|---|---|---|---|
| A1 | Dev A | Dataset selection + license check | done | 2026-12-18 | COCO-2017 8-class subset chosen over 2 Roboflow candidates; CC BY 4.0 quoted; classes frozen (nc=8); raw counts pending the Colab build run |
| A2 | Dev A | Dataset version (preprocess + augment) + YOLOv8 export | done | 2026-12-18 | Roboflow `colorid-objects` v1: 936 source images → 1,591 (train 1,310 / valid 187 / test 94; 70/20/10 before ×2 train aug); nc=8, ids remapped to the frozen order; recipe + counts in DATASET_CARD §6; 4 `results/dataset/roboflow_*.png`; Drive zip link in handoff/A.md |
| A3 | Dev A | Structure exploration + dataset statistics | done | 2026-12-18 | `dataset_stats.py` on the v1 Drive export: train 1,310 img / 2,731 boxes, valid 187 / 422, test 94 / 172 (1,591 / 3,325, matches A2); label_errors 0; bbox area p10/p50/p90 = 0.51/1.70/15.62% (320 boxes < 0.5% after letterboxing); `stats.json`, `class_distribution.png`, `bbox_size_hist.png`, `tree.txt` |
| A4 | Dev A | Representative images + annotations | done | 2026-12-18 | `visualize_labels.py` (seed 0): 3×3 grids `samples_{train,valid,test}.png`, all 8 classes in each, class-name tag on every box + legend; boxes match objects on spot-check; `samples_train_aug_pair.png` = 2 augmented outputs of one source (Roboflow's train export has no un-augmented source). COCO label noise seen: one glass boxed as both bottle and cup (000000447170) |
| A5 | Dev A | Dataset doc section + video segment A | done | 2026-12-18 | `01_dataset.md` (§4.1–4.5 matching the final-doc headings: source/license, recipe tables with failure-linked reasons, tree + data.yaml line by line, split/class tables, 6 figures, new vs midterm); `segment_A_dataset.md` 1:30–6:00, 12 beats, 532 words (≈3:48–4:06 read aloud); all numbers from `stats.json` / DATASET_CARD; verify_contracts A: 17 PASS, 0 WARN, 0 FAIL |
| B1 | Dev B | Variant selection + train.py + smoke test | done | 2026-12-18 | YOLOv8s justified (02_training.md table); `train.py` + Colab notebook 02; coco8 1-epoch smoke test wrote `runs/detect/train/weights/best.pt` (CPU, ultralytics 8.4.246); fixed 8.4 nesting relative `project` (runs/detect/runs/detect) |
| B2 | Dev B | Full training run (Colab GPU) | done | 2026-12-19 | Final run: AdamW lr 0.0001, first 10 layers frozen, 40/40 epochs on Colab T4 in 0.249 h (ultralytics 8.3.253), best epoch 10; replaces the first run (auto lr, val mAP50 0.317), kept in `results/training/run1_auto_lr/`. Run zips on Drive; start/end clips show the first run |
| B3 | Dev B | Validation + metrics export | done | 2026-12-19 | Final run: val P 0.602 R 0.577 mAP50 0.577 mAP50-95 0.416; test P 0.599 R 0.579 mAP50 0.540 mAP50-95 0.377; 10.0/10.1 ms inference on Tesla T4; JSONs, logs and console screenshots in `results/metrics/` |
| B4 | Dev B | Training graphs (labeled) | done | 2026-12-19 | 12/12 §4.6 artifacts from the final run in `results/training/`; `curves_labeled.png` labeled on all 6 panels; `runs_compared.png` compares the 3 runs |
| B5 | Dev B | Training doc section + video segment B | done | 2026-12-19 | `02_training.md` (3-run comparison, every graph interpreted, limits stated); segment B script fits the 5:00 slot |
| C1 | Dev C | Refactor midterm pipeline into colorid/ | done | 2026-12-18 | `colorid/` per §4.3; 77-shade palette CSV; 37 tests pass; names match color.py on synthetic patches and all 4 `samples/` images |
| C2 | Dev C | Color fixes for midterm failures + regression | in progress | 2026-12-18 | v2 fixes + 145-shade palette + `color_regression.py` done; synthetic sims: 4/5 failures fixed (F4 glass not), 0/8 controls regressed; 83 tests pass. **Pending:** real re-shoots in `test_media/unseen/regression/cases.csv` |
| C3 | Dev C | inference.py: YOLOv8 + color | in progress | 2026-12-18 | `inference.py` (image/folder/video/webcam, ByteTrack + EMA, predictions.csv merge, Figma overlay + side panel), notebook, 11 tests (94 total pass). Verified with `yolov8s.pt` on images + video + `--track`. **Pending:** live webcam check on a laptop |
| C4 | Dev C | Unseen test set + disjointness check | in progress | 2026-12-18 | `check_unseen_disjoint.py` (pHash + mirror vs all v1 splits, video frames 1/s, manifest schema + coverage report) verified on synthetic fixtures (planted mirrored/resized leak caught at distance 0; distinct scenes ≥ 16); capture plan + manifest guide in `test_media/unseen/README.md`. **Pending:** group photo/video shoot, manifest rows, real run → `results/unseen/disjoint_check.txt` |
| C5 | Dev C | Unseen testing + error analysis + limitations | todo | | |
| C6 | Dev C | (Optional) v2 web demo | todo | | |
| D1 | Dev D | Repo scaffold, ai/ folder, AI-free commit checks, CI, contracts, branches | done | 2026-12-18 | Scaffold + ai/ + commit-msg hook + CI on `dev-d/docs`; merge to main pending |
| D2 | Dev D | Documentation skeleton + video storyboard | done | 2026-12-18 | Skeleton (10 sections, sources named), storyboard 19:30, members + roles filled |
| D3 | Dev D | Merge streams + assemble final documentation | todo | | |
| D4 | Dev D | Full video script + recording/upload checklist | todo | | |
| D5 | Dev D | Rubric self-check + release | todo | | |
