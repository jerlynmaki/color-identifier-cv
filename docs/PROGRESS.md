# Progress

Each dev edits **only their own rows** (ai/CLAUDE.md §2). Status: `todo` | `in progress` | `blocked` | `done`.

| Step | Owner | Title | Status | Date | Notes |
|---|---|---|---|---|---|
| A1 | Dev A | Dataset selection + license check | done | 2026-12-18 | COCO-2017 8-class subset chosen over 2 Roboflow candidates; CC BY 4.0 quoted; classes frozen (nc=8); raw counts pending the Colab build run |
| A2 | Dev A | Dataset version (preprocess + augment) + YOLOv8 export | in progress | 2026-12-18 | `download_dataset.py`, `fix_data_yaml.py` (remaps Roboflow alphabetical ids to frozen order; tested on a fake export), notebook 01, `data/data.yaml` (nc=8), version recipe in DATASET_CARD §6. **Pending (Colab + Roboflow UI):** build/upload, generate v1, download, counts, roboflow_*.png screenshots, Drive zip link |
| A3 | Dev A | Structure exploration + dataset statistics | todo | | |
| A4 | Dev A | Representative images + annotations | todo | | |
| A5 | Dev A | Dataset doc section + video segment A | todo | | |
| B1 | Dev B | Variant selection + train.py + smoke test | done | 2026-12-18 | YOLOv8s justified (02_training.md table); `train.py` + Colab notebook 02; coco8 1-epoch smoke test wrote `runs/detect/train/weights/best.pt` (CPU, ultralytics 8.4.246); fixed 8.4 nesting relative `project` (runs/detect/runs/detect) |
| B2 | Dev B | Full training run (Colab GPU) | todo | | |
| B3 | Dev B | Validation + metrics export | todo | | |
| B4 | Dev B | Training graphs (labeled) | todo | | |
| B5 | Dev B | Training doc section + video segment B | todo | | |
| C1 | Dev C | Refactor midterm pipeline into colorid/ | done | 2026-12-18 | `colorid/` per §4.3; 77-shade palette CSV; 37 tests pass; names match color.py on synthetic patches and all 4 `samples/` images |
| C2 | Dev C | Color fixes for midterm failures + regression | in progress | 2026-12-18 | v2 fixes + 145-shade palette + `color_regression.py` done; synthetic sims: 4/5 failures fixed (F4 glass not), 0/8 controls regressed; 83 tests pass. **Pending:** real re-shoots in `test_media/unseen/regression/cases.csv` |
| C3 | Dev C | inference.py: YOLOv8 + color | in progress | 2026-12-18 | `inference.py` (image/folder/video/webcam, ByteTrack + EMA, predictions.csv merge, Figma overlay + side panel), notebook, 11 tests (94 total pass). Verified with `yolov8s.pt` on images + video + `--track`. **Pending:** live webcam check on a laptop |
| C4 | Dev C | Unseen test set + disjointness check | todo | | |
| C5 | Dev C | Unseen testing + error analysis + limitations | todo | | |
| C6 | Dev C | (Optional) v2 web demo | todo | | |
| D1 | Dev D | Repo scaffold, ai/ folder, AI-free commit checks, CI, contracts, branches | done | 2026-12-18 | Scaffold + ai/ + commit-msg hook + CI on `dev-d/docs`; merge to main pending |
| D2 | Dev D | Documentation skeleton + video storyboard | done | 2026-12-18 | Skeleton (10 sections, sources named), storyboard 19:30, members + roles filled |
| D3 | Dev D | Merge streams + assemble final documentation | todo | | |
| D4 | Dev D | Full video script + recording/upload checklist | todo | | |
| D5 | Dev D | Rubric self-check + release | todo | | |
