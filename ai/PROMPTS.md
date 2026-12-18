# PROMPTS.md: One-Line Terminal Prompts (execution order)

Paste one line at a time into Claude Code. Each line runs exactly one step under the rules in `ai/CLAUDE.md` §0.
Global order: D1 → (A1, B1, C1, D2) → A2 → (B2, A3, C2, C4) → … → D5. See `ai/CLAUDE.md` §6.
First time in a clone: `git config core.hooksPath .githooks` (blocks AI attribution lines in commits).

## Dev D (start here)
- I'm Dev D, proceed with Step 1  # Repo scaffold, ai/ folder, AI-free commit hook + CI check, .gitignore, requirements-final.txt, CI, verify_contracts.py, branches (BLOCKS ALL)
- I'm Dev D, proceed with Step 2  # FINAL_DOCUMENTATION.md skeleton + 20-min video STORYBOARD.md
- I'm Dev D, proceed with Step 3  # Merge A/B/C PRs, assemble final documentation, export PDF/DOCX (needs A5, B5, C5)
- I'm Dev D, proceed with Step 4  # Full timed video SCRIPT.md + recording/YouTube upload checklist
- I'm Dev D, proceed with Step 5  # RUBRIC_SELF_CHECK.md, README links, tag v2.0-final, Google Sheet submission

## Dev A
- I'm Dev A, proceed with Step 1  # Dataset selection + license/bbox/size check → data/DATASET_CARD.md
- I'm Dev A, proceed with Step 2  # Roboflow v1: preprocessing + augmentation + YOLOv8 export + data.yaml (unblocks B2, C4)
- I'm Dev A, proceed with Step 3  # Folder tree, split/class stats, bbox sizes → results/dataset/
- I'm Dev A, proceed with Step 4  # Representative image grids with ground-truth boxes (train/valid/test)
- I'm Dev A, proceed with Step 5  # docs/sections/01_dataset.md + video segment A notes

## Dev B
- I'm Dev B, proceed with Step 1  # YOLOv8s justification + train.py + coco8 smoke test
- I'm Dev B, proceed with Step 2  # Full training: yolov8s, 40 epochs, imgsz 640 on Colab → weights/best.pt (needs A2)
- I'm Dev B, proceed with Step 3  # evaluate.py: P, R, mAP50, mAP50-95, speed on val + test → results/metrics/
- I'm Dev B, proceed with Step 4  # Collect Ultralytics plots + labeled curves_labeled.png → results/training/
- I'm Dev B, proceed with Step 5  # docs/sections/02_training.md (interpretation) + video segment B notes

## Dev C
- I'm Dev C, proceed with Step 1  # Refactor midterm color pipeline into colorid/ (analyze_roi contract) + tests
- I'm Dev C, proceed with Step 2  # Fix midterm failures (WB, dark-blue, shade merge, glass, palette, adaptive K) + regression.csv
- I'm Dev C, proceed with Step 3  # inference.py: YOLOv8 detection + per-box color + webcam/video/image + CSV
- I'm Dev C, proceed with Step 4  # Unseen capture plan + manifest.csv + disjointness check vs training set
- I'm Dev C, proceed with Step 5  # Test best.pt on unseen media, score vs manifest, failures, limitations, 03_testing.md (needs B2)
- I'm Dev C, proceed with Step 6  # (Optional) web_final.py v2 demo

## Utilities (any dev)
- status  # all steps, owners, state, blockers
- what's next for Dev A  # next unblocked step for Dev A
- what's next for Dev B  # next unblocked step for Dev B
- what's next for Dev C  # next unblocked step for Dev C
- what's next for Dev D  # next unblocked step for Dev D
- show blockers  # steps waiting on hard dependencies
- verify contracts  # run scripts/verify_contracts.py --stream all
- verify contracts for Dev B  # stream-specific contract check
- rubric check  # current evidence vs rubric rows and estimated band
- explain Step C-5  # show a step's spec without executing it
- I'm Dev A, prepare PR for Step 2  # fill PR template from the diff (no PR opened unless told)
- I'm Dev C, sync with main  # fetch + rebase own branch
- I'm Dev B, request contract change: add per-class AP table to metrics JSON  # logs to docs/handoff/B.md only
- time check  # time left to Dec 20, 2026, 11:59 PM vs critical path
