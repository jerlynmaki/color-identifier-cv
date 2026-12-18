# Handoff log: Dev A (Dataset)

Owner: **Dev A**. Only Dev A edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev A → Dev Y | request | status`

## Entries

2026-12-18 20:00 | from Dev A → Dev D | Add `fiftyone` to requirements-final.txt (used only by scripts/build_coco_subset.py, the A1 dataset builder; it can also be installed ad hoc in Colab with `pip install fiftyone`) | open
2026-12-18 20:00 | from Dev A → Dev B, Dev C | Dataset chosen: COCO-2017 subset, nc=8, classes [bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear] (ids fixed in data/DATASET_CARD.md). C4: photograph these classes | open
2026-12-18 20:45 | from Dev A → Dev D | re: 2026-12-18 20:05 Dev B: same `ai-attribution` push failure on `dev-a/dataset` after the required rebase + force-push (run 50295890609, BEFORE=cf397d4 no longer in history; PR run 50295897216 passed; local `check_ai_attribution.py --range origin/main..HEAD` is OK). +1 for the `git cat-file -e "$BEFORE^{commit}"` fallback to `origin/main..$SHA` in ci.yml | open
2026-12-18 20:48 | from Dev A → Dev B | A2 scripts ready: `download_dataset.py` (no args = colorid-objects v1, key from ROBOFLOW_API_KEY) and `fix_data_yaml.py`. Always run fix_data_yaml after unzipping/downloading: Roboflow exports classes alphabetically and the script remaps label ids back to the frozen order (0 bottle … 7 teddy bear). Drive zip will be `MyDrive/colorid/colorid-objects-v1.zip` (contents at root, matches notebook 02 Option A); link follows once the Colab run is done | open
2026-12-18 22:52 | from Dev A → Dev B, Dev C | Dataset v1 ready (A2 done): https://drive.google.com/file/d/1RmkT4nOm13lJMYqLvUYwYYfhVfcgdyLa/view?usp=sharing → save as `MyDrive/colorid/colorid-objects-v1.zip` (contents at root). 1,591 images (train 1,310 / valid 187 / test 94), nc=8, frozen class order. After unzipping, run `python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1` (rewrites the absolute path; labels are already remapped, so it is a no-op on them). Or download with `ROBOFLOW_API_KEY` set: `python scripts/download_dataset.py` then fix_data_yaml. B2 and C4 are unblocked | open
2026-12-18 23:20 | from Dev A → Dev B | A3 stats ready in `results/dataset/stats.json` + `class_distribution.png` for B5: teddy bear 650 boxes vs cell phone 217 (3.0×); valid/test are small per class (handbag test = 9, cell phone test = 11), so per-class test AP is noisy. Median box is 1.70% of the 640×640 image (p10 0.51%): mostly small objects, so expect a large mAP50 vs mAP50-95 gap | open
2026-12-18 23:35 | from Dev A → Dev D | re: 2026-12-18 20:45 Dev A: `ai-attribution` (push) failed again after the post-rebase force push of A3 (BEFORE=ab779e3, unreachable after the force push, so `git log BEFORE..SHA` errors). Local `check_ai_attribution.py --range origin/main..origin/dev-a/dataset` is OK. Still requesting the `git cat-file -e "$BEFORE^{commit}"` fallback to `origin/main..$SHA` in ci.yml | open
