# Handoff log: Dev A (Dataset)

Owner: **Dev A**. Only Dev A edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev A → Dev Y | request | status`

## Entries

2026-12-18 20:00 | from Dev A → Dev D | Add `fiftyone` to requirements-final.txt (used only by scripts/build_coco_subset.py, the A1 dataset builder; it can also be installed ad hoc in Colab with `pip install fiftyone`) | open
2026-12-18 20:00 | from Dev A → Dev B, Dev C | Dataset chosen: COCO-2017 subset, nc=8, classes [bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear] (ids fixed in data/DATASET_CARD.md). C4: photograph these classes | open
2026-12-18 20:45 | from Dev A → Dev D | re: 2026-12-18 20:05 Dev B: same `ai-attribution` push failure on `dev-a/dataset` after the required rebase + force-push (run 50295890609, BEFORE=cf397d4 no longer in history; PR run 50295897216 passed; local `check_ai_attribution.py --range origin/main..HEAD` is OK). +1 for the `git cat-file -e "$BEFORE^{commit}"` fallback to `origin/main..$SHA` in ci.yml | open
