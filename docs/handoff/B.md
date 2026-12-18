# Handoff log: Dev B (Training)

Owner: **Dev B**. Only Dev B edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev B → Dev Y | request | status`

## Entries

2026-12-18 19:45 | from Dev B → Dev D | `requirements-final.txt` allows ultralytics 8.4.x, which writes plots as SVG with new names (`results.svg`, `BoxPR_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `BoxF1_curve.svg`, `confusion_matrix*.svg`) instead of the §4.6 `.png` names. Request: pin `ultralytics>=8.3.0,<8.4` so Colab (B2) produces the §4.6 files, or approve §4.6 accepting the 8.4 names (B4 `collect_training_artifacts.py` would then rasterize/rename) | open
2026-12-18 20:05 | from Dev B → Dev D | CI bug: `ai-attribution` push run fails after a rebase + force-push (which §7 requires) because `BEFORE..SHA` names a commit no longer in history (`fatal: Invalid revision range`, run 50290728607). The pull_request run passed. Suggest in `ci.yml`: if `git cat-file -e "$BEFORE^{commit}"` fails, fall back to `origin/main..$SHA` | open
2026-12-18 23:28 | from Dev B → Dev D | re: 2026-12-18 19:45 Dev B: no longer blocks B2. Notebook 02 installs `ultralytics==8.3.253` (inside the current range), tested on dataset v1: plots are `.png`. Curves are still named `BoxPR_curve.png` etc., so B4 `collect_training_artifacts.py` will copy them to the §4.6 names (no contract change). Still recommended: pin `ultralytics>=8.3.0,<8.4` in requirements-final.txt so everyone gets the same version | open
