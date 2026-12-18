# Handoff log

**Append-only.** One line per entry: `YYYY-MM-DD HH:MM | from Dev X → Dev Y | request | status`.
Status: `open` | `accepted` | `done` | `rejected (reason)`. Contract changes (ai/CLAUDE.md §4) need Dev D's approval here.

## Risk register

| # | Risk | Owner | Mitigation | Status |
|---|---|---|---|---|
| R1 | Option 1 + a newly added public dataset may not be accepted (midterm had no dataset) | Dev D | Confirm with the instructor before Dec 19; add the dataset to the class Google Sheet | open |
| R2 | A2 or B2 slips and delays the critical path (D1 → A1 → A2 → B2 → C5 → D3 → D4 → D5) | Dev A, Dev B | COCO-2017 subset fallback (A1); start B2 as soon as the export lands | open |
| R3 | Colab GPU session times out during training | Dev B | Save runs/ to Drive each epoch; `patience=50`, 40 epochs ≈ 1 h on T4 | open |
| R4 | Unseen media overlaps the training set | Dev C | `scripts/check_unseen_disjoint.py` must pass (C4) | open |
| R5 | AI attribution lines slip into commits or PR bodies | All | `git config core.hooksPath .githooks` once per clone; CI job `ai-attribution` | open |

## Entries

2026-12-18 18:30 | from Dev D → Dev A, B, C | Run `git config core.hooksPath .githooks` once in your clone; AI instructions moved to `ai/` (root `CLAUDE.md` is an import stub) | open
2026-12-18 19:45 | from Dev B → Dev D | `requirements-final.txt` allows ultralytics 8.4.x, which writes plots as SVG with new names (`results.svg`, `BoxPR_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `BoxF1_curve.svg`, `confusion_matrix*.svg`) instead of the §4.6 `.png` names. Request: pin `ultralytics>=8.3.0,<8.4` so Colab (B2) produces the §4.6 files, or approve §4.6 accepting the 8.4 names (B4 `collect_training_artifacts.py` would then rasterize/rename) | open
2026-12-18 21:00 | from Dev D → Dev C | Contract change (approved by Dev D): §4.3 `annotate()` label is now `"<class> 0.87 · Orange 62%"` (`·` instead of `|`), with yellow boxes and the toolbar from the Figma (ai/CLAUDE.md §1.2, C3). C6 screens: Camera, Upload, Learn, still optional | open
2026-12-18 20:05 | from Dev B → Dev D | CI bug: `ai-attribution` push run fails after a rebase + force-push (which §7 requires) because `BEFORE..SHA` names a commit no longer in history (`fatal: Invalid revision range`, run 50290728607). The pull_request run passed. Suggest in `ci.yml`: if `git cat-file -e "$BEFORE^{commit}"` fails, fall back to `origin/main..$SHA` | open
