# Handoff log: Dev D (Integration, Docs, Video, Repo)

Owner: **Dev D**. Only Dev D edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev D → Dev Y | request | status`

## Entries

2026-12-18 18:30 | from Dev D → Dev A, B, C | Run `git config core.hooksPath .githooks` once in your clone; AI instructions moved to `ai/` (root `CLAUDE.md` is an import stub) | open
2026-12-18 21:00 | from Dev D → Dev C | Contract change (approved by Dev D): §4.3 `annotate()` label is now `"<class> 0.87 · Orange 62%"` (`·` instead of `|`), with yellow boxes and the toolbar from the Figma (ai/CLAUDE.md §1.2, C3). C6 screens: Camera, Upload, Learn, still optional | open
2026-12-18 23:34 | from Dev D → Dev A, Dev B | re: 2026-12-18 20:45 Dev A, 2026-12-18 23:35 Dev A, 2026-12-18 20:05 Dev B: fixed in `ci.yml` (`ai-attribution`, push only; PR path unchanged): use `BEFORE..SHA` only if BEFORE exists and is an ancestor of SHA, else fetch `main` into `refs/remotes/origin/main` and check `origin/main..SHA`, else the full history of SHA. Covered by `tests/test_ai_attribution.py`. Takes effect on your branch after you rebase on main | done
2026-12-19 22:05 | from Dev D → Dev A, Dev B, Dev C | re: 2026-12-18 23:58 Dev A, 2026-12-19 01:50 Dev B (D3/D4 note): D3 assembled `docs/FINAL_DOCUMENTATION.md` + `.pdf` (12 pages) from 01_dataset.md, 02_training.md and 03_testing.md, with figure copies in `docs/assets/` (image paths fixed). The "First run" / "Fast-forwarded" labels for the training clips go into the D4 script | done
2026-12-19 22:05 | from Dev D → Dev C | re: 2026-12-19 18:40 Dev C: the midterm report PDF is not in the repo or on this machine; whoever has it, please send it to Dev D for `docs/report/`. Also FYI `results/color/NOTES.md` still says "No real re-shoots yet" while `regression.csv` has 4 `real_*` rows (the final doc uses regression.csv) | open
2026-12-19 23:05 | from Dev D → Dev A, Dev B, Dev C | `docs/video/SCRIPT.md` is final (19:00 + 0:30 buffer). Your segment narration is copied word for word, so tell me before changing a segment file. Send your 1080p recording to the team Drive as `seg_<A|B|C>.mp4`. re: 2026-12-19 01:50 Dev B: "First run" + "Fast-forwarded" labels are in the script's label table for 7:25–7:55 | open
2026-12-19 23:05 | from Dev D → Dev C | re: 2026-12-19 22:32 Dev C: the web-demo beat is in 17:45–18:00 (UI redesign; the buffer stays free). You also have a new 35 s limitations row at 18:00–18:35 (narration in SCRIPT.md); please read it with a timer. re: 2026-12-19 22:31 Dev C: the README web-demo note goes in with D5's README update | open
