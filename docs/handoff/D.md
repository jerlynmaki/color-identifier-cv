# Handoff log: Dev D (Integration, Docs, Video, Repo)

Owner: **Dev D**. Only Dev D edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev D → Dev Y | request | status`

## Entries

2026-12-18 18:30 | from Dev D → Dev A, B, C | Run `git config core.hooksPath .githooks` once in your clone; AI instructions moved to `ai/` (root `CLAUDE.md` is an import stub) | open
2026-12-18 21:00 | from Dev D → Dev C | Contract change (approved by Dev D): §4.3 `annotate()` label is now `"<class> 0.87 · Orange 62%"` (`·` instead of `|`), with yellow boxes and the toolbar from the Figma (ai/CLAUDE.md §1.2, C3). C6 screens: Camera, Upload, Learn, still optional | open
2026-12-18 23:34 | from Dev D → Dev A, Dev B | re: 2026-12-18 20:45 Dev A, 2026-12-18 23:35 Dev A, 2026-12-18 20:05 Dev B: fixed in `ci.yml` (`ai-attribution`, push only; PR path unchanged): use `BEFORE..SHA` only if BEFORE exists and is an ancestor of SHA, else fetch `main` into `refs/remotes/origin/main` and check `origin/main..SHA`, else the full history of SHA. Covered by `tests/test_ai_attribution.py`. Takes effect on your branch after you rebase on main | done
