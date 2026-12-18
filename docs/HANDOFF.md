# Handoff log (index)

Requests between devs live in **one file per dev**, so two branches never append to the same file and rebases
cannot conflict:

| File | Owner | Holds |
|---|---|---|
| [`docs/handoff/A.md`](handoff/A.md) | Dev A | entries `from Dev A → …` |
| [`docs/handoff/B.md`](handoff/B.md) | Dev B | entries `from Dev B → …` |
| [`docs/handoff/C.md`](handoff/C.md) | Dev C | entries `from Dev C → …` |
| [`docs/handoff/D.md`](handoff/D.md) | Dev D | entries `from Dev D → …` |

## Rules

- **Edit only your own file**, `docs/handoff/<your letter>.md`, and only by **appending a line at the bottom**.
  Never edit, reorder or delete an existing line, in your file or anyone else's.
- One line per entry: `YYYY-MM-DD HH:MM | from Dev X → Dev Y | request | status`. `X` must be the file's letter.
  Status: `open` | `accepted` | `done` | `rejected (reason)`.
- **Replying or changing a status:** the dev who answers appends a new line to *their own* file that starts the
  request field with `re: <date time of the original> Dev <X>`, e.g.
  `2026-12-19 09:00 | from Dev D → Dev B | re: 2026-12-18 19:45 Dev B: pinned ultralytics <8.4 | done`.
  The latest reply gives the current status.
- Contract changes (ai/CLAUDE.md §4) need Dev D's approval, written as such a reply in `docs/handoff/D.md`.
- Do not add entries to this file. Only Dev D edits it (index and risk register).
- `python scripts/verify_contracts.py` checks the format, that each line sits in its sender's file, time order, and
  (against `origin/main`) that a file was only appended to.

## Risk register

| # | Risk | Owner | Mitigation | Status |
|---|---|---|---|---|
| R1 | Option 1 + a newly added public dataset may not be accepted (midterm had no dataset) | Dev D | Confirm with the instructor before Dec 19; add the dataset to the class Google Sheet | open |
| R2 | A2 or B2 slips and delays the critical path (D1 → A1 → A2 → B2 → C5 → D3 → D4 → D5) | Dev A, Dev B | COCO-2017 subset fallback (A1); start B2 as soon as the export lands | open |
| R3 | Colab GPU session times out during training | Dev B | Save runs/ to Drive each epoch; `patience=50`, 40 epochs ≈ 1 h on T4 | open |
| R4 | Unseen media overlaps the training set | Dev C | `scripts/check_unseen_disjoint.py` must pass (C4) | open |
| R5 | AI attribution lines slip into commits or PR bodies | All | `git config core.hooksPath .githooks` once per clone; CI job `ai-attribution` | open |
