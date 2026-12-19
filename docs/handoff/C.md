# Handoff log: Dev C (Inference + Color + Testing)

Owner: **Dev C**. Only Dev C edits this file, and only by **appending a new line at the bottom**.
Never edit or delete an existing line. Index, rules and risk register: [`docs/HANDOFF.md`](../HANDOFF.md).

Format: `YYYY-MM-DD HH:MM | from Dev C → Dev Y | request | status`

## Entries

2026-12-18 23:00 | from Dev C → Dev D | Please add `lap>=0.5.12` to requirements-final.txt: `inference.py --track` (ByteTrack) needs it, and without it ultralytics pip-installs it at run time | open
2026-12-19 18:40 | from Dev C → Dev D | Please commit the midterm report (PDF) to docs/report/: scripts/color_regression.py MIDTERM_REPORTED cites its Figs. 2–5 (Pink 47/Purple 37/Blue 16, Cyan 71/Blue 29, Black 100, Khaki 36.5) and the folder is empty | open
2026-12-19 22:30 | from Dev C → Dev D | Please add `flask>=3.0.0` to requirements-final.txt: the optional web demo `web_final.py` (Step C6) needs it (it is already in the frozen requirements-render.txt) | open
2026-12-19 22:31 | from Dev C → Dev D | Please add to README: run the optional v2 web demo with `python web_final.py --weights weights/best.pt --port 5000`, open http://127.0.0.1:5000 (webcam needs localhost); it is not deployed because the free Render tier runs out of memory with torch, and the midterm Render service stays as it is | open
2026-12-19 22:32 | from Dev C → Dev D | Optional ≤ 25 s web-demo beat for the 19:00–19:30 buffer is in the editor notes of docs/video/segment_C_testing.md; place it in SCRIPT.md only if time allows | open
