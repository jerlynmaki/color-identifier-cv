# Unseen test set: capture plan and manifest guide (Step C4)

Owner: Dev C. These photos and clips are taken by the group and must **never** go into the
training dataset. `scripts/check_unseen_disjoint.py` checks this (rubric Instr #7).

## 1. What to capture

Classes (frozen, `data/data.yaml`): `bottle`, `cup`, `book`, `cell phone`, `backpack`, `handbag`, `umbrella`, `teddy bear`.

| Target | Minimum | Notes |
|---|---|---|
| Photos | **≥ 30** in `images/` | JPG or PNG, phone or laptop camera |
| Videos | **2–3** in `videos/`, 10–30 s each | ≤ 25 MB each. Larger clips go on the team Drive, linked in `notes` |
| Each class | **≥ 3 objects** across all media | 8 classes × 3 = 24 objects minimum |
| Lighting | some of each: `daylight`, `warm_indoor`, `dim` | `mixed` is also allowed, e.g. window light plus a lamp |
| Midterm failure objects | **all 4** | orange vitamin box, dark blue item, navy logo shirt, glass bottle |
| Negatives | ≥ 2 photos | scenes with none of the 8 classes (a desk, a wall, a chair) |
| Multi-object scenes | ≥ 3 photos | 2–4 target objects in one frame |

Shot checklist:
- Shoot handheld, as the app will be used: an object held up 30–80 cm from the camera, with some photos from farther away.
- Vary the background (plain wall, cluttered desk, fabric). Some backgrounds should share the object's color.
- Use **your own** objects and rooms. Never download images or take frames from COCO or Roboflow.
- Video 1: pass 3–4 objects in front of the webcam one at a time, under warm indoor light.
- Video 2: a multi-object table scene with a slow pan, under daylight. An optional video 3 uses dim light.
- Record the capture device(s) at the bottom of this file.
- Name files `IMG_<nn>_<short-desc>.jpg` / `VID_<nn>_<short-desc>.mp4`, e.g. `IMG_07_vitamin_box_warm.jpg`.

The midterm failure objects photographed here also feed the C2 re-shoots. Copy those photos to `regression/` and add a row to `regression/cases.csv`.

## 2. Filling `manifest.csv`

Columns (ai/CLAUDE.md §4.5): `file,media_type,lighting,expected_class,expected_color_family,is_midterm_failure_case,notes`

- `file`: repo-relative path with forward slashes, e.g. `test_media/unseen/images/IMG_07_vitamin_box_warm.jpg`.
- **One row per ground-truth object.** A photo with a cup and a book gets two rows with the same `file`.
- `media_type`: `image` or `video`. For a video, list each target object that appears in it.
- `lighting`: `daylight` | `warm_indoor` | `dim` | `mixed`.
- `expected_class`: one of the 8 classes, or `none` for a negative scene (then `expected_color_family` is `none` too).
- `expected_color_family`: the object's main color, as one of the 13 families: `Black, Gray, White, Red, Orange, Yellow, Brown, Beige, Pink, Green, Cyan, Blue, Purple`. Judge it by eye in daylight, and agree on it with a teammate who is not colorblind.
- `is_midterm_failure_case`: `yes` for the 4 midterm failure objects, otherwise `no`.
- `notes`: free text, e.g. "partly occluded", "glare", or a Drive link for a large video. It may be empty.

Example rows:
```
test_media/unseen/images/IMG_07_vitamin_box_warm.jpg,image,warm_indoor,book,Orange,yes,box shape; closest class is book
test_media/unseen/images/IMG_12_desk_cup_book.jpg,image,daylight,cup,White,no,
test_media/unseen/images/IMG_12_desk_cup_book.jpg,image,daylight,book,Blue,no,
test_media/unseen/images/IMG_20_empty_wall.jpg,image,dim,none,none,no,negative
```

## 3. Check

```bash
python scripts/check_unseen_disjoint.py --unseen test_media/unseen --dataset datasets/colorid-objects-v1
```
The check needs the A2 dataset unzipped at `datasets/colorid-objects-v1/` (Drive link in `docs/handoff/A.md`). It writes `results/unseen/disjoint_check.txt` and must end with `RESULT: PASS`. WARN lines show coverage gaps; fix them before C5.

## 4. Capture devices

| Who | Device | Media |
|---|---|---|
| _to fill_ | | |
