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
| Krischelle Ann M. Mernilo | VIVO V50 5G Lite (rear camera) | all 34 photos and all 3 videos (1280×720, 30 fps), 2026-12-19 |

Photos are shot at 3072×4096 and committed downscaled to 1600 px on the long side (JPEG q92), which keeps the repo small. YOLOv8 resizes to 640 px anyway. The full-resolution originals go on the team Drive (link: _to add_).

## 5. Set notes

- One physical object per class, each shot in three settings: `img_001`–`008` outdoor porch (daylight), `img_009`–`016` living room (warm indoor), `img_017`–`024` kitchen (dim), in the order bottle, cup, book, cell phone, backpack, handbag, umbrella, teddy bear.
- Stand-ins (the original midterm objects are unavailable; compare against the midterm report figures):

  | File | Object | Stands in for | Midterm report | expected_class | expected color |
  |---|---|---|---|---|---|
  | `img_025` | orange liquid in a glass vase | orange vitamin box (failure 1) | Fig. 5: Khaki 36.5% | none (vase) | Orange |
  | `img_027` | navy PEAK jacket with logo | navy logo + dark blue read as Black (failures 2, 3) | Fig. 2: Pink 47% / Purple 37% / Blue 16% | none (clothing) | Blue |
  | `img_026` | transparent Garnier micellar bottle | transparent blue bottle (failure 4) | Fig. 3: Cyan 71% / Blue 29% | bottle | Blue (Cyan ok) |
  | `img_028` | black A4Tech mouse | midterm **success** re-test | Fig. 4: Black 100% | none (mouse) | Black |

- Out-of-distribution rows (`expected_class=none` with a real color, note `out-of-distribution class – expected miss`): `img_025`, `img_027`, `img_028`. The detector should miss them; their colors are scored in `regression/cases.csv` (Step C2).
- `also_ok=<Family>` at the start of `notes` lists a second color the scorer accepts (Garnier bottle and phone case: Cyan).
- Negatives: `img_029`–`031`. Multi-object scenes: `img_032`–`034` and all three videos.
