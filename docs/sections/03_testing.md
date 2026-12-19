# Part 2b: Testing on new data

Every number below comes from a file in `results/unseen/` or `results/color/`. All tests use the trained
detector `weights/best.pt` (Dev B, Step B2), never the COCO `yolov8s.pt`. Run on 2026-12-19 on the group's
laptop CPU (AMD Ryzen 5 7535HS, no GPU), with `--conf 0.25 --iou 0.5 --imgsz 640` and gray-world white balance.

## 7.1 Unseen test set

| Item | Value | Source |
|---|---|---|
| Photos | 34 (`img_001`–`img_034`), shot at 3072×4096, committed at 1600 px | `test_media/unseen/images/`, `README.md` |
| Videos | 3 clips at 1280×720, 30 fps: 620, 470 and 481 frames (≈ 21, 16 and 16 s) | `test_media/unseen/videos/`, `results/unseen/run_videos.json` |
| Ground-truth objects | 39 (32 in photos, 7 in videos), every class at least 3 times | `test_media/unseen/manifest.csv` |
| Other scenes | 3 negatives (`img_029`–`031`), 3 out-of-distribution objects (`img_025`, `027`, `028`) | manifest |
| Lighting (photos) | 8 daylight, 12 warm indoor, 8 dim, 6 mixed | manifest |
| Device | VIVO V50 5G Lite rear camera (Krischelle Ann M. Mernilo) | `test_media/unseen/README.md` |
| Disjoint from training | **PASS**: closest perceptual-hash distance to any training image is 12 (fail ≤ 5) | `results/unseen/disjoint_check.txt` |

The group shot one real object per class in three rooms (porch in daylight, living room in warm light, kitchen in
dim light), plus multi-object scenes and videos. The midterm failure objects were no longer available, so
stand-ins were shot: an orange vase (orange vitamin box), a navy jacket with a logo (navy logo and dark blue), and a
clear Garnier bottle (glass bottle). A black mouse re-tests a midterm success. A vase, a jacket and a mouse are
not among the 8 classes, so the detector *should* ignore them. Their colors are tested in the color regression
(§7.4) instead.

Commands:
```bash
python inference.py --weights weights/best.pt --source test_media/unseen/images --conf 0.25 --save-dir results/unseen --csv
python inference.py --weights weights/best.pt --source test_media/unseen/videos --conf 0.25 --save-dir results/unseen --csv --track
python scripts/score_unseen.py --pred results/unseen/predictions.csv --manifest test_media/unseen/manifest.csv --out results/unseen
```

**How it is scored** (`scripts/score_unseen.py`). The manifest says which classes are in each file and their
main color, but has no boxes. So a prediction counts as a hit if its class is in the file. Each ground-truth object
takes at most one box, the most confident one. Every other box is a false positive. In videos, an object counts as
detected if its class appears in at least 15 frames (0.5 s), and a track of a class that is not in the video counts
as one false positive if it lasts 15 frames or more. Shorter tracks are flicker. Color is scored on detected objects
only: **top-1** means the dominant family is the expected one (or the `also_ok` alternative in the manifest notes),
**top-2** also accepts the second family.

## 7.2 Results

| Metric | Value | |
|---|---|---|
| Detection recall (unseen) | **0.590** | 23 of 39 objects; photos 18/32 (0.563), videos 5/7 (0.714) |
| False positives | **13** | 6 boxes in photos, 7 tracks in videos (plus 5 flicker tracks under 15 frames) |
| Mean confidence | **0.688** | over the 23 hits; SD 0.203, range 0.268–0.965. False positives average 0.397 |
| Color top-1 accuracy | **0.478** | 11 of 23 detected objects |
| Color top-2 accuracy | **0.565** | 13 of 23 |
| Midterm baseline accuracy | 0.83 | 5 of 6 midterm trials (see §7.4 before comparing) |
| CPU ms/frame | **292.8** | detection + color, frame-weighted over all 1,605 batch frames (≈ 3.4 FPS) |

Source: `results/unseen/summary.json`. Per-object rows: `results/unseen/per_object.csv`; false positives:
`results/unseen/false_positives.csv`; every box of every frame: `results/unseen/predictions.csv`.

**Speed.** The CPU time depends on the input: 208 ms/frame for the 1600 px photos, 295 ms/frame for the 720p
videos with tracking, and 179 ms/frame (≈ 5.6 FPS) in the live webcam run (`run_images.json`, `run_videos.json`,
`run_webcam.json`). The on-screen counter in the webcam test showed about 5 FPS. That is usable for holding an
object up and reading its color, but it is not smooth video. On the Colab T4 GPU the detector alone takes 10.1 ms
per image (`results/metrics/metrics_test.json`), so a GPU or a smaller input size would make it real-time.

**Recall per class** compared with the held-out test split (Dev B, `metrics_test.json`):

| Class | Unseen: found | Unseen: color top-1 | Test split recall | Reading |
|---|---|---|---|---|
| bottle | 6/6 | 4/6 | 0.64 | reliable detector |
| cup | 5/5 | 0/5 | 0.72 | detector fine, two-tone mug confuses the color (§7.3) |
| teddy bear | 5/5 | 3/5 | 0.92 | best class in both |
| backpack | 4/5 | 2/4 | 0.40 | better than on the test split |
| handbag | 2/5 | 2/2 | 0.22 | weak in both |
| umbrella | 1/5 | 0/1 | 0.71 | **much worse than the test split**: ours is folded |
| book | 0/5 | – | 0.28 | weak in both; ours is held alone, not on a shelf |
| cell phone | 0/3 | – | 0.73 | **much worse than the test split**: ours shows the back with a floral case |

By lighting (photos and videos), recall is 4/8 in daylight, 8/16 in warm light, 4/8 in dim light and 7/7 in mixed
light. Daylight was not easier: the daylight misses are books, phones and bags, not light problems. Low light hurts
the color more than the detector: both dim-light color errors (§7.3) come from the camera's dark, noisy pixels.

**Confidence** (`results/unseen/confidence_hist.png`). Per box and per video frame, detections of a class that is
really in the file cluster at 0.80–0.95, while wrong-class detections all sit between 0.25 and 0.65 except one.
Only one false positive (`img_034`, 0.82) is above 0.60. Raising `--conf` from 0.25 to about 0.45 would remove most false
positives, but it would also lose about 4 of the 23 hits (the umbrella, two handbags and one bottle are found at 0.27–0.38;
for the `vid_03` handbag that is the mean over its track).
For a colorblind user a missing answer is safer than a wrong one, so 0.45 is a sensible setting for the live app.
We kept 0.25 for scoring so that the numbers above match the plan.

Figures: `results/unseen/annotated/` (every photo and video with boxes and color labels),
`results/unseen/confidence_hist.png`.

### Per-image and per-video results

One row per ground-truth object, then the scenes with nothing to find. "fr" = frames.

| File | Light | Expected class / color | Detected (conf) | v2 color (dominant / 2nd) | Result | False positives in file |
|---|---|---|---|---|---|---|
| `img_001.jpg` | daylight | bottle / Purple | yes (0.72) | Purple 93.1% / Gray | color ✓ |  |
| `img_002.jpg` | daylight | cup / White | yes (0.87) | Brown 82.6% / White | color ✓ in top-2 only |  |
| `img_003.jpg` | daylight | book / Pink | **missed** | – | miss |  |
| `img_004.jpg` | daylight | cell phone / Green (or Cyan) | **missed** | – | miss |  |
| `img_005.jpg` | daylight | backpack / Black | **missed** | – | miss |  |
| `img_006.jpg` | daylight | handbag / Brown | **missed** | – | miss |  |
| `img_007.jpg` | daylight | umbrella / Red | yes (0.34) | Gray 51.3% / Pink | color ✗ |  |
| `img_008.jpg` | daylight | teddy bear / Black | yes (0.83) | Blue 82.3% / Pink | color ✗ |  |
| `img_009.jpg` | warm_indoor | bottle / Purple | yes (0.51) | Purple 90.8% / Brown | color ✓ |  |
| `img_010.jpg` | warm_indoor | cup / White | yes (0.76) | Brown 50.0% / Gray | color ✗ |  |
| `img_011.jpg` | warm_indoor | book / Pink | **missed** | – | miss |  |
| `img_012.jpg` | warm_indoor | cell phone / Green (or Cyan) | **missed** | – | miss |  |
| `img_013.jpg` | warm_indoor | backpack / Black | yes (0.55) | Black 100.0% | color ✓ |  |
| `img_014.jpg` | warm_indoor | handbag / Brown | yes (0.27) | Brown 86.3% / Black | color ✓ |  |
| `img_015.jpg` | warm_indoor | umbrella / Red | **missed** | – | miss |  |
| `img_016.jpg` | warm_indoor | teddy bear / Black | yes (0.96) | Black 64.5% / Gray | color ✓ |  |
| `img_017.jpg` | dim | bottle / Purple | yes (0.80) | Blue 100.0% | color ✗ |  |
| `img_018.jpg` | dim | cup / White | yes (0.76) | Black 100.0% | color ✗ |  |
| `img_019.jpg` | dim | book / Pink | **missed** | – | miss |  |
| `img_020.jpg` | dim | cell phone / Green (or Cyan) | **missed** | – | miss | teddy bear 0.44; teddy bear 0.29 |
| `img_021.jpg` | dim | backpack / Black | yes (0.58) | Black 100.0% | color ✓ |  |
| `img_022.jpg` | dim | handbag / Brown | **missed** | – | miss |  |
| `img_023.jpg` | dim | umbrella / Red | **missed** | – | miss |  |
| `img_024.jpg` | dim | teddy bear / Black | yes (0.84) | Black 73.4% / Gray | color ✓ |  |
| `img_025.jpg` | warm_indoor | none (OOD) / Orange | – | – | false positive | bottle 0.31 |
| `img_026.jpg` | mixed | bottle / Blue (or Cyan) | yes (0.71) | Cyan 47.3% / Gray | color ✓ |  |
| `img_027.jpg` | mixed | none (OOD) / Blue | – | – | correct: nothing detected |  |
| `img_028.jpg` | mixed | none (OOD) / Black | – | – | correct: nothing detected |  |
| `img_029.jpg` | mixed | none (negative) | – | – | correct: nothing detected |  |
| `img_030.jpg` | mixed | none (negative) | – | – | correct: nothing detected |  |
| `img_031.jpg` | warm_indoor | none (negative) | – | – | correct: nothing detected |  |
| `img_032.jpg` | mixed | bottle / Purple | yes (0.38) | Blue 77.1% / Gray | color ✗ |  |
| `img_032.jpg` | mixed | cup / White | yes (0.79) | Brown 56.5% / Gray | color ✗ |  |
| `img_032.jpg` | mixed | teddy bear / Black | yes (0.79) | Black 69.9% / Gray | color ✓ |  |
| `img_033.jpg` | warm_indoor | handbag / Brown | **missed** | – | miss |  |
| `img_033.jpg` | warm_indoor | book / Pink | **missed** | – | miss |  |
| `img_034.jpg` | warm_indoor | backpack / Black | yes (0.89) | Brown 51.4% / Red | color ✗ | backpack 0.82; backpack 0.38; bottle 0.25 |
| `img_034.jpg` | warm_indoor | umbrella / Red | **missed** | – | miss |  |
| `vid_01.mp4` | mixed | cup / White | yes (0.92), 620 fr | Gray 54.9% / Brown | color ✗ | book 0.33 (72 fr); book 0.42 (42 fr) |
| `vid_01.mp4` | mixed | teddy bear / Black | yes (0.53), 104 fr | Gray 51.5% / Black | color ✓ in top-2 only |  |
| `vid_01.mp4` | mixed | bottle / Purple | yes (0.85), 620 fr | Purple 86.3% / Gray | color ✓ |  |
| `vid_02.mp4` | warm_indoor | backpack / Black | yes (0.85), 470 fr | Gray 54.0% / Blue | color ✗ | bottle 0.44 (81 fr); handbag 0.35 (15 fr); teddy bear 0.38 (40 fr); teddy bear 0.39 (18 fr); teddy bear 0.35 (69 fr) |
| `vid_02.mp4` | warm_indoor | umbrella / Red | **missed** | – | miss |  |
| `vid_03.mp4` | warm_indoor | handbag / Brown | yes (0.33), 70 fr | Brown 73.5% / Gray | color ✓ |  |
| `vid_03.mp4` | warm_indoor | book / Pink | **missed** (2 fr) | – | miss |  |

## 7.3 Error analysis

Figure: `results/unseen/failure_gallery.png` (4 misses, 4 false positives, 4 color errors).

### Missed objects (16)

| Objects missed | Files | Likely cause |
|---|---|---|
| book, 5 of 5 | `img_003`, `011`, `019`, `033`, `vid_03` | **Out-of-distribution pose.** Most COCO books stand on shelves in rows, and the model learned to box shelves (Dev B: 72 of 165 missed validation objects are books). Ours is one book held up alone. In `img_033` it also overlaps the handbag. |
| cell phone, 3 of 3 | `img_004`, `012`, `020` | **Out-of-distribution view.** Training phones mostly show a screen, often held to an ear. Ours shows the back, with a teal floral case that hides the phone's outline. The test split's phone recall is 0.73, so this is a view problem and not a weak class. `img_020` is also in dim light. |
| umbrella, 4 of 5 | `img_015`, `023`, `034`, `vid_02` | **Out-of-distribution shape.** COCO umbrellas are mostly open. Ours is folded, which looks like a red cylinder; it was found only once, in daylight at 0.34 (`img_007`). In `img_034` and `vid_02` it also lies on the backpack (**occlusion / merge**), and in `img_034` it is boxed as part of a "backpack". |
| handbag, 3 of 5 | `img_006`, `022`, `033` | **Weak class + ambiguous object.** Handbag is the weakest class on the test split (recall 0.22). Our bag is a mini backpack with a flap, between "handbag" and "backpack". `img_022` is dim, and in `img_033` the book covers part of it. In `vid_03` it is found in only 70 of 481 frames. |
| backpack, 1 of 5 | `img_005` | **Large object cut off by the frame.** The bag fills the whole photo and its top is cropped; the same bag is found in warm and dim light at 0.55 and 0.58. |

### False positives (13)

| False positive | File | Likely cause |
|---|---|---|
| teddy bear 0.44 and 0.29 | `img_020` | Printed fruit on a wall poster, in dim light: round, colorful shapes that look like a plush toy's face and body. |
| bottle 0.31 | `img_025` | The orange vase: an out-of-distribution object with a bottle's shape. A reasonable confusion, but still a wrong answer. |
| backpack 0.82 | `img_034` | The carved chair back behind the backpack: the only high-confidence false positive. |
| backpack 0.38 | `img_034` | This box is actually on the backpack. The 0.89 box, over the umbrella and the front pocket, took the match (by confidence), so this one counts as a duplicate. With real boxes, the 0.89 box would be the false positive. |
| bottle 0.25 | `img_034` | A turned chair spindle in the background: a thin, rounded post. |
| book 0.33 (72 frames), book 0.42 (42 frames) | `vid_01` | Magenta flower print on the tablecloth, cut off at the bottom edge of the frame: a flat, colorful rectangle like a book cover. |
| bottle 0.44 (81 frames) | `vid_02` | A wooden chair spindle at the left edge (same cause as in `img_034`). |
| teddy bear 0.35, 0.38, 0.39 (69, 40, 18 frames) | `vid_02` | **One** small crocheted ornament hanging on a chair. The tracker lost it and gave it a new ID three times, so one object costs three false positives. |
| handbag 0.35 (15 frames) | `vid_02` | The hand holding the umbrella, at the bottom of the frame. |

Patterns: a busy background (carved chairs, printed cloth and posters) causes every false positive except the vase,
the hand and the duplicate backpack box. No negative scene (`img_029`–`031`) and no other out-of-distribution object (`img_027` jacket,
`img_028` mouse) produced a box.

### Color errors (12 of 23 detected objects not right at top-1)

| Object | Files | Result vs expected | Likely cause |
|---|---|---|---|
| cream mug with a brown drip glaze | `img_002`, `010`, `032`, `018`, `vid_01` | Brown 82.6 / 50.0 / 56.5%, Black 100% (dim), Gray 54.9% (video); expected White | **Two-tone object.** The brown glaze covers about half of the visible mug, so "Brown" is a fair answer (the manifest notes say Beige or Brown are plausible). The strict label is White. In dim light (`img_018`) the cream reads as Black, and under the video's lighting as Gray. |
| lavender bottle | `img_017` (dim), `img_032` (mixed) | Blue 100%, Blue 77.1%; expected Purple | **Low light / color cast.** Lavender is a pale, low-saturation purple. Dim or bluish light moves its hue toward blue. In daylight and warm light (`img_001`, `009`, `vid_01`) it is Purple. |
| doll in a dark dress | `img_008` | Blue 82.3%; expected Black | The dress is a very dark navy-purple, not pure black, and the doll's black hair is only a small part of the box. The detector box also includes the porch background. |
| doll in video | `vid_01` | Gray 51.5% / Black; expected Black | Dark colors near the black–gray border; Black is the second answer (correct at top-2). |
| folded umbrella | `img_007` | Gray 51.3% / Pink; expected Red | The box (0.34) is much larger than the umbrella and includes the patterned table, so table colors win. The umbrella's crimson in daylight reads as Pink. |
| black backpack | `img_034`, `vid_02` | Brown 51.4% / Red; Gray 54.0% | In `img_034` the matched box is mostly umbrella and table (see false positives). In `vid_02` the bag is charcoal, and under the warm lamp it reads as Gray. |

## 7.4 Comparison with the midterm

| | Midterm (`color.py`) | v2 (`inference.py` + `weights/best.pt`) |
|---|---|---|
| What is tested | 6 trials (desktop 4/4, web 1/2): an object placed by hand in a fixed Sampling Zone | 34 photos and 3 videos in daylight, warm, dim and mixed light: the detector finds the object, then names its color |
| Detector | none | YOLOv8s, 8 classes, recall 0.59 on unseen media |
| Color top-1 | **0.83** (5 of 6) | **0.48** (11 of 23 detected objects); top-2 0.57 |
| End to end (object found *and* color right) | – | 11 of 39 objects (0.28) |

**v2 does not beat the midterm's 83% on this test.** The two numbers come from different tests: the midterm
scored 6 hand-placed trials, and v2 scores 23 objects that the detector chose, in four kinds of light, with a single
strict color per object. Five of the 12 color errors are the two-tone mug; if Brown is accepted for it as the
manifest notes suggest, top-1 is 14 of 23 (0.61). The detector also adds its own errors: in `img_007` and `img_034`
the box covers mostly background, and the color pipeline reads the background. Without a manual Sampling Zone, the
color is only as good as the box.

**The midterm failures themselves** (`results/color/regression.csv`, `results/color/before_after.png`; Step C2 is
still in progress, so these rows may change):

| Midterm failure | Stand-in on the same photo | Midterm code | v2 | Fixed? |
|---|---|---|---|---|
| 1. Orange read as Khaki | orange vase (`img_025`) | Gray 39% | Brown 100% | **no**: warm light darkens the orange into Brown |
| 2–3. Navy split into Purple/Blue, dark blue read as Black | navy jacket (`img_027`) | Blue 60% | Blue 93.6% | the midterm code also got Blue on this photo, so the stand-in does not reproduce the failure; v2 is more certain |
| 4. Glass bottle read as Cyan + Blue | Garnier bottle (`img_026`) | Gray 58% | Cyan 57.9% | **no** for strict Blue; Cyan is accepted in the unseen manifest |
| Success re-test | black mouse (`img_028`) | Black 45% | Black 78.2% | kept |
| Synthetic simulations | rendered scenes of failures 1–5 and 8 controls | | | 4 of 5 failures fixed (not the glass bottle), 0 of 8 controls broken |

So the color fixes work on the controlled simulations, but not yet on the real stand-in photos: on the vase and the
bottle the answer changed but is still not the expected family, and the jacket photo did not reproduce its failure,
so it cannot show a fix.

## 8. Limitations and future work

**Limitations**
- **Closed class set.** Only 8 COCO classes are detected. A vase, a jacket or a mouse gets no answer at all, or the
  wrong class (`img_025`). A colorblind user would want any object.
- **The training data does not look like our objects.** Folded umbrellas, phone backs and single books held up are
  rare in COCO, so recall on unseen media (0.59) is close to the test split for most classes but collapses for these
  three.
- **Color depends on the light.** Gray-world white balance helps, but dim light still turns cream into Black and
  lavender into Blue, and warm light turns orange into Brown. A phone camera's own auto white balance adds to this.
- **Transparent and reflective objects.** The clear bottle's color comes from its cap, label and the background
  behind it (Cyan 57.9% instead of Blue).
- **Multicolor objects get one answer.** The manifest gives one color per object, but the mug, the doll and the
  handbag have two or more. The top-2 and secondary colors help, but the score treats them as wrong.
- **The color is only as good as the box.** Loose or wrong boxes (`img_007`, `img_034`) make the pipeline read the
  background.
- **No ground-truth colorimeter.** Expected colors were judged by eye by group members, not measured.
- **Speed.** About 5 FPS on a laptop CPU: fine for pointing at one object, not smooth video.
- **Small test set.** 39 objects from 8 physical items, one phone camera, one home. One misjudged object moves the
  color accuracy by about 4 points.
- **Scoring without boxes.** Matching by class can count a box on the wrong object as a hit (`img_034`).

**Future work**
- Fine-tune on our own photos of folded umbrellas, phone backs and single books (kept apart from the unseen set),
  or pick a dataset with more varied poses.
- Raise the live confidence threshold to about 0.45, and require a track to last a few frames before speaking a
  color.
- Draw ground-truth boxes for the unseen set, so matching uses IoU instead of class names.
- Use a segmentation model (YOLOv8-seg) so the color is read from the object's pixels, not from a box with
  background in it.
- Let the user calibrate white with a white sheet (already in the app: "Calibrate white") and measure how much it
  helps under warm and dim light.
- Report the top two colors by default for multicolor objects, and test with colorblind users.

## UI notes: Figma camera view vs the OpenCV overlay (Step C3)

`inference.py` draws the camera view from the Figma file [Color Identifier v2 – Camera-First UI](https://www.figma.com/design/s6fJHJ3O55y6w5MWbHoCBo/Color-Identifier-v2-%E2%80%93-Camera-First-UI?node-id=0-1), frame "A1 · Daylight (Light)".

Matches the Figma:
- **Yellow (#FACC15) rounded boxes**, and a yellow label chip above each box: `<class> <conf> · <Family> <pct>%` (e.g. `box 0.91 · Orange 62%`) with a dot in the dominant color.
- **Status pill** at the top left: `Live · <fps> FPS · <n> objects` (green dot; orange while frozen).
- **Toolbar** at the bottom center on a white pill: Freeze, Calibrate white, Switch camera, Mirror, Save. Active toggles turn blue (#1D4ED8).
- **"Selected object" side panel** (`--show`, or `--panel` for saved files): class and confidence, the color share bar, top-3 color rows (swatch, family, shade · HEX, percent), "In this frame" list, and the white-balance / smoothing footer.

Differences, and why:
| Figma | OpenCV overlay | Reason |
|---|---|---|
| Top bar (brand, Camera/Upload/Learn tabs, "How it works") | not drawn | page navigation belongs to the optional web demo (C6) |
| Object title is a human name ("Vitamin box") | class name ("Box") | the detector only knows its class names |
| "Speak color" and "Copy HEX" buttons | not drawn | OpenCV has no text-to-speech or clipboard; the HEX is printed in the color rows |
| Inter font | Segoe UI / Arial / DejaVu Sans (first one installed) | Inter is not installed with Python or Colab |
| Toolbar is touch/click only | click **or** keys F, C, S, M, P (Q quits) | keyboard is faster in a desktop window |
| Labels of nearby boxes can overlap | chips stack upward (or inside the box) when they would overlap | keeps every label readable in crowded frames |
| "Calibrate white" (not specified) | locks white-patch gains measured on the current frame; click again to clear | hold a white sheet in view, then click |
| "Save" (not specified) | saves a PNG snapshot of the full view to `<save-dir>/annotated/` | |

For still images the pill reads `<n> objects`, and for videos it reads `Video · <fps> FPS · <n> objects`.

## Optional v2 web demo (Step C6)

`web_final.py` is a local Flask version of the three Figma desktop screens: **Camera** ("A1 · Daylight (Light)"), **Upload** ("A1 · Upload (Desktop)") and **Learn** ("A1 · Learn (Desktop)"). It reuses the `inference.py` functions (`load_model`, `detect`, `add_colors`, `annotate`, `format_label`), so the classes, confidences and colors are the same as in the tests above. For example, uploading `img_001.jpg` gives `bottle 0.72 · Purple 93%`, the same as its row in `results/unseen/predictions.csv`.

```bash
python web_final.py --weights weights/best.pt --port 5000   # then open http://127.0.0.1:5000
```

- **Camera:** the browser's webcam sends one frame at a time (scaled to 640 px wide) to `/api/frame`. The server runs ByteTrack plus the per-track EMA (α = 0.25), and the page draws the overlay: yellow boxes, label chips, the status pill, the toolbar (Freeze, Calibrate white, Switch camera, Mirror, Save; keys F/C/S/M/P) and the "Selected object" panel with **Speak color** (browser text-to-speech) and **Copy HEX**. Click a box or a list row to select an object. In our check on the test laptop's CPU it ran at about 5 FPS (150–190 ms per frame on the server), like the OpenCV window in C3.
- **Upload:** a JPG/PNG (≤ 16 MB) goes to `/api/upload` and comes back annotated by `inference.annotate`, with the color rows of every detected object, **Download result**, and a "Recent results" grid kept in the browser tab (last 6).
- **Learn:** the Figma text on color vision deficiency and the four pipeline steps, plus the class list read from the loaded weights.

Differences from the Figma, and why:
| Figma | Web demo | Reason |
|---|---|---|
| Dropzone: "JPG, PNG or MP4" | JPG or PNG only; a video gets a clear error that points to `inference.py` | video needs per-frame tracking and an encoded output, which `inference.py --track` already does |
| Upload results are thumbnails only | the latest annotated image is also shown large above "Recent results" | the thumbnails are too small to read the labels |
| "Fixed from midterm" note written for the selected object (e.g. the navy shirt) | the same box, but with a general "Improved since the midterm" text | the app cannot tell which midterm failure an upload matches |
| Object title is a human name ("Vitamin box") | the class name ("Bottle") | the detector only knows its 8 class names |
| Inter font | Inter if installed, else Segoe UI / system font | no web-font download, so the demo also works offline |
| Learn swatch pairs (colors not given in the frame's text) | red/green, blue/teal, orange/its gray | pairs chosen to match each card's sentence |
| Mobile frames ("Camera (Mobile)", "Object Detail") | below 900 px wide the panel stacks under the camera view like a bottom sheet; no separate mobile layout | the screens are optional; the desktop layout is what the video shows |

Not deployed: the free Render tier does not have enough memory for torch, so the midterm service at color-identifier-cv.onrender.com stays as it is. Browsers allow the webcam only on `localhost` or HTTPS, so open the demo at `http://127.0.0.1:5000`. Tests: the `test_web_*` cases in `tests/test_inference_smoke.py` (pages, upload, rejected video and broken file, live frame, calibration, missing weights, and an end-to-end upload with `weights/best.pt`).
