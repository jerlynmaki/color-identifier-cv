# Video segment C: Testing (11:00–17:30, 6:30)

Speaker: **Dev C, Jerlyn T. Makiling**. Rubric: Instr #7, Testing the Trained Model on New Data (30 pts), and the
Option 1 "additional work and improvements".
Content source: `docs/sections/03_testing.md`. Dev D merges this into `docs/video/SCRIPT.md` (D4).

The narration below is about 700 words, which takes about 5:00–5:20 to read at 130–140 words per minute. That
leaves about 1:10 of the 6:30 slot for the live demo and screen changes. Read it aloud once with a timer before
recording.

**Every number is from `results/unseen/summary.json` or `results/color/regression.csv`.** If the scores are re-run,
update the numbers here first.

## Before recording (prep checklist)

- [ ] Editor, zoomed: `inference.py` (`detect`, `add_colors`, `annotate`), `test_media/unseen/manifest.csv`
- [ ] Image viewer: `results/unseen/annotated/img_001.jpg`, `img_016.jpg`, `img_026.jpg`, `img_032.jpg`, `img_029.jpg`
- [ ] Video player: `results/unseen/annotated/vid_01.mp4`
- [ ] Image viewer: `results/unseen/failure_gallery.png`, `results/unseen/confidence_hist.png`, `results/color/before_after.png`
- [ ] Rendered preview of `docs/sections/03_testing.md` §7.2 (results table) and §7.4 (comparison tables)
- [ ] Laptop webcam, plus the lavender bottle and the doll on the desk, in good light
- [ ] Terminal ready with `python inference.py --weights weights/best.pt --source 0 --show --track`
- [ ] Screen at 1080p; name tag "Jerlyn T. Makiling, Dev C: Testing" on screen at 11:00

## Shot list and narration

| Time | Screen | Narration | Rubric hit |
|---|---|---|---|
| 11:00–11:10 | Name tag over the title "Part 3: Testing on new data" | "I'm Jerlyn Makiling. I built the inference app and tested our trained model on new photos and videos." | Members identified |
| 11:10–12:00 | `inference.py`: `detect`, then `add_colors`, then `annotate` | "This is inference.py. For each frame it runs our trained weights, best.pt. Each box the model finds goes to our color pipeline, which names the main colors inside the box. In the midterm, you had to put the object inside a fixed square. Now the detector finds it for you. The label shows the class, the confidence, and the main color with its share." | Instr #7: inference code, best.pt |
| 12:00–12:30 | `manifest.csv`, then the disjointness result line in `results/unseen/disjoint_check.txt` | "Our test set is our own. We took 34 photos and 3 videos with a phone, of 8 real objects, in daylight, warm light and dim light. None of them is in the training data: our checker compared every photo with every training image and found no match." | Instr #7: new media, separate from training |
| 12:30–13:30 | Annotated photos: `img_001`, `img_016`, `img_026`, `img_032`, then the negative `img_029` | "Here are results. The lavender bottle: bottle, 0.72, Purple. The doll in warm light: teddy bear, 0.96, Black. The clear Garnier bottle, a stand-in for the glass bottle from our midterm: Cyan, which we accept. A table with three objects: all three are found. And this wreath has none of our classes, so nothing is boxed, which is also correct." | Instr #7: outputs with class, confidence, color |
| 13:30–14:15 | `vid_01.mp4` playing | "In video, we track each object, so its color is smoothed over frames and doesn't flicker. The cup and the bottle keep the same ID for all 620 frames. We count an object as found if it appears for at least half a second." | Instr #7: video test |
| 14:15–14:45 | §7.2 results table | "Overall, the model found 23 of 39 objects: a recall of 0.59. It made 13 false positives. The average confidence of correct detections is 0.69. The color is right for 11 of the 23 found objects, 48 percent, and 57 percent if we accept the second color." | Instr #7: metrics |
| 14:45–15:30 | `failure_gallery.png`: top row, middle row, bottom row | "Now the failures. Top row: it missed every book and every phone. Our book is held up alone, but in the training data books stand on shelves. Our phone shows its back, with a flower case. The folded umbrella is missed too, because training umbrellas are open. Middle row: false positives come from busy backgrounds, like the carved chairs, a fruit poster, and the tablecloth. Bottom row, color errors: the mug has a brown glaze, so it reads Brown, and in dim light, lavender turns Blue." | Instr #7: errors with causes |
| 15:30–15:45 | `confidence_hist.png` | "Blue is detections of objects that really were there, red is wrong ones. Most wrong detections are below 0.6. A higher threshold, around 0.45, would remove most of them, at the cost of a few weak correct ones." | Instr #7: confidence analysis |
| 15:45–16:45 | **Live webcam**: run the command, hold up the lavender bottle, then the doll; press F to freeze once | "Now live, on a normal laptop CPU. Here is the bottle: Purple. Here is the doll. It runs at about five frames per second, which is fine for holding an object up, but not smooth video. On a GPU, the detector alone takes about 10 milliseconds." | Instr #7: real-time demo, speed |
| 16:45–17:20 | §7.4 tables, then `before_after.png` | "Compared with the midterm: the midterm was right in 5 of 6 trials, 83 percent, with the object placed by hand. Our 48 percent is not the same test. It includes dim light, objects the detector chose, and one strict color per object. Five of our 12 color errors are the two-tone mug. Our color fixes solved 4 of 5 midterm failures in simulations, but on the real stand-ins the orange vase still reads Brown and the clear bottle reads Cyan." | Option 1 improvements, before/after with numbers |
| 17:20–17:30 | §8 limitations list | "So the main limits are: only eight classes, color that depends on light, and transparent objects. Next, we would train on our own kinds of photos and raise the threshold for the live app." | Instr #7: limitations |

## Notes for the editor (Dev D)

- Label the live demo on screen "Live, laptop CPU (AMD Ryzen 5 7535HS)".
- If the live demo runs long, cut from 15:30–15:45 (the confidence histogram), not from the failures.
- The webcam screenshot from Step C3 was not committed (it shows a group member). Record the live demo fresh.
- **Optional web demo (Step C6), ≤ 25 s.** It is not in the 6:30 timing above. If the 19:00–19:30 buffer is free, or the live beat runs short, show `python web_final.py --weights weights/best.pt` in the browser: the Camera tab with the bottle (click **Speak color**), then the Upload tab with `img_001.jpg`. Narration: "We also built the camera-first screens from our Figma design as a small web app. It uses the same model and color pipeline. It can read the color aloud and copy its HEX code." Run it on `127.0.0.1`, since the webcam needs localhost.
