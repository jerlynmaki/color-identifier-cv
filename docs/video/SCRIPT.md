# Video script (final, timed)

Owner: **Dev D (Krischelle Ann M. Mernilo)**, Step D4. Merges the storyboard (`STORYBOARD.md`, D2) with the segment
scripts of Dev A (`segment_A_dataset.md`), Dev B (`segment_B_training.md`) and Dev C (`segment_C_testing.md`). Their
narration is copied word for word; if a segment file changes, update the row here too.

**Length: 19:00 planned**, plus the storyboard's 0:30 buffer (19:00–19:30) for title cards and transitions: **19:30 at most, under the 20:00 limit.** The optional web demo is already inside 17:45–18:00, so the buffer stays free.
Narration: 1875 words, which reads in 13:24–14:25 at 130–140 words per minute; the remaining time is screen changes,
the fast-forwarded training clips and the live demo.

Every number spoken comes from a file in `results/` (via `docs/FINAL_DOCUMENTATION.md`). Do not change a number while
recording; if a result is re-run, update the doc and this script first.

## Timing per segment

| Time | Segment | Speaker | Slot | Narration words | Read time (140–130 wpm) |
|---|---|---|---|---|---|
| 0:00–1:30 | Intro | D | 1:30 | 165 | 1:11–1:16 |
| 1:30–6:00 | Dataset | A | 4:30 | 532 | 3:48–4:06 |
| 6:00–11:00 | Training | B | 5:00 | 461 | 3:18–3:33 |
| 11:00–17:30 | Testing | C | 6:30 | 566 | 4:03–4:21 |
| 17:30–18:00 | UI redesign | D | 0:30 | 53 | 0:23–0:24 |
| 18:00–19:00 | Limitations + conclusion | C/D | 1:00 | 98 | 0:42–0:45 |

Every segment's read time fits inside its slot.

## Full script

Columns: time code | speaker | screen | narration | rubric item hit.

| Time | Speaker | Screen | Narration | Rubric item |
|---|---|---|---|---|
| 0:00–0:20 | Dev D (Krischelle Ann M. Mernilo) | Title slide: "Real-Time Object Color Identifier for Colorblind Individuals, v2: YOLOv8 Object Detection + Color Identification", CSC 126 Final Project, Option 1 | "Hi! This is our CSC 126 final project: a real-time object color identifier for colorblind people. For the final, we took our midterm app and added a YOLOv8 object detector, trained on a public dataset, plus an improved color pipeline." | Project title; Option 1 framing |
| 0:20–0:45 | Dev D (Krischelle Ann M. Mernilo) | Members slide: four names + roles (from `docs/FINAL_DOCUMENTATION.md` §1); each member's face or name tag appears as they are named | "We are four. Lhyzl Jhyn Dooma built the dataset. Zym Makinano trained and evaluated the model. Jerlyn Makiling built the inference app and tested it on new data. And I'm Krischelle Ann Mernilo: I handled the repository, the documentation, the UI redesign and this video." | **Gate: all members identified** |
| 0:45–1:15 | Dev D (Krischelle Ann M. Mernilo) | Screen recording of the midterm `color.py` running: an object held inside the centered Sampling Zone, color list on the side | "This is our midterm. You held an object inside this fixed square, and the app named its colors. It was right in 5 of 6 trials, 83 percent. But it had no idea what the object was, and anything else inside the square, like the background behind a glass bottle, changed the answer." | Midterm recap (Option 1 baseline) |
| 1:15–1:30 | Dev D (Krischelle Ann M. Mernilo) | Slide: the 5 midterm failures (orange box → Khaki 36.5%; dark blue → Black; navy logo → Purple 37% + Blue 16%; glass bottle → Cyan 71% + Blue 29%; minor colors dropped) → arrow → "v2: dataset + YOLOv8s + per-box color pipeline" | "These five failures shaped version 2: a labeled dataset, a YOLOv8 detector that finds the object, and color fixes for each failure. Lhyzl starts with the dataset." | Option 1: what is new; hand-over to A |
| 1:30–1:45 | Dev A (Lhyzl Jhyn Dooma) | Name tag over the title "Part 1: Dataset". Then `color.py` Sampling Zone still (1 s) | "I'm Lhyzl Jhyn Dooma, and I built the dataset. Our midterm used no labeled data: the user had to hold an object inside a fixed box. For the final, a YOLOv8 detector finds the object instead, and a detector needs a labeled dataset." | Members identified; new vs midterm |
| 1:45–2:15 | Dev A (Lhyzl Jhyn Dooma) | `DATASET_CARD.md` §2 candidates table, then cocodataset.org | "We compared three public datasets. Two Roboflow sets were rejected: one was half kitchen appliances, the other had only two classes. We chose a subset of COCO 2017 with eight handheld classes: bottle, cup, book, cell phone, backpack, handbag, umbrella and teddy bear. These are things a colorblind user would hold up and ask, 'what color is this?'" | Instr #3: choice + justification |
| 2:15–2:30 | Dev A (Lhyzl Jhyn Dooma) | cocodataset.org Terms of Use, license sentence highlighted | "COCO annotations are licensed CC BY 4.0, and the images follow the Flickr terms of use, so educational use with credit is allowed. Our builder script sampled 936 images with 1,960 boxes." | Instr #3: source, license, credit |
| 2:30–2:50 | Dev A (Lhyzl Jhyn Dooma) | Roboflow v1 → Split screen (`roboflow_split.png`) | "We uploaded the subset to Roboflow as project colorid-objects and generated version 1. The split is 70, 20, 10: 655 training, 187 validation and 94 test images." | Instr #3: version, split |
| 2:50–3:20 | Dev A (Lhyzl Jhyn Dooma) | Preprocessing screen (`roboflow_preprocessing.png`) | "Preprocessing: auto-orient; keep only our eight classes; drop empty images; and resize to 640 by 640 with black edges. Letterboxing keeps the aspect ratio, so a bottle is never stretched. We also dropped boxes under half a percent of the image: nobody holds a tiny bottle up to a webcam." | Instr #3: preprocessing + reasons |
| 3:20–4:15 | Dev A (Lhyzl Jhyn Dooma) | Augmentation screen (`roboflow_augmentation.png`); point at each row while naming it | "Augmentation is on the training split only, two outputs per image, and each setting targets a midterm failure. Brightness plus or minus 25 percent and exposure plus or minus 15 cover dim and warm rooms, where the midterm read dark blue as black. Hue and saturation shifts make the detector find a box or bottle whatever its color. Blur and noise imitate a webcam, and flips and small rotations imitate an object held in either hand. One important point: augmentation only trains the detector. The color pipeline always reads the original camera pixels, so it never changes the color we tell the user." | Instr #3: augmentation + reasons (the 20-pt band) |
| 4:15–4:30 | Dev A (Lhyzl Jhyn Dooma) | Version screen (`roboflow_version.png`) | "Version 1 has 1,591 images: 1,310 training images after doubling, 187 validation and 94 test, well inside the 300 to 5,000 limit." | Instr #3: final size |
| 4:30–4:55 | Dev A (Lhyzl Jhyn Dooma) | Colab, cells 6 and 7: `download_dataset.py` and `fix_data_yaml.py` output | "We download version 1 in YOLOv8 format with our script; the API key comes from Colab Secrets, never from the code. Roboflow sorts class names alphabetically, so fix_data_yaml puts every label back in our frozen class order." | Instr #4: download/export |
| 4:55–5:15 | Dev A (Lhyzl Jhyn Dooma) | `results/dataset/tree.txt`, then open one label `.txt` file | "This is the YOLOv8 layout: train, valid and test, each with images and labels. Every image has a text file of the same name. Each line is one box: class id, then center x, center y, width and height, all normalized from zero to one." | Instr #4: folder structure, annotation format |
| 5:15–5:35 | Dev A (Lhyzl Jhyn Dooma) | `data/data.yaml`, cursor on each line | "data.yaml ties it together. path is the dataset root. train, val and test point to the image folders. nc is 8 classes, and names lists them by id: zero is bottle, seven is teddy bear. That order is frozen, because the trained weights depend on it." | Instr #4: data.yaml explained |
| 5:35–5:50 | Dev A (Lhyzl Jhyn Dooma) | `class_distribution.png`, then `bbox_size_hist.png` | "Across the splits there are 3,325 boxes and zero label errors. The classes are imbalanced: 650 teddy bears against 217 phones. And the median box covers only 1.7 percent of the image, so most COCO objects are small. Our own test photos check the close-up case." | Instr #4: classes, splits, statistics |
| 5:50–6:00 | Dev A (Lhyzl Jhyn Dooma) | `samples_train.png`, then `samples_valid.png` (2 s each), ending on `samples_train_aug_pair.png` | "Here are ground-truth boxes from each split, with every class shown. The training images are the augmented copies: rotated, noisier, brighter or darker." | Instr #4: representative images + annotations |
| 6:00–6:10 | Dev B (Zym Makinano) | Name tag over the title "Part 2: Training" | "I'm Zym Makinano, and I trained and evaluated the detector." | Members identified |
| 6:10–6:45 | Dev B (Zym Makinano) | Variant table (§5.1), YOLOv8s row highlighted | "YOLOv8 comes in five sizes. Nano is the fastest, but the least accurate, and our objects are often small. Medium is more accurate, but needs almost three times the compute of small on every webcam frame. So we chose YOLOv8 small: 11.2 million parameters, and 7.6 points more accurate than nano on the COCO benchmark." | Instr #5: variant + justification |
| 6:45–7:25 | Dev B (Zym Makinano) | `train.py`, then the command and settings table (§5.2) | "Our script, train.py, starts from pretrained weights, because 1,310 images are too few to train from scratch. We train for 40 epochs, at 640 pixels, with batch size 16. Patience is 50, so early stopping can't cut the run short. The seed is fixed, so the run can be repeated." | Instr #5: command, config, 20–50 epochs |
| 7:25–7:55 | Dev B (Zym Makinano) | Recorded clips, start then end, **fast-forwarded**. Labels: "First run" and "Fast-forwarded" | "This is our first run on a Colab T4 GPU, sped up. Each line is one epoch, with the losses and the validation scores. It finished all 40 epochs, but the result was poor." | Instr #5: training demo |
| 7:55–8:35 | Dev B (Zym Makinano) | `runs_compared.png`; point at the orange, grey, then blue line | "Orange is that first run. It peaked at epoch one, then collapsed. The automatic learning rate was too high, and it damaged what the model already knew. So we lowered it, the grey line, and mAP50 went from 0.32 to 0.54. Then we also froze the first ten layers, the blue line. That is our final model, at 0.58, and it stays stable." | Instr #5–#6: improvement explained |
| 8:35–8:50 | Dev B (Zym Makinano) | End of `results/training/train_console.txt` (final run) | "Here is the saved log of the final run: 40 epochs in about 15 minutes. The best epoch was number ten, and that is our best.pt file." | Instr #5: final run evidence |
| 8:50–9:30 | Dev B (Zym Makinano) | `val_console.png`, then `test_console.png`; point at the "all" row, then the Speed line | "On validation, precision is 0.60: six in ten detections are correct. Recall is 0.58: we find almost six in ten objects. For a colorblind user, low recall means no answer, and low precision means a wrong object. mAP50 combines both over all confidence levels: 0.58 here. The stricter mAP50-95, at 0.42, rewards tight boxes, which matter because we read the color inside the box. The test scores are similar, with mAP50 of 0.54. Inference takes about 10 milliseconds per image on the GPU." | Instr #6: P, R, mAP50, speed |
| 9:30–10:00 | Dev B (Zym Makinano) | `curves_labeled.png`; losses first, then the mAP panel | "These are the training graphs. The top row is loss, where lower is better, and the bottom row is precision, recall and mAP. The dashed line marks epoch ten. After it, training loss keeps falling but validation loss does not. That is mild overfitting, so we keep epoch ten and not the last one." | Instr #6: labeled graphs interpreted |
| 10:00–10:35 | Dev B (Zym Makinano) | `confusion_matrix.png`, then `PR_curve.png`, then the bookshelf in `val_batch0_pred.jpg` | "In the confusion matrix, 250 of 422 objects are found correctly, and only 7 get the wrong class. The real problem is missed objects: 165, and 72 of those are books. Teddy bear is our best class. Book is the weakest, because books are packed on shelves, and the model boxes the whole shelf." | Instr #6: confusion matrix, weakest classes |
| 10:35–11:00 | Dev B (Zym Makinano) | Back to the scores table (§6) | "One caution: our images come from COCO, which YOLOv8 was pretrained on, so these scores may be optimistic. The fair test is on photos we took ourselves, and that comes next." | Instr #6: honest interpretation; hand-over to C |
| 11:00–11:10 | Dev C (Jerlyn T. Makiling) | Name tag over the title "Part 3: Testing on new data" | "I'm Jerlyn Makiling. I built the inference app and tested our trained model on new photos and videos." | Members identified |
| 11:10–12:00 | Dev C (Jerlyn T. Makiling) | `inference.py`: `detect`, then `add_colors`, then `annotate` | "This is inference.py. For each frame it runs our trained weights, best.pt. Each box the model finds goes to our color pipeline, which names the main colors inside the box. In the midterm, you had to put the object inside a fixed square. Now the detector finds it for you. The label shows the class, the confidence, and the main color with its share." | Instr #7: inference code, best.pt |
| 12:00–12:30 | Dev C (Jerlyn T. Makiling) | `manifest.csv`, then the disjointness result line in `results/unseen/disjoint_check.txt` | "Our test set is our own. We took 34 photos and 3 videos with a phone, of 8 real objects, in daylight, warm light and dim light. None of them is in the training data: our checker compared every photo with every training image and found no match." | Instr #7: new media, separate from training |
| 12:30–13:30 | Dev C (Jerlyn T. Makiling) | Annotated photos: `img_001`, `img_016`, `img_026`, `img_032`, then the negative `img_029` | "Here are results. The lavender bottle: bottle, 0.72, Purple. The doll in warm light: teddy bear, 0.96, Black. The clear Garnier bottle, a stand-in for the glass bottle from our midterm: Cyan, which we accept. A table with three objects: all three are found. And this wreath has none of our classes, so nothing is boxed, which is also correct." | Instr #7: outputs with class, confidence, color |
| 13:30–14:15 | Dev C (Jerlyn T. Makiling) | `vid_01.mp4` playing | "In video, we track each object, so its color is smoothed over frames and doesn't flicker. The cup and the bottle keep the same ID for all 620 frames. We count an object as found if it appears for at least half a second." | Instr #7: video test |
| 14:15–14:45 | Dev C (Jerlyn T. Makiling) | §7.2 results table | "Overall, the model found 23 of 39 objects: a recall of 0.59. It made 13 false positives. The average confidence of correct detections is 0.69. The color is right for 11 of the 23 found objects, 48 percent, and 57 percent if we accept the second color." | Instr #7: metrics |
| 14:45–15:30 | Dev C (Jerlyn T. Makiling) | `failure_gallery.png`: top row, middle row, bottom row | "Now the failures. Top row: it missed every book and every phone. Our book is held up alone, but in the training data books stand on shelves. Our phone shows its back, with a flower case. The folded umbrella is missed too, because training umbrellas are open. Middle row: false positives come from busy backgrounds, like the carved chairs, a fruit poster, and the tablecloth. Bottom row, color errors: the mug has a brown glaze, so it reads Brown, and in dim light, lavender turns Blue." | Instr #7: errors with causes |
| 15:30–15:45 | Dev C (Jerlyn T. Makiling) | `confidence_hist.png` | "Blue is detections of objects that really were there, red is wrong ones. Most wrong detections are below 0.6. A higher threshold, around 0.45, would remove most of them, at the cost of a few weak correct ones." | Instr #7: confidence analysis |
| 15:45–16:45 | Dev C (Jerlyn T. Makiling) | **Live webcam**: run the command, hold up the lavender bottle, then the doll; press F to freeze once | "Now live, on a normal laptop CPU. Here is the bottle: Purple. Here is the doll. It runs at about five frames per second, which is fine for holding an object up, but not smooth video. On a GPU, the detector alone takes about 10 milliseconds." | Instr #7: real-time demo, speed |
| 16:45–17:20 | Dev C (Jerlyn T. Makiling) | §7.4 tables, then `before_after.png` | "Compared with the midterm: the midterm was right in 5 of 6 trials, 83 percent, with the object placed by hand. Our 48 percent is not the same test. It includes dim light, objects the detector chose, and one strict color per object. Five of our 12 color errors are the two-tone mug. Our color fixes solved 4 of 5 midterm failures in simulations, but on the real stand-ins the orange vase still reads Brown and the clear bottle reads Cyan." | Option 1 improvements, before/after with numbers |
| 17:20–17:30 | Dev C (Jerlyn T. Makiling) | §8 limitations list | "So the main limits are: only eight classes, color that depends on light, and transparent objects. Next, we would train on our own kinds of photos and raise the threshold for the live app." | Instr #7: limitations |
| 17:30–17:45 | Dev D (Krischelle Ann M. Mernilo) | Split screen: midterm `color.py` window (Sampling Zone) on the left, Figma frame "A1 · Daylight (Light)" of *Color Identifier v2 – Camera-First UI* on the right | "I redesigned the interface in Figma. Midterm: you aim at a square. Camera-first: no square, and every object gets its own yellow box with its name, color and share." | Option 1 improvement: UI redesign (Figma) |
| 17:45–18:00 | Dev D (Krischelle Ann M. Mernilo) | Live `inference.py --source 0 --show --track` overlay (yellow boxes, `bottle 0.72 · Purple 93%`-style chip, status pill, toolbar), then 3 s of `web_final.py` Camera tab with **Speak color** clicked. Label: "Live, laptop CPU" | "Jerlyn built it in the OpenCV app and a small web version, with freeze, white calibration for warm rooms, and the color read aloud." | UI redesign implemented (C3, C6) |
| 18:00–18:35 | Dev C (Jerlyn T. Makiling) | Limitations slide (`docs/FINAL_DOCUMENTATION.md` §8, bullet list) | "To be honest about the limits: the detector knows only 8 classes. Color still depends on the light, and clear objects show the background through them. Our expected colors were judged by eye, not measured, and our test set is small: 39 objects. Next, we'd fine-tune on our own kinds of photos and use segmentation, so the color comes only from the object's pixels." | Instr #7: limitations + future work |
| 18:35–19:00 | Dev D (Krischelle Ann M. Mernilo) | Closing slide: what v2 adds (dataset 1,591 images, YOLOv8s test mAP50 0.540, unseen recall 0.59, per-object colors), repository link https://github.com/jerlynmaki/color-identifier-cv, four member names | "So, compared with the midterm, v2 finds the object itself, handles several objects at once, and was tested on our own photos and videos, with every number in our repository. Thank you for watching!" | Conclusion; members on screen again |

## Rubric items and where the video hits them

| Rubric item | Pts | Time codes |
|---|---|---|
| Members identified | gate | 0:20–0:45 (all four), 1:30, 6:00, 11:00 (name tags), 18:35–19:00 (closing slide) |
| Option 1: midterm recap and what is new | gate | 0:45–1:30, 1:30–1:45 |
| Instr #3 Dataset Version Creation (preprocessing + augmentation, documented) | 20 | 1:45–4:30 (augmentation reasons at 3:20–4:15) |
| Instr #4 Dataset Download & Structure (YOLOv8 folders, data.yaml, classes, splits, samples) | 20 | 4:30–6:00 |
| Instr #5 Variant choice, training command and config, 20–50 epochs, training demo | 30 (with #6) | 6:10–8:50 (fast-forwarded clips at 7:25–7:55) |
| Instr #6 P, R, mAP50, inference speed, labeled graphs, interpretation | | 8:50–11:00 |
| Instr #7 best.pt on group-captured media, confidences, errors, limitations | 30 | 11:10–17:30, live webcam 15:45–16:45, limitations 18:00–18:35 |
| Option 1: improvements, before/after with numbers | gate | 16:45–17:20 (color fixes vs midterm), 17:30–18:00 (UI redesign) |
| Python code (training + inference) shown | gate | 6:45–7:25 (`train.py`), 11:10–12:00 (`inference.py`) |

## On-screen labels (editor)

| Time | Label | Why |
|---|---|---|
| 1:30, 6:00, 11:00 | Name tag "<Name>, Dev X: <Part>" | members identified |
| 7:25–7:55 | **"First run"** and **"Fast-forwarded"**, for the whole time the clips are on screen | the clips show the first run (val mAP50 0.317), not the final model (Dev B handoff, 2026-12-19 01:50) |
| 4:30–4:55 | "Output only" if the Colab download is cut | the cell's waiting time is removed |
| 15:45–16:45 | "Live, laptop CPU (AMD Ryzen 5 7535HS)" | real-time claim is CPU, not GPU |
| 17:45–18:00 | "Live, laptop CPU" | same |
| any cut-down upload or render | "Fast-forwarded" | rubric allows speed-up only if marked |

Do **not** show: the cell that reads `ROBOFLOW_API_KEY` with its output, any `.env`, or a group member's face unless
that member agreed (the C3 webcam screenshot was kept out of the repo for this reason).

## If the cut runs long

Cut in this order, so no rubric item loses its evidence:
1. 8:35–8:50 (final-run log beat, Dev B note)
2. 2:15–2:30 counts sentence (keep the license sentence on screen, Dev A note)
3. 15:30–15:45 confidence histogram (Dev C note)
4. 17:45–18:00 web-demo seconds (keep the OpenCV overlay)

Never cut: 0:20–0:45 members, 3:20–4:15 augmentation reasons, 8:50–9:30 metrics, 14:45–15:30 failures.

## Recording checklist

- [ ] Each speaker reads their rows aloud once with a timer before recording; the segment must fit its slot
- [ ] Screen at 1920×1080; terminal, notebook and editor fonts enlarged so console tables are readable
- [ ] Each speaker's prep list is done: `segment_A_dataset.md`, `segment_B_training.md`, `segment_C_testing.md` ("Before recording")
- [ ] Dev D records: title + members slides (0:00–0:45), midterm `color.py` with the Sampling Zone (0:45–1:15), failures slide (1:15–1:30), Figma frame + live overlay + `web_final.py` Camera tab (17:30–18:00), closing slide (18:35–19:00)
- [ ] Figma frame "A1 · Daylight (Light)" exported as PNG (also needed in `docs/assets/` for the documentation §3.1)
- [ ] Live demo recorded fresh with `python inference.py --weights weights/best.pt --source 0 --show --track` (never `yolov8s.pt`)
- [ ] Web demo (optional, 17:45–18:00): `python web_final.py --weights weights/best.pt --port 5000`, open http://127.0.0.1:5000 (the webcam needs localhost)
- [ ] Microphone checked; no background music over narration
- [ ] Every segment file exported in 1080p and sent to Dev D (Drive folder), named `seg_<0-intro|A|B|C|D-ui|end>.mp4`

## Editing checklist (Dev D)

- [ ] Segments joined in order: intro → A → B → C → UI → limitations → closing
- [ ] Every label in "On-screen labels" is placed
- [ ] Length checked: `ffprobe -v error -show_entries format=duration -of csv=p=0 final.mp4` prints **≤ 1200** seconds
- [ ] Watched once end to end at 1×: audio in sync, all console text readable at 1080p

## YouTube upload checklist

- [ ] Upload `final.mp4` to YouTube
- [ ] Visibility: **Unlisted** (or Public). Not Private: graders could not open it
- [ ] Title: **CSC 126 Final – YOLOv8 Object Color Identifier – Makiling, Mernilo, Dooma, Makinano**
- [ ] Description:
  ```
  CSC 126 Computer Vision – Final Project (Option 1).
  Real-Time Object Color Identifier for Colorblind Individuals, v2: YOLOv8s object detection + color identification.
  Members: Jerlyn T. Makiling, Krischelle Ann M. Mernilo, Lhyzl Jhyn Dooma, Zym Makinano.
  Code and documentation: https://github.com/jerlynmaki/color-identifier-cv
  Dataset: COCO 2017 (https://cocodataset.org), 8-class subset versioned in Roboflow as colorid-objects v1.
  COCO annotations CC BY 4.0, images under the Flickr Terms of Use.
  ```
- [ ] "Made for kids": No
- [ ] Wait for processing to finish (HD available), then open the link in a **logged-out / private browser window**: it plays and shows the right title
- [ ] Paste the link into the class Google Sheet, before **Dec 20, 2026, 11:59 PM** (internal target 8:00 PM)
- [ ] Send the link to Dev D for `README.md` and `docs/FINAL_DOCUMENTATION.md` (filled in Step D5)
