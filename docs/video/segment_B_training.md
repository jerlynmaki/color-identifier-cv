# Video segment B: Training (6:00–11:00, 5:00)

Speaker: **Dev B, Zym Makinano**. Rubric: Instr #5 and #6, Model Training Using a YOLOv8 Variant (30 pts).
Content source: `docs/sections/02_training.md`. Dev D merges this into `docs/video/SCRIPT.md` (D4).

Narration below is **461 words**; at a normal 130 to 140 words per minute it reads in 3:18 to 3:33, which leaves the rest of the 5:00 slot for screen changes and pauses. Read it aloud once with a timer before recording.

**The two training clips show the FIRST run, not the final one.** The final run used the same script and data with a lower learning rate and a frozen backbone, and was not screen-recorded. The narration says so, and the clips must carry an on-screen label. The final run is shown through its saved console log, scores and graphs.

## Before recording (prep checklist)

- [ ] The two recorded clips: start of training, and end of training (40/40 epochs)
- [ ] Editor, zoomed so text is readable: `docs/sections/02_training.md` §5.1 and §5.2 tables (rendered preview), `train.py`, and the end of `results/training/train_console.txt`
- [ ] Image viewer: `results/metrics/val_console.png`, `results/metrics/test_console.png`
- [ ] Image viewer: `results/training/runs_compared.png`, `curves_labeled.png`, `confusion_matrix.png`, `PR_curve.png`, `val_batch0_pred.jpg`
- [ ] Screen at 1080p; name tag "Zym Makinano, Dev B: Training" on screen at 6:00

## Shot list and narration

| Time | Screen | Narration | Rubric hit |
|---|---|---|---|
| 6:00–6:10 | Name tag over the title "Part 2: Training" | "I'm Zym Makinano, and I trained and evaluated the detector." | Members identified |
| 6:10–6:45 | Variant table (§5.1), YOLOv8s row highlighted | "YOLOv8 comes in five sizes. Nano is the fastest, but the least accurate, and our objects are often small. Medium is more accurate, but needs almost three times the compute of small on every webcam frame. So we chose YOLOv8 small: 11.2 million parameters, and 7.6 points more accurate than nano on the COCO benchmark." | Instr #5: variant + justification |
| 6:45–7:25 | `train.py`, then the command and settings table (§5.2) | "Our script, train.py, starts from pretrained weights, because 1,310 images are too few to train from scratch. We train for 40 epochs, at 640 pixels, with batch size 16. Patience is 50, so early stopping can't cut the run short. The seed is fixed, so the run can be repeated." | Instr #5: command, config, 20–50 epochs |
| 7:25–7:55 | Recorded clips, start then end, **fast-forwarded**. Labels: "First run" and "Fast-forwarded" | "This is our first run on a Colab T4 GPU, sped up. Each line is one epoch, with the losses and the validation scores. It finished all 40 epochs, but the result was poor." | Instr #5: training demo |
| 7:55–8:35 | `runs_compared.png`; point at the orange, grey, then blue line | "Orange is that first run. It peaked at epoch one, then collapsed. The automatic learning rate was too high, and it damaged what the model already knew. So we lowered it, the grey line, and mAP50 went from 0.32 to 0.54. Then we also froze the first ten layers, the blue line. That is our final model, at 0.58, and it stays stable." | Instr #5–#6: improvement explained |
| 8:35–8:50 | End of `results/training/train_console.txt` (final run) | "Here is the saved log of the final run: 40 epochs in about 15 minutes. The best epoch was number ten, and that is our best.pt file." | Instr #5: final run evidence |
| 8:50–9:30 | `val_console.png`, then `test_console.png`; point at the "all" row, then the Speed line | "On validation, precision is 0.60: six in ten detections are correct. Recall is 0.58: we find almost six in ten objects. For a colorblind user, low recall means no answer, and low precision means a wrong object. mAP50 combines both over all confidence levels: 0.58 here. The stricter mAP50-95, at 0.42, rewards tight boxes, which matter because we read the color inside the box. The test scores are similar, with mAP50 of 0.54. Inference takes about 10 milliseconds per image on the GPU." | Instr #6: P, R, mAP50, speed |
| 9:30–10:00 | `curves_labeled.png`; losses first, then the mAP panel | "These are the training graphs. The top row is loss, where lower is better, and the bottom row is precision, recall and mAP. The dashed line marks epoch ten. After it, training loss keeps falling but validation loss does not. That is mild overfitting, so we keep epoch ten and not the last one." | Instr #6: labeled graphs interpreted |
| 10:00–10:35 | `confusion_matrix.png`, then `PR_curve.png`, then the bookshelf in `val_batch0_pred.jpg` | "In the confusion matrix, 250 of 422 objects are found correctly, and only 7 get the wrong class. The real problem is missed objects: 165, and 72 of those are books. Teddy bear is our best class. Book is the weakest, because books are packed on shelves, and the model boxes the whole shelf." | Instr #6: confusion matrix, weakest classes |
| 10:35–11:00 | Back to the scores table (§6) | "One caution: our images come from COCO, which YOLOv8 was pretrained on, so these scores may be optimistic. The fair test is on photos we took ourselves, and that comes next." | Instr #6: honest interpretation; hand-over to C |

## Notes for the editor (Dev D)

- **Label both training clips "First run" and "Fast-forwarded" for as long as they are on screen.** Do not place them next to the final scores: the numbers in those clips (validation mAP50 0.317) belong to the first run.
- If the segment runs long, shorten the 8:35–8:50 log beat first, then the settings list at 6:45. Keep the metrics and graph beats, which carry the points for explanation.
- Every number spoken is in `docs/sections/02_training.md`, which names its source file.
