# Part 2a: Model training and evaluation

Owner: Dev B (Zym Makinano). Steps B1 to B5. Dev D copies this section into `docs/FINAL_DOCUMENTATION.md` §5 and §6 (D3); the sub-headings below match §5.1 to §5.3 and §6 there.

**Sources for every number in this section.** Metrics and speed: `results/metrics/metrics_val.json` and `metrics_test.json`. Per-epoch values: `results/training/results.csv`. Settings, versions and training time: `results/training/args.yaml`, `train_config.json` and `train_console.txt`. Earlier runs: `results/training/run1_auto_lr/` and `run2_low_lr_no_freeze/`. Detection counts: `results/training/confusion_matrix.png`. Dataset counts: `results/dataset/stats.json`. The only outside figures are the official Ultralytics numbers in the variant table.

## 5.1 Variant choice

The detector has to (1) learn 8 everyday-object classes from a small dataset (1,310 training images), (2) train inside one free Colab session, and (3) stay light enough for a live webcam aid on a student laptop.

| Variant | Params (M) | FLOPs @640 (B) | COCO mAP50-95 | Compute vs v8s | Verdict |
|---|---|---|---|---|---|
| YOLOv8n | 3.2 | 8.7 | 37.3 | 0.3× | lightest, but least accurate; our objects are often small |
| **YOLOv8s** | **11.2** | **28.6** | **44.9** | **1×** | **chosen** |
| YOLOv8m | 25.9 | 78.9 | 50.2 | 2.8× | too heavy for live video on a laptop CPU |
| YOLOv8l / x | 43.7 / 68.2 | 165.2 / 257.8 | 52.9 / 53.9 | 5.8× / 9.0× | far too heavy for this use |

Params, FLOPs and COCO mAP50-95 are the official Ultralytics figures (val2017, 640 px).

**Why YOLOv8s.** It scores 7.6 mAP points more than v8n on COCO. That matters here because the median box in our dataset covers only 1.7% of the image. Going up to v8m adds 5.3 points but costs 2.8 times the compute on every webcam frame. We trained only v8s, so this comparison rests on the published figures, not on our own runs of the other variants. Laptop CPU speed is measured in Step C5.

## 5.2 Environment and configuration

| Item | Value |
|---|---|
| Hardware | Google Colab, Tesla T4 GPU |
| Software | Python 3.13.18, ultralytics 8.3.253, torch 2.14.1+cu130 |
| Data | `colorid-objects` v1: 1,310 train / 187 valid / 94 test images |
| Training time | 40 epochs in 0.249 hours (about 15 minutes) |

`train.py` wraps `ultralytics.YOLO(model).train(...)`. Every setting is a documented command-line argument, and the script saves the full configuration with library versions and GPU name. `notebooks/02_train_colab.ipynb` runs the whole flow on Colab.

```bash
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0 --optimizer AdamW --lr0 0.0001 --freeze 10
```

| Setting | Value | Why |
|---|---|---|
| `model` | `yolov8s.pt` | start from COCO-pretrained weights; 1,310 images are too few to train from scratch |
| `epochs` | 40 | inside the required 20 to 50 |
| `patience` | 50 | longer than the run, so early stopping cannot end it early |
| `imgsz` | 640 | the size the dataset was exported at, and the YOLOv8 default |
| `batch` | 16 | fits in the T4's memory |
| `optimizer`, `lr0` | AdamW, 0.0001 | about 8 times lower than the automatic 0.000833, which damaged the pretrained features (see 5.3) |
| `freeze` | 10 | keeps the first 10 layers (the backbone) as pretrained, so only the later layers adapt to our data |
| `seed` | 0 | makes the run repeatable |
| Built-in augmentation | mosaic 1.0 (off for the last 10 epochs), HSV 0.015 / 0.7 / 0.4, scale 0.5, horizontal flip 0.5 | Ultralytics defaults, applied on top of the Roboflow augmentation in §4.2 |

Ultralytics saves the epoch with the highest validation mAP50-95 as `best.pt`.

## 5.3 Training runs and curves

### From the first run to the final one

We trained three times, 40 epochs each, with the same data, model size and seed. Only the settings in the table changed.

![Validation mAP50 per epoch for the three runs](../../results/training/runs_compared.png)

| Run | Learning rate | Frozen layers | Best epoch | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|
| 1. First run | 0.000833 (automatic) | none | 1 | 0.317 | 0.201 | 0.367 | 0.228 |
| 2. Lower learning rate | 0.0001 | none | 2 | 0.539 | 0.381 | 0.504 | 0.358 |
| **3. Final** | **0.0001** | **first 10** | **10** | **0.577** | **0.416** | **0.540** | **0.377** |

**What went wrong in the first run.** Its best epoch was the first one. Validation mAP50 fell from 0.317 to 0.094 by epoch 4 and recovered only to 0.225 by epoch 40. Training box loss also *rose* at first, from 1.43 to 1.66, so the model was getting worse even on its own training images. Overfitting cannot explain that. The learning rate was still ramping up to its full value over those epochs, so we suspected it was too high for fine-tuning on a small dataset.

**What fixed it.** Run 2 changed the learning rate and gave most of the gain (0.317 to 0.539), which supports that explanation. Run 3 also froze the backbone. It added a smaller gain and made training steadier: run 2 drops to 0.439 by epoch 40, while the final run still holds 0.550. We chose the final model by its validation score. The test split ranks the three runs in the same order.

### Curves of the final run

![Training and validation curves](../../results/training/curves_labeled.png)

The best epoch is **10**. Validation mAP50 levels off from about epoch 2, between 0.54 and 0.59. From epoch 10 on, training losses keep falling but validation losses do not, which is **mild overfitting**. The later epochs did not help, and `best.pt` avoids them by keeping epoch 10.

| Graph | What it shows |
|---|---|
| Box loss | Training falls from 1.38 to 0.85, while validation rises from 1.07 to about 1.2. Boxes get tighter only on the training images. |
| Classification loss | Both fall quickly at first. Validation is lowest at epoch 10 (1.43) and then drifts up to 1.56, while training continues down to 0.75. |
| DFL loss (box edges) | Same pattern as box loss: 1.06 on training against 1.28 on validation at epoch 40. |
| Precision | Moves between 0.49 and 0.64 with no clear trend. |
| Recall | Moves between 0.50 and 0.63 with no clear trend. |
| mAP50 and mAP50-95 | Jump at epoch 2, then stay nearly flat with a slow decline at the end. |

The sudden drop in training loss at epoch 31 is where Ultralytics turns mosaic augmentation off for the last 10 epochs. The training images become easier, so it is not a real improvement.

`results/training/results.png` is the original Ultralytics version of the same curves.

## 6. Evaluation metrics

### What the metrics mean for a colorblind user

- **Precision:** of the objects the app reports, how many are real. Low precision means the app names the color of something that is not the object it claims.
- **Recall:** of the objects actually there, how many the app finds. Low recall means the user holds up an item and gets no answer.
- **mAP50:** detection quality over all confidence levels, counting a box as correct when it overlaps the true box by at least 50%.
- **mAP50-95:** the same, averaged over stricter overlaps from 50% to 95%. It rewards tight boxes, which matter here because the color is read from the pixels inside the box, and a loose box mixes in background color.

### Overall results

| Split | Precision | Recall | mAP50 | mAP50-95 | Inference (ms/img) |
|---|---|---|---|---|---|
| val | 0.602 | 0.577 | 0.577 | 0.416 | 10.0 |
| test | 0.599 | 0.579 | 0.540 | 0.377 | 10.1 |

![Validation console output](../../results/metrics/val_console.png)

![Test console output](../../results/metrics/test_console.png)

These are moderate results. About 6 in 10 detections are correct, and the model finds a little under 6 in 10 of the objects. Precision and recall are nearly the same on both splits, so the model does not depend on the validation images used to pick it.

**Box tightness.** mAP50-95 is 70 to 72% of mAP50 on the two splits, up from 62 to 63% in the first run. Some boxes that pass at 50% overlap still fail at stricter levels, so part of the background can enter the color reading.

**Speed.** On the T4, validation takes 5.4 ms preprocessing + 10.0 ms inference + 1.9 ms postprocessing = 17.2 ms per image (from the unrounded values), or about 58 images per second. This was measured in batches of 16 on a GPU, so it is not the webcam speed on a laptop.

### Results per class

| Class | Training boxes | Val P | Val R | Val mAP50 | Test mAP50 |
|---|---|---|---|---|---|
| teddy bear | 542 | 0.747 | 0.805 | **0.840** | **0.956** |
| umbrella | 458 | 0.822 | 0.640 | 0.744 | 0.687 |
| cell phone | 180 | 0.746 | 0.692 | 0.727 | 0.804 |
| cup | 280 | 0.567 | 0.750 | 0.583 | 0.758 |
| bottle | 252 | 0.414 | 0.783 | 0.567 | 0.403 |
| backpack | 272 | 0.573 | 0.310 | 0.458 | 0.265 |
| handbag | 298 | 0.417 | 0.355 | **0.365** | **0.147** |
| book | 449 | 0.529 | 0.280 | **0.330** | 0.302 |

**Strongest: teddy bear, umbrella and cell phone.** Teddy bears and umbrellas have a distinctive shape and many training boxes. Cell phones do well with the fewest boxes (180).

**Weakest: book, handbag and backpack.** Number of examples alone does not explain it: book has the third most training boxes (449) and the lowest validation score. Likely reasons, from looking at the sample images:

- **Book:** many are thin spines packed on shelves, where single books are hard to separate. In the sample predictions (`val_batch0_pred.jpg`), the model draws one "book" box around a whole shelf.
- **Handbag and backpack:** they vary widely in shape and are often partly hidden by the person carrying them.

**Bottle** is found often (recall 0.783) but with many false alarms (precision 0.414).

Per-class test scores are rough, because some classes have very few test objects (handbag 9, cell phone 11, backpack 15).

### Confusion matrix

![Confusion matrix (counts)](../../results/training/confusion_matrix.png)

| Of the 422 validation objects | First run | Final run | Final share |
|---|---|---|---|
| Found with the right class | 187 | **250** | 59% |
| Found with the wrong class | 11 | 7 | 2% |
| Missed | 224 | 165 | 39% |
| *Detections matching no labeled object* | 424 | 192 | |

**The model rarely mixes up classes. Its problem is telling objects from background.** It misses 165 objects, 72 of them books. It also reports 192 detections that match no labeled object, less than half as many as the first run. Some of those may be real objects that COCO did not label.

`confusion_matrix_normalized.png` shows the same data as a share of each class: teddy bear is found most often (83%) and backpack least (31%), just below book (33%).

### Confidence curves

| Graph | What it shows |
|---|---|
| `PR_curve.png` | Precision drops steadily as recall rises. Teddy bear, umbrella and cell phone stay well above the rest; book and handbag fall early. |
| `F1_curve.png` | The best balance of precision and recall is F1 = 0.57 at confidence 0.325. The curve is nearly flat from about 0.2 to 0.4, so the app's default of 0.25 costs little. |
| `P_curve.png` | Precision rises with confidence, averaging nearly 0.8 at confidence 0.7 to 0.8. Cup, bottle, book and handbag stay below that, so a high score is less reliable for them. |
| `R_curve.png` | Recall falls steadily as the threshold rises, so a strict threshold would hide many real objects. |

### How far to trust these numbers

- **Validation and test images are not fully new to the model.** Our images come from COCO `train2017`, the same split YOLOv8s was pretrained on. Our fine-tuning never used the validation and test images, but the starting weights had already seen them, so these scores may be optimistic.
- **We do not claim to beat the original YOLOv8s.** In a separate local check, the untouched pretrained weights scored higher than our model on these same images. They had already trained on them, so the comparison is not fair to either side, but it means these results do not show a gain from fine-tuning. What the runs do show is that our training settings mattered a great deal.
- **The fairest test is Part 2b** (`03_testing.md`), which uses photos and videos taken by the group.
