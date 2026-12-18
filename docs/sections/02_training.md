# Part 2a: Model training

<!-- Owner: Dev B. B1 draft: variant selection. Full section (environment, metrics, graphs, interpretation) is written in Step B5. -->

## Variant selection: YOLOv8s

The project needs a detector that (1) learns our everyday-object classes from a small dataset (≤ 5,000 images), (2) trains inside one Colab T4 session, and (3) still runs live on a student laptop CPU, because the end use is a real-time webcam aid for colorblind users.

| Variant | Params (M) | FLOPs @640 (B) | COCO mAP50-95 | Training fit (T4, 40 epochs, ≤ 5k images) | Live webcam on a laptop CPU | Verdict |
|---|---|---|---|---|---|---|
| YOLOv8n | 3.2 | 8.7 | 37.3 | fastest | fastest | weakest on small/thin objects (cups, pens, bottle caps) |
| **YOLOv8s** | **11.2** | **28.6** | **44.9** | **about 1 h** | **real-time-capable** | **chosen** |
| YOLOv8m | 25.9 | 78.9 | 50.2 | about 2–3× longer, risks the Colab time limit | too slow for smooth live video | rejected |
| YOLOv8l / x | 43.7 / 68.2 | 165.2 / 257.8 | 52.9 / 53.9 | exceeds the time budget | not real-time on CPU | rejected |

Params, FLOPs and COCO mAP50-95 are the official Ultralytics YOLOv8 detection figures (val2017, 640 px). The training-time and CPU columns are planning estimates; our own measured numbers replace them in B3 (GPU speed from `results/metrics/*.json`) and C5 (CPU ms/frame from `results/unseen/summary.json`).

**Why YOLOv8s:** it adds about +7.6 mAP50-95 over v8n on COCO for about 3.5× the parameters. That matters because many of our objects are small in the frame. It is also still light enough for the real-time requirement. v8m and larger give only a few more mAP points at 2–9× the compute. That would slow the live webcam use case and put the 40-epoch run at risk in one Colab session.

## Training code

`train.py` wraps `ultralytics.YOLO(model).train(...)`. Every hyperparameter is a CLI argument (`python train.py --help`). The run layout is fixed (`project=runs/detect name=train exist_ok=True`), and `seed=0` + `deterministic=True` make the run reproducible. The script prints the full configuration with library versions and GPU name, and saves it as `runs/detect/train/train_config.json`. `notebooks/02_train_colab.ipynb` runs the whole flow on Colab: clone → install → Drive → dataset → fix `data.yaml` → train → copy artifacts.

Full run (Step B2):

```bash
python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0
```

<!-- B5: environment, hyperparameters, metrics table (val/test), graph interpretations, inference speed. -->
