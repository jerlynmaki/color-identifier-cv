"""Train a YOLOv8 detector for the color-identifier project (rubric: "training code").

Wraps ``ultralytics.YOLO(model).train(...)`` with the fixed run layout from ai/CLAUDE.md §4.2
(``project=runs/detect name=train exist_ok=True``), prints the full configuration before
training, and saves it next to the Ultralytics outputs as ``train_config.json``.

Variant: YOLOv8s (see docs/sections/02_training.md for the n/s/m comparison).

Fine-tuning defaults: AdamW at lr0=0.0001 with the 10 backbone layers frozen. Our first run used
``--optimizer auto`` (AdamW, lr 0.000833, nothing frozen) and peaked at epoch 1; the comparison is
in docs/sections/02_training.md. Reproduce it with ``--optimizer auto --freeze 0``.

Examples:
    # smoke test, no team dataset needed (coco8 downloads automatically)
    python train.py --data coco8.yaml --model yolov8s.pt --epochs 1 --imgsz 320 --batch 8

    # full run (Colab T4), CLI contract from ai/CLAUDE.md §4.4 (fine-tuning settings are the defaults)
    python train.py --data datasets/colorid-objects-v1/data.yaml --model yolov8s.pt \
        --epochs 40 --imgsz 640 --batch 16 --patience 50 --seed 0
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED_MODELS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt")


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser. Defaults reproduce the B2 full-training command."""
    p = argparse.ArgumentParser(
        description="Train YOLOv8 on the colorid-objects dataset (ai/CLAUDE.md §4.4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="datasets/colorid-objects-v1/data.yaml",
                   help="dataset YAML (runtime copy with absolute path, or 'coco8.yaml' for the smoke test)")
    p.add_argument("--model", default="yolov8s.pt",
                   help=f"pretrained YOLOv8 weights to fine-tune; one of {', '.join(ALLOWED_MODELS)} "
                        "or a path to a YOLOv8 .pt checkpoint")
    p.add_argument("--epochs", type=int, default=40, help="number of training epochs (rubric range 20-50)")
    p.add_argument("--imgsz", type=int, default=640, help="square input image size in pixels")
    p.add_argument("--batch", type=int, default=16, help="batch size (-1 = Ultralytics auto-batch)")
    p.add_argument("--patience", type=int, default=50, help="early-stopping patience in epochs without improvement")
    p.add_argument("--seed", type=int, default=0, help="random seed (deterministic=True is also set)")
    p.add_argument("--device", default=None,
                   help="device: '0' for first GPU, 'cpu', or omit to let Ultralytics pick")
    p.add_argument("--workers", type=int, default=8, help="dataloader worker processes")
    p.add_argument("--optimizer", default="AdamW",
                   help="optimizer: auto, SGD, Adam, AdamW, ... ('auto' also picks the learning rate)")
    p.add_argument("--lr0", type=float, default=0.0001, help="initial learning rate (ignored when optimizer=auto)")
    p.add_argument("--warmup-bias-lr", type=float, default=0.0,
                   help="bias learning rate at the start of warmup (Ultralytics default 0.1 is too high for AdamW)")
    p.add_argument("--freeze", type=int, default=10,
                   help="freeze the first N layers (10 = YOLOv8 backbone, 0 = train every layer)")
    p.add_argument("--project", default="runs/detect", help="output project folder (contract: runs/detect)")
    p.add_argument("--name", default="train", help="run name inside --project (contract: train)")
    return p


def check_model(model: str) -> None:
    """Reject non-YOLOv8 model families (ai/CLAUDE.md global rules: YOLOv8 only)."""
    name = Path(model).name
    if name in ALLOWED_MODELS or (Path(model).suffix == ".pt" and Path(model).exists()):
        return
    sys.exit(f"error: --model must be one of {ALLOWED_MODELS} or an existing YOLOv8 .pt file, got {model!r}")


def environment_info() -> dict[str, Any]:
    """Collect versions and the device name so the run is reproducible and documentable."""
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
    }


def train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Map CLI args to ``YOLO.train`` keyword arguments (fixed: exist_ok, plots, deterministic)."""
    kw: dict[str, Any] = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "seed": args.seed,
        "deterministic": True,
        "workers": args.workers,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "warmup_bias_lr": args.warmup_bias_lr,
        "freeze": args.freeze or None,
        # resolved at runtime: Ultralytics >= 8.4 nests a *relative* project under its own
        # runs dir (runs/detect/runs/detect/train), breaking the §4.2 contract path
        "project": str(Path(args.project).resolve()),
        "name": args.name,
        "exist_ok": True,
        "plots": True,
    }
    if args.device is not None:
        kw["device"] = args.device
    return kw


def main(argv: list[str] | None = None) -> int:
    """Parse args, print the config, train, save the config and report the best weights path."""
    args = build_parser().parse_args(argv)
    check_model(args.model)
    if not 20 <= args.epochs <= 50:
        print(f"note: epochs={args.epochs} is outside the rubric range 20-50 (fine for smoke tests only)")

    from ultralytics import YOLO

    kw = train_kwargs(args)
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "train_kwargs": kw,
        "environment": environment_info(),
    }
    print("=== train.py configuration ===")
    print(json.dumps(config, indent=2))

    model = YOLO(args.model)
    model.train(**kw)

    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) else Path(args.project) / args.name
    config["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config["save_dir"] = save_dir.as_posix()
    (save_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        print(f"error: training finished but {best.as_posix()} was not written", file=sys.stderr)
        return 1
    print(f"best weights: {best.as_posix()}")
    print(f"config saved: {(save_dir / 'train_config.json').as_posix()}")
    print("next: mkdir -p weights && cp runs/detect/train/weights/best.pt weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
