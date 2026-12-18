"""Validate the trained detector and export its metrics as JSON (ai/CLAUDE.md §4.4, §4.5).

Runs ``YOLO(weights).val(split=...)``, prints the usual Ultralytics table (Box(P), R, mAP50,
mAP50-95 and the Speed line) and writes ``results/metrics/metrics_{val,test}.json`` with the
overall metrics, one row per class and the speed in ms per image.

Examples:
    python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split val
    python evaluate.py --weights weights/best.pt --data datasets/colorid-objects-v1/data.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser."""
    p = argparse.ArgumentParser(
        description="Evaluate YOLOv8 weights on the val or test split and write the metrics JSON.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", default="weights/best.pt", help="trained weights to evaluate")
    p.add_argument("--data", default="datasets/colorid-objects-v1/data.yaml",
                   help="runtime dataset YAML (absolute path:, written by scripts/fix_data_yaml.py)")
    p.add_argument("--split", choices=("val", "test"), default="val", help="dataset split to evaluate")
    p.add_argument("--imgsz", type=int, default=640, help="image size in pixels (same as training)")
    p.add_argument("--batch", type=int, default=16, help="batch size (same as training)")
    p.add_argument("--device", default=None, help="'0' for the first GPU, 'cpu', or omit to let Ultralytics pick")
    p.add_argument("--workers", type=int, default=8, help="dataloader worker processes")
    p.add_argument("--out", type=Path, default=Path("results/metrics"), help="folder for metrics_<split>.json")
    p.add_argument("--project", default="runs/detect", help="folder for the Ultralytics validation plots")
    return p


def device_name(device: Any) -> str:
    """Human-readable name of the device the model ran on, e.g. 'Tesla T4'."""
    import torch

    if getattr(device, "type", "cpu") == "cuda":
        return torch.cuda.get_device_name(device)
    return f"CPU ({platform.processor() or platform.machine()})"


def build_report(metrics: Any, train_args: dict[str, Any], args: argparse.Namespace, device: str) -> dict[str, Any]:
    """Map Ultralytics ``DetMetrics`` to the §4.5 metrics schema. Classes absent from the split are omitted."""
    box = metrics.box
    per_class = {
        metrics.names[int(c)]: {
            "P": round(float(box.p[i]), 4),
            "R": round(float(box.r[i]), 4),
            "mAP50": round(float(box.ap50[i]), 4),
            "mAP50_95": round(float(box.ap[i]), 4),
        }
        for i, c in enumerate(box.ap_class_index)
    }
    return {
        "model": Path(str(train_args.get("model", "unknown"))).stem,
        "weights": Path(args.weights).as_posix(),
        "split": args.split,
        "epochs": int(train_args.get("epochs", 0)),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class": per_class,
        "speed_ms": {k: round(float(metrics.speed[k]), 3) for k in ("preprocess", "inference", "postprocess")},
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    for label, path in (("--weights", args.weights), ("--data", args.data)):
        if not Path(path).is_file():
            sys.exit(f"error: {label} file not found: {path}")

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import select_device

    device = select_device(args.device or "", verbose=False)
    model = YOLO(args.weights)
    train_args = dict((model.ckpt or {}).get("train_args") or {})  # read before val() fuses the model
    metrics = model.val(
        data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch, workers=args.workers, device=device,
        # absolute for the same reason as in train.py: some releases nest a relative project
        project=str(Path(args.project).resolve()), name=f"eval_{args.split}", exist_ok=True, plots=True,
    )
    report = build_report(metrics, train_args, args, device_name(device))

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"metrics_{args.split}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"device: {report['device']}")
    print(f"{args.split}: P={report['precision']} R={report['recall']} mAP50={report['mAP50']} "
          f"mAP50-95={report['mAP50_95']} inference={report['speed_ms']['inference']} ms/image")
    print(f"wrote {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
