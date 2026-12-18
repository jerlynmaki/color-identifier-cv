"""Download a Roboflow dataset version (default: colorid-objects v1) in YOLOv8 format.

The API key is read only from the ``ROBOFLOW_API_KEY`` environment variable (in Colab,
copy it from Colab Secrets into ``os.environ`` first). It is never a CLI argument, so it
cannot end up in shell history, notebook output or git.

The export lands in ``datasets/colorid-objects-v1/`` with Roboflow's YOLOv8 layout
(``train/ valid/ test/``, each with ``images/`` and ``labels/``, plus ``data.yaml``).
Run ``scripts/fix_data_yaml.py`` next; it restores the frozen class order and writes
the absolute ``path:`` that training needs.

    export ROBOFLOW_API_KEY=...          # or Colab: os.environ[...] = userdata.get(...)
    python scripts/download_dataset.py --project colorid-objects --version 1 \\
        --format yolov8 --out datasets/colorid-objects-v1
    python scripts/fix_data_yaml.py --dataset datasets/colorid-objects-v1
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SPLITS = ("train", "valid", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=os.environ.get("ROBOFLOW_WORKSPACE"),
                    help="Roboflow workspace id (default: $ROBOFLOW_WORKSPACE, else the API key's own workspace)")
    ap.add_argument("--project", default="colorid-objects", help="Roboflow project id")
    ap.add_argument("--version", type=int, default=1, help="dataset version number")
    ap.add_argument("--format", default="yolov8", help="Roboflow export format")
    ap.add_argument("--out", type=Path, default=Path("datasets/colorid-objects-v1"),
                    help="folder the export is written to")
    ap.add_argument("--overwrite", action="store_true", help="re-download even if --out already holds an export")
    return ap.parse_args(argv)


def check_layout(root: Path) -> list[str]:
    """Return a list of problems with a YOLOv8 export folder (empty list = OK)."""
    problems = [] if (root / "data.yaml").is_file() else [f"missing {root / 'data.yaml'}"]
    for split in SPLITS:
        for sub in ("images", "labels"):
            if not (root / split / sub).is_dir():
                problems.append(f"missing {root / split / sub}")
    return problems


def count_images(root: Path) -> dict[str, int]:
    """Number of files in each split's ``images/`` folder."""
    return {s: sum(1 for p in (root / s / "images").glob("*") if p.is_file())
            for s in SPLITS if (root / s / "images").is_dir()}


def download(workspace: str | None, project: str, version: int, fmt: str, out: Path, overwrite: bool) -> Path:
    """Download the version with the Roboflow SDK and return the export folder."""
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY is not set. Export it (or, in Colab, copy it from Colab Secrets "
                 "into os.environ) and retry. Never paste the key into code or a notebook cell output.")
    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("roboflow is not installed: pip install -r requirements-final.txt")

    if out.exists() and not check_layout(out) and not overwrite:
        print(f"{out} already holds a YOLOv8 export; pass --overwrite to download again.")
        return out
    rf = Roboflow(api_key=key)
    ws = rf.workspace(workspace) if workspace else rf.workspace()
    ver = ws.project(project).version(version)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = ver.download(fmt, location=str(out), overwrite=True)
    return Path(getattr(ds, "location", out))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    a = parse_args(argv)
    root = download(a.workspace, a.project, a.version, a.format, a.out, a.overwrite)
    problems = check_layout(root)
    if problems:
        sys.exit("export layout check failed:\n  " + "\n  ".join(problems))
    counts = count_images(root)
    print(f"OK: {root}  images per split {counts}  total {sum(counts.values())}")
    print(f"next: python scripts/fix_data_yaml.py --dataset {a.out.as_posix()}")


if __name__ == "__main__":
    main()
