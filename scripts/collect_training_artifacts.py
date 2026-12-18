"""Copy the training artifacts listed in ai/CLAUDE.md §4.6 from a run folder to results/training/.

Newer Ultralytics releases prefix the curve plots with ``Box`` (``BoxPR_curve.png``). They are
copied to the contract names (``PR_curve.png``), so other scripts and docs see one set of names.
``train_console.txt`` and ``curves_labeled.png`` are not part of the run folder: the first is
written while training, the second by ``scripts/plot_training_curves.py``.

    python scripts/collect_training_artifacts.py --run runs/detect/train --out results/training
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# contract name -> accepted names in the run folder, first match wins
ARTIFACTS: dict[str, tuple[str, ...]] = {
    "results.png": ("results.png",),
    "results.csv": ("results.csv",),
    "args.yaml": ("args.yaml",),
    "confusion_matrix.png": ("confusion_matrix.png",),
    "confusion_matrix_normalized.png": ("confusion_matrix_normalized.png",),
    "PR_curve.png": ("PR_curve.png", "BoxPR_curve.png"),
    "P_curve.png": ("P_curve.png", "BoxP_curve.png"),
    "R_curve.png": ("R_curve.png", "BoxR_curve.png"),
    "F1_curve.png": ("F1_curve.png", "BoxF1_curve.png"),
    "labels.jpg": ("labels.jpg",),
    "val_batch0_labels.jpg": ("val_batch0_labels.jpg",),
    "val_batch0_pred.jpg": ("val_batch0_pred.jpg",),
}
OPTIONAL = ("train_config.json",)  # versions and GPU name, written by train.py


def collect(run: Path, out: Path) -> list[str]:
    """Copy every artifact from ``run`` to ``out``. Returns the contract names that were not found."""
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for target, names in ARTIFACTS.items():
        src = next((run / n for n in names if (run / n).is_file()), None)
        if src is None:
            missing.append(target)
            continue
        shutil.copyfile(src, out / target)
        print(f"copied {src.name} -> {(out / target).as_posix()}")
    for name in OPTIONAL:
        if (run / name).is_file():
            shutil.copyfile(run / name, out / name)
            print(f"copied {name} -> {(out / name).as_posix()}")
    return missing


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exit code 1 if any required artifact is missing."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("runs/detect/train"), help="Ultralytics run folder")
    ap.add_argument("--out", type=Path, default=Path("results/training"), help="destination folder")
    a = ap.parse_args(argv)
    if not a.run.is_dir():
        sys.exit(f"error: run folder not found: {a.run}")
    missing = collect(a.run, a.out)
    if missing:
        print(f"error: not found in {a.run}: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"all {len(ARTIFACTS)} artifacts collected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
