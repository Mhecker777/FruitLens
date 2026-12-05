"""One-command semi-automatic own-data pipeline: prepare -> prelabel -> launch AnyLabeling."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import resolve_device, setup_logging  # noqa: E402
from scripts.prelabel_own import prelabel_own  # noqa: E402
from scripts.prepare_own_raw import prepare_own_raw  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw own photos, deduplicate, pre-label, and open AnyLabeling for review."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_own")
    parser.add_argument("--review-dir", type=Path, default=PROJECT_ROOT / "data" / "own_to_review")
    parser.add_argument(
        "--duplicates-dir", type=Path, default=PROJECT_ROOT / "data" / "own_duplicates"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "stage1_ext.pt",
        help="Stage 1 model weights (falls back to yolov8l-oiv7.pt if absent).",
    )
    parser.add_argument("--fallback-weights", default="yolov8l-oiv7.pt")
    parser.add_argument("--conf", type=float, default=None, help="Pre-label confidence threshold.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing annotations.")
    parser.add_argument("--skip-gui", action="store_true", help="Do not launch AnyLabeling GUI.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)

    logger.info("Step 1/3: Preparing raw own photos from %s...", args.raw_dir)
    prepare_own_raw(
        input_dir=args.raw_dir,
        output_dir=args.review_dir,
        duplicates_dir=args.duplicates_dir,
        logger=logger,
    )

    conf = args.conf if args.conf is not None else (0.35 if args.weights.exists() else 0.25)
    device = resolve_device(args.device)
    logger.info("Step 2/3: Pre-labeling scenes (weights=%s, conf=%.2f)...", args.weights, conf)
    prelabel_own(
        input_dir=args.review_dir,
        weights_path=args.weights,
        fallback_weights=args.fallback_weights,
        conf=conf,
        device=device,
        overwrite=args.overwrite,
        logger=logger,
    )

    if args.skip_gui:
        logger.info("Step 3/3: Skipping GUI (--skip-gui). Review dir: %s", args.review_dir)
        return 0

    anylabeling_bin = PROJECT_ROOT / ".venv-label" / "bin" / "anylabeling"
    if not anylabeling_bin.exists():
        logger.error("AnyLabeling binary not found at %s", anylabeling_bin)
        return 1

    labels_file = PROJECT_ROOT / "configs" / "classes.txt"
    cmd = [
        str(anylabeling_bin),
        "--nodata",
        "--autosave",
        "--labels",
        str(labels_file),
        "--validatelabel",
        "exact",
        str(args.review_dir),
    ]
    logger.info("Step 3/3: Launching AnyLabeling GUI: %s", " ".join(cmd))
    subprocess.run(cmd, check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
