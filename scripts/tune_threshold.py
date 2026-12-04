"""Sweep confidence threshold on own_val and freeze conf_threshold + weights_sha256."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import load_yolo_gt_dataset, setup_logging  # noqa: E402
from src.core.config import DEFAULT_INFERENCE_CONFIG_PATH, load_inference_config  # noqa: E402
from src.ml.detector import FruitDetector  # noqa: E402
from src.ml.metrics import BoxRecord, PredictionImage, evaluate_operating_point  # noqa: E402


def select_best_threshold(
    rows: list[dict[str, float]], f1_tie_tol: float = 0.002
) -> dict[str, float]:
    """Select threshold maximizing Macro F1; tie-break by min MAE_macro_class then Clean Rate."""
    max_f1 = max(row["macro_f1"] for row in rows)
    near_best = [row for row in rows if (max_f1 - row["macro_f1"]) <= f1_tie_tol]
    # Primary: min mae_macro_class; secondary: max empty_scene_clean_rate; tertiary: higher macro_f1
    near_best.sort(
        key=lambda r: (
            r["mae_macro_class"],
            -r["empty_scene_clean_rate"],
            -r["macro_f1"],
            abs(r["conf_threshold"] - 0.40),
        )
    )
    return near_best[0]


def save_sweep_plot(rows: list[dict[str, float]], best_conf: float, out_png: Path) -> None:
    """Plot Macro F1, Precision, Recall, and Empty-Scene Clean Rate across thresholds."""
    confs = [r["conf_threshold"] for r in rows]
    macro_f1 = [r["macro_f1"] for r in rows]
    precision = [r["micro_precision"] for r in rows]
    recall = [r["micro_recall"] for r in rows]
    clean_rate = [r["empty_scene_clean_rate"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    ax.plot(confs, macro_f1, label="Macro F1", linewidth=2.2, color="#2563EB")
    ax.plot(confs, precision, label="Micro Precision", linestyle="--", color="#16A34A")
    ax.plot(confs, recall, label="Micro Recall", linestyle="--", color="#EA580C")
    ax.plot(confs, clean_rate, label="Empty-Scene Clean Rate", linestyle=":", color="#7C3AED")
    ax.axvline(best_conf, color="#DC2626", linestyle="-.", label=f"Selected conf={best_conf:.2f}")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_title("FruitLens Threshold Sweep on own_val (IoU=0.50)")
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def freeze_inference_config(
    config_path: Path,
    weights_path: Path,
    weights_sha256: str,
    best_conf: float,
) -> None:
    """Persist frozen conf_threshold and weights_sha256 into configs/inference.yaml."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        rel_weights = weights_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        rel_weights = str(weights_path)
    raw["model"]["weights_path"] = rel_weights
    raw["model"]["weights_sha256"] = weights_sha256
    raw["inference"]["conf_threshold"] = round(float(best_conf), 2)
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tune confidence threshold strictly on own_val and freeze configs/inference.yaml."
        )
    )
    parser.add_argument("--own-val-dir", type=Path, default=PROJECT_ROOT / "data" / "own_val")
    parser.add_argument("--config", type=Path, default=DEFAULT_INFERENCE_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=None, help="Override weights path.")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cuda, or cpu.")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for matching.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "own_val")
    parser.add_argument(
        "--no-freeze",
        action="store_true",
        help="Do not overwrite configs/inference.yaml with the selected threshold.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)

    cfg = load_inference_config(args.config)
    weights_path = args.weights or cfg.resolve_weights_path()
    detector = FruitDetector(
        config=cfg,
        weights_path=weights_path,
        conf_threshold=0.001,
        iou_threshold=cfg.inference.iou_threshold,
        device=args.device,
    )

    img_paths, ground_truths = load_yolo_gt_dataset(args.own_val_dir)
    logger.info(
        "Running single-pass inference (conf=0.001) on %d own_val images...", len(img_paths)
    )

    predictions: list[PredictionImage] = []
    for img_path in img_paths:
        res = detector.predict(img_path, conf_threshold=0.001)
        preds = tuple(
            BoxRecord(
                class_id=det.class_id,
                bbox_xyxy=(det.bbox_xyxy[0], det.bbox_xyxy[1], det.bbox_xyxy[2], det.bbox_xyxy[3]),
                confidence=det.confidence,
            )
            for det in res.detections
        )
        predictions.append(PredictionImage(image_id=img_path.name, boxes=preds))

    sweep_rows: list[dict[str, float]] = []
    thresholds = [round(float(x), 2) for x in np.arange(0.15, 0.855, 0.01)]
    for conf in thresholds:
        metrics = evaluate_operating_point(
            ground_truths=ground_truths,
            predictions=predictions,
            conf_threshold=conf,
            iou_threshold=args.iou,
        )
        sweep_rows.append(
            {
                "conf_threshold": conf,
                "macro_f1": float(metrics["macro_f1"]),
                "micro_precision": float(metrics["micro_precision"]),
                "micro_recall": float(metrics["micro_recall"]),
                "mae_total": float(metrics["mae_total"]),
                "mae_macro_class": float(metrics["mae_macro_class"]),
                "empty_scene_clean_rate": float(metrics["empty_scene_clean_rate"]),
            }
        )

    best = select_best_threshold(sweep_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "threshold_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    png_path = args.out_dir / "threshold_sweep.png"
    save_sweep_plot(sweep_rows, best["conf_threshold"], png_path)

    logger.info(
        "Best threshold: conf=%.2f | Macro F1=%.4f | MAE_macro_class=%.4f | EmptyClean=%.4f",
        best["conf_threshold"],
        best["macro_f1"],
        best["mae_macro_class"],
        best["empty_scene_clean_rate"],
    )

    if not args.no_freeze:
        freeze_inference_config(
            config_path=args.config,
            weights_path=weights_path,
            weights_sha256=detector.weights_sha256,
            best_conf=best["conf_threshold"],
        )
        logger.info(
            "Froze conf_threshold=%.2f and weights_sha256=%s in %s",
            best["conf_threshold"],
            detector.weights_sha256,
            args.config,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
