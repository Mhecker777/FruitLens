"""Evaluate baseline_oiv7, stage1, or final model and generate metrics tables + error gallery."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import hex_to_bgr, load_yolo_gt_dataset, setup_logging  # noqa: E402
from src.core.config import DEFAULT_INFERENCE_CONFIG_PATH, load_inference_config  # noqa: E402
from src.core.constants import CLASS_COLORS, CLASS_NAMES, COCO_ID_TO_CLASS  # noqa: E402
from src.ml.detector import FruitDetector  # noqa: E402
from src.ml.metrics import (  # noqa: E402
    BoxRecord,
    GroundTruthImage,
    PredictionImage,
    benchmark_latency,
    collect_hardware_info,
    evaluate_coco_map,
    evaluate_operating_point,
)


def _render_error_sample(
    img_path: Path,
    gt: GroundTruthImage,
    preds: list[BoxRecord],
    category_tag: str,
    out_path: Path,
) -> None:
    """Render GT boxes in green and predicted boxes in class color with confidence."""
    img = cv2.imread(str(img_path))
    if img is None:
        return

    for gb in gt.boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in gb.bbox_xyxy)
        cls_name = COCO_ID_TO_CLASS[gb.class_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), (34, 197, 94), 2)
        cv2.putText(
            img,
            f"GT:{cls_name}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (34, 197, 94),
            1,
            cv2.LINE_AA,
        )

    for pb in preds:
        x1, y1, x2, y2 = (int(round(v)) for v in pb.bbox_xyxy)
        cls_name = COCO_ID_TO_CLASS[pb.class_id]
        color = hex_to_bgr(CLASS_COLORS[cls_name])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            f"{cls_name} {pb.confidence:.2f}",
            (x1, min(img.shape[0] - 6, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        img,
        category_tag,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def render_error_gallery(
    img_paths: list[Path],
    ground_truths: list[GroundTruthImage],
    op_predictions: list[PredictionImage],
    op_metrics: dict[str, Any],
    errors_dir: Path,
) -> dict[str, list[str]]:
    """Render 5 worst FP, 5 worst FN, and 5 best hard-success scenes into errors/."""
    path_by_id = {p.name: p for p in img_paths}
    gt_by_id = {g.image_id: g for g in ground_truths}
    pred_by_id = {p.image_id: p for p in op_predictions}
    details: list[dict[str, Any]] = op_metrics["per_image"]

    top_fp = sorted([d for d in details if d["fp"] > 0], key=lambda d: (-d["fp"], d["image_id"]))[
        :5
    ]
    top_fn = sorted([d for d in details if d["fn"] > 0], key=lambda d: (-d["fn"], d["image_id"]))[
        :5
    ]
    best_hard = sorted(
        [d for d in details if d["fp"] == 0 and d["fn"] == 0 and d["gt_count"] >= 2],
        key=lambda d: (-d["gt_count"], d["image_id"]),
    )[:5]

    saved: dict[str, list[str]] = {"top_fp": [], "top_fn": [], "best_hard": []}
    for group_name, items in (("top_fp", top_fp), ("top_fn", top_fn), ("best_hard", best_hard)):
        for rank, item in enumerate(items, start=1):
            img_id = item["image_id"]
            tag = f"{group_name}#{rank} TP={item['tp']} FP={item['fp']} FN={item['fn']}"
            out_file = errors_dir / f"{group_name}_{rank:02d}_{img_id}"
            _render_error_sample(
                img_path=path_by_id[img_id],
                gt=gt_by_id[img_id],
                preds=list(pred_by_id[img_id].boxes),
                category_tag=tag,
                out_path=out_file,
            )
            saved[group_name].append(out_file.name)
    return saved


def build_markdown_table(report: dict[str, Any]) -> str:
    """Format metrics.json into ready-to-paste Markdown tables for README/presentation."""
    op = report["operating_point"]
    coco = report["coco"]
    lat = report["latency"]
    hw = report["hardware"]

    lines = [
        f"# Evaluation Report — `{report['mode']}`",
        "",
        f"- **Dataset:** `{report['dataset_dir']}` (`{op['num_images']}` images, "
        f"`{op['empty_scenes_total']}` negatives)",
        (
            f"- **Weights:** `{report['weights_ref']}` "
            f"(SHA-256: `{report['weights_sha256'] or 'n/a'}`)"
        ),
        f"- **Settings:** `conf={op['conf_threshold']:.2f}`, `iou={op['iou_threshold']:.2f}`, "
        f"`imgsz={report['imgsz']}`, `device={hw['device']}`",
        (
            f"- **Hardware:** `{hw['os']}` | CPU cores: `{hw['cpu_count']}` | "
            f"RAM: `{hw['ram_gb']} GB` | "
            f"PyTorch `{hw['torch_version']}` | Ultralytics `{hw['ultralytics_version']}`"
        ),
        "",
        "## Aggregate Metrics",
        "",
        (
            "| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | "
            "MAE total | MAE macro class | Mean ms | p95 ms | FPS |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {coco['mAP50']:.4f} | {coco['mAP50_95']:.4f} | {op['macro_f1']:.4f} | "
            f"{op['micro_precision']:.4f} | {op['micro_recall']:.4f} | "
            f"{op['empty_scene_clean_rate']:.4f} | {op['mae_total']:.4f} | "
            f"{op['mae_macro_class']:.4f} | {lat['mean_ms']:.1f} | {lat['p95_ms']:.1f} | "
            f"{lat['fps']:.1f} |"
        ),
        "",
        "## Per-Class Metrics (IoU = 0.50)",
        "",
        "| Class | TP | FP | FN | Precision | Recall | F1 | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cls_name in CLASS_NAMES:
        c = op["per_class"][cls_name]
        lines.append(
            f"| `{cls_name}` | {c['tp']} | {c['fp']} | {c['fn']} | "
            f"{c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['mae']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FruitLens detector and render error gallery."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["baseline_oiv7", "stage1", "final"],
        help="Evaluation mode.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "own_val")
    parser.add_argument("--config", type=Path, default=DEFAULT_INFERENCE_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=None, help="Override weights path.")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.50, help="Operating point IoU threshold.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    cfg = load_inference_config(args.config)

    if args.mode == "baseline_oiv7":
        weights_ref: Path | str = args.weights or "yolov8l-oiv7.pt"
        conf_thresh = args.conf if args.conf is not None else 0.40
    elif args.mode == "stage1":
        weights_ref = args.weights or (PROJECT_ROOT / "weights" / "stage1_ext.pt")
        conf_thresh = args.conf if args.conf is not None else cfg.inference.conf_threshold
    else:
        weights_ref = args.weights or cfg.resolve_weights_path()
        conf_thresh = args.conf if args.conf is not None else cfg.inference.conf_threshold

    out_dir = args.out_dir or (PROJECT_ROOT / "reports" / "own_val" / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = FruitDetector(
        config=cfg,
        weights_path=weights_ref,
        conf_threshold=conf_thresh,
        device=args.device,
    )

    img_paths, ground_truths = load_yolo_gt_dataset(args.dataset_dir)
    logger.info("Evaluating mode='%s' on %d images...", args.mode, len(img_paths))

    # Full PR pass at conf=0.001, max_det=150 for honest COCO mAP
    pr_predictions: list[PredictionImage] = []
    op_predictions: list[PredictionImage] = []
    for img_path in img_paths:
        res = detector.predict(img_path, conf_threshold=0.001, max_det=150)
        all_boxes = tuple(
            BoxRecord(
                class_id=det.class_id,
                bbox_xyxy=(det.bbox_xyxy[0], det.bbox_xyxy[1], det.bbox_xyxy[2], det.bbox_xyxy[3]),
                confidence=det.confidence,
            )
            for det in res.detections
        )
        pr_predictions.append(PredictionImage(image_id=img_path.name, boxes=all_boxes))
        op_predictions.append(
            PredictionImage(
                image_id=img_path.name,
                boxes=tuple(b for b in all_boxes if b.confidence >= conf_thresh),
            )
        )

    coco_metrics = evaluate_coco_map(ground_truths, pr_predictions)
    op_metrics = evaluate_operating_point(
        ground_truths=ground_truths,
        predictions=op_predictions,
        conf_threshold=conf_thresh,
        iou_threshold=args.iou,
    )
    latency_metrics = benchmark_latency(
        items=img_paths,
        infer_fn=lambda p: detector.predict(p, conf_threshold=conf_thresh),
        device=detector.device,
        warmup=5,
    )
    hw_info = collect_hardware_info(device=detector.device)
    gallery = render_error_gallery(
        img_paths=img_paths,
        ground_truths=ground_truths,
        op_predictions=op_predictions,
        op_metrics=op_metrics,
        errors_dir=out_dir / "errors",
    )

    report: dict[str, Any] = {
        "mode": args.mode,
        "dataset_dir": str(args.dataset_dir),
        "weights_ref": detector.weights_ref,
        "weights_sha256": detector.weights_sha256,
        "imgsz": detector.imgsz,
        "coco": coco_metrics,
        "operating_point": {k: v for k, v in op_metrics.items() if k != "per_image"},
        "latency": latency_metrics,
        "hardware": hw_info,
        "error_gallery": gallery,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "metrics_table.md").write_text(build_markdown_table(report), encoding="utf-8")
    logger.info(
        "Evaluation complete -> %s | mAP50=%.4f | Macro F1=%.4f | Mean=%.1f ms",
        out_dir,
        coco_metrics["mAP50"],
        op_metrics["macro_f1"],
        latency_metrics["mean_ms"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
