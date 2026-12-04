"""Anti-panic organizer dataset inference: strict SHA-256 check + all 5 export formats."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import setup_logging  # noqa: E402
from src.core.config import DEFAULT_INFERENCE_CONFIG_PATH, load_inference_config  # noqa: E402
from src.core.constants import CLASS_COLORS, CLASS_NAMES  # noqa: E402
from src.ml.detector import DetectionResult, FruitDetector  # noqa: E402
from src.ml.exporters import ImagePredictionRecord, export_all_formats  # noqa: E402
from src.ml.metrics import collect_hardware_info  # noqa: E402

ALLOWED_PREDICT_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _render_visualization(img_path: Path, result: DetectionResult, out_path: Path) -> None:
    """Draw crisp high-contrast bounding boxes and 'class · 0.92' labels."""
    with Image.open(img_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=16)

    for det in result.detections:
        color = CLASS_COLORS[det.class_name]
        x1, y1, x2, y2 = det.bbox_xyxy
        # Dark outer outline for contrast on bright backgrounds, then class-colored box
        draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline="#111827", width=4)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{det.class_name} · {det.confidence:.2f}"
        text_bbox = draw.textbbox((0, 0), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad_x, pad_y = 6, 4
        pill_x1 = max(0.0, x1)
        pill_y1 = max(0.0, y1 - th - pad_y * 2 - 2)
        if y1 < th + pad_y * 2 + 4:
            pill_y1 = y1 + 2
        pill_x2 = min(float(img.width), pill_x1 + tw + pad_x * 2)
        pill_y2 = pill_y1 + th + pad_y * 2

        draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill=color)
        draw.text(
            (pill_x1 + pad_x, pill_y1 + pad_y - text_bbox[1]), label, fill="#FFFFFF", font=font
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run frozen FruitLens model on an organizer image folder and export all 5 formats."
        )
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Input directory of images.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for exports.")
    parser.add_argument("--config", type=Path, default=DEFAULT_INFERENCE_CONFIG_PATH)
    parser.add_argument(
        "--also-coco-full",
        action="store_true",
        help="Also generate predictions_coco_full_pr.json at conf=0.001.",
    )
    parser.add_argument("--device", default=None, help="Optional device override (auto/mps/cpu).")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)

    if not args.images_dir.exists():
        logger.error("Images directory not found: %s", args.images_dir)
        return 1

    cfg = load_inference_config(args.config)
    if not cfg.model.weights_sha256.strip():
        logger.error(
            "weights_sha256 is empty in %s. Freeze model via tune_threshold.py first!",
            args.config,
        )
        return 1

    try:
        detector = FruitDetector(
            config=cfg,
            device=args.device,
            strict_sha256=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Strict model verification failed: %s", exc)
        return 1

    image_paths = sorted(
        p
        for p in args.images_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in ALLOWED_PREDICT_EXTS
    )
    if not image_paths:
        logger.error("No .jpg/.jpeg/.png images found in %s", args.images_dir)
        return 1

    detector.warmup(iterations=5)
    logger.info(
        "Running frozen inference on %d images (conf=%.2f, sha256=%s)...",
        len(image_paths),
        detector.conf_threshold,
        detector.weights_sha256[:12],
    )

    records: list[ImagePredictionRecord] = []
    full_pr_records: list[ImagePredictionRecord] = []
    vis_dir = args.out_dir / "visualizations"
    latencies_ms: list[float] = []
    total_counts = {name: 0 for name in CLASS_NAMES}
    empty_images = 0

    for idx, img_path in enumerate(image_paths, start=1):
        res = detector.predict(img_path)
        records.append(ImagePredictionRecord(image_name=img_path.name, result=res))
        latencies_ms.append(res.inference_ms)
        if res.total_count == 0:
            empty_images += 1
        for name in CLASS_NAMES:
            total_counts[name] += res.counts.get(name, 0)

        _render_visualization(img_path, res, vis_dir / f"{img_path.stem}.jpg")

        if args.also_coco_full:
            full_res = detector.predict(img_path, conf_threshold=0.001, max_det=150)
            full_pr_records.append(ImagePredictionRecord(image_name=img_path.name, result=full_res))

        if idx % 25 == 0 or idx == len(image_paths):
            logger.info("Processed %d/%d images", idx, len(image_paths))

    run_metadata = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _get_git_commit(),
        "config_path": str(args.config),
        "weights_path": cfg.model.weights_path,
        "weights_sha256": detector.weights_sha256,
        "conf_threshold": detector.conf_threshold,
        "iou_threshold": detector.iou_threshold,
        "imgsz": detector.imgsz,
        "hardware": collect_hardware_info(device=detector.device),
        "summary": {
            "total_images": len(image_paths),
            "empty_images": empty_images,
            "total_detections": sum(total_counts.values()),
            "counts_by_class": total_counts,
            "mean_inference_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
            "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        },
    }

    export_all_formats(
        records=records,
        out_dir=args.out_dir,
        coco_full_records=full_pr_records if args.also_coco_full else None,
        metadata=run_metadata,
    )
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("All exports + visualizations saved to %s", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
