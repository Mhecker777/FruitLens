"""Pre-label own scenes (scene_* with YOLO model, neg_* with empty labels) for X-AnyLabeling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import (  # noqa: E402
    IMAGE_EXTENSIONS,
    extract_scene_name,
    resolve_device,
    setup_logging,
    write_xanylabeling_json,
    write_yolo_bbox_file,
    xyxy_to_yolo,
)
from src.core.constants import CLASS_NAMES, CLASS_TO_YOLO_ID, YOLO_ID_TO_CLASS  # noqa: E402

OIV7_TARGET_NAMES: dict[str, int] = {
    "apple": CLASS_TO_YOLO_ID["apple"],
    "banana": CLASS_TO_YOLO_ID["banana"],
    "pear": CLASS_TO_YOLO_ID["pear"],
    "orange": CLASS_TO_YOLO_ID["orange"],
}


def _collect_images(input_dir: Path) -> list[Path]:
    """Collect images from flat or scene-nested directory layout."""
    images = [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return images


def prelabel_own(
    input_dir: Path,
    weights_path: Path,
    fallback_weights: str,
    conf: float,
    device: str,
    overwrite: bool,
    logger,
) -> dict[str, int]:
    """Generate draft YOLO .txt and X-AnyLabeling .json files in data/own_to_review/."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    all_images = _collect_images(input_dir)
    if not all_images:
        raise RuntimeError(f"No images found in {input_dir}")

    # Write classes.txt so AnyLabeling / X-AnyLabeling restricts labels to our 4 classes
    (input_dir / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    neg_images: list[Path] = []
    pos_images: list[Path] = []
    for img_path in all_images:
        scene = extract_scene_name(img_path)
        if scene.startswith("neg_"):
            neg_images.append(img_path)
        else:
            pos_images.append(img_path)

    stats = {"neg_created": 0, "pos_labeled": 0, "skipped_existing": 0, "boxes": 0}

    for img_path in neg_images:
        txt_path = img_path.with_suffix(".txt")
        json_path = img_path.with_suffix(".json")
        if not overwrite and txt_path.exists() and json_path.exists():
            stats["skipped_existing"] += 1
            continue
        with Image.open(img_path) as img:
            w, h = ImageOps.exif_transpose(img).size
        write_yolo_bbox_file(txt_path, [])
        write_xanylabeling_json(json_path, img_path.name, w, h, [])
        stats["neg_created"] += 1

    if pos_images:
        from ultralytics import YOLO

        use_stage1 = weights_path.exists()
        model_ref = str(weights_path) if use_stage1 else fallback_weights
        logger.info(
            "Loading prelabel model '%s' (conf=%.2f, device=%s)...", model_ref, conf, device
        )
        model = YOLO(model_ref)
        model_names = {int(k): str(v).strip().lower() for k, v in model.names.items()}

        # Map model class indices to canonical YOLO 0..3
        raw_to_canonical: dict[int, int] = {}
        for raw_idx, raw_name in model_names.items():
            if raw_name in OIV7_TARGET_NAMES:
                raw_to_canonical[raw_idx] = OIV7_TARGET_NAMES[raw_name]
            elif use_stage1 and raw_idx in YOLO_ID_TO_CLASS:
                raw_to_canonical[raw_idx] = raw_idx

        for idx, img_path in enumerate(pos_images, start=1):
            txt_path = img_path.with_suffix(".txt")
            json_path = img_path.with_suffix(".json")
            if not overwrite and txt_path.exists() and json_path.exists():
                stats["skipped_existing"] += 1
                continue

            with Image.open(img_path) as img:
                w, h = ImageOps.exif_transpose(img).size

            results = model.predict(
                source=str(img_path),
                conf=conf,
                device=device,
                verbose=False,
            )

            yolo_boxes: list[tuple[int, float, float, float, float]] = []
            xyxy_boxes: list[tuple[int, float, float, float, float]] = []

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                raw_xyxy = results[0].boxes.xyxy.cpu().numpy()
                raw_cls = results[0].boxes.cls.cpu().numpy().astype(int)
                for box_coords, r_cls in zip(raw_xyxy, raw_cls, strict=True):
                    canon_cls = raw_to_canonical.get(int(r_cls))
                    if canon_cls is None:
                        continue
                    x1, y1, x2, y2 = (float(v) for v in box_coords[:4])
                    norm_box = xyxy_to_yolo(x1, y1, x2, y2, w, h)
                    if norm_box is not None:
                        yolo_boxes.append((canon_cls, *norm_box))
                        xyxy_boxes.append(
                            (
                                canon_cls,
                                max(0.0, x1),
                                max(0.0, y1),
                                min(float(w), x2),
                                min(float(h), y2),
                            )
                        )

            write_yolo_bbox_file(txt_path, yolo_boxes)
            write_xanylabeling_json(json_path, img_path.name, w, h, xyxy_boxes)
            stats["pos_labeled"] += 1
            stats["boxes"] += len(yolo_boxes)
            if idx % 50 == 0 or idx == len(pos_images):
                logger.info("Pre-labeled %d/%d scene_* images", idx, len(pos_images))

    logger.info("Pre-labeling finished: %s", stats)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-label own scenes into YOLO .txt + X-AnyLabeling .json."
    )
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "own_to_review")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "stage1_ext.pt",
        help="Primary Stage 1 weights path.",
    )
    parser.add_argument(
        "--fallback-weights",
        default="yolov8l-oiv7.pt",
        help="Fallback Open Images model when weights/stage1_ext.pt is absent.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cuda, or cpu.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing labels.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    device = resolve_device(args.device)
    prelabel_own(
        input_dir=args.input_dir,
        weights_path=args.weights,
        fallback_weights=args.fallback_weights,
        conf=args.conf,
        device=device,
        overwrite=args.overwrite,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
