"""Export FruitDetector predictions into COCO JSON, detailed JSON, CSVs, and YOLO .txt."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.constants import CLASS_NAMES, CLASS_TO_COCO_ID, coco_to_yolo_id
from src.ml.detector import DetectionResult


@dataclass(frozen=True)
class ImagePredictionRecord:
    """Prediction record bound to a concrete image filename."""

    image_name: str
    result: DetectionResult


def export_coco_json(
    records: Sequence[ImagePredictionRecord],
    out_json_path: Path,
    index_json_path: Path | None = None,
) -> dict[str, Any]:
    """Export predictions in COCO detection JSON format (category_id 1..4, [x, y, w, h])."""
    categories = [
        {"id": CLASS_TO_COCO_ID[name], "name": name, "supercategory": "fruit"}
        for name in CLASS_NAMES
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    index_map: dict[str, int] = {}

    ann_id = 1
    for img_id, rec in enumerate(records, start=1):
        index_map[rec.image_name] = img_id
        images.append(
            {
                "id": img_id,
                "file_name": rec.image_name,
                "width": rec.result.width,
                "height": rec.result.height,
            }
        )
        for det in rec.result.detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            w = round(max(0.0, x2 - x1), 2)
            h = round(max(0.0, y2 - y1), 2)
            if w <= 0.0 or h <= 0.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": det.class_id,
                    "bbox": [round(x1, 2), round(y1, 2), w, h],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                    "score": det.confidence,
                }
            )
            ann_id += 1

    payload = {
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if index_json_path is not None:
        index_json_path.parent.mkdir(parents=True, exist_ok=True)
        index_json_path.write_text(
            json.dumps(index_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return payload


def export_detailed_json(
    records: Sequence[ImagePredictionRecord],
    out_json_path: Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export per-image detailed predictions including counts and bbox_xyxy."""
    files_payload: dict[str, Any] = {}
    for rec in records:
        files_payload[rec.image_name] = {
            "width": rec.result.width,
            "height": rec.result.height,
            "counts": rec.result.counts,
            "total_count": rec.result.total_count,
            "inference_ms": rec.result.inference_ms,
            "detections": [det.model_dump() for det in rec.result.detections],
        }

    payload: dict[str, Any] = {
        "metadata": metadata or {},
        "total_images": len(records),
        "images": files_payload,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


def export_boxes_csv(records: Sequence[ImagePredictionRecord], out_csv_path: Path) -> None:
    """Export per-detection rows to UTF-8-SIG CSV."""
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["image_name", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        )
        for rec in records:
            for det in rec.result.detections:
                x1, y1, x2, y2 = det.bbox_xyxy
                writer.writerow(
                    [
                        rec.image_name,
                        det.class_id,
                        det.class_name,
                        det.confidence,
                        x1,
                        y1,
                        x2,
                        y2,
                    ]
                )


def export_counts_csv(records: Sequence[ImagePredictionRecord], out_csv_path: Path) -> None:
    """Export per-image fruit counts to UTF-8-SIG CSV."""
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_name", "apple", "banana", "pear", "orange", "total"])
        for rec in records:
            c = rec.result.counts
            writer.writerow(
                [
                    rec.image_name,
                    c.get("apple", 0),
                    c.get("banana", 0),
                    c.get("pear", 0),
                    c.get("orange", 0),
                    rec.result.total_count,
                ]
            )


def export_yolo_txt(
    records: Sequence[ImagePredictionRecord],
    out_labels_dir: Path,
    include_confidence: bool = True,
) -> None:
    """Export normalized YOLO .txt labels (class_id 0..3) per image."""
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        stem = Path(rec.image_name).stem
        txt_path = out_labels_dir / f"{stem}.txt"
        w = float(rec.result.width)
        h = float(rec.result.height)
        lines: list[str] = []
        for det in rec.result.detections:
            yolo_id = coco_to_yolo_id(det.class_id)
            x1, y1, x2, y2 = det.bbox_xyxy
            xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
            yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
            bw = max(0.0, min(1.0, (x2 - x1) / w))
            bh = max(0.0, min(1.0, (y2 - y1) / h))
            if include_confidence:
                lines.append(f"{yolo_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {det.confidence:.4f}")
            else:
                lines.append(f"{yolo_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def export_all_formats(
    records: Sequence[ImagePredictionRecord],
    out_dir: Path,
    coco_full_records: Sequence[ImagePredictionRecord] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write all 5 prediction export formats simultaneously into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    export_coco_json(
        records,
        out_json_path=out_dir / "predictions_coco.json",
        index_json_path=out_dir / "images_index.json",
    )
    if coco_full_records is not None:
        export_coco_json(
            coco_full_records,
            out_json_path=out_dir / "predictions_coco_full_pr.json",
        )
    export_detailed_json(
        records,
        out_json_path=out_dir / "predictions_detailed.json",
        metadata=metadata,
    )
    export_boxes_csv(records, out_dir / "predictions_boxes.csv")
    export_counts_csv(records, out_dir / "predictions_counts.csv")
    export_yolo_txt(records, out_dir / "yolo_labels", include_confidence=True)
