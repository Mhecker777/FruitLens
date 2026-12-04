"""Unit tests for COCO JSON, detailed JSON, UTF-8-SIG CSVs, and YOLO .txt exporters."""

import csv
import json
from pathlib import Path

from src.ml.detector import DetectionItem, DetectionResult
from src.ml.exporters import (
    ImagePredictionRecord,
    export_all_formats,
    export_boxes_csv,
    export_coco_json,
    export_counts_csv,
    export_detailed_json,
    export_yolo_txt,
)


def _sample_records() -> list[ImagePredictionRecord]:
    return [
        ImagePredictionRecord(
            image_name="яблоко_сцена_01.jpg",
            result=DetectionResult(
                width=1000,
                height=500,
                counts={"apple": 1, "banana": 0, "pear": 1, "orange": 0},
                total_count=2,
                inference_ms=14.2,
                detections=[
                    DetectionItem(
                        class_id=1,
                        class_name="apple",
                        confidence=0.93,
                        bbox_xyxy=[100.0, 50.0, 300.0, 250.0],
                    ),
                    DetectionItem(
                        class_id=3,
                        class_name="pear",
                        confidence=0.81,
                        bbox_xyxy=[500.0, 100.0, 700.0, 300.0],
                    ),
                ],
            ),
        ),
        ImagePredictionRecord(
            image_name="empty_scene.jpg",
            result=DetectionResult(
                width=800,
                height=600,
                counts={"apple": 0, "banana": 0, "pear": 0, "orange": 0},
                total_count=0,
                inference_ms=11.0,
                detections=[],
            ),
        ),
    ]


def test_export_coco_json_category_ids_and_xywh(tmp_path: Path) -> None:
    records = _sample_records()
    coco_path = tmp_path / "predictions_coco.json"
    idx_path = tmp_path / "images_index.json"

    payload = export_coco_json(records, coco_path, index_json_path=idx_path)
    assert [c["id"] for c in payload["categories"]] == [1, 2, 3, 4]
    assert [c["name"] for c in payload["categories"]] == ["apple", "banana", "pear", "orange"]
    assert len(payload["images"]) == 2
    assert len(payload["annotations"]) == 2

    ann0 = payload["annotations"][0]
    assert ann0["category_id"] == 1
    assert ann0["bbox"] == [100.0, 50.0, 200.0, 200.0]
    assert ann0["area"] == 40000.0

    idx_map = json.loads(idx_path.read_text(encoding="utf-8"))
    assert idx_map == {"яблоко_сцена_01.jpg": 1, "empty_scene.jpg": 2}


def test_export_detailed_json(tmp_path: Path) -> None:
    records = _sample_records()
    out_path = tmp_path / "predictions_detailed.json"
    payload = export_detailed_json(records, out_path, metadata={"conf": 0.4})

    assert payload["metadata"] == {"conf": 0.4}
    assert payload["total_images"] == 2
    first = payload["images"]["яблоко_сцена_01.jpg"]
    assert first["total_count"] == 2
    assert first["detections"][0]["bbox_xyxy"] == [100.0, 50.0, 300.0, 250.0]
    assert "contour_xy" not in first["detections"][0]


def test_export_csv_utf8_sig_with_cyrillic(tmp_path: Path) -> None:
    records = _sample_records()
    boxes_csv = tmp_path / "boxes.csv"
    counts_csv = tmp_path / "counts.csv"

    export_boxes_csv(records, boxes_csv)
    export_counts_csv(records, counts_csv)

    raw_boxes = boxes_csv.read_bytes()
    assert raw_boxes.startswith(b"\xef\xbb\xbf")
    with boxes_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["image_name"] == "яблоко_сцена_01.jpg"
    assert rows[0]["class_id"] == "1"

    raw_counts = counts_csv.read_bytes()
    assert raw_counts.startswith(b"\xef\xbb\xbf")
    with counts_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        crows = list(csv.DictReader(fh))
    assert crows[0]["image_name"] == "яблоко_сцена_01.jpg"
    assert crows[0]["apple"] == "1"
    assert crows[0]["pear"] == "1"
    assert crows[0]["total"] == "2"
    assert crows[1]["total"] == "0"


def test_export_yolo_txt_zero_indexed_classes(tmp_path: Path) -> None:
    records = _sample_records()
    lbl_dir = tmp_path / "yolo_labels"
    export_yolo_txt(records, lbl_dir, include_confidence=True)

    txt1 = (lbl_dir / "яблоко_сцена_01.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(txt1) == 2
    # apple (COCO 1 -> YOLO 0), center (200/1000=0.2, 150/500=0.3), size (200/1000=0.2, 200/500=0.4)
    parts0 = txt1[0].split()
    assert parts0[0] == "0"
    assert float(parts0[1]) == 0.2
    assert float(parts0[2]) == 0.3
    assert float(parts0[3]) == 0.2
    assert float(parts0[4]) == 0.4
    assert float(parts0[5]) == 0.93

    # pear (COCO 3 -> YOLO 2)
    assert txt1[1].startswith("2 ")

    # empty scene -> empty .txt
    assert (lbl_dir / "empty_scene.txt").read_text(encoding="utf-8") == ""


def test_export_all_formats(tmp_path: Path) -> None:
    records = _sample_records()
    export_all_formats(records, tmp_path, coco_full_records=records, metadata={"run": "test"})
    expected = [
        "predictions_coco.json",
        "predictions_coco_full_pr.json",
        "images_index.json",
        "predictions_detailed.json",
        "predictions_boxes.csv",
        "predictions_counts.csv",
        "yolo_labels/яблоко_сцена_01.txt",
        "yolo_labels/empty_scene.txt",
    ]
    for rel in expected:
        assert (tmp_path / rel).exists(), f"Missing {rel}"
