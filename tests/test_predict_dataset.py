"""Tests for scripts/predict_dataset.py (strict SHA-256 guard and 5-format exports)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from PIL import Image

from scripts import predict_dataset
from src.ml.detector import DetectionItem, DetectionResult, compute_sha256


class _StubDetector:
    """Stub FruitDetector verifying strict_sha256 and returning deterministic boxes."""

    def __init__(self, config, device=None, strict_sha256=False) -> None:
        self.config = config
        self.device = device or "cpu"
        self.conf_threshold = config.inference.conf_threshold
        self.iou_threshold = config.inference.iou_threshold
        self.imgsz = config.inference.imgsz

        w_path = config.resolve_weights_path()
        self.weights_sha256 = compute_sha256(w_path)
        expected = config.model.weights_sha256.strip().lower()
        if strict_sha256 and self.weights_sha256.lower() != expected:
            raise ValueError("SHA-256 mismatch")

    def warmup(self, iterations: int = 5) -> None:
        _ = iterations

    def predict(
        self,
        image_or_path,
        conf_threshold: float | None = None,
        max_det: int | None = None,
    ) -> DetectionResult:
        _ = max_det
        with Image.open(image_or_path) as im:
            w, h = im.size
        if Path(image_or_path).stem.startswith("empty"):
            return DetectionResult(
                width=w,
                height=h,
                counts={"apple": 0, "banana": 0, "pear": 0, "orange": 0},
                total_count=0,
                inference_ms=3.1,
                detections=[],
            )
        conf = 0.92 if conf_threshold is None else max(0.01, conf_threshold)
        return DetectionResult(
            width=w,
            height=h,
            counts={"apple": 1, "banana": 0, "pear": 1, "orange": 0},
            total_count=2,
            inference_ms=5.4,
            detections=[
                DetectionItem(
                    class_id=1,
                    class_name="apple",
                    confidence=conf,
                    bbox_xyxy=[10.0, 10.0, 90.0, 90.0],
                ),
                DetectionItem(
                    class_id=3,
                    class_name="pear",
                    confidence=0.81,
                    bbox_xyxy=[100.0, 20.0, 180.0, 120.0],
                ),
            ],
        )


def _write_test_setup(tmp_path: Path, sha_override: str | None = None) -> tuple[Path, Path, Path]:
    weights_file = tmp_path / "dummy.pt"
    weights_file.write_bytes(b"fake-yolo26l-weights-payload")
    actual_sha = compute_sha256(weights_file)

    cfg_path = tmp_path / "inference.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "architecture": "yolo26l",
                    "weights_path": str(weights_file),
                    "weights_sha256": actual_sha if sha_override is None else sha_override,
                    "weights_url": "",
                    "task": "detect",
                },
                "inference": {
                    "imgsz": 640,
                    "conf_threshold": 0.45,
                    "iou_threshold": 0.60,
                    "max_det": 150,
                    "device": "cpu",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    images_dir = tmp_path / "org_images"
    images_dir.mkdir(exist_ok=True)
    Image.new("RGB", (240, 180), (200, 60, 60)).save(images_dir / "01_scene.jpg")
    Image.new("RGB", (200, 160), (20, 20, 20)).save(images_dir / "empty_02.png")

    out_dir = tmp_path / "out_preds"
    return cfg_path, images_dir, out_dir


def test_predict_dataset_rejects_empty_and_mismatched_sha256(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(predict_dataset, "FruitDetector", _StubDetector)

    cfg_empty, images_dir, out_dir = _write_test_setup(tmp_path, sha_override="")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_dataset.py",
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir),
            "--config",
            str(cfg_empty),
        ],
    )
    assert predict_dataset.main() == 1

    cfg_bad, _, _ = _write_test_setup(tmp_path, sha_override="0" * 64)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_dataset.py",
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir),
            "--config",
            str(cfg_bad),
        ],
    )
    assert predict_dataset.main() == 1


def test_predict_dataset_exports_all_formats_and_visualizations(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(predict_dataset, "FruitDetector", _StubDetector)

    cfg_ok, images_dir, out_dir = _write_test_setup(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_dataset.py",
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir),
            "--config",
            str(cfg_ok),
            "--also-coco-full",
        ],
    )
    assert predict_dataset.main() == 0

    expected_files = [
        "predictions_coco.json",
        "predictions_coco_full_pr.json",
        "images_index.json",
        "predictions_detailed.json",
        "predictions_boxes.csv",
        "predictions_counts.csv",
        "yolo_labels/01_scene.txt",
        "yolo_labels/empty_02.txt",
        "run_metadata.json",
        "visualizations/01_scene.jpg",
        "visualizations/empty_02.jpg",
    ]
    for rel in expected_files:
        assert (out_dir / rel).exists(), f"Missing output artifact: {rel}"

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["summary"]["total_images"] == 2
    assert meta["summary"]["empty_images"] == 1
    assert meta["summary"]["total_detections"] == 2
    assert meta["summary"]["counts_by_class"] == {"apple": 1, "banana": 0, "pear": 1, "orange": 0}
