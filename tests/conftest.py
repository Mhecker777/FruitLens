"""Shared pytest fixtures: isolated temp storage/DB and deterministic FakeDetector."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.app.database import init_db
from src.app.main import create_app
from src.core.config import ProjectPaths, get_project_paths
from src.ml.detector import DetectionItem, DetectionResult


class FakeDetector:
    """Deterministic bounding-box detector for API tests (0 detections on pure-black images)."""

    def __init__(self, conf_threshold: float = 0.40, iou_threshold: float = 0.50) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = "cpu"
        self.weights_sha256 = "fake_sha256_000000"

    def predict(self, image: Image.Image) -> DetectionResult:
        width, height = image.size
        # Treat near-black images (e.g. (0, 0, 0) or (10, 10, 10)) as empty scenes
        center_pixel = image.getpixel((width // 2, height // 2))
        if isinstance(center_pixel, tuple) and sum(center_pixel[:3]) <= 30:
            return DetectionResult(
                width=width,
                height=height,
                counts={"apple": 0, "banana": 0, "pear": 0, "orange": 0},
                total_count=0,
                inference_ms=4.5,
                detections=[],
            )

        detections = [
            DetectionItem(
                class_id=1,
                class_name="apple",
                confidence=0.94,
                bbox_xyxy=[10.0, 10.0, float(min(width, 90)), float(min(height, 90))],
            ),
            DetectionItem(
                class_id=2,
                class_name="banana",
                confidence=0.88,
                bbox_xyxy=[20.0, 15.0, float(min(width, 100)), float(min(height, 85))],
            ),
        ]
        return DetectionResult(
            width=width,
            height=height,
            counts={"apple": 1, "banana": 1, "pear": 0, "orange": 0},
            total_count=2,
            inference_ms=8.25,
            detections=detections,
        )


@pytest.fixture()
def temp_paths(tmp_path: Path) -> ProjectPaths:
    """Provide isolated temporary storage and database paths."""
    return init_db(get_project_paths(tmp_path))


@pytest.fixture()
def fake_detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture()
def api_client(temp_paths: ProjectPaths, fake_detector: FakeDetector) -> Iterator[TestClient]:
    """FastAPI TestClient backed by temp SQLite/storage and FakeDetector."""
    app = create_app(paths=temp_paths, detector=fake_detector)
    with TestClient(app) as client:
        yield client
