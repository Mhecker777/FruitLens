"""Slow smoke test for frozen production weights (weights/best.pt + SHA-256)."""

import pytest
from PIL import Image

from src.core.config import load_inference_config
from src.ml.detector import FruitDetector


@pytest.mark.slow
def test_frozen_model_smoke_inference() -> None:
    cfg = load_inference_config()
    weights_path = cfg.resolve_weights_path()
    if not weights_path.exists():
        pytest.skip(f"Frozen model weights not found at {weights_path}")

    strict = bool(cfg.model.weights_sha256.strip())
    detector = FruitDetector(config=cfg, strict_sha256=strict)

    blank = Image.new("RGB", (640, 480), (240, 240, 240))
    res = detector.predict(blank)
    assert res.width == 640
    assert res.height == 480
    assert res.total_count == sum(res.counts.values())
    assert res.inference_ms >= 0.0
    for det in res.detections:
        assert len(det.bbox_xyxy) == 4
        assert not hasattr(det, "contour_xy")
