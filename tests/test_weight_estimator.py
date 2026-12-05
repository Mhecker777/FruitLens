"""Unit tests for deterministic Lab+Otsu+minAreaRect fruit weight estimation."""

from __future__ import annotations

import ast
from pathlib import Path

from PIL import Image, ImageDraw

from src.core.config import load_nutrition_reference
from src.ml.detector import DetectionItem
from src.ml.weight_estimator import MAX_SCALE_FACTOR, MIN_SCALE_FACTOR, estimate_scene_weights


def test_weight_estimator_has_no_random_import() -> None:
    src_path = Path(__file__).resolve().parents[1] / "src" / "ml" / "weight_estimator.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "random" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "random"


def test_single_fruit_weight_estimation_is_deterministic_and_bounded() -> None:
    ref = load_nutrition_reference()
    img = Image.new("RGB", (400, 300), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.ellipse([110, 60, 290, 240], fill=(210, 45, 45))

    det = DetectionItem(
        class_id=1,
        class_name="apple",
        confidence=0.95,
        bbox_xyxy=[100.0, 50.0, 300.0, 250.0],
    )
    res1 = estimate_scene_weights(img, [det], ref)
    res2 = estimate_scene_weights(img, [det], ref)
    assert res1 == res2
    assert len(res1.per_detection) == 1

    est = res1.per_detection[0]
    assert MIN_SCALE_FACTOR <= est.scale_factor <= MAX_SCALE_FACTOR
    assert est.caliber in {"small", "medium", "large"}
    assert res1.portion_grams_by_class["apple"] == est.estimated_grams


def test_multi_fruit_median_scale_distinguishes_small_and_large() -> None:
    ref = load_nutrition_reference()
    img = Image.new("RGB", (600, 400), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    # Small apple
    draw.ellipse([30, 50, 120, 140], fill=(205, 40, 40))
    # Medium apple
    draw.ellipse([170, 50, 300, 180], fill=(215, 50, 45))
    # Large apple
    draw.ellipse([350, 50, 530, 230], fill=(200, 35, 35))

    dets = [
        DetectionItem(class_id=1, class_name="apple", confidence=0.9, bbox_xyxy=[25, 45, 125, 145]),
        DetectionItem(
            class_id=1, class_name="apple", confidence=0.9, bbox_xyxy=[165, 45, 305, 185]
        ),
        DetectionItem(
            class_id=1, class_name="apple", confidence=0.9, bbox_xyxy=[345, 45, 535, 235]
        ),
    ]
    res = estimate_scene_weights(img, dets, ref)
    grams = [d.estimated_grams for d in res.per_detection]
    assert grams[0] < grams[1] < grams[2]
    assert res.per_detection[0].caliber == "small"
    assert res.per_detection[1].caliber == "medium"
    assert res.per_detection[2].caliber == "large"
    assert round(sum(grams), 1) == res.portion_grams_by_class["apple"]


def test_empty_detections_returns_empty_weights() -> None:
    ref = load_nutrition_reference()
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    res = estimate_scene_weights(img, [], ref)
    assert res.per_detection == []
    assert res.portion_grams_by_class == {}
    assert res.caliber_by_class == {}
