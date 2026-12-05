"""Deterministic fruit mass and caliber estimation from Lab+Otsu contours and minAreaRect."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

from src.core.config import NutritionReference
from src.core.constants import CLASS_NAMES

if TYPE_CHECKING:
    from collections.abc import Sequence

MIN_SCALE_FACTOR = 0.65
MAX_SCALE_FACTOR = 1.45
SMALL_THRESHOLD = 0.88
LARGE_THRESHOLD = 1.12
ELLIPSE_FILL_REF = math.pi / 4.0

TYPICAL_THICKNESS_RATIO: dict[str, float] = {
    "apple": 0.88,
    "banana": 0.30,
    "pear": 0.68,
    "orange": 0.92,
}


@dataclass(frozen=True)
class FruitWeightEstimate:
    """Estimated weight and size caliber for one detected fruit."""

    estimated_grams: float
    scale_factor: float
    caliber: str  # "small" | "medium" | "large"


@dataclass(frozen=True)
class SceneWeightResult:
    """Aggregated deterministic weight estimates for a whole analyzed frame."""

    per_detection: list[FruitWeightEstimate]
    portion_grams_by_class: dict[str, float]
    caliber_by_class: dict[str, str]


@dataclass(frozen=True)
class _ContourFeatures:
    contour_area_px: float
    ellipsoid_factor: float


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def scale_to_caliber(scale_factor: float) -> str:
    """Map a relative mass scale factor to small/medium/large caliber."""
    if scale_factor < SMALL_THRESHOLD:
        return "small"
    if scale_factor > LARGE_THRESHOLD:
        return "large"
    return "medium"


def _extract_contour_features(
    rgb_arr: np.ndarray,
    bbox_xyxy: Sequence[float],
    class_name: str,
) -> _ContourFeatures:
    """Segment fruit contour inside bbox using Lab color distance + Otsu + minAreaRect."""
    img_h, img_w = rgb_arr.shape[:2]
    x1 = max(0, min(img_w - 1, int(round(float(bbox_xyxy[0])))))
    y1 = max(0, min(img_h - 1, int(round(float(bbox_xyxy[1])))))
    x2 = max(x1 + 1, min(img_w, int(round(float(bbox_xyxy[2])))))
    y2 = max(y1 + 1, min(img_h, int(round(float(bbox_xyxy[3])))))

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    box_area_px = float(bw * bh)

    fallback_area = ELLIPSE_FILL_REF * box_area_px
    fallback_ratio = min(bw, bh) / float(max(bw, bh))
    expected_ratio = TYPICAL_THICKNESS_RATIO.get(class_name, 0.80)

    roi_rgb = rgb_arr[y1:y2, x1:x2]
    roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    cx1 = max(0, int(bw * 0.35))
    cx2 = max(cx1 + 1, min(bw, int(math.ceil(bw * 0.65))))
    cy1 = max(0, int(bh * 0.35))
    cy2 = max(cy1 + 1, min(bh, int(math.ceil(bh * 0.65))))
    center_patch = roi_lab[cy1:cy2, cx1:cx2]
    center_lab = np.median(center_patch.reshape(-1, 3), axis=0)

    dist = np.linalg.norm(roi_lab - center_lab, axis=2)
    max_dist = float(dist.max()) if dist.size else 0.0

    contour_area_px = fallback_area
    fill_ratio = ELLIPSE_FILL_REF
    thickness_ratio = fallback_ratio

    if max_dist >= 2.0 and bw >= 6 and bh >= 6:
        dist_u8 = np.clip((dist / max_dist) * 255.0, 0.0, 255.0).astype(np.uint8)
        _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        if min(bw, bh) >= 9:
            kernel = np.ones((3, 3), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            center_pt = (bw / 2.0, bh / 2.0)
            containing = [
                c for c in contours if cv2.pointPolygonTest(c, center_pt, False) >= 0
            ]
            best = max(containing or contours, key=cv2.contourArea)
            raw_area = float(cv2.contourArea(best))
            if raw_area >= max(9.0, 0.08 * box_area_px):
                (_, _), (rw, rh), _ = cv2.minAreaRect(best)
                long_side = max(float(rw), float(rh), 1.0)
                short_side = max(min(float(rw), float(rh)), 1.0)
                rect_area = max(1.0, long_side * short_side)
                contour_area_px = raw_area
                fill_ratio = min(1.0, raw_area / rect_area)
                thickness_ratio = short_side / long_side

    shape_rel = _clamp(thickness_ratio / expected_ratio, 0.65, 1.35)
    fullness_rel = _clamp(fill_ratio / ELLIPSE_FILL_REF, 0.70, 1.25)
    ellipsoid_factor = _clamp(0.65 * fullness_rel + 0.35 * shape_rel, 0.78, 1.24)

    return _ContourFeatures(
        contour_area_px=contour_area_px,
        ellipsoid_factor=ellipsoid_factor,
    )


def estimate_scene_weights(
    rgb_image: Image.Image,
    detections: Sequence[Any],
    nutrition_ref: NutritionReference,
) -> SceneWeightResult:
    """Deterministically estimate weight (grams) and caliber for every fruit detection."""
    if not detections:
        return SceneWeightResult(
            per_detection=[],
            portion_grams_by_class={},
            caliber_by_class={},
        )

    rgb_arr = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8)
    img_h, img_w = rgb_arr.shape[:2]
    frame_area_px = float(max(1, img_w * img_h))

    features: list[_ContourFeatures] = [
        _extract_contour_features(rgb_arr, det.bbox_xyxy, det.class_name)
        for det in detections
    ]

    per_detection: list[FruitWeightEstimate] = []
    class_grams: dict[str, float] = {}
    class_counts: dict[str, int] = {}

    if len(detections) >= 2:
        px_per_cm2_list = [
            feat.contour_area_px / float(nutrition_ref.items[det.class_name].reference_area_cm2)
            for det, feat in zip(detections, features, strict=True)
        ]
        median_px_per_cm2 = max(1e-3, float(np.median(px_per_cm2_list)))

        for det, feat in zip(detections, features, strict=True):
            item_ref = nutrition_ref.items[det.class_name]
            est_area_cm2 = feat.contour_area_px / median_px_per_cm2
            area_ratio = max(0.1, est_area_cm2 / float(item_ref.reference_area_cm2))
            shape_mod = 0.85 + 0.15 * feat.ellipsoid_factor
            raw_scale = (area_ratio ** 1.15) * shape_mod
            scale = _clamp(raw_scale, MIN_SCALE_FACTOR, MAX_SCALE_FACTOR)
            grams = round(float(item_ref.average_fruit_grams) * scale, 1)

            per_detection.append(
                FruitWeightEstimate(
                    estimated_grams=grams,
                    scale_factor=round(scale, 3),
                    caliber=scale_to_caliber(scale),
                )
            )
            class_grams[det.class_name] = class_grams.get(det.class_name, 0.0) + grams
            class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
    else:
        det = detections[0]
        feat = features[0]
        item_ref = nutrition_ref.items[det.class_name]
        frame_fraction = _clamp(feat.contour_area_px / frame_area_px, 0.02, 0.60)
        fraction_factor = (frame_fraction / 0.16) ** 0.25
        raw_scale = fraction_factor * (0.75 + 0.25 * feat.ellipsoid_factor)
        scale = _clamp(raw_scale, MIN_SCALE_FACTOR, MAX_SCALE_FACTOR)
        grams = round(float(item_ref.average_fruit_grams) * scale, 1)

        per_detection.append(
            FruitWeightEstimate(
                estimated_grams=grams,
                scale_factor=round(scale, 3),
                caliber=scale_to_caliber(scale),
            )
        )
        class_grams[det.class_name] = grams
        class_counts[det.class_name] = 1

    portion_grams_by_class: dict[str, float] = {}
    caliber_by_class: dict[str, str] = {}
    for cls in CLASS_NAMES:
        if cls in class_grams:
            total_cls_grams = round(class_grams[cls], 1)
            avg_grams = float(nutrition_ref.items[cls].average_fruit_grams)
            cls_scale = total_cls_grams / max(1e-6, class_counts[cls] * avg_grams)
            portion_grams_by_class[cls] = total_cls_grams
            caliber_by_class[cls] = scale_to_caliber(cls_scale)

    return SceneWeightResult(
        per_detection=per_detection,
        portion_grams_by_class=portion_grams_by_class,
        caliber_by_class=caliber_by_class,
    )
