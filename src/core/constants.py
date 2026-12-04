"""Unified class mappings and visual constants for FruitLens."""

from typing import Final

CLASS_NAMES: Final[tuple[str, ...]] = ("apple", "banana", "pear", "orange")

# YOLO internal .txt / model output IDs (0..3)
YOLO_ID_TO_CLASS: Final[dict[int, str]] = {
    0: "apple",
    1: "banana",
    2: "pear",
    3: "orange",
}
CLASS_TO_YOLO_ID: Final[dict[str, int]] = {name: idx for idx, name in YOLO_ID_TO_CLASS.items()}

# PDF / COCO / REST API / Export IDs (1..4)
COCO_ID_TO_CLASS: Final[dict[int, str]] = {
    1: "apple",
    2: "banana",
    3: "pear",
    4: "orange",
}
CLASS_TO_COCO_ID: Final[dict[str, int]] = {name: idx for idx, name in COCO_ID_TO_CLASS.items()}

# Unified colors for HTML5 Canvas and UI badges
CLASS_COLORS: Final[dict[str, str]] = {
    "apple": "#EF4444",
    "banana": "#EAB308",
    "pear": "#22C55E",
    "orange": "#F97316",
}


def yolo_to_coco_id(yolo_id: int) -> int:
    """Convert a YOLO class ID (0..3) to a COCO/API class ID (1..4)."""
    if yolo_id not in YOLO_ID_TO_CLASS:
        raise ValueError(f"Invalid YOLO class ID: {yolo_id}. Expected one of 0..3.")
    return CLASS_TO_COCO_ID[YOLO_ID_TO_CLASS[yolo_id]]


def coco_to_yolo_id(coco_id: int) -> int:
    """Convert a COCO/API class ID (1..4) to a YOLO class ID (0..3)."""
    if coco_id not in COCO_ID_TO_CLASS:
        raise ValueError(f"Invalid COCO class ID: {coco_id}. Expected one of 1..4.")
    return CLASS_TO_YOLO_ID[COCO_ID_TO_CLASS[coco_id]]
