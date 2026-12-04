"""Shared utilities for FruitLens data preparation scripts."""

import json
import logging
import sys
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.constants import CLASS_NAMES, CLASS_TO_YOLO_ID, YOLO_ID_TO_CLASS  # noqa: E402

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic"})


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure consistent console logging for CLI scripts."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("fruitlens.scripts")


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device ('cuda' -> 'mps' -> 'cpu' when 'auto')."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def clamp_box_xyxy(
    x1: float, y1: float, x2: float, y2: float, width: float, height: float
) -> tuple[float, float, float, float] | None:
    """Clamp pixel xyxy coordinates to image bounds and return None if degenerate."""
    cx1 = max(0.0, min(float(width), float(x1)))
    cy1 = max(0.0, min(float(height), float(y1)))
    cx2 = max(0.0, min(float(width), float(x2)))
    cy2 = max(0.0, min(float(height), float(y2)))
    if cx2 - cx1 <= 1e-3 or cy2 - cy1 <= 1e-3:
        return None
    return (cx1, cy1, cx2, cy2)


def xyxy_to_yolo(
    x1: float, y1: float, x2: float, y2: float, width: float, height: float
) -> tuple[float, float, float, float] | None:
    """Convert pixel xyxy box into validated normalized YOLO (cx, cy, w, h) in [0, 1]."""
    if width <= 0 or height <= 0:
        return None
    clamped = clamp_box_xyxy(x1, y1, x2, y2, width, height)
    if clamped is None:
        return None
    cx1, cy1, cx2, cy2 = clamped
    cx = max(0.0, min(1.0, ((cx1 + cx2) * 0.5) / width))
    cy = max(0.0, min(1.0, ((cy1 + cy2) * 0.5) / height))
    bw = max(0.0, min(1.0, (cx2 - cx1) / width))
    bh = max(0.0, min(1.0, (cy2 - cy1) / height))
    if bw <= 1e-4 or bh <= 1e-4:
        return None
    return (cx, cy, bw, bh)


def validate_yolo_box(
    cx: float, cy: float, bw: float, bh: float
) -> tuple[float, float, float, float] | None:
    """Validate and clamp a normalized YOLO box so edges stay strictly inside [0, 1]."""
    if bw <= 1e-4 or bh <= 1e-4:
        return None
    x1 = max(0.0, min(1.0, cx - bw * 0.5))
    y1 = max(0.0, min(1.0, cy - bh * 0.5))
    x2 = max(0.0, min(1.0, cx + bw * 0.5))
    y2 = max(0.0, min(1.0, cy + bh * 0.5))
    new_w = x2 - x1
    new_h = y2 - y1
    if new_w <= 1e-4 or new_h <= 1e-4:
        return None
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5, new_w, new_h)


def parse_yolo_bbox_file(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse YOLO .txt (bbox or polygon lines converted to bbox) into validated boxes."""
    if not label_path.exists():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in YOLO_ID_TO_CLASS:
            continue
        if len(parts) == 5:
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        else:
            coords = [float(v) for v in parts[1:]]
            if len(coords) < 6 or len(coords) % 2 != 0:
                continue
            xs = coords[0::2]
            ys = coords[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            cx, cy, bw, bh = (x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1
        valid = validate_yolo_box(cx, cy, bw, bh)
        if valid is not None:
            boxes.append((cls_id, *valid))
    return boxes


def write_yolo_bbox_file(
    label_path: Path, boxes: list[tuple[int, float, float, float, float]]
) -> None:
    """Write YOLO bbox lines (or empty file when boxes is empty)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not boxes:
        label_path.write_text("", encoding="utf-8")
        return
    lines = [f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls_id, cx, cy, bw, bh in boxes]
    label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_xanylabeling_json(
    json_path: Path,
    image_filename: str,
    image_width: int,
    image_height: int,
    boxes_xyxy: list[tuple[int, float, float, float, float]],
) -> None:
    """Write an X-AnyLabeling compatible annotation JSON file."""
    shapes = []
    for cls_id, x1, y1, x2, y2 in boxes_xyxy:
        label = YOLO_ID_TO_CLASS.get(cls_id)
        if label is None:
            continue
        shapes.append(
            {
                "kie_linking": [],
                "label": label,
                "score": None,
                "points": [
                    [round(float(x1), 2), round(float(y1), 2)],
                    [round(float(x2), 2), round(float(y2), 2)],
                ],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
            }
        )

    payload = {
        "version": "2.4.4",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_xanylabeling_json(
    json_path: Path, image_width: int | None = None, image_height: int | None = None
) -> list[tuple[int, float, float, float, float]]:
    """Parse X-AnyLabeling JSON (rectangle or polygon shapes) into normalized YOLO boxes."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = float(data.get("imageWidth") or image_width or 0)
    height = float(data.get("imageHeight") or image_height or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"Missing image dimensions in {json_path}")

    boxes: list[tuple[int, float, float, float, float]] = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        if label not in CLASS_TO_YOLO_ID:
            continue
        points = shape.get("points") or []
        if len(points) < 2:
            continue
        xs = [float(pt[0]) for pt in points]
        ys = [float(pt[1]) for pt in points]
        yolo_box = xyxy_to_yolo(min(xs), min(ys), max(xs), max(ys), width, height)
        if yolo_box is not None:
            boxes.append((CLASS_TO_YOLO_ID[label], *yolo_box))
    return boxes


def compute_dhash(image_path: Path, hash_size: int = 8) -> imagehash.ImageHash:
    """Compute perceptual dHash for an image after EXIF transpose."""
    with Image.open(image_path) as img:
        normalized = ImageOps.exif_transpose(img).convert("RGB")
        return imagehash.dhash(normalized, hash_size=hash_size)


def compute_box_iou(
    box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]
) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def extract_scene_name(image_path: Path) -> str:
    """Extract scene name from '<scene>__0001.jpg' or parent directory."""
    stem = image_path.stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    parent_name = image_path.parent.name
    if parent_name.startswith(("scene_", "neg_")):
        return parent_name
    return parent_name


def write_ultralytics_yaml(yaml_path: Path, dataset_dir: Path) -> None:
    """Write portable Ultralytics dataset YAML pointing to train/val image directories."""
    import yaml

    resolved_dir = dataset_dir.resolve()
    try:
        rel_dir = resolved_dir.relative_to(PROJECT_ROOT.resolve()).as_posix()
        path_str = f"./{rel_dir}"
    except ValueError:
        path_str = resolved_dir.as_posix()

    payload = {
        "path": path_str,
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": dict(enumerate(CLASS_NAMES)),
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to OpenCV BGR tuple."""
    stripped = hex_color.lstrip("#")
    r, g, b = int(stripped[0:2], 16), int(stripped[2:4], 16), int(stripped[4:6], 16)
    return (b, g, r)


def load_yolo_gt_dataset(dataset_dir: Path):
    """Load images and ground-truth boxes (COCO class_id 1..4) from images/ + labels/."""
    from src.core.constants import yolo_to_coco_id
    from src.ml.metrics import BoxRecord, GroundTruthImage

    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected images/ and labels/ under {dataset_dir}")

    img_paths = [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not img_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    gts: list[GroundTruthImage] = []
    for img_path in img_paths:
        with Image.open(img_path) as raw:
            w, h = ImageOps.exif_transpose(raw).size
        yolo_boxes = parse_yolo_bbox_file(labels_dir / f"{img_path.stem}.txt")
        gt_boxes = []
        for cls_id, cx, cy, bw, bh in yolo_boxes:
            x1 = max(0.0, (cx - bw * 0.5) * w)
            y1 = max(0.0, (cy - bh * 0.5) * h)
            x2 = min(float(w), (cx + bw * 0.5) * w)
            y2 = min(float(h), (cy + bh * 0.5) * h)
            if x2 > x1 and y2 > y1:
                gt_boxes.append(
                    BoxRecord(
                        class_id=yolo_to_coco_id(cls_id),
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=1.0,
                    )
                )
        gts.append(
            GroundTruthImage(
                image_id=img_path.name,
                width=w,
                height=h,
                boxes=tuple(gt_boxes),
            )
        )
    return img_paths, gts
