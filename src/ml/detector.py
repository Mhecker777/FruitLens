"""Local fruit bounding-box detector built on Ultralytics YOLO."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from src.core.config import InferenceConfig, load_inference_config
from src.core.constants import CLASS_NAMES, CLASS_TO_COCO_ID, YOLO_ID_TO_CLASS

logger = logging.getLogger("fruitlens.ml.detector")


class DetectionItem(BaseModel):
    """Single detected fruit bounding box with COCO/API class ID (1..4)."""

    class_id: int = Field(ge=1, le=4)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class DetectionResult(BaseModel):
    """Structured bounding-box inference result for one image."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    counts: dict[str, int]
    total_count: int = Field(ge=0)
    inference_ms: float = Field(ge=0.0)
    detections: list[DetectionItem] = Field(default_factory=list)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_device(requested: str = "auto") -> str:
    """Resolve runtime device: cuda -> mps -> cpu when 'auto'."""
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


def synchronize_device(device: str) -> None:
    """Synchronize accelerator execution before timing measurements."""
    try:
        import torch

        if device.startswith("mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _load_rgb_image(image_or_path: Image.Image | Path | str) -> Image.Image:
    """Load image (from PIL or path), apply EXIF transpose, and convert to RGB."""
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    return ImageOps.exif_transpose(image_or_path).convert("RGB")


class FruitDetector:
    """Local YOLO bounding-box fruit detector with unified COCO 1..4 outputs."""

    def __init__(
        self,
        config: InferenceConfig | None = None,
        config_path: Path | str | None = None,
        weights_path: Path | str | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        device: str | None = None,
        strict_sha256: bool = False,
    ) -> None:
        self.config = config or load_inference_config(config_path)
        self.conf_threshold = (
            conf_threshold if conf_threshold is not None else self.config.inference.conf_threshold
        )
        self.iou_threshold = (
            iou_threshold if iou_threshold is not None else self.config.inference.iou_threshold
        )
        self.imgsz = self.config.inference.imgsz
        self.max_det = self.config.inference.max_det
        self.device = select_device(device or self.config.inference.device)

        if weights_path is not None:
            raw_w = str(weights_path)
            candidate = Path(raw_w)
            self.weights_ref = str(candidate.resolve()) if candidate.exists() else raw_w
            self.weights_file = candidate.resolve() if candidate.exists() else None
        else:
            resolved = self.config.resolve_weights_path()
            self.weights_ref = str(resolved)
            self.weights_file = resolved

        self.weights_sha256 = ""
        if self.weights_file is not None and self.weights_file.exists():
            self.weights_sha256 = compute_sha256(self.weights_file)
            expected_sha = self.config.model.weights_sha256.strip().lower()
            if expected_sha and self.weights_sha256.lower() != expected_sha:
                msg = (
                    f"Weights SHA-256 mismatch for {self.weights_file}: "
                    f"expected {expected_sha}, got {self.weights_sha256}"
                )
                if strict_sha256:
                    raise ValueError(msg)
                logger.warning(msg)
        elif strict_sha256:
            raise FileNotFoundError(f"Weights file not found: {self.weights_ref}")

        from ultralytics import YOLO

        logger.info("Loading YOLO weights '%s' on device '%s'...", self.weights_ref, self.device)
        self._model = YOLO(self.weights_ref)
        self._raw_to_class = self._build_class_map(self._model.names)

    @staticmethod
    def _build_class_map(names: dict[int, str] | list[str]) -> dict[int, str]:
        """Map model class indices to canonical FruitLens class names."""
        if isinstance(names, list):
            items = list(enumerate(names))
        else:
            items = [(int(k), str(v)) for k, v in names.items()]

        mapping: dict[int, str] = {}
        canonical_set = set(CLASS_NAMES)
        for idx, raw_name in items:
            norm = raw_name.strip().lower()
            if norm in canonical_set:
                mapping[idx] = norm
            elif len(items) == len(CLASS_NAMES) and idx in YOLO_ID_TO_CLASS:
                mapping[idx] = YOLO_ID_TO_CLASS[idx]
        return mapping

    def warmup(self, iterations: int = 5) -> None:
        """Run dummy forward passes to stabilize MPS/CUDA kernels."""
        dummy = Image.new("RGB", (self.imgsz, self.imgsz), (128, 128, 128))
        for _ in range(max(1, iterations)):
            self._model.predict(
                source=dummy,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                max_det=self.max_det,
                device=self.device,
                verbose=False,
            )
        synchronize_device(self.device)

    def predict(
        self,
        image_or_path: Image.Image | Path | str,
        conf_threshold: float | None = None,
        max_det: int | None = None,
    ) -> DetectionResult:
        """Run bounding-box detection on an image and return unified DetectionResult."""
        rgb = _load_rgb_image(image_or_path)
        width, height = rgb.size

        conf = self.conf_threshold if conf_threshold is None else conf_threshold
        limit_det = self.max_det if max_det is None else max_det

        synchronize_device(self.device)
        t0 = time.perf_counter()
        results = self._model.predict(
            source=rgb,
            imgsz=self.imgsz,
            conf=conf,
            iou=self.iou_threshold,
            max_det=limit_det,
            device=self.device,
            verbose=False,
        )
        synchronize_device(self.device)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
        detections: list[DetectionItem] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            res = results[0]
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy().astype(int)

            for box, score, raw_cls in zip(boxes_xyxy, confs, classes, strict=True):
                class_name = self._raw_to_class.get(int(raw_cls))
                if class_name is None:
                    continue

                x1 = round(float(max(0.0, min(float(width), float(box[0])))), 2)
                y1 = round(float(max(0.0, min(float(height), float(box[1])))), 2)
                x2 = round(float(max(0.0, min(float(width), float(box[2])))), 2)
                y2 = round(float(max(0.0, min(float(height), float(box[3])))), 2)
                if x2 <= x1 or y2 <= y1:
                    continue

                counts[class_name] += 1
                detections.append(
                    DetectionItem(
                        class_id=CLASS_TO_COCO_ID[class_name],
                        class_name=class_name,
                        confidence=round(float(min(1.0, max(0.0, float(score)))), 4),
                        bbox_xyxy=[x1, y1, x2, y2],
                    )
                )

        return DetectionResult(
            width=width,
            height=height,
            counts=counts,
            total_count=sum(counts.values()),
            inference_ms=inference_ms,
            detections=detections,
        )
