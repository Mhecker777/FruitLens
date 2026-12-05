"""Application services: image validation, Analyze->Atomic Save, KBJU, and exports."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import shutil
import time
import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from src.app.repository import SceneRepository
from src.app.schemas import (
    AnalyzeResponse,
    BatchAnalyzeItem,
    BatchAnalyzeResponse,
    DebugEvalImageItem,
    DebugEvaluateResponse,
    DetectionDTO,
    DiaryMetricProgress,
    GroundTruthBoxDTO,
    HealthResponse,
    SaveSceneRequest,
    SceneDetail,
    SceneListResponse,
    SceneSummary,
    TodayDiaryResponse,
)
from src.core.config import (
    InferenceConfig,
    NutritionReference,
    ProjectPaths,
    load_inference_config,
    load_nutrition_reference,
)
from src.core.constants import (
    CLASS_NAMES,
    CLASS_TO_COCO_ID,
    COCO_ID_TO_CLASS,
    YOLO_ID_TO_CLASS,
)
from src.core.nutrition import SceneNutrition, calculate_scene_nutrition
from src.ml.metrics import (
    BoxRecord,
    GroundTruthImage,
    PredictionImage,
    evaluate_coco_map,
    evaluate_operating_point,
)
from src.ml.weight_estimator import estimate_scene_weights

logger = logging.getLogger("fruitlens.app.services")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_PIL_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG"})
ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}
)
TMP_TTL_SECONDS = 24 * 3600
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")


class BadRequestError(ValueError):
    """Raised when client upload or input validation fails (HTTP 400)."""


class NotFoundError(LookupError):
    """Raised when a staged upload or saved scene does not exist (HTTP 404)."""


class DetectorUnavailableError(RuntimeError):
    """Raised when inference is requested while the detector is not loaded (HTTP 503)."""


DAILY_NORM_KCAL = 2000.0
DAILY_NORM_VITAMIN_C_MG = 90.0
DAILY_NORM_POTASSIUM_MG = 3500.0
DAILY_NORM_FIBER_G = 30.0


def _pick_metric(row: dict[str, Any], nutrition_raw: dict[str, Any], key: str) -> float:
    col_val = row.get(key)
    raw_val = nutrition_raw.get(key)
    if col_val is not None and (float(col_val) > 0.0 or not raw_val):
        return float(col_val)
    return float(raw_val or 0.0)


def _row_to_summary(row: dict[str, Any]) -> SceneSummary:
    nutrition_raw = json.loads(row["nutrition_json"] or "{}")
    total_mass_g = _pick_metric(row, nutrition_raw, "total_mass_g")
    total_kcal = row["total_kcal"]
    if total_kcal is None and "total_kcal" in nutrition_raw:
        total_kcal = float(nutrition_raw.get("total_kcal", 0.0) or 0.0)
    image_filename = Path(row["image_rel_path"]).name
    return SceneSummary(
        id=row["id"],
        created_at=row["created_at"],
        original_filename=row["original_filename"],
        image_url=f"/media/images/{image_filename}",
        image_rel_path=row["image_rel_path"],
        image_width=int(row["image_width"]),
        image_height=int(row["image_height"]),
        note=row["note"],
        model_name=row["model_name"],
        conf_threshold=float(row["conf_threshold"]),
        inference_ms=float(row["inference_ms"]),
        counts={
            "apple": int(row["count_apple"]),
            "banana": int(row["count_banana"]),
            "pear": int(row["count_pear"]),
            "orange": int(row["count_orange"]),
        },
        total_count=int(row["total_count"]),
        total_kcal=float(total_kcal) if total_kcal is not None else None,
        total_mass_g=total_mass_g,
        total_protein_g=_pick_metric(row, nutrition_raw, "total_protein_g"),
        total_fat_g=_pick_metric(row, nutrition_raw, "total_fat_g"),
        total_carbs_g=_pick_metric(row, nutrition_raw, "total_carbs_g"),
        total_fiber_g=_pick_metric(row, nutrition_raw, "total_fiber_g"),
        total_vitamin_c_mg=_pick_metric(row, nutrition_raw, "total_vitamin_c_mg"),
        total_potassium_mg=_pick_metric(row, nutrition_raw, "total_potassium_mg"),
    )


def build_diet_recommendation(
    scenes_count: int,
    vitamin_c_mg: float,
    potassium_mg: float,
    fiber_g: float,
) -> str:
    """Return a deterministic rule-based diet hint from today's micronutrient totals."""
    if scenes_count == 0:
        return (
            "Сегодня приёмов пищи ещё не было. Просканируйте фрукты на вкладке "
            "«Анализ фото», чтобы увидеть дневной баланс витаминов"
        )
    if (vitamin_c_mg / DAILY_NORM_VITAMIN_C_MG) < 0.50:
        missing_vit_c = max(1, round(DAILY_NORM_VITAMIN_C_MG - vitamin_c_mg))
        return (
            f"Не хватает {missing_vit_c} мг витамина C до суточной нормы — "
            "добавьте 1 средний апельсин (~70 мг)"
        )
    if (potassium_mg / DAILY_NORM_POTASSIUM_MG) < 0.40:
        return "Для поддержки энергии и баланса калия добавьте 1 банан (~422 мг калия)"
    if (fiber_g / DAILY_NORM_FIBER_G) < 0.40:
        missing_fiber = max(0.1, round(DAILY_NORM_FIBER_G - fiber_g, 1))
        missing_str = f"{missing_fiber:.1f}".rstrip("0").rstrip(".")
        return (
            f"До дневной нормы клетчатки не хватает {missing_str} г — "
            "отлично подойдёт 1 груша или яблоко (~4.5–5.5 г клетчатки)"
        )
    return (
        "Отличный витаминный баланс за сегодня! "
        "Вы уже закрыли основную норму фруктовых нутриентов"
    )


def _row_to_detail(row: dict[str, Any]) -> SceneDetail:
    summary = _row_to_summary(row)
    detections = [DetectionDTO.model_validate(d) for d in json.loads(row["detections_json"])]
    nutrition = SceneNutrition.model_validate(json.loads(row["nutrition_json"]))
    return SceneDetail(
        **summary.model_dump(),
        detections=detections,
        nutrition=nutrition,
    )


class SceneService:
    """Business logic orchestrating validation, detection, persistence, KBJU, and exports."""

    def __init__(
        self,
        paths: ProjectPaths,
        repository: SceneRepository,
        inference_config: InferenceConfig | None = None,
        nutrition_ref: NutritionReference | None = None,
        detector: Any | None = None,
        detector_error: str | None = None,
    ) -> None:
        self.paths = paths
        self.repository = repository
        self.inference_config = inference_config or load_inference_config()
        self.nutrition_ref = nutrition_ref or load_nutrition_reference()
        self.detector = detector
        self.detector_error = detector_error

    def cleanup_expired_tmp(self, ttl_seconds: int = TMP_TTL_SECONDS) -> int:
        """Delete staged files in storage/tmp/ older than ttl_seconds."""
        removed = 0
        now = time.time()
        if not self.paths.storage_tmp_dir.exists():
            return 0
        for item in self.paths.storage_tmp_dir.iterdir():
            if not item.is_file():
                continue
            try:
                if (now - item.stat().st_mtime) > ttl_seconds:
                    item.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def _validate_and_decode_image(
        self, file_bytes: bytes, content_type: str | None
    ) -> Image.Image:
        if not file_bytes:
            raise BadRequestError("Uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise BadRequestError("File exceeds maximum allowed size of 20 MB.")

        if content_type:
            mime = content_type.split(";", 1)[0].strip().lower()
            if mime not in ALLOWED_MIME_TYPES:
                raise BadRequestError(
                    f"Unsupported content type '{mime}'. Only JPEG and PNG are allowed."
                )

        try:
            with Image.open(io.BytesIO(file_bytes)) as probe:
                img_format = (probe.format or "").upper()
                probe.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise BadRequestError(f"Invalid or corrupted image file: {exc}") from exc

        if img_format not in ALLOWED_PIL_FORMATS:
            raise BadRequestError(
                f"Unsupported image format '{img_format}'. Only JPEG and PNG are allowed."
            )

        with Image.open(io.BytesIO(file_bytes)) as raw:
            transposed = ImageOps.exif_transpose(raw)
            if transposed.mode in ("RGBA", "LA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                return bg
            return transposed.convert("RGB")

    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str | None = None,
    ) -> AnalyzeResponse:
        """Validate upload, run FruitDetector, stage image+JSON in tmp/, return response."""
        if self.detector is None:
            raise DetectorUnavailableError(self.detector_error or "Detector is not initialized.")

        rgb = self._validate_and_decode_image(file_bytes, content_type)
        det_result = self.detector.predict(rgb)

        upload_id = uuid.uuid4().hex
        self.paths.storage_tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_img_path = self.paths.storage_tmp_dir / f"{upload_id}.jpg"
        tmp_json_path = self.paths.storage_tmp_dir / f"{upload_id}.json"

        rgb.save(tmp_img_path, format="JPEG", quality=95)

        model_name = self.inference_config.model.architecture
        conf_threshold = float(
            getattr(self.detector, "conf_threshold", self.inference_config.inference.conf_threshold)
        )
        clean_filename = Path(filename or "upload.jpg").name
        weight_result = estimate_scene_weights(rgb, det_result.detections, self.nutrition_ref)

        detections_dto = [
            DetectionDTO(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox_xyxy=list(d.bbox_xyxy),
                estimated_grams=w.estimated_grams,
                caliber=w.caliber,
            )
            for d, w in zip(det_result.detections, weight_result.per_detection, strict=True)
        ]

        staged_payload = {
            "upload_id": upload_id,
            "original_filename": clean_filename,
            "width": det_result.width,
            "height": det_result.height,
            "model_name": model_name,
            "conf_threshold": conf_threshold,
            "inference_ms": det_result.inference_ms,
            "counts": det_result.counts,
            "total_count": det_result.total_count,
            "detections": [d.model_dump() for d in detections_dto],
            "estimated_portion_grams": weight_result.portion_grams_by_class,
            "estimated_calibers": weight_result.caliber_by_class,
        }
        tmp_json_path.write_text(
            json.dumps(staged_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self.cleanup_expired_tmp()

        return AnalyzeResponse(
            upload_id=upload_id,
            preview_url=f"/api/tmp/{upload_id}",
            original_filename=clean_filename,
            width=det_result.width,
            height=det_result.height,
            model_name=model_name,
            conf_threshold=conf_threshold,
            inference_ms=det_result.inference_ms,
            counts=det_result.counts,
            total_count=det_result.total_count,
            detections=detections_dto,
            estimated_portion_grams=weight_result.portion_grams_by_class,
            estimated_calibers=weight_result.caliber_by_class,
        )

    def get_tmp_image_path(self, upload_id: str) -> Path:
        """Resolve a staged temporary preview JPEG safely."""
        if not SAFE_ID_RE.fullmatch(upload_id):
            raise BadRequestError("Invalid upload_id.")
        path = (self.paths.storage_tmp_dir / f"{upload_id}.jpg").resolve()
        if path.parent != self.paths.storage_tmp_dir.resolve() or not path.exists():
            raise NotFoundError(f"Staged upload not found: {upload_id}")
        return path

    def get_saved_image_path(self, filename: str) -> Path:
        """Resolve a persisted scene image safely inside storage/images/."""
        if Path(filename).name != filename or not filename.endswith(".jpg"):
            raise BadRequestError("Invalid image filename.")
        path = (self.paths.storage_images_dir / filename).resolve()
        if path.parent != self.paths.storage_images_dir.resolve() or not path.exists():
            raise NotFoundError(f"Saved image not found: {filename}")
        return path

    def save_scene(self, req: SaveSceneRequest) -> SceneDetail:
        """Atomically persist staged upload, calculate USDA nutrition, and store in SQLite."""
        if not SAFE_ID_RE.fullmatch(req.upload_id):
            raise BadRequestError("Invalid upload_id.")

        tmp_json_path = self.paths.storage_tmp_dir / f"{req.upload_id}.json"
        tmp_img_path = self.paths.storage_tmp_dir / f"{req.upload_id}.jpg"
        if not tmp_json_path.exists() or not tmp_img_path.exists():
            raise NotFoundError(f"Staged upload expired or not found: {req.upload_id}")

        staged = json.loads(tmp_json_path.read_text(encoding="utf-8"))

        try:
            nutrition = calculate_scene_nutrition(req.portion_grams, self.nutrition_ref)
        except ValueError as exc:
            raise BadRequestError(str(exc)) from exc

        scene_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        created_at = datetime.now(UTC).isoformat()
        image_filename = f"{scene_id}.jpg"
        image_rel_path = f"images/{image_filename}"
        dest_img_path = self.paths.storage_images_dir / image_filename

        self.paths.storage_images_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_img_path, dest_img_path)

        counts = staged["counts"]
        record = {
            "id": scene_id,
            "created_at": created_at,
            "original_filename": staged["original_filename"],
            "image_rel_path": image_rel_path,
            "image_width": int(staged["width"]),
            "image_height": int(staged["height"]),
            "note": req.note.strip(),
            "model_name": staged["model_name"],
            "conf_threshold": float(staged["conf_threshold"]),
            "inference_ms": float(staged["inference_ms"]),
            "count_apple": int(counts.get("apple", 0)),
            "count_banana": int(counts.get("banana", 0)),
            "count_pear": int(counts.get("pear", 0)),
            "count_orange": int(counts.get("orange", 0)),
            "total_count": int(staged["total_count"]),
            "detections_json": json.dumps(staged["detections"], ensure_ascii=False),
            "nutrition_json": nutrition.model_dump_json(),
            "total_kcal": float(nutrition.total_kcal),
            "total_mass_g": float(nutrition.total_mass_g),
            "total_protein_g": float(nutrition.total_protein_g),
            "total_fat_g": float(nutrition.total_fat_g),
            "total_carbs_g": float(nutrition.total_carbs_g),
            "total_fiber_g": float(nutrition.total_fiber_g),
            "total_vitamin_c_mg": float(nutrition.total_vitamin_c_mg),
            "total_potassium_mg": float(nutrition.total_potassium_mg),
        }

        try:
            stored = self.repository.create_scene(record)
        except Exception:
            dest_img_path.unlink(missing_ok=True)
            raise

        tmp_img_path.unlink(missing_ok=True)
        tmp_json_path.unlink(missing_ok=True)
        return _row_to_detail(stored)

    def get_today_diary(self, tz_offset_minutes: int | None = None) -> TodayDiaryResponse:
        """Aggregate all saved scenes for today's calendar date into nutrition progress."""
        tz = (
            timezone(timedelta(minutes=tz_offset_minutes))
            if tz_offset_minutes is not None
            else (datetime.now().astimezone().tzinfo or UTC)
        )
        today_date = datetime.now(tz).date()

        scenes_count = 0
        total_count = 0
        total_mass_g = 0.0
        total_kcal = 0.0
        total_vit_c = 0.0
        total_potassium = 0.0
        total_fiber = 0.0

        for row in self.repository.list_scenes_nutrition_rows():
            try:
                created_dt = datetime.fromisoformat(str(row["created_at"]))
            except ValueError:
                continue
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=UTC)
            if created_dt.astimezone(tz).date() != today_date:
                continue

            nutrition_raw = json.loads(row.get("nutrition_json") or "{}")
            scenes_count += 1
            total_count += int(row.get("total_count", 0) or 0)
            total_mass_g += _pick_metric(row, nutrition_raw, "total_mass_g")
            row_kcal = row.get("total_kcal")
            total_kcal += float(
                row_kcal if row_kcal is not None else (nutrition_raw.get("total_kcal") or 0.0)
            )
            total_vit_c += _pick_metric(row, nutrition_raw, "total_vitamin_c_mg")
            total_potassium += _pick_metric(row, nutrition_raw, "total_potassium_mg")
            total_fiber += _pick_metric(row, nutrition_raw, "total_fiber_g")

        def _make_progress(current: float, target: float, decimals: int) -> DiaryMetricProgress:
            rounded = round(current, decimals)
            pct = round((current / target) * 100.0) if target > 0 else 0
            return DiaryMetricProgress(
                current=rounded,
                target=target,
                percent=pct,
                achieved=pct >= 80,
            )

        kcal_prog = _make_progress(total_kcal, DAILY_NORM_KCAL, 1)
        vit_c_prog = _make_progress(total_vit_c, DAILY_NORM_VITAMIN_C_MG, 1)
        pot_prog = _make_progress(total_potassium, DAILY_NORM_POTASSIUM_MG, 1)
        fib_prog = _make_progress(total_fiber, DAILY_NORM_FIBER_G, 1)

        return TodayDiaryResponse(
            date=today_date.isoformat(),
            scenes_count=scenes_count,
            total_count=total_count,
            total_mass_g=round(total_mass_g, 1),
            kcal=kcal_prog,
            vitamin_c_mg=vit_c_prog,
            potassium_mg=pot_prog,
            fiber_g=fib_prog,
            recommendation=build_diet_recommendation(
                scenes_count=scenes_count,
                vitamin_c_mg=total_vit_c,
                potassium_mg=total_potassium,
                fiber_g=total_fiber,
            ),
        )

    def list_scenes(
        self,
        fruit: str | None = None,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> SceneListResponse:
        """List saved scenes with optional fruit filter and text search."""
        rows, total = self.repository.list_scenes(fruit=fruit, q=q, limit=limit, offset=offset)
        return SceneListResponse(
            items=[_row_to_summary(row) for row in rows],
            total=total,
        )

    def get_scene(self, scene_id: str) -> SceneDetail:
        """Get full details for a single saved scene."""
        row = self.repository.get_scene(scene_id)
        if row is None:
            raise NotFoundError(f"Scene not found: {scene_id}")
        return _row_to_detail(row)

    def delete_scene(self, scene_id: str) -> None:
        """Delete a scene from SQLite and remove its persisted image file."""
        deleted = self.repository.delete_scene(scene_id)
        if deleted is None:
            raise NotFoundError(f"Scene not found: {scene_id}")
        image_filename = Path(deleted["image_rel_path"]).name
        (self.paths.storage_images_dir / image_filename).unlink(missing_ok=True)

    def get_health(self) -> HealthResponse:
        """Return model metadata, device info, and saved scenes count."""
        sha = getattr(self.detector, "weights_sha256", "") if self.detector else ""
        device = getattr(self.detector, "device", self.inference_config.inference.device)
        conf = float(
            getattr(self.detector, "conf_threshold", self.inference_config.inference.conf_threshold)
        )
        iou = float(
            getattr(self.detector, "iou_threshold", self.inference_config.inference.iou_threshold)
        )
        return HealthResponse(
            status="ok" if self.detector is not None else "degraded",
            model_name=self.inference_config.model.architecture,
            weights_sha256=sha or self.inference_config.model.weights_sha256,
            conf_threshold=conf,
            iou_threshold=iou,
            device=device,
            saved_scenes_count=self.repository.count_scenes(),
            detector_loaded=self.detector is not None,
            detail=self.detector_error,
        )

    def export_scenes(
        self, fmt: Literal["csv", "json"], scene_ids: list[str] | None = None
    ) -> tuple[bytes, str, str]:
        """Export selected scenes (or full history when scene_ids is empty) as CSV or JSON."""
        rows = self.repository.get_scenes_by_ids(scene_ids)
        details = [_row_to_detail(row) for row in rows]
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

        if fmt == "json":
            payload = {
                "exported_at": datetime.now(UTC).isoformat(),
                "app_name": "FruitLens",
                "nutrition_source": self.nutrition_ref.source,
                "records_count": len(details),
                "scenes": [d.model_dump() for d in details],
            }
            content = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            return content, "application/json; charset=utf-8", f"fruitlens_export_{stamp}.json"

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "scene_id",
                "created_at",
                "original_filename",
                "image_rel_path",
                "note",
                *CLASS_NAMES,
                "total_count",
                "avg_confidence",
                "total_mass_g",
                "total_kcal",
                "total_protein_g",
                "total_fat_g",
                "total_carbs_g",
                "total_fiber_g",
                "total_vitamin_c_mg",
                "total_potassium_mg",
                "detections_summary",
            ]
        )
        for item in details:
            confs = [d.confidence for d in item.detections]
            avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
            det_summary = "; ".join(f"{d.class_name}({d.confidence:.2f})" for d in item.detections)
            writer.writerow(
                [
                    item.id,
                    item.created_at,
                    item.original_filename,
                    item.image_rel_path,
                    item.note,
                    item.counts.get("apple", 0),
                    item.counts.get("banana", 0),
                    item.counts.get("pear", 0),
                    item.counts.get("orange", 0),
                    item.total_count,
                    avg_conf,
                    item.nutrition.total_mass_g,
                    item.nutrition.total_kcal,
                    item.nutrition.total_protein_g,
                    item.nutrition.total_fat_g,
                    item.nutrition.total_carbs_g,
                    item.nutrition.total_fiber_g,
                    item.nutrition.total_vitamin_c_mg,
                    item.nutrition.total_potassium_mg,
                    det_summary,
                ]
            )

        content = buf.getvalue().encode("utf-8-sig")
        return content, "text/csv; charset=utf-8", f"fruitlens_export_{stamp}.csv"

    def _stage_tmp_preview_jpeg(self, rgb: Image.Image) -> str:
        """Save RGB image to storage/tmp/ and return its /api/tmp preview URL."""
        upload_id = uuid.uuid4().hex
        self.paths.storage_tmp_dir.mkdir(parents=True, exist_ok=True)
        rgb.save(self.paths.storage_tmp_dir / f"{upload_id}.jpg", format="JPEG", quality=92)
        return f"/api/tmp/{upload_id}"

    def _predict_dual_pass(
        self, rgb: Image.Image, op_conf: float
    ) -> tuple[tuple[BoxRecord, ...], list[DetectionDTO], float]:
        """Run one PR-pass (if supported) and filter detections by operating threshold."""
        max_det = int(getattr(self.detector, "max_det", self.inference_config.inference.max_det))
        try:
            pr_res = self.detector.predict(rgb, conf_threshold=0.001, max_det=max_det)
        except TypeError:
            pr_res = self.detector.predict(rgb)

        pr_boxes = tuple(
            BoxRecord(
                class_id=int(d.class_id),
                bbox_xyxy=(
                    float(d.bbox_xyxy[0]),
                    float(d.bbox_xyxy[1]),
                    float(d.bbox_xyxy[2]),
                    float(d.bbox_xyxy[3]),
                ),
                confidence=float(d.confidence),
            )
            for d in pr_res.detections
        )
        op_dtos = [
            DetectionDTO(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox_xyxy=list(d.bbox_xyxy),
            )
            for d in pr_res.detections
            if float(d.confidence) >= op_conf
        ]
        return pr_boxes, op_dtos, float(pr_res.inference_ms)

    def _resolve_op_conf(self, conf_threshold: float | None) -> float:
        default_conf = float(
            getattr(self.detector, "conf_threshold", self.inference_config.inference.conf_threshold)
        )
        if conf_threshold is None:
            return default_conf
        if not (0.01 <= conf_threshold <= 0.99):
            raise BadRequestError("conf_threshold must be between 0.01 and 0.99.")
        return round(float(conf_threshold), 4)

    def analyze_batch(
        self,
        files: list[tuple[str, bytes, str | None]],
        conf_threshold: float | None = None,
    ) -> BatchAnalyzeResponse:
        """Run FruitDetector over multiple uploaded JPEG/PNG images for batch inspection."""
        if self.detector is None:
            raise DetectorUnavailableError(self.detector_error or "Detector is not initialized.")
        if not files:
            raise BadRequestError("No image files provided for batch analysis.")

        op_conf = self._resolve_op_conf(conf_threshold)
        total_counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
        empty_images = 0
        total_ms = 0.0
        items: list[BatchAnalyzeItem] = []

        for filename, raw_bytes, content_type in files:
            clean_name = Path(filename or "image.jpg").name
            rgb = self._validate_and_decode_image(raw_bytes, content_type)
            width, height = rgb.size
            _, op_dtos, infer_ms = self._predict_dual_pass(rgb, op_conf=op_conf)
            preview_url = self._stage_tmp_preview_jpeg(rgb)

            counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
            for det in op_dtos:
                if det.class_name in counts:
                    counts[det.class_name] += 1
                    total_counts[det.class_name] += 1
            total_count = sum(counts.values())
            if total_count == 0:
                empty_images += 1
            total_ms += infer_ms

            items.append(
                BatchAnalyzeItem(
                    filename=clean_name,
                    preview_url=preview_url,
                    width=width,
                    height=height,
                    counts=counts,
                    total_count=total_count,
                    inference_ms=round(infer_ms, 2),
                    detections=op_dtos,
                )
            )

        self.cleanup_expired_tmp()
        n = len(items)
        return BatchAnalyzeResponse(
            total_images=n,
            empty_images=empty_images,
            total_objects=sum(total_counts.values()),
            counts=total_counts,
            avg_inference_ms=round(total_ms / n, 2) if n else 0.0,
            conf_threshold=op_conf,
            items=items,
        )

    def evaluate_labeled_batch(
        self,
        images: list[tuple[str, bytes, str | None]],
        label_files: dict[str, bytes],
        coco_json_bytes: bytes | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float = 0.50,
        treat_unlabeled_as_empty: bool = True,
    ) -> DebugEvaluateResponse:
        """Evaluate detector metrics on uploaded images paired with YOLO .txt or COCO JSON."""
        if self.detector is None:
            raise DetectorUnavailableError(self.detector_error or "Detector is not initialized.")
        if not images:
            raise BadRequestError("No image files provided for evaluation.")
        if not (0.10 <= iou_threshold <= 0.95):
            raise BadRequestError("iou_threshold must be between 0.10 and 0.95.")

        op_conf = self._resolve_op_conf(conf_threshold)
        coco_gt_map = _parse_coco_labels_bytes(coco_json_bytes) if coco_json_bytes else {}
        yolo_by_stem = {Path(k).stem.lower(): v for k, v in label_files.items()}

        ground_truths: list[GroundTruthImage] = []
        pr_preds: list[PredictionImage] = []
        op_preds: list[PredictionImage] = []
        staged_rows: list[dict[str, Any]] = []

        labeled_images = 0
        unlabeled_as_empty_count = 0
        skipped_unlabeled_count = 0
        total_ms = 0.0

        for idx, (filename, raw_bytes, content_type) in enumerate(images):
            clean_name = Path(filename or f"image_{idx}.jpg").name
            stem_lower = Path(clean_name).stem.lower()
            rgb = self._validate_and_decode_image(raw_bytes, content_type)
            width, height = rgb.size

            has_coco = clean_name in coco_gt_map or stem_lower in coco_gt_map
            has_yolo = stem_lower in yolo_by_stem
            has_label = has_coco or has_yolo

            if not has_label and not treat_unlabeled_as_empty:
                skipped_unlabeled_count += 1
                continue

            if has_coco:
                gt_boxes = coco_gt_map.get(clean_name) or coco_gt_map.get(stem_lower, ())
            elif has_yolo:
                gt_boxes = _parse_yolo_label_bytes(yolo_by_stem[stem_lower], width, height)
            else:
                gt_boxes = ()

            if has_label:
                labeled_images += 1
            else:
                unlabeled_as_empty_count += 1

            pr_boxes, op_dtos, infer_ms = self._predict_dual_pass(rgb, op_conf=op_conf)
            preview_url = self._stage_tmp_preview_jpeg(rgb)
            total_ms += infer_ms

            eval_key = f"{idx:04d}__{clean_name}"
            ground_truths.append(
                GroundTruthImage(image_id=eval_key, width=width, height=height, boxes=gt_boxes)
            )
            pr_preds.append(PredictionImage(image_id=eval_key, boxes=pr_boxes))
            op_boxes = tuple(
                BoxRecord(
                    class_id=int(d.class_id),
                    bbox_xyxy=(
                        float(d.bbox_xyxy[0]),
                        float(d.bbox_xyxy[1]),
                        float(d.bbox_xyxy[2]),
                        float(d.bbox_xyxy[3]),
                    ),
                    confidence=float(d.confidence),
                )
                for d in op_dtos
            )
            op_preds.append(PredictionImage(image_id=eval_key, boxes=op_boxes))

            gt_counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
            gt_dtos: list[GroundTruthBoxDTO] = []
            for gb in gt_boxes:
                cname = COCO_ID_TO_CLASS.get(gb.class_id)
                if cname is None:
                    continue
                gt_counts[cname] += 1
                gt_dtos.append(
                    GroundTruthBoxDTO(
                        class_id=gb.class_id,
                        class_name=cname,
                        bbox_xyxy=list(gb.bbox_xyxy),
                    )
                )

            pred_counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
            for pdto in op_dtos:
                if pdto.class_name in pred_counts:
                    pred_counts[pdto.class_name] += 1

            staged_rows.append(
                {
                    "filename": clean_name,
                    "preview_url": preview_url,
                    "width": width,
                    "height": height,
                    "has_label": has_label,
                    "gt_counts": gt_counts,
                    "pred_counts": pred_counts,
                    "inference_ms": round(infer_ms, 2),
                    "gt_boxes": gt_dtos,
                    "detections": op_dtos,
                }
            )

        self.cleanup_expired_tmp()
        if not ground_truths:
            raise BadRequestError(
                "No matching images with annotations found. Include .txt / COCO JSON labels "
                "or enable empty handling for unlabeled photos."
            )

        coco_metrics = evaluate_coco_map(ground_truths, pr_preds)
        op_metrics = evaluate_operating_point(
            ground_truths=ground_truths,
            predictions=op_preds,
            conf_threshold=op_conf,
            iou_threshold=iou_threshold,
        )

        items = [
            DebugEvalImageItem(
                filename=row["filename"],
                preview_url=row["preview_url"],
                width=row["width"],
                height=row["height"],
                has_label=row["has_label"],
                gt_count=int(per_img["gt_count"]),
                pred_count=int(per_img["pred_count"]),
                tp=int(per_img["tp"]),
                fp=int(per_img["fp"]),
                fn=int(per_img["fn"]),
                gt_counts=row["gt_counts"],
                pred_counts=row["pred_counts"],
                inference_ms=row["inference_ms"],
                gt_boxes=row["gt_boxes"],
                detections=row["detections"],
            )
            for row, per_img in zip(staged_rows, op_metrics["per_image"], strict=True)
        ]

        n_eval = len(items)
        return DebugEvaluateResponse(
            total_images=len(images),
            evaluated_images=n_eval,
            labeled_images=labeled_images,
            unlabeled_as_empty_count=unlabeled_as_empty_count,
            skipped_unlabeled_count=skipped_unlabeled_count,
            conf_threshold=op_conf,
            iou_threshold=round(float(iou_threshold), 4),
            mAP50=coco_metrics["mAP50"],
            mAP50_95=coco_metrics["mAP50_95"],
            macro_f1=float(op_metrics["macro_f1"]),
            micro_precision=float(op_metrics["micro_precision"]),
            micro_recall=float(op_metrics["micro_recall"]),
            micro_f1=float(op_metrics["micro_f1"]),
            empty_scene_clean_rate=float(op_metrics["empty_scene_clean_rate"]),
            mae_total=float(op_metrics["mae_total"]),
            mae_macro_class=float(op_metrics["mae_macro_class"]),
            avg_inference_ms=round(total_ms / n_eval, 2) if n_eval else 0.0,
            per_class=op_metrics["per_class"],
            items=items,
        )


def _parse_yolo_label_bytes(raw_bytes: bytes, width: int, height: int) -> tuple[BoxRecord, ...]:
    """Parse normalized YOLO .txt annotations (0..3) into pixel COCO BoxRecords (1..4)."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    boxes: list[BoxRecord] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise BadRequestError(f"Invalid YOLO label format at line {line_no}: '{line}'")
        try:
            yolo_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError as exc:
            raise BadRequestError(f"Non-numeric YOLO coordinates at line {line_no}") from exc
        cls_name = YOLO_ID_TO_CLASS.get(yolo_id)
        if cls_name is None:
            continue
        x1 = max(0.0, (xc - bw * 0.5) * width)
        y1 = max(0.0, (yc - bh * 0.5) * height)
        x2 = min(float(width), (xc + bw * 0.5) * width)
        y2 = min(float(height), (yc + bh * 0.5) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append(
            BoxRecord(
                class_id=CLASS_TO_COCO_ID[cls_name],
                bbox_xyxy=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
                confidence=1.0,
            )
        )
    return tuple(boxes)


def _parse_coco_labels_bytes(raw_bytes: bytes) -> dict[str, tuple[BoxRecord, ...]]:
    """Parse COCO detection JSON into a lookup keyed by filename and lowercase stem."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadRequestError(f"Invalid COCO JSON annotation file: {exc}") from exc

    if not isinstance(payload, dict) or "images" not in payload or "annotations" not in payload:
        raise BadRequestError("COCO JSON must contain 'images' and 'annotations' arrays.")

    cat_to_coco_id: dict[int, int] = {}
    for cat in payload.get("categories") or []:
        cid = int(cat.get("id", -1))
        cname = str(cat.get("name", "")).strip().lower()
        if cname in CLASS_TO_COCO_ID:
            cat_to_coco_id[cid] = CLASS_TO_COCO_ID[cname]
        elif cid in COCO_ID_TO_CLASS:
            cat_to_coco_id[cid] = cid

    img_id_to_names: dict[int, tuple[str, str]] = {}
    for img in payload.get("images") or []:
        img_id = int(img["id"])
        fname = Path(str(img["file_name"])).name
        img_id_to_names[img_id] = (fname, Path(fname).stem.lower())

    grouped: dict[str, list[BoxRecord]] = {}
    for names in img_id_to_names.values():
        grouped.setdefault(names[0], [])
        grouped.setdefault(names[1], [])

    for ann in payload.get("annotations") or []:
        img_id = int(ann.get("image_id", -1))
        if img_id not in img_id_to_names:
            continue
        raw_cid = int(ann.get("category_id", -1))
        coco_cid = cat_to_coco_id.get(raw_cid, raw_cid if raw_cid in COCO_ID_TO_CLASS else None)
        if coco_cid is None:
            continue
        bbox = ann.get("bbox") or []
        if len(bbox) != 4:
            continue
        x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if w <= 0.0 or h <= 0.0:
            continue
        box = BoxRecord(
            class_id=coco_cid,
            bbox_xyxy=(round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)),
            confidence=1.0,
        )
        fname, stem = img_id_to_names[img_id]
        grouped[fname].append(box)
        grouped[stem].append(box)

    return {k: tuple(v) for k, v in grouped.items()}
