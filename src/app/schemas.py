"""Pydantic v2 request and response DTOs for FruitLens REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.nutrition import SceneNutrition


class DetectionDTO(BaseModel):
    """Single bounding-box detection (COCO/API class_id 1..4, no contours)."""

    class_id: int = Field(ge=1, le=4)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    estimated_grams: float | None = None
    caliber: str | None = None


class AnalyzeResponse(BaseModel):
    """Response returned by POST /api/analyze before saving a scene."""

    upload_id: str
    preview_url: str
    original_filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    model_name: str
    conf_threshold: float
    inference_ms: float = Field(ge=0.0)
    counts: dict[str, int]
    total_count: int = Field(ge=0)
    detections: list[DetectionDTO] = Field(default_factory=list)
    estimated_portion_grams: dict[str, float] = Field(default_factory=dict)
    estimated_calibers: dict[str, str] = Field(default_factory=dict)


class SaveSceneRequest(BaseModel):
    """Request body for POST /api/scenes."""

    upload_id: str = Field(min_length=1)
    note: str = Field(default="", max_length=1000)
    portion_grams: dict[str, float] = Field(default_factory=dict)


class SceneSummary(BaseModel):
    """Compact scene record for history listing."""

    id: str
    created_at: str
    original_filename: str
    image_url: str
    image_rel_path: str
    image_width: int
    image_height: int
    note: str
    model_name: str
    conf_threshold: float
    inference_ms: float
    counts: dict[str, int]
    total_count: int
    total_kcal: float | None = None
    total_mass_g: float | None = None
    total_protein_g: float = 0.0
    total_fat_g: float = 0.0
    total_carbs_g: float = 0.0
    total_fiber_g: float = 0.0
    total_vitamin_c_mg: float = 0.0
    total_potassium_mg: float = 0.0


class SceneDetail(SceneSummary):
    """Full scene record including detections and USDA nutrition breakdown."""

    detections: list[DetectionDTO]
    nutrition: SceneNutrition


class SceneListResponse(BaseModel):
    """Paginated history response for GET /api/scenes."""

    items: list[SceneSummary]
    total: int = Field(ge=0)


class DiaryMetricProgress(BaseModel):
    """Daily norm progress metrics for the nutrition diary."""

    current: float
    target: float
    percent: int
    achieved: bool


class TodayDiaryResponse(BaseModel):
    """Aggregated nutrition balance and deterministic recommendation for today."""

    date: str
    scenes_count: int = Field(ge=0)
    total_count: int = Field(ge=0)
    total_mass_g: float = 0.0
    kcal: DiaryMetricProgress
    vitamin_c_mg: DiaryMetricProgress
    potassium_mg: DiaryMetricProgress
    fiber_g: DiaryMetricProgress
    recommendation: str


class HealthResponse(BaseModel):
    """Service and model status returned by GET /api/health."""

    status: str
    model_name: str
    weights_sha256: str
    conf_threshold: float
    iou_threshold: float
    device: str
    saved_scenes_count: int = Field(ge=0)
    detector_loaded: bool = True
    detail: str | None = None


class GroundTruthBoxDTO(BaseModel):
    """Ground-truth bounding box in pixel xyxy coordinates (COCO/API class_id 1..4)."""

    class_id: int = Field(ge=1, le=4)
    class_name: str
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class BatchAnalyzeItem(BaseModel):
    """Per-image inference summary for batch debug mode."""

    filename: str
    preview_url: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    counts: dict[str, int]
    total_count: int = Field(ge=0)
    inference_ms: float = Field(ge=0.0)
    detections: list[DetectionDTO] = Field(default_factory=list)


class BatchAnalyzeResponse(BaseModel):
    """Aggregated response for POST /api/debug/batch."""

    total_images: int = Field(ge=0)
    empty_images: int = Field(ge=0)
    total_objects: int = Field(ge=0)
    counts: dict[str, int]
    avg_inference_ms: float = Field(ge=0.0)
    conf_threshold: float
    items: list[BatchAnalyzeItem] = Field(default_factory=list)


class DebugEvalImageItem(BaseModel):
    """Per-image comparison between ground-truth annotations and detections."""

    filename: str
    preview_url: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    has_label: bool
    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    gt_counts: dict[str, int]
    pred_counts: dict[str, int]
    inference_ms: float = Field(ge=0.0)
    gt_boxes: list[GroundTruthBoxDTO] = Field(default_factory=list)
    detections: list[DetectionDTO] = Field(default_factory=list)


class DebugEvaluateResponse(BaseModel):
    """Full metrics breakdown for POST /api/debug/evaluate."""

    total_images: int = Field(ge=0)
    evaluated_images: int = Field(ge=0)
    labeled_images: int = Field(ge=0)
    unlabeled_as_empty_count: int = Field(ge=0)
    skipped_unlabeled_count: int = Field(ge=0)
    conf_threshold: float
    iou_threshold: float
    mAP50: float
    mAP50_95: float
    macro_f1: float
    micro_precision: float
    micro_recall: float
    micro_f1: float
    empty_scene_clean_rate: float
    mae_total: float
    mae_macro_class: float
    avg_inference_ms: float = Field(ge=0.0)
    per_class: dict[str, dict[str, float | int]] = Field(default_factory=dict)
    items: list[DebugEvalImageItem] = Field(default_factory=list)
