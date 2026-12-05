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
