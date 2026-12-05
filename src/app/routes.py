"""FastAPI REST endpoints for FruitLens."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from src.app.schemas import (
    AnalyzeResponse,
    BatchAnalyzeResponse,
    DebugEvaluateResponse,
    HealthResponse,
    SaveSceneRequest,
    SceneDetail,
    SceneListResponse,
    TodayDiaryResponse,
)
from src.app.services import (
    BadRequestError,
    DetectorUnavailableError,
    NotFoundError,
    SceneService,
)
from src.core.config import NutritionReference

router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent / "static"


def get_scene_service(request: Request) -> SceneService:
    """Resolve the active SceneService from app state (overridable in tests)."""
    return request.app.state.scene_service


@router.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the SPA entry point."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@router.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    """Serve the FruitLens SVG favicon for default browser requests."""
    favicon_path = STATIC_DIR / "favicon.svg"
    if not favicon_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found.")
    return FileResponse(favicon_path, media_type="image/svg+xml")


@router.get("/media/images/{filename}", include_in_schema=False)
def serve_saved_image(
    filename: str,
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> FileResponse:
    """Serve persisted scene JPEG images from storage/images/."""
    try:
        img_path = service.get_saved_image_path(filename)
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(img_path, media_type="image/jpeg")


@router.get("/api/tmp/{upload_id}", include_in_schema=False)
def serve_tmp_preview(
    upload_id: str,
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> FileResponse:
    """Serve temporary preview image for a staged upload."""
    try:
        img_path = service.get_tmp_image_path(upload_id)
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(img_path, media_type="image/jpeg")


@router.get("/api/health", response_model=HealthResponse)
def health(
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> HealthResponse:
    """Return service health, model metadata, and saved scene count."""
    return service.get_health()


@router.get("/api/nutrition/reference", response_model=NutritionReference)
def nutrition_reference(
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> NutritionReference:
    """Return the offline USDA FoodData Central SR Legacy reference table."""
    return service.nutrition_ref


@router.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_image(
    file: UploadFile = File(...),  # noqa: B008
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> AnalyzeResponse:
    """Validate uploaded JPEG/PNG, run detection, stage result, and return detections."""
    raw_bytes = await file.read()
    try:
        return service.analyze_upload(
            file_bytes=raw_bytes,
            filename=file.filename or "upload.jpg",
            content_type=file.content_type,
        )
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/api/scenes", response_model=SceneDetail, status_code=status.HTTP_201_CREATED)
def create_scene(
    payload: SaveSceneRequest,
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> SceneDetail:
    """Atomically save a staged analysis with user-supplied USDA portion weights."""
    try:
        return service.save_scene(payload)
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/diary/today", response_model=TodayDiaryResponse)
def get_today_diary(
    tz_offset_minutes: int | None = Query(default=None, ge=-840, le=840),
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> TodayDiaryResponse:
    """Return today's aggregated calories/micronutrient progress and diet tip."""
    return service.get_today_diary(tz_offset_minutes=tz_offset_minutes)


@router.get("/api/scenes", response_model=SceneListResponse)
def list_scenes(
    fruit: Literal["apple", "banana", "pear", "orange", "empty"] | None = None,
    q: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> SceneListResponse:
    """List saved scenes with optional fruit filter and text search."""
    return service.list_scenes(fruit=fruit, q=q, limit=limit, offset=offset)


@router.get("/api/scenes/{scene_id}", response_model=SceneDetail)
def get_scene(
    scene_id: str,
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> SceneDetail:
    """Retrieve full details for a single saved scene."""
    try:
        return service.get_scene(scene_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/scenes/{scene_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_scene(
    scene_id: str,
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> Response:
    """Delete a scene from SQLite and remove its persisted image."""
    try:
        service.delete_scene(scene_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/api/export")
def export_scenes(
    format: Literal["csv", "json"] = Query(default="json"),
    ids: str | None = Query(default=None),
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> Response:
    """Export selected scene IDs (comma-separated) or full history as CSV or JSON."""
    parsed_ids = [item.strip() for item in ids.split(",") if item.strip()] if ids else None
    content, media_type, filename = service.export_scenes(fmt=format, scene_ids=parsed_ids)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/api/debug/batch", response_model=BatchAnalyzeResponse)
async def debug_batch_analyze(
    files: list[UploadFile] = File(...),  # noqa: B008
    conf: float | None = Form(default=None),
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> BatchAnalyzeResponse:
    """Run batch inference on multiple uploaded JPEG/PNG images."""
    staged: list[tuple[str, bytes, str | None]] = []
    for item in files:
        raw_bytes = await item.read()
        staged.append((item.filename or "image.jpg", raw_bytes, item.content_type))
    try:
        return service.analyze_batch(staged, conf_threshold=conf)
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/api/debug/evaluate", response_model=DebugEvaluateResponse)
async def debug_evaluate_labeled(
    files: list[UploadFile] = File(...),  # noqa: B008
    conf: float | None = Form(default=None),
    iou: float = Form(default=0.50),
    treat_unlabeled_as_empty: bool = Form(default=True),
    service: SceneService = Depends(get_scene_service),  # noqa: B008
) -> DebugEvaluateResponse:
    """Evaluate detector against uploaded images paired with YOLO .txt or COCO JSON labels."""
    images: list[tuple[str, bytes, str | None]] = []
    label_files: dict[str, bytes] = {}
    coco_json_bytes: bytes | None = None

    for item in files:
        fname = Path(item.filename or "file").name
        suffix = Path(fname).suffix.lower()
        raw_bytes = await item.read()
        if suffix == ".txt":
            label_files[fname] = raw_bytes
        elif suffix == ".json":
            coco_json_bytes = raw_bytes
        else:
            images.append((fname, raw_bytes, item.content_type))

    try:
        return service.evaluate_labeled_batch(
            images=images,
            label_files=label_files,
            coco_json_bytes=coco_json_bytes,
            conf_threshold=conf,
            iou_threshold=iou,
            treat_unlabeled_as_empty=treat_unlabeled_as_empty,
        )
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
