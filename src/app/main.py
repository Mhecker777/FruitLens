"""FastAPI application factory and lifespan management for FruitLens."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.app.database import init_db
from src.app.repository import SceneRepository
from src.app.routes import STATIC_DIR, router
from src.app.services import SceneService
from src.core.config import (
    InferenceConfig,
    ProjectPaths,
    get_project_paths,
    load_inference_config,
    load_nutrition_reference,
)
from src.ml.detector import FruitDetector

logger = logging.getLogger("fruitlens.app")


def create_app(
    paths: ProjectPaths | None = None,
    detector: Any | None = None,
    inference_config: InferenceConfig | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_paths = paths or get_project_paths()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        initialized_paths = init_db(resolved_paths)
        cfg = inference_config or load_inference_config()
        nutrition_ref = load_nutrition_reference()
        repository = SceneRepository(initialized_paths.db_path)

        active_detector = detector
        detector_error: str | None = None
        if active_detector is None:
            try:
                active_detector = FruitDetector(config=cfg)
            except Exception as exc:  # noqa: BLE001
                detector_error = str(exc)
                logger.warning("Detector could not be loaded at startup: %s", exc)

        fastapi_app.state.paths = initialized_paths
        fastapi_app.state.scene_service = SceneService(
            paths=initialized_paths,
            repository=repository,
            inference_config=cfg,
            nutrition_ref=nutrition_ref,
            detector=active_detector,
            detector_error=detector_error,
        )
        yield

    fastapi_app = FastAPI(
        title="FruitLens",
        description="Local visual fruit counting and USDA nutrition analysis.",
        version="1.0.0",
        lifespan=lifespan,
        telemetry={"logs": False, "tracing": False, "metrics": False},
    )

    Path(STATIC_DIR).mkdir(parents=True, exist_ok=True)
    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    fastapi_app.include_router(router)
    return fastapi_app


app = create_app()
