"""Configuration loaders and project path definitions."""

import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from src.core.constants import CLASS_NAMES

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DEFAULT_INFERENCE_CONFIG_PATH: Path = CONFIGS_DIR / "inference.yaml"
DEFAULT_NUTRITION_CONFIG_PATH: Path = CONFIGS_DIR / "nutrition_usda.json"


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem layout for FruitLens runtime and training artifacts."""

    root: Path
    configs_dir: Path
    weights_dir: Path
    storage_dir: Path
    storage_images_dir: Path
    storage_tmp_dir: Path
    db_path: Path
    reports_dir: Path
    artifacts_dir: Path


def get_project_paths(root: Path | None = None) -> ProjectPaths:
    """Build project paths anchored at the given root or repository root."""
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    storage_dir = base / "storage"
    return ProjectPaths(
        root=base,
        configs_dir=base / "configs",
        weights_dir=base / "weights",
        storage_dir=storage_dir,
        storage_images_dir=storage_dir / "images",
        storage_tmp_dir=storage_dir / "tmp",
        db_path=storage_dir / "fruitlens.db",
        reports_dir=base / "reports",
        artifacts_dir=base / "artifacts",
    )


def ensure_storage_dirs(paths: ProjectPaths | None = None) -> ProjectPaths:
    """Create runtime storage subdirectories if they do not exist."""
    target = paths or get_project_paths()
    target.storage_dir.mkdir(parents=True, exist_ok=True)
    target.storage_images_dir.mkdir(parents=True, exist_ok=True)
    target.storage_tmp_dir.mkdir(parents=True, exist_ok=True)
    return target


class ModelConfig(BaseModel):
    """Model artifact settings from inference.yaml."""

    architecture: str
    weights_path: str
    weights_sha256: str = ""
    weights_url: str = ""
    task: str = "detect"


class InferenceSettings(BaseModel):
    """Detector runtime parameters from inference.yaml."""

    imgsz: int = Field(default=640, ge=32)
    conf_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    max_det: int = Field(default=150, ge=1)
    device: str = "auto"


class InferenceConfig(BaseModel):
    """Top-level inference configuration contract."""

    model: ModelConfig
    inference: InferenceSettings

    def resolve_weights_path(self, root: Path | None = None) -> Path:
        """Resolve weights_path relative to the project root if not absolute."""
        raw_path = Path(self.model.weights_path)
        if raw_path.is_absolute():
            return raw_path
        base = Path(root).resolve() if root is not None else PROJECT_ROOT
        return (base / raw_path).resolve()


class NutrientPer100g(BaseModel):
    """Macronutrient, fiber, vitamin, and mineral values per 100 g edible portion."""

    kcal: float = Field(ge=0.0)
    protein_g: float = Field(ge=0.0)
    fat_g: float = Field(ge=0.0)
    carbs_g: float = Field(ge=0.0)
    fiber_g: float = Field(ge=0.0)
    vitamin_c_mg: float = Field(default=0.0, ge=0.0)
    potassium_mg: float = Field(default=0.0, ge=0.0)


class USDAFoodItem(BaseModel):
    """Single USDA SR Legacy reference entry."""

    fdc_id: int = Field(gt=0)
    usda_description: str
    per_100g: NutrientPer100g
    average_fruit_grams: float = Field(gt=0.0)
    reference_area_cm2: float = Field(default=50.0, gt=0.0)


class NutritionReference(BaseModel):
    """Offline USDA nutrition table loaded from configs/nutrition_usda.json."""

    source: str
    source_url: str
    basis_grams: int = Field(gt=0)
    note: str = ""
    items: dict[str, USDAFoodItem]

    @model_validator(mode="after")
    def validate_required_classes(self) -> "NutritionReference":
        missing = [name for name in CLASS_NAMES if name not in self.items]
        if missing:
            raise ValueError(f"Missing required classes in USDA nutrition table: {missing}")
        return self


def load_inference_config(path: Path | str | None = None) -> InferenceConfig:
    """Load and validate inference settings from YAML."""
    config_path = Path(path) if path is not None else DEFAULT_INFERENCE_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML mapping in {config_path}")
    return InferenceConfig.model_validate(data)


def load_nutrition_reference(path: Path | str | None = None) -> NutritionReference:
    """Load and validate the offline USDA SR Legacy nutrition table from JSON."""
    json_path = Path(path) if path is not None else DEFAULT_NUTRITION_CONFIG_PATH
    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return NutritionReference.model_validate(data)
