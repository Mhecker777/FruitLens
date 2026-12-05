"""Pure nutrition (KBJU) calculation based on offline USDA SR Legacy per-100g data."""

import math
from collections.abc import Mapping

from pydantic import BaseModel

from src.core.config import NutritionReference, load_nutrition_reference
from src.core.constants import CLASS_NAMES


class ItemNutrition(BaseModel):
    """Calculated nutrition values for a single fruit class and user-supplied mass."""

    class_name: str
    fdc_id: int
    usda_description: str
    portion_grams: float
    kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float
    fiber_g: float
    vitamin_c_mg: float = 0.0
    potassium_mg: float = 0.0


class SceneNutrition(BaseModel):
    """Aggregated nutrition breakdown and totals for a whole scene."""

    source: str
    source_url: str
    basis_grams: int
    items: dict[str, ItemNutrition]
    total_mass_g: float
    total_kcal: float
    total_protein_g: float
    total_fat_g: float
    total_carbs_g: float
    total_fiber_g: float
    total_vitamin_c_mg: float = 0.0
    total_potassium_mg: float = 0.0


def _validate_portion_grams(portion_grams: float, fruit_class: str) -> float:
    """Validate that user-supplied portion weight is finite and non-negative."""
    if isinstance(portion_grams, bool) or not isinstance(portion_grams, (int, float)):
        raise ValueError(f"portion_grams for '{fruit_class}' must be a number.")
    value = float(portion_grams)
    if not math.isfinite(value):
        raise ValueError(f"portion_grams for '{fruit_class}' must be finite.")
    if value < 0.0:
        raise ValueError(f"portion_grams for '{fruit_class}' must be >= 0, got {portion_grams}.")
    return value


def calculate_item_nutrition(
    fruit_class: str,
    portion_grams: float,
    reference: NutritionReference | None = None,
) -> ItemNutrition:
    """Calculate KBJU and fiber for a given fruit class and user-provided mass in grams."""
    ref = reference or load_nutrition_reference()
    if fruit_class not in ref.items:
        raise ValueError(
            f"Unknown fruit class '{fruit_class}'. Expected one of {list(ref.items.keys())}."
        )

    grams = _validate_portion_grams(portion_grams, fruit_class)
    entry = ref.items[fruit_class]
    factor = grams / float(ref.basis_grams)

    return ItemNutrition(
        class_name=fruit_class,
        fdc_id=entry.fdc_id,
        usda_description=entry.usda_description,
        portion_grams=round(grams, 2),
        kcal=round(entry.per_100g.kcal * factor, 1),
        protein_g=round(entry.per_100g.protein_g * factor, 2),
        fat_g=round(entry.per_100g.fat_g * factor, 2),
        carbs_g=round(entry.per_100g.carbs_g * factor, 1),
        fiber_g=round(entry.per_100g.fiber_g * factor, 1),
        vitamin_c_mg=round(entry.per_100g.vitamin_c_mg * factor, 1),
        potassium_mg=round(entry.per_100g.potassium_mg * factor, 1),
    )


def calculate_scene_nutrition(
    portion_grams_by_class: Mapping[str, float],
    reference: NutritionReference | None = None,
) -> SceneNutrition:
    """Calculate per-class nutrition items and scene totals from user-provided masses."""
    ref = reference or load_nutrition_reference()

    # Validate all keys upfront so unknown classes fail explicitly
    for fruit_class in portion_grams_by_class:
        if fruit_class not in ref.items:
            raise ValueError(
                f"Unknown fruit class '{fruit_class}'. Expected one of {list(ref.items.keys())}."
            )

    items: dict[str, ItemNutrition] = {}
    ordered_classes = [name for name in CLASS_NAMES if name in portion_grams_by_class]
    for name in portion_grams_by_class:
        if name not in ordered_classes:
            ordered_classes.append(name)

    for fruit_class in ordered_classes:
        items[fruit_class] = calculate_item_nutrition(
            fruit_class=fruit_class,
            portion_grams=portion_grams_by_class[fruit_class],
            reference=ref,
        )

    return SceneNutrition(
        source=ref.source,
        source_url=ref.source_url,
        basis_grams=ref.basis_grams,
        items=items,
        total_mass_g=round(sum(item.portion_grams for item in items.values()), 2),
        total_kcal=round(sum(item.kcal for item in items.values()), 1),
        total_protein_g=round(sum(item.protein_g for item in items.values()), 2),
        total_fat_g=round(sum(item.fat_g for item in items.values()), 2),
        total_carbs_g=round(sum(item.carbs_g for item in items.values()), 1),
        total_fiber_g=round(sum(item.fiber_g for item in items.values()), 1),
        total_vitamin_c_mg=round(sum(item.vitamin_c_mg for item in items.values()), 1),
        total_potassium_mg=round(sum(item.potassium_mg for item in items.values()), 1),
    )
