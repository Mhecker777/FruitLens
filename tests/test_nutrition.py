"""Unit tests for USDA nutrition reference loading and KBJU calculations."""

import math

import pytest

from src.core.config import load_inference_config, load_nutrition_reference
from src.core.constants import (
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_TO_COCO_ID,
    CLASS_TO_YOLO_ID,
    COCO_ID_TO_CLASS,
    YOLO_ID_TO_CLASS,
    coco_to_yolo_id,
    yolo_to_coco_id,
)
from src.core.nutrition import calculate_item_nutrition, calculate_scene_nutrition


def test_load_usda_nutrition_reference() -> None:
    ref = load_nutrition_reference()
    assert ref.basis_grams == 100
    assert "USDA FoodData Central" in ref.source
    assert set(ref.items.keys()) == {"apple", "banana", "pear", "orange"}

    assert ref.items["apple"].fdc_id == 171688
    assert ref.items["apple"].per_100g.kcal == 52.0
    assert ref.items["apple"].per_100g.protein_g == 0.3
    assert ref.items["apple"].per_100g.fat_g == 0.2
    assert ref.items["apple"].per_100g.carbs_g == 13.8
    assert ref.items["apple"].per_100g.fiber_g == 2.4
    assert ref.items["apple"].per_100g.vitamin_c_mg == 4.6
    assert ref.items["apple"].per_100g.potassium_mg == 107.0
    assert ref.items["apple"].average_fruit_grams == 182
    assert ref.items["apple"].reference_area_cm2 == 48.0

    assert ref.items["banana"].fdc_id == 173944
    assert ref.items["banana"].per_100g.vitamin_c_mg == 8.7
    assert ref.items["banana"].per_100g.potassium_mg == 358.0
    assert ref.items["banana"].average_fruit_grams == 118
    assert ref.items["banana"].reference_area_cm2 == 63.0

    assert ref.items["pear"].fdc_id == 169118
    assert ref.items["pear"].per_100g.vitamin_c_mg == 4.3
    assert ref.items["pear"].per_100g.potassium_mg == 116.0
    assert ref.items["pear"].average_fruit_grams == 178
    assert ref.items["pear"].reference_area_cm2 == 49.0

    assert ref.items["orange"].fdc_id == 169097
    assert ref.items["orange"].per_100g.vitamin_c_mg == 53.2
    assert ref.items["orange"].per_100g.potassium_mg == 181.0
    assert ref.items["orange"].average_fruit_grams == 131
    assert ref.items["orange"].reference_area_cm2 == 44.0


def test_constants_and_inference_config() -> None:
    assert CLASS_NAMES == ("apple", "banana", "pear", "orange")
    assert YOLO_ID_TO_CLASS == {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    assert COCO_ID_TO_CLASS == {1: "apple", 2: "banana", 3: "pear", 4: "orange"}
    assert CLASS_TO_YOLO_ID == {"apple": 0, "banana": 1, "pear": 2, "orange": 3}
    assert CLASS_TO_COCO_ID == {"apple": 1, "banana": 2, "pear": 3, "orange": 4}
    assert set(CLASS_COLORS.keys()) == set(CLASS_NAMES)

    for yolo_id in range(4):
        coco_id = yolo_to_coco_id(yolo_id)
        assert coco_id == yolo_id + 1
        assert coco_to_yolo_id(coco_id) == yolo_id

    cfg = load_inference_config()
    assert cfg.model.architecture == "yolo26l"
    assert cfg.model.task == "detect"
    assert 0.0 < cfg.inference.conf_threshold < 1.0
    assert 0.0 < cfg.inference.iou_threshold <= 1.0


def test_per_100g_arithmetic_and_rounding() -> None:
    apple_100 = calculate_item_nutrition("apple", 100.0)
    assert apple_100.portion_grams == 100.0
    assert apple_100.kcal == 52.0
    assert apple_100.protein_g == 0.3
    assert apple_100.fat_g == 0.2
    assert apple_100.carbs_g == 13.8
    assert apple_100.fiber_g == 2.4
    assert apple_100.vitamin_c_mg == 4.6
    assert apple_100.potassium_mg == 107.0

    # 120 g banana: 89*1.2=106.8, 1.1*1.2=1.32, 0.3*1.2=0.36, 22.8*1.2=27.36->27.4, 358*1.2=429.6
    banana_120 = calculate_item_nutrition("banana", 120)
    assert banana_120.kcal == 106.8
    assert banana_120.protein_g == 1.32
    assert banana_120.fat_g == 0.36
    assert banana_120.carbs_g == 27.4
    assert banana_120.fiber_g == 3.1
    assert banana_120.vitamin_c_mg == 10.4
    assert banana_120.potassium_mg == 429.6


def test_zero_grams_returns_zeros() -> None:
    item = calculate_item_nutrition("orange", 0)
    assert item.portion_grams == 0.0
    assert item.kcal == 0.0
    assert item.protein_g == 0.0
    assert item.fat_g == 0.0
    assert item.carbs_g == 0.0
    assert item.fiber_g == 0.0
    assert item.vitamin_c_mg == 0.0
    assert item.potassium_mg == 0.0


@pytest.mark.parametrize("bad_grams", [-0.1, -100, math.nan, math.inf, -math.inf, True])
def test_invalid_or_negative_portion_raises(bad_grams: float) -> None:
    with pytest.raises(ValueError):
        calculate_item_nutrition("pear", bad_grams)


def test_unknown_fruit_class_raises() -> None:
    with pytest.raises(ValueError, match="Unknown fruit class"):
        calculate_item_nutrition("mandarin", 100.0)

    with pytest.raises(ValueError, match="Unknown fruit class"):
        calculate_scene_nutrition({"apple": 100.0, "lemon": 50.0})


def test_scene_nutrition_sum() -> None:
    scene = calculate_scene_nutrition({"banana": 100.0, "apple": 200.0, "pear": 0.0})
    assert list(scene.items.keys()) == ["apple", "banana", "pear"]
    assert scene.total_mass_g == 300.0
    # apple 200g (104.0 kcal, 0.6 P, 0.4 F, 27.6 C, 4.8 Fib, 9.2 VitC, 214.0 K)
    # + banana 100g (89.0 kcal, 1.1 P, 0.3 F, 22.8 C, 2.6 Fib, 8.7 VitC, 358.0 K)
    assert scene.total_kcal == 193.0
    assert scene.total_protein_g == 1.7
    assert scene.total_fat_g == 0.7
    assert scene.total_carbs_g == 50.4
    assert scene.total_fiber_g == 7.4
    assert scene.total_vitamin_c_mg == 17.9
    assert scene.total_potassium_mg == 572.0


def test_empty_scene_nutrition() -> None:
    scene = calculate_scene_nutrition({})
    assert scene.items == {}
    assert scene.total_mass_g == 0.0
    assert scene.total_kcal == 0.0
    assert scene.total_protein_g == 0.0
    assert scene.total_fat_g == 0.0
    assert scene.total_carbs_g == 0.0
    assert scene.total_fiber_g == 0.0


def test_scene_nutrition_rejects_negative_mass() -> None:
    with pytest.raises(ValueError):
        calculate_scene_nutrition({"apple": 100.0, "orange": -5.0})
