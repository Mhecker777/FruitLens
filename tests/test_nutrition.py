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
    assert ref.items["apple"].per_100g.protein_g == 0.26
    assert ref.items["apple"].per_100g.fat_g == 0.17
    assert ref.items["apple"].per_100g.carbs_g == 13.8
    assert ref.items["apple"].per_100g.fiber_g == 2.4
    assert ref.items["apple"].average_fruit_grams == 182

    assert ref.items["banana"].fdc_id == 173944
    assert ref.items["banana"].average_fruit_grams == 118

    assert ref.items["pear"].fdc_id == 169118
    assert ref.items["pear"].average_fruit_grams == 178

    assert ref.items["orange"].fdc_id == 169097
    assert ref.items["orange"].average_fruit_grams == 131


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
    assert cfg.inference.conf_threshold == pytest.approx(0.40)
    assert cfg.inference.iou_threshold == pytest.approx(0.50)


def test_per_100g_arithmetic_and_rounding() -> None:
    apple_100 = calculate_item_nutrition("apple", 100.0)
    assert apple_100.portion_grams == 100.0
    assert apple_100.kcal == 52.0
    assert apple_100.protein_g == 0.26
    assert apple_100.fat_g == 0.17
    assert apple_100.carbs_g == 13.8
    assert apple_100.fiber_g == 2.4

    # 120 g banana: 89*1.2=106.8, 1.09*1.2=1.308->1.31, 0.33*1.2=0.396->0.4, 22.8*1.2=27.36->27.4
    banana_120 = calculate_item_nutrition("banana", 120)
    assert banana_120.kcal == 106.8
    assert banana_120.protein_g == 1.31
    assert banana_120.fat_g == 0.4
    assert banana_120.carbs_g == 27.4
    assert banana_120.fiber_g == 3.1


def test_zero_grams_returns_zeros() -> None:
    item = calculate_item_nutrition("orange", 0)
    assert item.portion_grams == 0.0
    assert item.kcal == 0.0
    assert item.protein_g == 0.0
    assert item.fat_g == 0.0
    assert item.carbs_g == 0.0
    assert item.fiber_g == 0.0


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
    # apple 200g (104.0 kcal, 0.52 P, 0.34 F, 27.6 C, 4.8 Fib)
    # + banana 100g (89.0 kcal, 1.09 P, 0.33 F, 22.8 C, 2.6 Fib)
    assert scene.total_kcal == 193.0
    assert scene.total_protein_g == 1.61
    assert scene.total_fat_g == 0.67
    assert scene.total_carbs_g == 50.4
    assert scene.total_fiber_g == 7.4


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
