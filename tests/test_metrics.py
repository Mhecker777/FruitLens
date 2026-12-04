"""Unit tests for detection metrics, pycocotools mAP, greedy 1-to-1 matching, and MAE."""

import pytest

from src.ml.metrics import (
    BoxRecord,
    GroundTruthImage,
    PredictionImage,
    collect_hardware_info,
    compute_iou_xyxy,
    evaluate_coco_map,
    evaluate_operating_point,
)


def test_compute_iou_xyxy() -> None:
    assert compute_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    # Overlap: [5, 0, 10, 10] -> area 50; union: 100 + 100 - 50 = 150
    assert compute_iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_greedy_one_to_one_matching_duplicates_and_empty_scenes() -> None:
    gts = [
        GroundTruthImage(
            image_id="img1.jpg",
            width=640,
            height=480,
            boxes=(
                BoxRecord(class_id=1, bbox_xyxy=(10, 10, 110, 110)),  # apple
                BoxRecord(class_id=2, bbox_xyxy=(200, 50, 300, 150)),  # banana
            ),
        ),
        GroundTruthImage(
            image_id="img2.jpg",
            width=640,
            height=480,
            boxes=(
                BoxRecord(class_id=3, bbox_xyxy=(50, 50, 150, 150)),  # pear
                BoxRecord(class_id=4, bbox_xyxy=(300, 200, 400, 300)),  # orange
            ),
        ),
        # Empty scenes (hard negatives)
        GroundTruthImage(image_id="neg1.jpg", width=640, height=480, boxes=()),
        GroundTruthImage(image_id="neg2.jpg", width=640, height=480, boxes=()),
    ]

    preds = [
        PredictionImage(
            image_id="img1.jpg",
            boxes=(
                # Exact apple TP
                BoxRecord(class_id=1, bbox_xyxy=(10, 10, 110, 110), confidence=0.95),
                # Duplicate apple on same GT -> must become FP!
                BoxRecord(class_id=1, bbox_xyxy=(12, 12, 108, 108), confidence=0.80),
                # Banana with IoU >= 0.50 -> TP
                BoxRecord(class_id=2, bbox_xyxy=(210, 50, 310, 150), confidence=0.90),
            ),
        ),
        PredictionImage(
            image_id="img2.jpg",
            boxes=(
                # Pear matched
                BoxRecord(class_id=3, bbox_xyxy=(50, 50, 150, 150), confidence=0.88),
                # Orange below conf_threshold -> ignored -> becomes FN
                BoxRecord(class_id=4, bbox_xyxy=(300, 200, 400, 300), confidence=0.20),
            ),
        ),
        # neg1 clean (0 preds), neg2 dirty (1 FP apple)
        PredictionImage(image_id="neg1.jpg", boxes=()),
        PredictionImage(
            image_id="neg2.jpg",
            boxes=(BoxRecord(class_id=1, bbox_xyxy=(20, 20, 80, 80), confidence=0.70),),
        ),
    ]

    res = evaluate_operating_point(gts, preds, conf_threshold=0.40, iou_threshold=0.50)

    # Empty-Scene Clean Rate: 1 of 2 empty scenes clean -> 0.5
    assert res["empty_scenes_total"] == 2
    assert res["empty_scenes_clean"] == 1
    assert res["empty_scene_clean_rate"] == pytest.approx(0.5)

    # Apple: TP=1, FP=2 (dup + neg2), FN=0 -> P=1/3, R=1.0, F1=0.5
    apple = res["per_class"]["apple"]
    assert apple["tp"] == 1
    assert apple["fp"] == 2
    assert apple["fn"] == 0
    assert apple["precision"] == pytest.approx(1 / 3, abs=1e-5)
    assert apple["recall"] == pytest.approx(1.0)
    assert apple["f1"] == pytest.approx(0.5)

    # Banana: TP=1, FP=0, FN=0 -> F1=1.0
    assert res["per_class"]["banana"]["f1"] == pytest.approx(1.0)
    # Pear: TP=1, FP=0, FN=0 -> F1=1.0
    assert res["per_class"]["pear"]["f1"] == pytest.approx(1.0)
    # Orange: TP=0, FP=0, FN=1 -> F1=0.0
    assert res["per_class"]["orange"]["f1"] == pytest.approx(0.0)

    # Macro F1 = (0.5 + 1.0 + 1.0 + 0.0) / 4 = 0.625
    assert res["macro_f1"] == pytest.approx(0.625)

    # MAE_total: |3-2|=1 (img1), |1-2|=1 (img2), |0-0|=0 (neg1), |1-0|=1 (neg2) -> mean = 3/4 = 0.75
    assert res["mae_total"] == pytest.approx(0.75)
    # MAE_apple: |2-1|=1, |0-0|=0, |0-0|=0, |1-0|=1 -> 0.5
    # MAE_banana: 0.0, MAE_pear: 0.0, MAE_orange: |0-1|/4 = 0.25 -> macro_class = (0.5+0+0+0.25)/4
    assert res["per_class"]["apple"]["mae"] == pytest.approx(0.5)
    assert res["per_class"]["orange"]["mae"] == pytest.approx(0.25)
    assert res["mae_macro_class"] == pytest.approx(0.1875)


def test_pycocotools_map_perfect_and_zero() -> None:
    gts = [
        GroundTruthImage(
            image_id="scene1.jpg",
            width=640,
            height=480,
            boxes=(
                BoxRecord(class_id=1, bbox_xyxy=(10, 10, 110, 110)),
                BoxRecord(class_id=2, bbox_xyxy=(200, 100, 320, 220)),
                BoxRecord(class_id=3, bbox_xyxy=(350, 50, 450, 170)),
                BoxRecord(class_id=4, bbox_xyxy=(50, 250, 150, 350)),
            ),
        )
    ]

    perfect_preds = [
        PredictionImage(
            image_id="scene1.jpg",
            boxes=(
                BoxRecord(class_id=1, bbox_xyxy=(10, 10, 110, 110), confidence=0.99),
                BoxRecord(class_id=2, bbox_xyxy=(200, 100, 320, 220), confidence=0.98),
                BoxRecord(class_id=3, bbox_xyxy=(350, 50, 450, 170), confidence=0.97),
                BoxRecord(class_id=4, bbox_xyxy=(50, 250, 150, 350), confidence=0.96),
            ),
        )
    ]
    perfect = evaluate_coco_map(gts, perfect_preds)
    assert perfect["mAP50"] == pytest.approx(1.0, abs=1e-4)
    assert perfect["mAP50_95"] == pytest.approx(1.0, abs=1e-4)

    empty_preds = [PredictionImage(image_id="scene1.jpg", boxes=())]
    zero_res = evaluate_coco_map(gts, empty_preds)
    assert zero_res["mAP50"] == 0.0
    assert zero_res["mAP50_95"] == 0.0

    wrong_preds = [
        PredictionImage(
            image_id="scene1.jpg",
            boxes=(BoxRecord(class_id=1, bbox_xyxy=(500, 400, 600, 460), confidence=0.95),),
        )
    ]
    wrong_res = evaluate_coco_map(gts, wrong_preds)
    assert wrong_res["mAP50"] == 0.0
    assert wrong_res["mAP50_95"] == 0.0


def test_collect_hardware_info() -> None:
    info = collect_hardware_info("cpu")
    assert info["device"] == "cpu"
    assert info["cpu_count"] >= 1
    assert "torch_version" in info
    assert "ultralytics_version" in info
