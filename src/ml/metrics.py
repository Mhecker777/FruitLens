"""Evaluation metrics: pycocotools mAP, greedy 1-to-1 IoU=0.50 F1, MAE, and latency."""

from __future__ import annotations

import contextlib
import io
import os
import platform
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.core.constants import CLASS_NAMES, CLASS_TO_COCO_ID, COCO_ID_TO_CLASS
from src.ml.detector import synchronize_device


@dataclass(frozen=True)
class BoxRecord:
    """Single bounding box in pixel xyxy coordinates with COCO class_id (1..4)."""

    class_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass(frozen=True)
class GroundTruthImage:
    """Ground-truth boxes for one image."""

    image_id: str
    width: int
    height: int
    boxes: tuple[BoxRecord, ...]


@dataclass(frozen=True)
class PredictionImage:
    """Predicted boxes for one image."""

    image_id: str
    boxes: tuple[BoxRecord, ...]


def compute_iou_xyxy(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute intersection-over-union between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def evaluate_coco_map(
    ground_truths: Sequence[GroundTruthImage],
    predictions: Sequence[PredictionImage],
) -> dict[str, float]:
    """Compute COCO mAP50 and mAP50:95 using pycocotools (iouType='bbox')."""
    if not ground_truths:
        return {"mAP50": 0.0, "mAP50_95": 0.0}

    image_name_to_int: dict[str, int] = {}
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    ann_id = 1

    for idx, gt in enumerate(ground_truths, start=1):
        image_name_to_int[gt.image_id] = idx
        coco_images.append(
            {
                "id": idx,
                "file_name": gt.image_id,
                "width": int(gt.width),
                "height": int(gt.height),
            }
        )
        for box in gt.boxes:
            x1, y1, x2, y2 = box.bbox_xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": int(box.class_id),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    if not coco_annotations:
        return {"mAP50": 0.0, "mAP50_95": 0.0}

    coco_categories = [
        {"id": CLASS_TO_COCO_ID[name], "name": name, "supercategory": "fruit"}
        for name in CLASS_NAMES
    ]
    gt_dataset = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }

    dt_list: list[dict[str, Any]] = []
    for pred in predictions:
        img_int_id = image_name_to_int.get(pred.image_id)
        if img_int_id is None:
            continue
        for box in pred.boxes:
            x1, y1, x2, y2 = box.bbox_xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            dt_list.append(
                {
                    "image_id": img_int_id,
                    "category_id": int(box.class_id),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(box.confidence),
                }
            )

    if not dt_list:
        return {"mAP50": 0.0, "mAP50_95": 0.0}

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dataset
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt_list)
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    map_50_95 = max(0.0, float(evaluator.stats[0]))
    map_50 = max(0.0, float(evaluator.stats[1]))
    return {"mAP50": round(map_50, 6), "mAP50_95": round(map_50_95, 6)}


def evaluate_operating_point(
    ground_truths: Sequence[GroundTruthImage],
    predictions: Sequence[PredictionImage],
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate greedy 1-to-1 matching at IoU>=iou_threshold, Macro F1, Empty Clean Rate & MAE."""
    pred_by_id: dict[str, PredictionImage] = {p.image_id: p for p in predictions}

    tp_by_class: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    fp_by_class: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    fn_by_class: dict[str, int] = {name: 0 for name in CLASS_NAMES}

    abs_err_total: list[int] = []
    abs_err_by_class: dict[str, list[int]] = {name: [] for name in CLASS_NAMES}

    empty_scenes_total = 0
    empty_scenes_clean = 0
    per_image_details: list[dict[str, Any]] = []

    for gt in ground_truths:
        pred = pred_by_id.get(gt.image_id, PredictionImage(image_id=gt.image_id, boxes=()))
        filtered_preds = [b for b in pred.boxes if b.confidence >= conf_threshold]

        gt_count_cls: dict[str, int] = {name: 0 for name in CLASS_NAMES}
        pred_count_cls: dict[str, int] = {name: 0 for name in CLASS_NAMES}
        for b in gt.boxes:
            if b.class_id in COCO_ID_TO_CLASS:
                gt_count_cls[COCO_ID_TO_CLASS[b.class_id]] += 1
        for b in filtered_preds:
            if b.class_id in COCO_ID_TO_CLASS:
                pred_count_cls[COCO_ID_TO_CLASS[b.class_id]] += 1

        gt_total = sum(gt_count_cls.values())
        pred_total = sum(pred_count_cls.values())
        abs_err_total.append(abs(pred_total - gt_total))
        for name in CLASS_NAMES:
            abs_err_by_class[name].append(abs(pred_count_cls[name] - gt_count_cls[name]))

        if gt_total == 0:
            empty_scenes_total += 1
            if pred_total == 0:
                empty_scenes_clean += 1

        img_tp = 0
        img_fp = 0
        img_fn = 0

        for cls_name in CLASS_NAMES:
            cid = CLASS_TO_COCO_ID[cls_name]
            cls_gts = [b for b in gt.boxes if b.class_id == cid]
            cls_preds = sorted(
                [b for b in filtered_preds if b.class_id == cid],
                key=lambda b: (-b.confidence, *b.bbox_xyxy),
            )
            matched_gt: set[int] = set()

            for pb in cls_preds:
                best_iou = 0.0
                best_gt_idx = -1
                for g_idx, gb in enumerate(cls_gts):
                    if g_idx in matched_gt:
                        continue
                    iou = compute_iou_xyxy(pb.bbox_xyxy, gb.bbox_xyxy)
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_gt_idx = g_idx
                if best_gt_idx >= 0:
                    matched_gt.add(best_gt_idx)
                    tp_by_class[cls_name] += 1
                    img_tp += 1
                else:
                    fp_by_class[cls_name] += 1
                    img_fp += 1

            unmatched = len(cls_gts) - len(matched_gt)
            fn_by_class[cls_name] += unmatched
            img_fn += unmatched

        per_image_details.append(
            {
                "image_id": gt.image_id,
                "gt_count": gt_total,
                "pred_count": pred_total,
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
            }
        )

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    mae_class_values: list[float] = []

    for cls_name in CLASS_NAMES:
        tp = tp_by_class[cls_name]
        fp = fp_by_class[cls_name]
        fn = fn_by_class[cls_name]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mae_c = float(np.mean(abs_err_by_class[cls_name])) if abs_err_by_class[cls_name] else 0.0

        f1_values.append(f1)
        mae_class_values.append(mae_c)
        per_class[cls_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "mae": round(mae_c, 6),
        }

    total_tp = sum(tp_by_class.values())
    total_fp = sum(fp_by_class.values())
    total_fn = sum(fn_by_class.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    macro_f1 = float(np.mean(f1_values))
    mae_total = float(np.mean(abs_err_total)) if abs_err_total else 0.0
    mae_macro_class = float(np.mean(mae_class_values))
    empty_clean_rate = empty_scenes_clean / empty_scenes_total if empty_scenes_total > 0 else 1.0

    return {
        "conf_threshold": round(conf_threshold, 4),
        "iou_threshold": round(iou_threshold, 4),
        "num_images": len(ground_truths),
        "empty_scenes_total": empty_scenes_total,
        "empty_scenes_clean": empty_scenes_clean,
        "empty_scene_clean_rate": round(empty_clean_rate, 6),
        "macro_f1": round(macro_f1, 6),
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "mae_total": round(mae_total, 6),
        "mae_macro_class": round(mae_macro_class, 6),
        "per_class": per_class,
        "per_image": per_image_details,
    }


def collect_hardware_info(device: str = "cpu") -> dict[str, Any]:
    """Collect OS, CPU, RAM, Python, PyTorch, and Ultralytics runtime specs."""
    import torch
    import ultralytics

    ram_bytes = 0
    try:
        import psutil

        ram_bytes = int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        if hasattr(os, "sysconf"):
            try:
                ram_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except (ValueError, OSError):
                ram_bytes = 0

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 0,
        "ram_gb": round(ram_bytes / (1024**3), 2) if ram_bytes else 0.0,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
    }


def benchmark_latency(
    items: Sequence[Any],
    infer_fn: Callable[[Any], Any],
    device: str = "cpu",
    warmup: int = 5,
) -> dict[str, float]:
    """Measure per-image latency (mean, median/p50, p95, FPS) with warmup and device sync."""
    if not items:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0, "samples": 0}

    for i in range(max(0, warmup)):
        infer_fn(items[i % len(items)])
    synchronize_device(device)

    latencies_ms: list[float] = []
    for item in items:
        synchronize_device(device)
        t0 = time.perf_counter()
        infer_fn(item)
        synchronize_device(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(statistics.mean(latencies_ms))
    median_ms = float(statistics.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "samples": len(latencies_ms),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(median_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
    }
