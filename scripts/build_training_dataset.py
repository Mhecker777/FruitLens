"""Build YOLO bbox datasets for Stage 1 (external) and Stage 2 (own + curated external)."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import (  # noqa: E402
    IMAGE_EXTENSIONS,
    extract_scene_name,
    parse_yolo_bbox_file,
    setup_logging,
    write_ultralytics_yaml,
    write_yolo_bbox_file,
    xyxy_to_yolo,
)
from src.core.constants import CLASS_NAMES, CLASS_TO_YOLO_ID  # noqa: E402

LVIS_TARGET_SYNONYMS: dict[str, int] = {
    "apple": CLASS_TO_YOLO_ID["apple"],
    "banana": CLASS_TO_YOLO_ID["banana"],
    "pear": CLASS_TO_YOLO_ID["pear"],
    "orange": CLASS_TO_YOLO_ID["orange"],
    "orange/orange fruit": CLASS_TO_YOLO_ID["orange"],
}

LVIS_HARD_NEGATIVE_NAMES: frozenset[str] = frozenset(
    {
        "clementine",
        "lemon",
        "lime",
        "tangerine",
        "mandarin orange",
        "grapefruit",
        "tomato",
        "peach",
        "persimmon",
        "bell pepper/capsicum",
        "grape",
        "pumpkin",
        "cucumber/cuke",
        "avocado",
        "strawberry",
        "cantaloup/cantaloupe",
        "melon",
        "papaya",
    }
)

LVIS_HARD_NEG_PRIORITY: tuple[str, ...] = (
    "persimmon",
    "mandarin orange",
    "clementine",
    "tomato",
    "bell pepper/capsicum",
    "lemon",
    "lime",
    "grape",
    "peach",
)

LVIS_ORANGE_CONFOUNDERS: frozenset[str] = frozenset(
    {
        "tomato",
        "peach",
        "lemon",
        "clementine",
        "mandarin orange",
        "persimmon",
        "bell pepper/capsicum",
    }
)
LVIS_MIN_BOX_SIDE = 0.025
LVIS_MIN_BOX_AREA = 0.001
LVIS_MAX_BOXES_PER_IMAGE = 25


@dataclass(frozen=True)
class SampleRecord:
    """Single image + validated YOLO boxes entry from an external or own dataset."""

    sample_id: str
    source: str
    image_path: Path
    boxes: tuple[tuple[int, float, float, float, float], ...]
    is_hard_negative: bool = False


def _find_matching_image(
    stem_dir: Path, stem: str, explicit_filename: str | None = None
) -> Path | None:
    if explicit_filename:
        candidate = stem_dir / explicit_filename
        if candidate.exists():
            return candidate
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG"):
        candidate = stem_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_kaggle_starter(kaggle_dir: Path, logger) -> list[SampleRecord]:
    """Parse Pascal VOC XML annotations from data/external_raw/kaggle_starter."""
    if not kaggle_dir.exists():
        logger.warning("Kaggle starter dir not found: %s", kaggle_dir)
        return []

    records: list[SampleRecord] = []
    xml_files = sorted(kaggle_dir.rglob("*.xml"))
    skipped_single_banana = 0
    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError as exc:
            logger.warning("Skipping invalid XML %s: %s", xml_path, exc)
            continue

        filename = root.findtext("filename")
        img_path = _find_matching_image(xml_path.parent, xml_path.stem, filename)
        if img_path is None:
            continue

        with Image.open(img_path) as img:
            width, height = ImageOps.exif_transpose(img).size

        boxes: list[tuple[int, float, float, float, float]] = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            if name not in CLASS_TO_YOLO_ID:
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            try:
                x1 = float(bnd.findtext("xmin") or 0.0)
                y1 = float(bnd.findtext("ymin") or 0.0)
                x2 = float(bnd.findtext("xmax") or 0.0)
                y2 = float(bnd.findtext("ymax") or 0.0)
            except ValueError:
                continue
            converted = xyxy_to_yolo(x1, y1, x2, y2, width, height)
            if converted is not None:
                boxes.append((CLASS_TO_YOLO_ID[name], *converted))

        banana_id = CLASS_TO_YOLO_ID["banana"]
        if boxes and sum(1 for b in boxes if b[0] == banana_id) == 1:
            skipped_single_banana += 1
            continue

        if boxes:
            rel_tag = xml_path.parent.name
            records.append(
                SampleRecord(
                    sample_id=f"kaggle_{rel_tag}_{xml_path.stem}",
                    source="kaggle_starter",
                    image_path=img_path,
                    boxes=tuple(boxes),
                    is_hard_negative=False,
                )
            )
    logger.info(
        "Loaded %d samples from kaggle_starter (skipped %d single-box banana bunch frames).",
        len(records),
        skipped_single_banana,
    )
    return records


def load_lvis_fruits(
    lvis_dir: Path,
    max_positives: int,
    max_negatives: int,
    seed: int,
    logger,
) -> list[SampleRecord]:
    """Load balanced positive samples + hard negatives from data/external_raw/lvis_fruits."""
    data_yaml = lvis_dir / "data.yaml"
    if not data_yaml.exists():
        logger.warning("LVIS data.yaml not found: %s", data_yaml)
        return []

    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_names = meta.get("names", {})
    if isinstance(raw_names, list):
        id_to_name = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        id_to_name = {int(k): str(v) for k, v in raw_names.items()}

    lvis_to_yolo: dict[int, int] = {}
    hard_neg_id_to_name: dict[int, str] = {}
    for lvis_id, raw_name in id_to_name.items():
        norm = raw_name.strip().lower()
        if norm in LVIS_TARGET_SYNONYMS:
            lvis_to_yolo[lvis_id] = LVIS_TARGET_SYNONYMS[norm]
        elif norm in LVIS_HARD_NEGATIVE_NAMES:
            hard_neg_id_to_name[lvis_id] = norm

    pos_candidates: list[SampleRecord] = []
    orange_confounder_ids: set[str] = set()
    neg_candidates: list[tuple[SampleRecord, tuple[str, ...]]] = []
    seen_base_keys: set[str] = set()

    images_root = lvis_dir / "images"
    labels_root = lvis_dir / "labels"
    for img_path in sorted(images_root.rglob("*")):
        if not img_path.is_file() or img_path.name.startswith("."):
            continue
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel_img = img_path.relative_to(images_root)
        lbl_path = (labels_root / rel_img).with_suffix(".txt")
        if not lbl_path.exists():
            continue
        split_tag = rel_img.parts[0] if rel_img.parts else "root"

        # Deduplicate Roboflow augmented/hash variants sharing the same original image prefix
        base_key = img_path.stem.split(".rf.")[0]
        if base_key in seen_base_keys:
            continue

        target_boxes: list[tuple[int, float, float, float, float]] = []
        has_any_target = False
        matched_hard_negs: set[str] = set()

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            raw_cls = int(float(parts[0]))
            if raw_cls in lvis_to_yolo:
                has_any_target = True
                if len(parts) == 5:
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                    x1, x2 = cx - bw * 0.5, cx + bw * 0.5
                    y1, y2 = cy - bh * 0.5, cy + bh * 0.5
                else:
                    coords = [float(v) for v in parts[1:]]
                    if len(coords) < 6 or len(coords) % 2 != 0:
                        continue
                    xs, ys = coords[0::2], coords[1::2]
                    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                norm_box = xyxy_to_yolo(x1, y1, x2, y2, 1.0, 1.0)
                if norm_box is not None:
                    _, _, bw_norm, bh_norm = norm_box
                    if (
                        bw_norm >= LVIS_MIN_BOX_SIDE
                        and bh_norm >= LVIS_MIN_BOX_SIDE
                        and (bw_norm * bh_norm) >= LVIS_MIN_BOX_AREA
                    ):
                        target_boxes.append((lvis_to_yolo[raw_cls], *norm_box))
            elif raw_cls in hard_neg_id_to_name:
                matched_hard_negs.add(hard_neg_id_to_name[raw_cls])

        if has_any_target:
            if 1 <= len(target_boxes) <= LVIS_MAX_BOXES_PER_IMAGE:
                seen_base_keys.add(base_key)
                rec = SampleRecord(
                    sample_id=f"lvis_{split_tag}_{img_path.stem}",
                    source="lvis_fruits",
                    image_path=img_path,
                    boxes=tuple(target_boxes),
                    is_hard_negative=False,
                )
                pos_candidates.append(rec)
                orange_id = CLASS_TO_YOLO_ID["orange"]
                if (
                    any(b[0] == orange_id for b in target_boxes)
                    and (matched_hard_negs & LVIS_ORANGE_CONFOUNDERS)
                ):
                    orange_confounder_ids.add(rec.sample_id)
        elif matched_hard_negs:
            seen_base_keys.add(base_key)
            neg_candidates.append(
                (
                    SampleRecord(
                        sample_id=f"lvis_neg_{split_tag}_{img_path.stem}",
                        source="lvis_fruits_neg",
                        image_path=img_path,
                        boxes=(),
                        is_hard_negative=True,
                    ),
                    tuple(sorted(matched_hard_negs)),
                )
            )

    rng = random.Random(seed)
    banana_id = CLASS_TO_YOLO_ID["banana"]

    # 1. Mandatory inclusion of mixed orange + confounder scenes
    mixed_orange_recs = [rec for rec in pos_candidates if rec.sample_id in orange_confounder_ids]
    rng.shuffle(mixed_orange_recs)
    selected_pos: list[SampleRecord] = mixed_orange_recs[:max_positives]
    selected_pos_ids: set[str] = {rec.sample_id for rec in selected_pos}

    # 2. Priority sampling for pear, banana (>=3 separated boxes first), orange, then apple
    priority_order = ("pear", "banana", "orange", "apple")
    by_class: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in pos_candidates:
        if rec.sample_id in selected_pos_ids:
            continue
        cls_counts = Counter(b[0] for b in rec.boxes)
        # Assign to highest-priority class present in the image
        for cls_name in priority_order:
            cid = CLASS_TO_YOLO_ID[cls_name]
            if cls_counts[cid] > 0:
                by_class[cid].append(rec)
                break

    for cid, bucket in by_class.items():
        rng.shuffle(bucket)
        if cid == banana_id:
            # Prioritize multi-banana bunch scenes (>=3 separated boxes) before 1-2 box shots
            bucket.sort(
                key=lambda r: -(sum(1 for b in r.boxes if b[0] == banana_id) >= 3)
            )

    class_pointers = {cid: 0 for cid in range(len(CLASS_NAMES))}
    while len(selected_pos) < max_positives:
        progressed = False
        for cls_name in priority_order:
            cid = CLASS_TO_YOLO_ID[cls_name]
            bucket = by_class.get(cid, [])
            if class_pointers[cid] < len(bucket) and len(selected_pos) < max_positives:
                rec = bucket[class_pointers[cid]]
                class_pointers[cid] += 1
                if rec.sample_id not in selected_pos_ids:
                    selected_pos_ids.add(rec.sample_id)
                    selected_pos.append(rec)
                progressed = True
        if not progressed:
            break

    multi_banana_selected = sum(
        1 for rec in selected_pos if sum(1 for b in rec.boxes if b[0] == banana_id) >= 3
    )
    logger.info(
        "LVIS priority stats: %d mixed orange+confounder, %d multi-banana (>=3 boxes).",
        sum(1 for rec in selected_pos if rec.sample_id in orange_confounder_ids),
        multi_banana_selected,
    )

    # Balanced round-robin selection of hard negatives by confounder class
    remaining_neg_classes = sorted(LVIS_HARD_NEGATIVE_NAMES - set(LVIS_HARD_NEG_PRIORITY))
    neg_priority_order = [*LVIS_HARD_NEG_PRIORITY, *remaining_neg_classes]
    neg_by_class: dict[str, list[SampleRecord]] = {name: [] for name in neg_priority_order}
    for rec, matched_names in neg_candidates:
        for neg_name in matched_names:
            if neg_name in neg_by_class:
                neg_by_class[neg_name].append(rec)

    for bucket in neg_by_class.values():
        rng.shuffle(bucket)

    selected_neg: list[SampleRecord] = []
    selected_neg_ids: set[str] = set()
    neg_pointers: dict[str, int] = {name: 0 for name in neg_priority_order}
    while len(selected_neg) < max_negatives:
        progressed = False
        for neg_name in neg_priority_order:
            if len(selected_neg) >= max_negatives:
                break
            bucket = neg_by_class[neg_name]
            idx = neg_pointers[neg_name]
            while idx < len(bucket):
                candidate = bucket[idx]
                idx += 1
                if candidate.sample_id not in selected_neg_ids:
                    selected_neg_ids.add(candidate.sample_id)
                    selected_neg.append(candidate)
                    progressed = True
                    break
            neg_pointers[neg_name] = idx
        if not progressed:
            break

    logger.info(
        "Loaded LVIS fruits: %d positives (from %d candidates), %d hard negatives (from %d).",
        len(selected_pos),
        len(pos_candidates),
        len(selected_neg),
        len(neg_candidates),
    )
    return selected_pos + selected_neg


def load_open_images_processed(oi_dir: Path, logger) -> list[SampleRecord]:
    """Load downloaded Open Images dataset from data/external_processed/open_images."""
    images_dir = oi_dir / "images"
    labels_dir = oi_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        logger.warning("Open Images processed dir not found (skipping): %s", oi_dir)
        return []

    records: list[SampleRecord] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        boxes = parse_yolo_bbox_file(lbl_path)
        records.append(
            SampleRecord(
                sample_id=f"oi_{img_path.stem}",
                source="open_images" if boxes else "open_images_neg",
                image_path=img_path,
                boxes=tuple(boxes),
                is_hard_negative=len(boxes) == 0,
            )
        )
    logger.info("Loaded %d samples from open_images.", len(records))
    return records


def _apply_sensor_degradation(
    src_path: Path,
    dest_path: Path,
    rng: np.random.Generator,
    severity: str,
) -> None:
    """Apply deterministic sensor noise, blur, brightness shift, and JPEG compression."""
    with Image.open(src_path) as img:
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.float32)

    if severity == "moderate":
        sigma = float(rng.uniform(8.0, 22.0))
        bright = float(rng.uniform(0.84, 1.12))
        blur_prob = 0.40
        blur_k = 3
        jpeg_q = int(rng.integers(36, 62))
    else:
        sigma = float(rng.uniform(22.0, 36.0))
        bright = float(rng.uniform(0.68, 0.94))
        blur_prob = 0.65
        blur_k = 5
        jpeg_q = int(rng.integers(22, 38))

    out = rgb * bright
    if rng.random() < blur_prob:
        out = cv2.GaussianBlur(out, (blur_k, blur_k), 0)

    noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    out_u8 = np.clip(out + noise, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        dest_path.write_bytes(enc.tobytes())
    else:
        cv2.imwrite(str(dest_path), bgr)


def _materialize_split(
    records: list[SampleRecord],
    images_out: Path,
    labels_out: Path,
    prefix: str = "",
    noise_mod_frac: float = 0.0,
    noise_heavy_frac: float = 0.0,
    noise_seed: int = 42,
) -> dict[str, int]:
    """Copy images and write validated YOLO bbox labels to a split directory."""
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    noise_rng = np.random.default_rng(noise_seed)

    for idx, rec in enumerate(records):
        name_stem = f"{prefix}{rec.sample_id}" if prefix else rec.sample_id
        # Ensure unique filename even if duplicate sample_id appears
        dest_img = images_out / f"{name_stem}.jpg"
        if dest_img.exists():
            dest_img = images_out / f"{name_stem}_{idx:04d}.jpg"
        dest_lbl = labels_out / f"{dest_img.stem}.txt"

        p_roll = float(noise_rng.random()) if (noise_mod_frac > 0 or noise_heavy_frac > 0) else 1.0
        if p_roll < noise_heavy_frac:
            _apply_sensor_degradation(rec.image_path, dest_img, noise_rng, severity="heavy")
            stats["noisy_heavy"] += 1
        elif p_roll < (noise_heavy_frac + noise_mod_frac):
            _apply_sensor_degradation(rec.image_path, dest_img, noise_rng, severity="moderate")
            stats["noisy_moderate"] += 1
        elif rec.image_path.suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copy2(rec.image_path, dest_img)
        else:
            with Image.open(rec.image_path) as img:
                ImageOps.exif_transpose(img).convert("RGB").save(
                    dest_img, format="JPEG", quality=95
                )

        write_yolo_bbox_file(dest_lbl, list(rec.boxes))
        stats["images"] += 1
        if rec.is_hard_negative or not rec.boxes:
            stats["negatives"] += 1
        else:
            stats["positives"] += 1
            for cls_id, *_ in rec.boxes:
                stats[f"boxes_{CLASS_NAMES[cls_id]}"] += 1

    return dict(stats)


def build_stage1(args: argparse.Namespace, logger) -> int:
    """Build Stage 1 dataset (external sources only, 90/10 train/val)."""
    records: list[SampleRecord] = []
    records.extend(load_kaggle_starter(args.kaggle_dir, logger))
    records.extend(
        load_lvis_fruits(
            args.lvis_dir,
            max_positives=args.lvis_max_positives,
            max_negatives=args.lvis_max_negatives,
            seed=args.seed,
            logger=logger,
        )
    )
    records.extend(load_open_images_processed(args.open_images_dir, logger))

    if not records:
        raise RuntimeError("No Stage 1 records found from any external source.")

    # Stratified 90/10 split by primary class or hard_negative
    rng = random.Random(args.seed)
    strata: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        if rec.is_hard_negative or not rec.boxes:
            strata["neg"].append(rec)
        else:
            primary_cls = Counter(b[0] for b in rec.boxes).most_common(1)[0][0]
            strata[CLASS_NAMES[primary_cls]].append(rec)

    train_records: list[SampleRecord] = []
    val_records: list[SampleRecord] = []
    for bucket in strata.values():
        rng.shuffle(bucket)
        val_count = max(1, int(round(len(bucket) * 0.10))) if len(bucket) >= 5 else 0
        val_records.extend(bucket[:val_count])
        train_records.extend(bucket[val_count:])

    out_dir = args.stage1_out
    if out_dir.exists():
        shutil.rmtree(out_dir)

    train_stats = _materialize_split(
        train_records, out_dir / "images" / "train", out_dir / "labels" / "train"
    )
    val_stats = _materialize_split(
        val_records, out_dir / "images" / "val", out_dir / "labels" / "val"
    )

    write_ultralytics_yaml(args.stage1_yaml, out_dir)
    meta = {
        "stage": 1,
        "seed": args.seed,
        "train": train_stats,
        "val": val_stats,
    }
    (out_dir / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Stage 1 complete: train=%s | val=%s", train_stats, val_stats)
    logger.info("Wrote YAML: %s", args.stage1_yaml)
    return 0


def _load_yolo_folder_records(folder: Path, source_name: str) -> list[SampleRecord]:
    images_dir = folder / "images"
    labels_dir = folder / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected images/ and labels/ under {folder}")

    records: list[SampleRecord] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        boxes = parse_yolo_bbox_file(lbl_path)
        records.append(
            SampleRecord(
                sample_id=img_path.stem,
                source=source_name,
                image_path=img_path,
                boxes=tuple(boxes),
                is_hard_negative=len(boxes) == 0,
            )
        )
    return records


def build_stage2(args: argparse.Namespace, logger) -> int:
    """Build Stage 2 dataset: own_train (2x) + hard external pos + external neg; val=own_val."""
    own_train = _load_yolo_folder_records(args.own_train_dir, "own_train")
    own_val = _load_yolo_folder_records(args.own_val_dir, "own_val")
    if not own_train or not own_val:
        raise RuntimeError("own_train and own_val must both be non-empty.")

    # Hard anti-leakage assertion on scenes
    train_scenes = {extract_scene_name(r.image_path) for r in own_train}
    val_scenes = {extract_scene_name(r.image_path) for r in own_val}
    overlap = train_scenes & val_scenes
    if overlap:
        raise AssertionError(
            f"Scene leakage detected between own_train and own_val: {sorted(overlap)}"
        )

    # Gather external pool from stage1 train (NEVER own_val or stage1 val if avoidable)
    ext_pos_pool: list[SampleRecord] = []
    ext_neg_pool: list[SampleRecord] = []
    stage1_train_imgs = args.stage1_out / "images" / "train"
    stage1_train_lbls = args.stage1_out / "labels" / "train"
    if stage1_train_imgs.exists() and stage1_train_lbls.exists():
        for img_path in sorted(stage1_train_imgs.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            boxes = parse_yolo_bbox_file(stage1_train_lbls / f"{img_path.stem}.txt")
            rec = SampleRecord(
                sample_id=img_path.stem,
                source="ext_stage1",
                image_path=img_path,
                boxes=tuple(boxes),
                is_hard_negative=len(boxes) == 0,
            )
            if boxes:
                ext_pos_pool.append(rec)
            else:
                ext_neg_pool.append(rec)
    else:
        logger.warning(
            "Stage 1 train folder not found at %s; reading external raw directly.",
            stage1_train_imgs,
        )
        all_ext = (
            load_kaggle_starter(args.kaggle_dir, logger)
            + load_lvis_fruits(args.lvis_dir, 600, 150, args.seed, logger)
            + load_open_images_processed(args.open_images_dir, logger)
        )
        ext_pos_pool = [r for r in all_ext if r.boxes]
        ext_neg_pool = [r for r in all_ext if not r.boxes]

    banana_id = CLASS_TO_YOLO_ID["banana"]
    filtered_ext_pos: list[SampleRecord] = []
    skipped_banana_bunches = 0
    for rec in ext_pos_pool:
        banana_boxes = [b for b in rec.boxes if b[0] == banana_id]
        if 1 <= len(banana_boxes) <= 2:
            skipped_banana_bunches += 1
            continue
        filtered_ext_pos.append(rec)
    ext_pos_pool = filtered_ext_pos
    logger.info(
        "Stage 2 external positive pool: %d kept (filtered out %d 1-2 box banana frames).",
        len(ext_pos_pool),
        skipped_banana_bunches,
    )

    rng = random.Random(args.seed)
    rng.shuffle(ext_pos_pool)
    rng.shuffle(ext_neg_pool)

    # Class-balanced selection across all 4 fruit classes (prioritizing multi-object scenes)
    target_pos = args.stage2_ext_positives
    selected_ids: set[str] = set()
    sampled_ext_pos: list[SampleRecord] = []

    per_class_buckets: dict[int, list[SampleRecord]] = {cls_id: [] for cls_id in (3, 2, 1, 0)}
    for rec in ext_pos_pool:
        rec_classes = {b[0] for b in rec.boxes}
        for cls_id in per_class_buckets:
            if cls_id in rec_classes:
                per_class_buckets[cls_id].append(rec)
    for cls_id in per_class_buckets:
        per_class_buckets[cls_id].sort(key=lambda r: -(len(r.boxes) >= 2))

    bucket_cursors = {cls_id: 0 for cls_id in per_class_buckets}
    while len(sampled_ext_pos) < target_pos:
        progressed = False
        for cls_id in (3, 2, 1, 0):  # minority-first: orange, pear, banana, apple
            bucket = per_class_buckets[cls_id]
            while bucket_cursors[cls_id] < len(bucket):
                cand = bucket[bucket_cursors[cls_id]]
                bucket_cursors[cls_id] += 1
                if cand.sample_id not in selected_ids:
                    selected_ids.add(cand.sample_id)
                    sampled_ext_pos.append(cand)
                    progressed = True
                    break
            if len(sampled_ext_pos) >= target_pos:
                break
        if not progressed:
            break

    sampled_ext_neg = ext_neg_pool[: args.stage2_ext_negatives]

    out_dir = args.stage2_out
    if out_dir.exists():
        shutil.rmtree(out_dir)

    train_images = out_dir / "images" / "train"
    train_labels = out_dir / "labels" / "train"
    val_images = out_dir / "images" / "val"
    val_labels = out_dir / "labels" / "val"

    use_noise = bool(getattr(args, "noise_augment", False))
    stats_r1 = _materialize_split(own_train, train_images, train_labels, prefix="own_r1__")
    stats_r2 = _materialize_split(
        own_train,
        train_images,
        train_labels,
        prefix="own_r2__",
        noise_mod_frac=0.50 if use_noise else 0.0,
        noise_heavy_frac=0.25 if use_noise else 0.0,
        noise_seed=args.seed + 101,
    )
    stats_ext = _materialize_split(
        sampled_ext_pos + sampled_ext_neg,
        train_images,
        train_labels,
        prefix="ext__",
        noise_mod_frac=0.30 if use_noise else 0.0,
        noise_heavy_frac=0.15 if use_noise else 0.0,
        noise_seed=args.seed + 202,
    )
    val_stats = _materialize_split(own_val, val_images, val_labels)

    write_ultralytics_yaml(args.stage2_yaml, out_dir)
    meta = {
        "stage": 2,
        "seed": args.seed,
        "own_train_2x": {"r1": stats_r1, "r2": stats_r2},
        "external_curated": stats_ext,
        "own_val": val_stats,
    }
    (out_dir / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(
        "Stage 2 complete: own_train(2x)=%d imgs, ext=%d imgs, own_val=%d imgs",
        stats_r1.get("images", 0) + stats_r2.get("images", 0),
        stats_ext.get("images", 0),
        val_stats.get("images", 0),
    )
    logger.info("Wrote YAML: %s", args.stage2_yaml)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build YOLO bbox datasets for Stage 1 or Stage 2.")
    parser.add_argument(
        "--stage", type=int, required=True, choices=[1, 2], help="Training stage (1 or 2)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--kaggle-dir", type=Path, default=PROJECT_ROOT / "data" / "external_raw" / "kaggle_starter"
    )
    parser.add_argument(
        "--lvis-dir", type=Path, default=PROJECT_ROOT / "data" / "external_raw" / "lvis_fruits"
    )
    parser.add_argument(
        "--open-images-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "external_processed" / "open_images",
    )
    parser.add_argument("--lvis-max-positives", type=int, default=2200)
    parser.add_argument("--lvis-max-negatives", type=int, default=900)
    parser.add_argument("--stage1-out", type=Path, default=PROJECT_ROOT / "data" / "stage1_bbox")
    parser.add_argument(
        "--stage1-yaml", type=Path, default=PROJECT_ROOT / "configs" / "data_stage1.yaml"
    )
    parser.add_argument("--own-train-dir", type=Path, default=PROJECT_ROOT / "data" / "own_train")
    parser.add_argument("--own-val-dir", type=Path, default=PROJECT_ROOT / "data" / "own_val")
    parser.add_argument("--stage2-out", type=Path, default=PROJECT_ROOT / "data" / "stage2_bbox")
    parser.add_argument(
        "--stage2-yaml", type=Path, default=PROJECT_ROOT / "configs" / "data_stage2.yaml"
    )
    parser.add_argument("--stage2-ext-positives", type=int, default=200)
    parser.add_argument("--stage2-ext-negatives", type=int, default=100)
    parser.add_argument(
        "--noise-augment",
        action="store_true",
        help="Add deterministic moderate/heavy noise, blur, and JPEG artifacts to Stage 2 train.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    if args.stage == 1:
        return build_stage1(args, logger)
    return build_stage2(args, logger)


if __name__ == "__main__":
    raise SystemExit(main())
