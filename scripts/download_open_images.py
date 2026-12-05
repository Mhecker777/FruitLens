"""Direct HTTPS downloader for Open Images V5/V7 without fiftyone/MongoDB."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import (  # noqa: E402
    setup_logging,
    write_yolo_bbox_file,
    xyxy_to_yolo,
)
from src.core.constants import CLASS_NAMES, CLASS_TO_YOLO_ID  # noqa: E402

DEFAULT_META_BASE_URL = "https://storage.googleapis.com/openimages/v5"
DEFAULT_TRAIN_META_URL = (
    "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv"
)
DEFAULT_IMAGE_BASE_URL = "https://s3.amazonaws.com/open-images-dataset"

META_FILES: dict[str, str] = {
    "classes": "class-descriptions-boxable.csv",
    "validation": "validation-annotations-bbox.csv",
    "test": "test-annotations-bbox.csv",
}

TARGET_DISPLAY_NAMES: dict[str, str] = {
    "Apple": "apple",
    "Banana": "banana",
    "Pear": "pear",
    "Orange": "orange",
}
EXCLUDE_FROM_NEG_DISPLAY_NAMES: tuple[str, ...] = ("Fruit",)
HARD_NEGATIVE_DISPLAY_NAMES: tuple[str, ...] = (
    "Mango",
    "Box",
    "Container",
    "Tomato",
    "Peach",
    "Pomegranate",
    "Bell pepper",
    "Lemon",
    "Grapefruit",
    "Grape",
    "Cucumber",
    "Pumpkin",
    "Strawberry",
    "Ball",
    "Toy",
)
ORANGE_MIXED_CONFOUNDERS: frozenset[str] = frozenset(
    {"peach", "tomato", "lemon", "grapefruit", "mango"}
)
CLASS_PRIORITY: tuple[str, ...] = ("pear", "banana", "orange", "apple")


def download_file_with_retry(
    url: str,
    dest_path: Path,
    retries: int = 3,
    timeout_s: float = 60.0,
) -> Path:
    """Stream-download a file with retries and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            fh.write(chunk)
            tmp_path.replace(dest_path)
            return dest_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_error}")


def load_mid_mappings(classes_csv: Path) -> tuple[dict[str, int], dict[str, str], set[str]]:
    """Map Open Images MIDs to YOLO IDs (0..3), hard-negative names, and exclusion MIDs."""
    target_mid_to_yolo: dict[str, int] = {}
    neg_mid_to_name: dict[str, str] = {}
    exclude_neg_mids: set[str] = set()

    with classes_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) < 2:
                continue
            mid, display_name = row[0].strip(), row[1].strip()
            if display_name in TARGET_DISPLAY_NAMES:
                cls_name = TARGET_DISPLAY_NAMES[display_name]
                target_mid_to_yolo[mid] = CLASS_TO_YOLO_ID[cls_name]
            elif display_name in HARD_NEGATIVE_DISPLAY_NAMES:
                neg_mid_to_name[mid] = display_name.lower()
            if display_name in EXCLUDE_FROM_NEG_DISPLAY_NAMES:
                exclude_neg_mids.add(mid)

    if len(target_mid_to_yolo) != len(TARGET_DISPLAY_NAMES):
        raise RuntimeError(f"Could not resolve all target MIDs: {target_mid_to_yolo}")
    if not exclude_neg_mids:
        raise RuntimeError("Could not resolve generic 'Fruit' exclusion MID.")
    return target_mid_to_yolo, neg_mid_to_name, exclude_neg_mids


def parse_annotations(
    csv_paths: dict[str, Path],
    target_mid_to_yolo: dict[str, int],
    neg_mid_to_name: dict[str, str],
    exclude_neg_mids: set[str],
) -> tuple[
    dict[tuple[str, str], list[tuple[int, float, float, float, float]]],
    list[tuple[str, str, str]],
    set[tuple[str, str]],
]:
    """Scan Open Images CSVs and filter strict positives and hard negatives."""
    valid_target_boxes: dict[tuple[str, str], list[tuple[int, float, float, float, float]]] = (
        defaultdict(list)
    )
    bad_target_images: set[tuple[str, str]] = set()
    depiction_target_images: set[tuple[str, str]] = set()
    any_target_images: set[tuple[str, str]] = set()
    any_excluded_images: set[tuple[str, str]] = set()
    neg_candidates: dict[tuple[str, str], set[str]] = defaultdict(set)

    for split, csv_path in csv_paths.items():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header:
                continue
            col_idx = {name: i for i, name in enumerate(header)}
            idx_img = col_idx["ImageID"]
            idx_label = col_idx["LabelName"]
            idx_xmin = col_idx["XMin"]
            idx_xmax = col_idx["XMax"]
            idx_ymin = col_idx["YMin"]
            idx_ymax = col_idx["YMax"]
            idx_group = col_idx.get("IsGroupOf")
            idx_depiction = col_idx.get("IsDepiction")

            for row in reader:
                mid = row[idx_label]
                in_target = mid in target_mid_to_yolo
                in_excl = mid in exclude_neg_mids
                in_neg = mid in neg_mid_to_name
                if not (in_target or in_excl or in_neg):
                    continue

                img_key = (split, row[idx_img])
                if in_excl:
                    any_excluded_images.add(img_key)
                if in_target:
                    any_target_images.add(img_key)
                    is_group = idx_group is not None and row[idx_group] == "1"
                    is_depiction = idx_depiction is not None and row[idx_depiction] == "1"
                    if is_depiction:
                        depiction_target_images.add(img_key)
                    if is_group or is_depiction:
                        bad_target_images.add(img_key)
                        continue
                    x1 = float(row[idx_xmin])
                    x2 = float(row[idx_xmax])
                    y1 = float(row[idx_ymin])
                    y2 = float(row[idx_ymax])
                    if x2 <= x1 or y2 <= y1:
                        continue
                    valid_target_boxes[img_key].append((target_mid_to_yolo[mid], x1, y1, x2, y2))
                elif in_neg:
                    neg_candidates[img_key].add(neg_mid_to_name[mid])

    positives: dict[tuple[str, str], list[tuple[int, float, float, float, float]]] = {
        key: boxes
        for key, boxes in valid_target_boxes.items()
        if key not in bad_target_images and boxes
    }

    hard_negatives: list[tuple[str, str, str]] = []
    # Pool 1: Confounders with zero target class AND zero generic 'Fruit' annotations
    for (split, img_id), labels in sorted(neg_candidates.items()):
        img_key = (split, img_id)
        if img_key not in any_target_images and img_key not in any_excluded_images:
            hard_negatives.append((split, img_id, f"confounder:{','.join(sorted(labels))}"))

    # Pool 2: IsDepiction==1 on target classes with zero real (IsDepiction==0) target boxes
    for split, img_id in sorted(depiction_target_images):
        if (split, img_id) not in valid_target_boxes:
            hard_negatives.append((split, img_id, "depiction_only"))

    orange_id = CLASS_TO_YOLO_ID["orange"]
    mixed_orange_keys: set[tuple[str, str]] = {
        key
        for key, boxes in positives.items()
        if any(b[0] == orange_id for b in boxes)
        and bool(neg_candidates.get(key, set()) & ORANGE_MIXED_CONFOUNDERS)
    }

    return positives, hard_negatives, mixed_orange_keys


def select_balanced_samples(
    positives: dict[tuple[str, str], list[tuple[int, float, float, float, float]]],
    hard_negatives: list[tuple[str, str, str]],
    max_positives: int,
    max_negatives: int,
    mixed_orange_keys: set[tuple[str, str]] | None = None,
    max_mixed_orange: int = 250,
) -> tuple[
    list[tuple[str, str, list[tuple[int, float, float, float, float]]]],
    list[tuple[str, str, str]],
]:
    """Select balanced positive images (priority: Pear, mixed Orange, single Banana) + negatives."""
    by_class: dict[str, list[tuple[str, str, int]]] = {name: [] for name in CLASS_NAMES}

    for img_key, boxes in positives.items():
        class_counts: dict[str, int] = defaultdict(int)
        for cls_id, *_ in boxes:
            class_counts[CLASS_NAMES[cls_id]] += 1
        for cls_name, cnt in class_counts.items():
            # Sort key: fewer boxes (single banana / clean shot) first, deterministic by ID
            by_class[cls_name].append((*img_key, cnt))

    for cls_name in CLASS_NAMES:
        by_class[cls_name].sort(key=lambda item: (item[2], item[0], item[1]))

    selected_pos_keys: set[tuple[str, str]] = set()
    selected_pos: list[tuple[str, str, list[tuple[int, float, float, float, float]]]] = []
    per_class_selected: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    pointers: dict[str, int] = {name: 0 for name in CLASS_NAMES}

    # Include up to max_mixed_orange clean scenes with Orange + orange-like confounders
    if mixed_orange_keys and max_mixed_orange > 0:
        for split, img_id in sorted(mixed_orange_keys):
            if len(selected_pos) >= max_positives or len(selected_pos) >= max_mixed_orange:
                break
            img_key = (split, img_id)
            if img_key in positives and img_key not in selected_pos_keys:
                selected_pos_keys.add(img_key)
                boxes = positives[img_key]
                selected_pos.append((split, img_id, boxes))
                for b_cls, *_ in boxes:
                    per_class_selected[CLASS_NAMES[b_cls]] += 1

    # Round-robin by priority so classes stay balanced and Pear / single Banana get priority
    while len(selected_pos) < max_positives:
        added_in_round = False
        # Pick class with fewest selected so far, breaking ties with CLASS_PRIORITY
        ordered = sorted(
            CLASS_PRIORITY,
            key=lambda c: (per_class_selected[c], CLASS_PRIORITY.index(c)),
        )
        for cls_name in ordered:
            if len(selected_pos) >= max_positives:
                break
            candidates = by_class[cls_name]
            idx = pointers[cls_name]
            while idx < len(candidates):
                split, img_id, _ = candidates[idx]
                idx += 1
                if (split, img_id) not in selected_pos_keys:
                    selected_pos_keys.add((split, img_id))
                    boxes = positives[(split, img_id)]
                    selected_pos.append((split, img_id, boxes))
                    for b_cls, *_ in boxes:
                        per_class_selected[CLASS_NAMES[b_cls]] += 1
                    added_in_round = True
                    break
            pointers[cls_name] = idx
        if not added_in_round:
            break

    # Hard negatives: ~88% uniform round-robin across confounder classes, ~12% depiction-only
    confounders = [
        item
        for item in hard_negatives
        if item[2].startswith("confounder:") and (item[0], item[1]) not in positives
    ]
    depictions = [
        item
        for item in hard_negatives
        if item[2] == "depiction_only" and (item[0], item[1]) not in positives
    ]
    dep_quota = (
        min(len(depictions), max(1, int(round(max_negatives * 0.12))))
        if max_negatives > 0 and depictions
        else 0
    )
    conf_quota = max(0, max_negatives - dep_quota)

    neg_order = [name.lower() for name in HARD_NEGATIVE_DISPLAY_NAMES]
    neg_by_class: dict[str, list[tuple[str, str, str]]] = {lbl: [] for lbl in neg_order}
    for item in confounders:
        labels_part = item[2].split(":", 1)[1] if ":" in item[2] else ""
        for raw_lbl in labels_part.split(","):
            lbl = raw_lbl.strip().lower()
            if lbl in neg_by_class:
                neg_by_class[lbl].append(item)

    for lbl in neg_by_class:
        neg_by_class[lbl].sort(key=lambda item: (item[2].count(","), item[0], item[1]))

    selected_neg: list[tuple[str, str, str]] = []
    selected_neg_keys: set[tuple[str, str]] = set(selected_pos_keys) | set(positives.keys())
    neg_pointers: dict[str, int] = {lbl: 0 for lbl in neg_order}
    neg_class_counts: dict[str, int] = {lbl: 0 for lbl in neg_order}

    while len(selected_neg) < conf_quota:
        added_neg = False
        ordered_neg = sorted(
            neg_order,
            key=lambda lbl: (neg_class_counts[lbl], neg_order.index(lbl)),
        )
        for lbl in ordered_neg:
            if len(selected_neg) >= conf_quota:
                break
            candidates = neg_by_class[lbl]
            idx = neg_pointers[lbl]
            while idx < len(candidates):
                split, img_id, reason = candidates[idx]
                idx += 1
                if (split, img_id) not in selected_neg_keys:
                    selected_neg_keys.add((split, img_id))
                    selected_neg.append((split, img_id, reason))
                    labels_part = reason.split(":", 1)[1] if ":" in reason else ""
                    for item_lbl in labels_part.split(","):
                        norm_lbl = item_lbl.strip().lower()
                        if norm_lbl in neg_class_counts:
                            neg_class_counts[norm_lbl] += 1
                    added_neg = True
                    break
            neg_pointers[lbl] = idx
        if not added_neg:
            break

    for split, img_id, reason in depictions:
        if len(selected_neg) >= max_negatives:
            break
        if (split, img_id) not in selected_neg_keys:
            selected_neg_keys.add((split, img_id))
            selected_neg.append((split, img_id, reason))

    if len(selected_neg) < max_negatives:
        for split, img_id, reason in confounders:
            if len(selected_neg) >= max_negatives:
                break
            if (split, img_id) not in selected_neg_keys:
                selected_neg_keys.add((split, img_id))
                selected_neg.append((split, img_id, reason))

    return selected_pos, selected_neg[:max_negatives]


def _download_one_image(
    split: str,
    image_id: str,
    boxes_norm_xyxy: list[tuple[int, float, float, float, float]],
    out_images_dir: Path,
    out_labels_dir: Path,
    image_base_url: str,
    retries: int,
    timeout_s: float,
) -> tuple[bool, str]:
    """Download one Open Images JPEG, verify with PIL, and write YOLO labels."""
    stem = f"oi_{split}_{image_id}"
    img_path = out_images_dir / f"{stem}.jpg"
    lbl_path = out_labels_dir / f"{stem}.txt"

    if img_path.exists() and lbl_path.exists():
        return True, "cached"

    url = f"{image_base_url}/{split}/{image_id}.jpg"
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                raw_bytes = resp.content

            with Image.open(BytesIO(raw_bytes)) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                width, height = rgb.size
                rgb.save(img_path, format="JPEG", quality=95)

            yolo_boxes: list[tuple[int, float, float, float, float]] = []
            for cls_id, x1n, y1n, x2n, y2n in boxes_norm_xyxy:
                converted = xyxy_to_yolo(
                    x1n * width, y1n * height, x2n * width, y2n * height, width, height
                )
                if converted is not None:
                    yolo_boxes.append((cls_id, *converted))

            if boxes_norm_xyxy and not yolo_boxes:
                img_path.unlink(missing_ok=True)
                return False, "invalid_boxes"

            write_yolo_bbox_file(lbl_path, yolo_boxes)
            return True, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            if attempt < retries:
                time.sleep(min(attempt * 0.8, 3.0))
    return False, last_err


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct HTTPS downloader for Open Images V5/V7 (no fiftyone/MongoDB)."
    )
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "external_raw" / "open_images_meta",
        help="Cache directory for Open Images CSV metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "external_processed" / "open_images",
        help="Destination directory for downloaded images and YOLO labels.",
    )
    parser.add_argument("--max-positives", type=int, default=700, help="Max positive images.")
    parser.add_argument("--max-negatives", type=int, default=600, help="Max hard-negative images.")
    parser.add_argument(
        "--max-mixed-orange",
        type=int,
        default=250,
        help="Max clean Orange + confounder (Peach/Tomato/Lemon/Grapefruit/Mango) scenes.",
    )
    parser.add_argument("--workers", type=int, default=16, help="Download worker threads.")
    parser.add_argument("--retries", type=int, default=3, help="HTTP retry attempts.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--force-download-meta",
        action="store_true",
        help="Re-download Open Images CSV metadata even if cached.",
    )
    parser.add_argument(
        "--include-train",
        action="store_true",
        help="Also download/parse Open Images V5 train-annotations-bbox.csv (~1.14 GB).",
    )
    parser.add_argument("--meta-base-url", default=DEFAULT_META_BASE_URL)
    parser.add_argument("--train-meta-url", default=DEFAULT_TRAIN_META_URL)
    parser.add_argument("--image-base-url", default=DEFAULT_IMAGE_BASE_URL)
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)

    args.meta_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir = args.output_dir / "images"
    out_labels_dir = args.output_dir / "labels"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    local_csvs: dict[str, Path] = {}
    for key, filename in META_FILES.items():
        dest = args.meta_dir / filename
        if args.force_download_meta or not dest.exists():
            url = f"{args.meta_base_url.rstrip('/')}/{filename}"
            logger.info("Downloading metadata %s -> %s", url, dest)
            download_file_with_retry(url, dest, retries=args.retries, timeout_s=120.0)
        else:
            logger.info("Using cached metadata: %s", dest)
        local_csvs[key] = dest

    if args.include_train:
        train_dest = args.meta_dir / "train-annotations-bbox.csv"
        if args.force_download_meta or not train_dest.exists():
            logger.info("Downloading train metadata %s -> %s", args.train_meta_url, train_dest)
            download_file_with_retry(
                args.train_meta_url, train_dest, retries=args.retries, timeout_s=300.0
            )
        else:
            logger.info("Using cached metadata: %s", train_dest)
        local_csvs["train"] = train_dest

    target_mid_to_yolo, neg_mid_to_name, exclude_neg_mids = load_mid_mappings(local_csvs["classes"])
    logger.info(
        "Target MIDs: %s | Negative MIDs: %s | Exclude MIDs: %s",
        target_mid_to_yolo,
        neg_mid_to_name,
        sorted(exclude_neg_mids),
    )

    ann_csvs = {"validation": local_csvs["validation"], "test": local_csvs["test"]}
    if "train" in local_csvs:
        ann_csvs["train"] = local_csvs["train"]

    positives, hard_negatives, mixed_orange_keys = parse_annotations(
        ann_csvs,
        target_mid_to_yolo=target_mid_to_yolo,
        neg_mid_to_name=neg_mid_to_name,
        exclude_neg_mids=exclude_neg_mids,
    )
    logger.info(
        "Filtered candidates: %d clean positives (IsGroupOf=0, IsDepiction=0, %d mixed Orange), "
        "%d hard negatives",
        len(positives),
        len(mixed_orange_keys),
        len(hard_negatives),
    )

    selected_pos, selected_neg = select_balanced_samples(
        positives=positives,
        hard_negatives=hard_negatives,
        max_positives=args.max_positives,
        max_negatives=args.max_negatives,
        mixed_orange_keys=mixed_orange_keys,
        max_mixed_orange=args.max_mixed_orange,
    )
    mixed_orange_selected = sum(
        1 for split, img_id, _ in selected_pos if (split, img_id) in mixed_orange_keys
    )
    logger.info(
        "Selected %d positives (%d mixed Orange+confounder) and %d hard negatives.",
        len(selected_pos),
        mixed_orange_selected,
        len(selected_neg),
    )

    tasks: list[tuple[str, str, list[tuple[int, float, float, float, float]]]] = [
        *selected_pos,
        *((split, img_id, []) for split, img_id, _ in selected_neg),
    ]
    expected_stems = {f"oi_{split}_{img_id}" for split, img_id, _ in tasks}
    for folder in (out_images_dir, out_labels_dir):
        for stale in folder.iterdir():
            if stale.is_file() and stale.stem not in expected_stems:
                stale.unlink(missing_ok=True)

    ok_count = 0
    fail_count = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                _download_one_image,
                split,
                img_id,
                boxes,
                out_images_dir,
                out_labels_dir,
                args.image_base_url.rstrip("/"),
                args.retries,
                args.timeout,
            )
            for split, img_id, boxes in tasks
        ]
        for idx, future in enumerate(as_completed(futures), start=1):
            ok, status = future.result()
            if ok:
                ok_count += 1
            else:
                fail_count += 1
                logger.debug("Download failed: %s", status)
            if idx % 100 == 0 or idx == len(futures):
                logger.info(
                    "Progress: %d/%d (ok=%d, failed=%d)", idx, len(futures), ok_count, fail_count
                )

    manifest = {
        "positives_selected": len(selected_pos),
        "negatives_selected": len(selected_neg),
        "downloaded_ok": ok_count,
        "failed": fail_count,
        "hard_negative_reasons": {
            f"oi_{split}_{img_id}": reason for split, img_id, reason in selected_neg
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Done. Saved Open Images dataset to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
