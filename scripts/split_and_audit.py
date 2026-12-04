"""GroupSplit own reviewed dataset by scene, audit PDF minimums & leakage, and render collages."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import (  # noqa: E402
    IMAGE_EXTENSIONS,
    compute_dhash,
    extract_scene_name,
    parse_xanylabeling_json,
    parse_yolo_bbox_file,
    setup_logging,
    write_yolo_bbox_file,
)
from src.core.constants import CLASS_COLORS, CLASS_NAMES  # noqa: E402

PDF_MINIMUMS: dict[str, dict[str, int]] = {
    "total": {"images": 200, "positives": 160, "negatives": 40, "per_class": 60},
    "own_train": {"images": 150, "negatives": 30, "per_class": 40},
    "own_val": {"images": 50, "negatives": 10, "per_class": 15},
}


@dataclass(frozen=True)
class OwnItem:
    """Single reviewed own image with its scene ID, boxes, and perceptual dHash."""

    image_path: Path
    scene: str
    boxes: tuple[tuple[int, float, float, float, float], ...]
    dhash: imagehash.ImageHash

    @property
    def is_negative(self) -> bool:
        return len(self.boxes) == 0


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    stripped = hex_color.lstrip("#")
    r, g, b = int(stripped[0:2], 16), int(stripped[2:4], 16), int(stripped[4:6], 16)
    return (b, g, r)


def load_reviewed_items(input_dir: Path, logger) -> list[OwnItem]:
    """Read reviewed images and annotations (X-AnyLabeling JSON prioritized over YOLO .txt)."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Reviewed input dir not found: {input_dir}")

    img_paths = [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not img_paths:
        raise RuntimeError(f"No images found in {input_dir}")

    items: list[OwnItem] = []
    json_used = 0
    txt_used = 0

    for img_path in img_paths:
        scene = extract_scene_name(img_path)
        json_path = img_path.with_suffix(".json")
        txt_path = img_path.with_suffix(".txt")

        with Image.open(img_path) as img:
            w, h = ImageOps.exif_transpose(img).size

        if json_path.exists():
            boxes = parse_xanylabeling_json(json_path, image_width=w, image_height=h)
            json_used += 1
        elif txt_path.exists():
            boxes = parse_yolo_bbox_file(txt_path)
            txt_used += 1
        elif scene.startswith("neg_"):
            boxes = []
        else:
            raise FileNotFoundError(
                f"Missing annotation (.json or .txt) for positive image: {img_path}"
            )

        items.append(
            OwnItem(
                image_path=img_path,
                scene=scene,
                boxes=tuple(boxes),
                dhash=compute_dhash(img_path),
            )
        )

    logger.info(
        "Loaded %d reviewed images (from JSON=%d, from TXT=%d).",
        len(items),
        json_used,
        txt_used,
    )
    return items


def compute_split_stats(items: list[OwnItem]) -> dict[str, object]:
    """Compute image counts, pos/neg split, scenes, and per-class instance counts."""
    class_counts = {name: 0 for name in CLASS_NAMES}
    positives = 0
    negatives = 0
    scenes: set[str] = set()

    for item in items:
        scenes.add(item.scene)
        if item.is_negative:
            negatives += 1
        else:
            positives += 1
            for cls_id, *_ in item.boxes:
                class_counts[CLASS_NAMES[cls_id]] += 1

    return {
        "images": len(items),
        "positives": positives,
        "negatives": negatives,
        "scenes": len(scenes),
        "class_instances": class_counts,
    }


def meets_pdf_minimums(
    total_stats: dict[str, object],
    train_stats: dict[str, object],
    val_stats: dict[str, object],
) -> tuple[bool, list[str]]:
    """Verify all hard PDF minimums for total, own_train, and own_val."""
    failures: list[str] = []

    if total_stats["images"] < PDF_MINIMUMS["total"]["images"]:
        failures.append(f"total.images={total_stats['images']} < 200")
    if total_stats["positives"] < PDF_MINIMUMS["total"]["positives"]:
        failures.append(f"total.positives={total_stats['positives']} < 160")
    if total_stats["negatives"] < PDF_MINIMUMS["total"]["negatives"]:
        failures.append(f"total.negatives={total_stats['negatives']} < 40")
    for cls_name in CLASS_NAMES:
        cnt = total_stats["class_instances"][cls_name]
        if cnt < PDF_MINIMUMS["total"]["per_class"]:
            failures.append(f"total.{cls_name}={cnt} < 60")

    if train_stats["images"] < PDF_MINIMUMS["own_train"]["images"]:
        failures.append(f"own_train.images={train_stats['images']} < 150")
    if train_stats["negatives"] < PDF_MINIMUMS["own_train"]["negatives"]:
        failures.append(f"own_train.negatives={train_stats['negatives']} < 30")
    for cls_name in CLASS_NAMES:
        cnt = train_stats["class_instances"][cls_name]
        if cnt < PDF_MINIMUMS["own_train"]["per_class"]:
            failures.append(f"own_train.{cls_name}={cnt} < 40")

    if val_stats["images"] < PDF_MINIMUMS["own_val"]["images"]:
        failures.append(f"own_val.images={val_stats['images']} < 50")
    if val_stats["negatives"] < PDF_MINIMUMS["own_val"]["negatives"]:
        failures.append(f"own_val.negatives={val_stats['negatives']} < 10")
    for cls_name in CLASS_NAMES:
        cnt = val_stats["class_instances"][cls_name]
        if cnt < PDF_MINIMUMS["own_val"]["per_class"]:
            failures.append(f"own_val.{cls_name}={cnt} < 15")

    return len(failures) == 0, failures


def stratified_group_split(
    items: list[OwnItem],
    val_ratio: float,
    max_seeds: int,
    allow_below_min: bool,
    logger,
) -> tuple[list[OwnItem], list[OwnItem], int, bool, list[str]]:
    """Find a scene-grouped ~75/25 split that satisfies all PDF minimums."""
    by_scene: dict[str, list[OwnItem]] = defaultdict(list)
    for item in items:
        by_scene[item.scene].append(item)

    neg_scenes: list[str] = []
    pos_scenes_by_stratum: dict[str, list[str]] = defaultdict(list)

    for scene, scene_items in sorted(by_scene.items()):
        cls_counts: Counter[int] = Counter()
        for it in scene_items:
            for cls_id, *_ in it.boxes:
                cls_counts[cls_id] += 1
        if not cls_counts:
            neg_scenes.append(scene)
        else:
            # Stratify by rarest class present in the scene, or dominant class
            dominant_cls = cls_counts.most_common(1)[0][0]
            pos_scenes_by_stratum[CLASS_NAMES[dominant_cls]].append(scene)

    total_stats = compute_split_stats(items)
    best_candidate: tuple[float, int, list[OwnItem], list[OwnItem], bool, list[str]] | None = None

    for seed in range(max_seeds):
        rng = random.Random(seed)
        val_scenes: set[str] = set()

        # Split negative scenes
        shuffled_neg = list(neg_scenes)
        rng.shuffle(shuffled_neg)
        neg_val_target = max(1, int(round(len(shuffled_neg) * val_ratio))) if shuffled_neg else 0
        val_scenes.update(shuffled_neg[:neg_val_target])

        # Split positive scenes per stratum
        for _, stratum_scenes in sorted(pos_scenes_by_stratum.items()):
            shuffled = list(stratum_scenes)
            rng.shuffle(shuffled)
            n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) >= 2 else 0
            val_scenes.update(shuffled[:n_val])

        train_items = [it for it in items if it.scene not in val_scenes]
        val_items = [it for it in items if it.scene in val_scenes]
        if not train_items or not val_items:
            continue

        train_stats = compute_split_stats(train_items)
        val_stats = compute_split_stats(val_items)
        passed, failures = meets_pdf_minimums(total_stats, train_stats, val_stats)

        # Balance score: proximity to val_ratio + class ratio parity
        ratio_err = abs((len(val_items) / len(items)) - val_ratio)
        cls_ratio_errs = []
        for cls_name in CLASS_NAMES:
            tot_c = max(1, total_stats["class_instances"][cls_name])
            cls_ratio_errs.append(abs((val_stats["class_instances"][cls_name] / tot_c) - val_ratio))
        score = len(failures) * 100.0 + ratio_err + sum(cls_ratio_errs)

        if passed:
            logger.info(
                "Found valid GroupSplit at seed=%d (train=%d, val=%d).",
                seed,
                len(train_items),
                len(val_items),
            )
            return train_items, val_items, seed, True, []

        if best_candidate is None or score < best_candidate[0]:
            best_candidate = (score, seed, train_items, val_items, passed, failures)

    if best_candidate is None:
        raise RuntimeError("Could not split scenes into non-empty train and val sets.")

    _, best_seed, train_items, val_items, passed, failures = best_candidate
    if not allow_below_min:
        raise AssertionError(f"PDF minimums not met across {max_seeds} seeds: {failures}")

    logger.warning(
        "Proceeding with --allow-below-min (best seed=%d). Unmet minimums: %s",
        best_seed,
        failures,
    )
    return train_items, val_items, best_seed, passed, failures


def verify_zero_leakage(
    train_items: list[OwnItem],
    val_items: list[OwnItem],
    hash_threshold: int,
) -> tuple[int, int]:
    """Assert 0% scene overlap and 0% cross-split perceptual dHash near-duplicates."""
    train_scenes = {it.scene for it in train_items}
    val_scenes = {it.scene for it in val_items}
    scene_overlap = train_scenes & val_scenes
    if scene_overlap:
        raise AssertionError(
            f"Scene leakage between own_train and own_val: {sorted(scene_overlap)}"
        )

    hash_collisions = 0
    for tr in train_items:
        for va in val_items:
            if int(tr.dhash - va.dhash) <= hash_threshold:
                hash_collisions += 1
                raise AssertionError(
                    "Cross-split dHash near-duplicate detected: "
                    f"{tr.image_path.name} <-> {va.image_path.name}"
                )
    return len(scene_overlap), hash_collisions


def _write_split_dir(items: list[OwnItem], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        dest_img = img_dir / f"{item.image_path.stem}.jpg"
        if item.image_path.suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copy2(item.image_path, dest_img)
        else:
            with Image.open(item.image_path) as img:
                ImageOps.exif_transpose(img).convert("RGB").save(
                    dest_img, format="JPEG", quality=95
                )
        write_yolo_bbox_file(lbl_dir / f"{item.image_path.stem}.txt", list(item.boxes))


def render_audit_collages(
    items: list[OwnItem],
    split_name: str,
    audit_dir: Path,
    max_tiles: int = 16,
    tile_size: int = 384,
) -> list[str]:
    """Render 4x4 labeled verification collages for visual QA."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        return []

    sample_items = items[:max_tiles]
    cols = 4
    rows = max(1, (len(sample_items) + cols - 1) // cols)
    canvas = np.full((rows * tile_size, cols * tile_size, 3), 24, dtype=np.uint8)

    for idx, item in enumerate(sample_items):
        r, c = divmod(idx, cols)
        img_bgr = cv2.imread(str(item.image_path))
        if img_bgr is None:
            continue
        ih, iw = img_bgr.shape[:2]
        scale = min(tile_size / float(iw), tile_size / float(ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

        for cls_id, cx, cy, bw, bh in item.boxes:
            x1 = int(round((cx - bw * 0.5) * nw))
            y1 = int(round((cy - bh * 0.5) * nh))
            x2 = int(round((cx + bw * 0.5) * nw))
            y2 = int(round((cy + bh * 0.5) * nh))
            color = _hex_to_bgr(CLASS_COLORS[CLASS_NAMES[cls_id]])
            cv2.rectangle(resized, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                resized,
                CLASS_NAMES[cls_id],
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        caption = f"{item.image_path.stem} ({len(item.boxes)})"
        cv2.putText(
            resized, caption[:34], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
        )
        y_off = r * tile_size
        x_off = c * tile_size
        canvas[y_off : y_off + nh, x_off : x_off + nw] = resized

    out_file = audit_dir / f"{split_name}_collage_01.jpg"
    cv2.imwrite(str(out_file), canvas)
    return [out_file.name]


def save_summary_reports(
    reports_dir: Path,
    total_stats: dict[str, object],
    train_stats: dict[str, object],
    val_stats: dict[str, object],
    seed: int,
    passed: bool,
    failures: list[str],
    collages: dict[str, list[str]],
) -> None:
    """Save dataset summary JSON and Markdown tables to reports/dataset_summary.{json,md}."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "split_seed": seed,
        "pdf_minimums_passed": passed,
        "pdf_minimum_failures": failures,
        "scene_overlap": 0,
        "dhash_cross_split_collisions": 0,
        "total": total_stats,
        "own_train": train_stats,
        "own_val": val_stats,
        "audit_collages": collages,
    }
    (reports_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# FruitLens — Own Dataset Summary & Audit",
        "",
        f"- **GroupSplit seed:** `{seed}`",
        f"- **PDF minimums passed:** `{'YES' if passed else 'NO'}`",
        "- **Scene overlap (`own_train` ∩ `own_val`):** `0`",
        "- **Cross-split dHash collisions:** `0`",
        "",
        "## Split Overview",
        "",
        "| Split | Images | Positives | Negatives | Scenes |",
        "|---|---:|---:|---:|---:|",
        (
            f"| `own_train` | {train_stats['images']} | {train_stats['positives']} | "
            f"{train_stats['negatives']} | {train_stats['scenes']} |"
        ),
        (
            f"| `own_val` | {val_stats['images']} | {val_stats['positives']} | "
            f"{val_stats['negatives']} | {val_stats['scenes']} |"
        ),
        (
            f"| **Total** | **{total_stats['images']}** | **{total_stats['positives']}** | "
            f"**{total_stats['negatives']}** | **{total_stats['scenes']}** |"
        ),
        "",
        "## Class Instance Distribution",
        "",
        "| Class | YOLO ID | COCO ID | `own_train` | `own_val` | Total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for idx, cls_name in enumerate(CLASS_NAMES):
        md_lines.append(
            f"| `{cls_name}` | {idx} | {idx + 1} | "
            f"{train_stats['class_instances'][cls_name]} | "
            f"{val_stats['class_instances'][cls_name]} | "
            f"{total_stats['class_instances'][cls_name]} |"
        )
    if failures:
        md_lines.extend(["", "## Unmet PDF Minimums", ""])
        md_lines.extend(f"- {msg}" for msg in failures)

    (reports_dir / "dataset_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stratified GroupSplit by scene + PDF audit + label collages."
    )
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "own_to_review")
    parser.add_argument("--train-out", type=Path, default=PROJECT_ROOT / "data" / "own_train")
    parser.add_argument("--val-out", type=Path, default=PROJECT_ROOT / "data" / "own_val")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument("--max-seeds", type=int, default=2000)
    parser.add_argument("--hash-threshold", type=int, default=4)
    parser.add_argument(
        "--allow-below-min",
        action="store_true",
        help="Allow running on smaller datasets without failing PDF minimum assertions.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)

    items = load_reviewed_items(args.input_dir, logger)
    train_items, val_items, seed, passed, failures = stratified_group_split(
        items=items,
        val_ratio=args.val_ratio,
        max_seeds=args.max_seeds,
        allow_below_min=args.allow_below_min,
        logger=logger,
    )
    verify_zero_leakage(train_items, val_items, hash_threshold=args.hash_threshold)

    _write_split_dir(train_items, args.train_out)
    _write_split_dir(val_items, args.val_out)

    audit_dir = args.reports_dir / "label_audit"
    if audit_dir.exists():
        shutil.rmtree(audit_dir)
    collages = {
        "own_train": render_audit_collages(train_items, "own_train", audit_dir),
        "own_val": render_audit_collages(val_items, "own_val", audit_dir),
    }

    total_stats = compute_split_stats(items)
    train_stats = compute_split_stats(train_items)
    val_stats = compute_split_stats(val_items)
    save_summary_reports(
        reports_dir=args.reports_dir,
        total_stats=total_stats,
        train_stats=train_stats,
        val_stats=val_stats,
        seed=seed,
        passed=passed,
        failures=failures,
        collages=collages,
    )
    logger.info(
        "Saved own_train (%d), own_val (%d), and audit reports to %s.",
        len(train_items),
        len(val_items),
        args.reports_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
