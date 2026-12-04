"""Preprocess raw own photos: HEIC/PNG/JPG -> RGB JPEG <=1600px, EXIF transpose, dHash dedup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imagehash
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import IMAGE_EXTENSIONS, setup_logging  # noqa: E402


def _to_rgb(img: Image.Image) -> Image.Image:
    """Transpose EXIF orientation and convert any mode (including RGBA/P) cleanly to RGB."""
    transposed = ImageOps.exif_transpose(img)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return transposed.convert("RGB")


def _resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    """Downscale image preserving aspect ratio if max(width, height) > max_side."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def prepare_own_raw(
    input_dir: Path,
    output_dir: Path,
    duplicates_dir: Path,
    max_size: int = 1600,
    hash_threshold: int = 4,
    clean_output: bool = False,
    logger=None,
) -> dict[str, object]:
    """Convert raw own scene folders to normalized JPEGs and quarantine near-duplicates."""
    register_heif_opener()

    if not input_dir.exists():
        raise FileNotFoundError(f"Raw input directory does not exist: {input_dir}")

    if clean_output and output_dir.exists():
        for existing in output_dir.glob("*"):
            if existing.is_file():
                existing.unlink()

    output_dir.mkdir(parents=True, exist_ok=True)
    duplicates_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not scene_dirs:
        raise RuntimeError(f"No scene subdirectories found in {input_dir}")

    kept_total = 0
    dup_total = 0
    duplicates_log: list[dict[str, object]] = []
    scenes_summary: dict[str, dict[str, int]] = {}

    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        raw_files = sorted(
            p
            for p in scene_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        kept_hashes: list[tuple[str, imagehash.ImageHash]] = []
        kept_idx = 0
        dup_idx = 0

        for src_path in raw_files:
            try:
                with Image.open(src_path) as img:
                    rgb = _to_rgb(img)
                    resized = _resize_max_side(rgb, max_size)
            except Exception as exc:  # noqa: BLE001
                if logger:
                    logger.warning("Failed to read %s: %s", src_path, exc)
                continue

            cur_hash = imagehash.dhash(resized)
            matched_kept: str | None = None
            matched_dist: int | None = None
            for prev_name, prev_hash in kept_hashes:
                dist = int(cur_hash - prev_hash)
                if dist <= hash_threshold:
                    matched_kept = prev_name
                    matched_dist = dist
                    break

            if matched_kept is not None:
                dup_idx += 1
                dup_total += 1
                scene_dup_dir = duplicates_dir / scene_name
                scene_dup_dir.mkdir(parents=True, exist_ok=True)
                dup_name = f"{scene_name}__dup_{dup_idx:04d}.jpg"
                resized.save(scene_dup_dir / dup_name, format="JPEG", quality=95)
                duplicates_log.append(
                    {
                        "scene": scene_name,
                        "source_file": str(src_path.relative_to(input_dir)),
                        "duplicate_file": dup_name,
                        "matched_kept": matched_kept,
                        "hamming_distance": matched_dist,
                    }
                )
            else:
                kept_idx += 1
                kept_total += 1
                out_name = f"{scene_name}__{kept_idx:04d}.jpg"
                resized.save(output_dir / out_name, format="JPEG", quality=95)
                kept_hashes.append((out_name, cur_hash))

        scenes_summary[scene_name] = {"kept": kept_idx, "duplicates": dup_idx}
        if logger:
            logger.info("Scene %-28s | kept=%3d | duplicates=%2d", scene_name, kept_idx, dup_idx)

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "duplicates_dir": str(duplicates_dir),
        "max_size": max_size,
        "hash_threshold": hash_threshold,
        "total_kept": kept_total,
        "total_duplicates": dup_total,
        "scenes": scenes_summary,
        "duplicates": duplicates_log,
    }
    report_path = duplicates_dir / "duplicates_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if logger:
        logger.info(
            "Prepared %d images in %s (%d near-duplicates moved to %s). Report: %s",
            kept_total,
            output_dir,
            dup_total,
            duplicates_dir,
            report_path,
        )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare raw own photos (HEIC/PNG/JPG -> JPEG <=1600px) and deduplicate via dHash."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_own")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "own_to_review")
    parser.add_argument(
        "--duplicates-dir", type=Path, default=PROJECT_ROOT / "data" / "own_duplicates"
    )
    parser.add_argument("--max-size", type=int, default=1600, help="Max longest side in pixels.")
    parser.add_argument(
        "--hash-threshold", type=int, default=4, help="Max dHash Hamming distance for duplicates."
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing files in output_dir before writing.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    prepare_own_raw(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        duplicates_dir=args.duplicates_dir,
        max_size=args.max_size,
        hash_threshold=args.hash_threshold,
        clean_output=args.clean_output,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
