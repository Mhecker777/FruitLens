"""Two-stage YOLO26l bounding-box training on MPS with 2-epoch benchmark & YOLO11 fallback."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import resolve_device, setup_logging  # noqa: E402

EPOCH_TIME_LIMIT_SEC = 95.0


def _copy_training_artifacts(save_dir: Path, target_dir: Path) -> None:
    """Copy training logs, curves, and confusion matrices into artifacts/training/<stage>/."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.csv", "*.yaml", "*.png", "*.jpg"):
        for src in save_dir.glob(pattern):
            shutil.copy2(src, target_dir / src.name)


def run_benchmark(
    data_yaml: Path,
    device: str,
    fallback_yolo11: bool,
    time_limit_sec: float,
    logger,
) -> str:
    """Run a 2-epoch benchmark of yolo26l (or yolo11l) and pick large vs medium by sec/epoch."""
    from ultralytics import YOLO

    large_model = "yolo11l.pt" if fallback_yolo11 else "yolo26l.pt"
    med_model = "yolo11m.pt" if fallback_yolo11 else "yolo26m.pt"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Benchmark dataset YAML not found: {data_yaml}")

    logger.info("Running 2-epoch benchmark for '%s' on device='%s'...", large_model, device)
    model = YOLO(large_model)
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        imgsz=640,
        batch=16,
        epochs=2,
        device=device,
        workers=4,
        cache=False,
        seed=42,
        project=str(PROJECT_ROOT / "runs" / "benchmark"),
        name="bench_2ep",
        exist_ok=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    sec_per_epoch = elapsed / 2.0
    selected = med_model if sec_per_epoch > time_limit_sec else large_model

    bench_dir = PROJECT_ROOT / "artifacts" / "training"
    bench_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "tested_model": large_model,
        "selected_model": selected,
        "device": device,
        "total_2epochs_sec": round(elapsed, 2),
        "sec_per_epoch": round(sec_per_epoch, 2),
        "time_limit_sec": time_limit_sec,
    }
    (bench_dir / "benchmark.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Benchmark result: %.1f sec/epoch (limit=%.1f) -> selected '%s'",
        sec_per_epoch,
        time_limit_sec,
        selected,
    )
    return selected


def run_stage1(
    data_yaml: Path,
    base_model: str,
    device: str,
    epochs: int,
    batch: int,
    workers: int,
    logger,
) -> Path:
    """Train Stage 1 detect model on external datasets and save weights/stage1_ext.pt."""
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(f"Stage 1 dataset YAML not found: {data_yaml}")

    logger.info(
        "Starting Stage 1 training: model=%s, data=%s, device=%s",
        base_model,
        data_yaml,
        device,
    )
    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        imgsz=640,
        batch=batch,
        epochs=epochs,
        patience=12,
        cos_lr=True,
        close_mosaic=8,
        optimizer="auto",
        hsv_v=0.55,
        hsv_s=0.60,
        hsv_h=0.025,
        mosaic=1.0,
        mixup=0.10,
        scale=0.60,
        erasing=0.20,
        translate=0.15,
        degrees=10.0,
        fliplr=0.50,
        device=device,
        workers=workers,
        cache=False,
        seed=42,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="stage1",
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_ckpt = save_dir / "weights" / "best.pt"
    if not best_ckpt.exists():
        best_ckpt = save_dir / "weights" / "last.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"No checkpoint produced in {save_dir / 'weights'}")

    out_weights = PROJECT_ROOT / "weights" / "stage1_ext.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt, out_weights)
    _copy_training_artifacts(save_dir, PROJECT_ROOT / "artifacts" / "training" / "stage1")
    logger.info("Stage 1 complete. Saved weights -> %s", out_weights)
    return out_weights


def run_stage2(
    data_yaml: Path,
    stage1_weights: Path,
    device: str,
    epochs: int,
    batch: int,
    workers: int,
    logger,
) -> Path:
    """Fine-tune Stage 2 on own_train (2x) + curated external, validating strictly on own_val."""
    from ultralytics import YOLO

    if not stage1_weights.exists():
        raise FileNotFoundError(f"Stage 1 weights not found: {stage1_weights}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Stage 2 dataset YAML not found: {data_yaml}")

    logger.info(
        "Starting Stage 2 fine-tuning: init=%s, data=%s, device=%s",
        stage1_weights,
        data_yaml,
        device,
    )
    model = YOLO(str(stage1_weights))
    results = model.train(
        data=str(data_yaml),
        imgsz=640,
        batch=batch,
        epochs=epochs,
        patience=8,
        lr0=0.0002,
        lrf=0.1,
        warmup_epochs=2,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=10,
        hsv_v=0.45,
        hsv_s=0.50,
        hsv_h=0.02,
        device=device,
        workers=workers,
        cache=False,
        seed=42,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="stage2",
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_ckpt = save_dir / "weights" / "best.pt"
    if not best_ckpt.exists():
        best_ckpt = save_dir / "weights" / "last.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"No checkpoint produced in {save_dir / 'weights'}")

    out_weights = PROJECT_ROOT / "weights" / "best.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt, out_weights)
    _copy_training_artifacts(save_dir, PROJECT_ROOT / "artifacts" / "training" / "stage2")
    logger.info("Stage 2 complete. Saved weights -> %s", out_weights)
    return out_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train FruitLens YOLO26l (or YOLO11 fallback) in 2 stages on MPS."
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2],
        default=None,
        help="Training stage to run (1 or 2). Optional if running --benchmark alone.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 2-epoch benchmark first and switch to yolo26m if >95 sec/epoch.",
    )
    parser.add_argument(
        "--fallback-yolo11",
        action="store_true",
        help="Use yolo11l.pt / yolo11m.pt instead of yolo26l.pt / yolo26m.pt.",
    )
    parser.add_argument("--model", default=None, help="Explicit base model for Stage 1.")
    parser.add_argument(
        "--stage1-weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "stage1_ext.pt",
        help="Starting weights for Stage 2.",
    )
    parser.add_argument(
        "--data-yaml",
        "--data",
        dest="data_yaml",
        type=Path,
        default=None,
        help="Override dataset YAML path (defaults to configs/data_stage{1,2}.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cuda, or cpu.")
    parser.add_argument(
        "--time-limit-sec",
        type=float,
        default=EPOCH_TIME_LIMIT_SEC,
        help="Benchmark sec/epoch limit before switching to medium model.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    device = resolve_device(args.device)

    if not args.benchmark and args.stage is None:
        raise SystemExit("Specify at least one of --benchmark or --stage {1,2}.")

    stage1_yaml = args.data_yaml or (PROJECT_ROOT / "configs" / "data_stage1.yaml")
    stage2_yaml = args.data_yaml or (PROJECT_ROOT / "configs" / "data_stage2.yaml")

    selected_model = args.model or ("yolo11l.pt" if args.fallback_yolo11 else "yolo26l.pt")
    if args.benchmark:
        selected_model = run_benchmark(
            data_yaml=stage1_yaml,
            device=device,
            fallback_yolo11=args.fallback_yolo11,
            time_limit_sec=args.time_limit_sec,
            logger=logger,
        )

    if args.stage == 1:
        run_stage1(
            data_yaml=stage1_yaml,
            base_model=selected_model,
            device=device,
            epochs=args.epochs or 35,
            batch=args.batch,
            workers=args.workers,
            logger=logger,
        )
    elif args.stage == 2:
        run_stage2(
            data_yaml=stage2_yaml,
            stage1_weights=args.stage1_weights,
            device=device,
            epochs=args.epochs or 20,
            batch=args.batch,
            workers=args.workers,
            logger=logger,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
