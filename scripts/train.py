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
    stage1_init: Path | None = None,
    lr0: float | None = None,
    close_mosaic: int = 10,
    mosaic: float = 0.35,
) -> Path:
    """Train or fine-tune Stage 1 detect model and save weights/stage1_ext.pt."""
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(f"Stage 1 dataset YAML not found: {data_yaml}")

    if stage1_init is not None:
        if not stage1_init.exists():
            raise FileNotFoundError(f"Stage 1 init weights not found: {stage1_init}")
        backup_path = PROJECT_ROOT / "weights" / "stage1_ext_night_backup.pt"
        if not backup_path.exists():
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage1_init, backup_path)
            logger.info("Backed up initial Stage 1 weights -> %s", backup_path)
        init_ref = str(stage1_init)
        patience = 10
        optimizer_name = "AdamW"
        init_lr0 = lr0 if lr0 is not None else 0.0003
        lrf = 0.1
        warmup_epochs = 2.0
    else:
        init_ref = base_model
        patience = 12
        optimizer_name = "AdamW" if lr0 is not None else "auto"
        init_lr0 = lr0 if lr0 is not None else 0.01
        lrf = 0.01
        warmup_epochs = 3.0

    logger.info(
        "Starting Stage 1 training: model=%s, data=%s, device=%s, epochs=%d, lr0=%.5f, opt=%s",
        init_ref,
        data_yaml,
        device,
        epochs,
        init_lr0,
        optimizer_name,
    )
    model = YOLO(init_ref)
    results = model.train(
        data=str(data_yaml),
        imgsz=640,
        batch=batch,
        epochs=epochs,
        patience=patience,
        cos_lr=True,
        close_mosaic=close_mosaic,
        optimizer=optimizer_name,
        lr0=init_lr0,
        lrf=lrf,
        warmup_epochs=warmup_epochs,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.40,
        mosaic=mosaic,
        mixup=0.0,
        erasing=0.0,
        scale=0.35,
        translate=0.10,
        degrees=10.0,
        fliplr=0.50,
        flipud=0.0,
        perspective=0.0,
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
    lr0: float | None = None,
    close_mosaic: int = 10,
    mosaic: float = 0.25,
    freeze: int | None = None,
) -> Path:
    """Fine-tune Stage 2 on own_train (2x) + curated external, validating strictly on own_val."""
    from ultralytics import YOLO

    if not stage1_weights.exists():
        raise FileNotFoundError(f"Stage 1 weights not found: {stage1_weights}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Stage 2 dataset YAML not found: {data_yaml}")

    init_lr0 = lr0 if lr0 is not None else 0.0002
    logger.info(
        "Starting Stage 2 fine-tuning: init=%s, data=%s, device=%s, epochs=%d, lr0=%.5f, "
        "opt=AdamW, freeze=%s",
        stage1_weights,
        data_yaml,
        device,
        epochs,
        init_lr0,
        freeze,
    )
    model = YOLO(str(stage1_weights))
    results = model.train(
        data=str(data_yaml),
        imgsz=640,
        batch=batch,
        epochs=epochs,
        patience=8,
        optimizer="AdamW",
        lr0=init_lr0,
        lrf=0.1,
        warmup_epochs=1.0,
        warmup_bias_lr=init_lr0,
        freeze=freeze,
        mosaic=mosaic,
        mixup=0.0,
        erasing=0.0,
        close_mosaic=close_mosaic,
        scale=0.35,
        translate=0.10,
        degrees=10.0,
        fliplr=0.50,
        flipud=0.0,
        perspective=0.0,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.40,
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
        "--stage1-init",
        type=Path,
        default=None,
        help="Optional existing Stage 1 weights to fine-tune from (backs up to v1_backup).",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=None,
        help="Optional initial learning rate override for Stage 1.",
    )
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=10,
        help="Disable mosaic augmentation for final N epochs in Stage 1.",
    )
    parser.add_argument(
        "--mosaic",
        type=float,
        default=0.35,
        help="Mosaic augmentation probability for Stage 1.",
    )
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
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        help="Optional number of initial layers to freeze during Stage 2.",
    )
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
            epochs=args.epochs or (25 if args.stage1_init is not None else 35),
            batch=args.batch,
            workers=args.workers,
            logger=logger,
            stage1_init=args.stage1_init,
            lr0=args.lr0,
            close_mosaic=args.close_mosaic,
            mosaic=args.mosaic,
        )
    elif args.stage == 2:
        stage2_mosaic = args.mosaic if "--mosaic" in sys.argv else 0.25
        run_stage2(
            data_yaml=stage2_yaml,
            stage1_weights=args.stage1_weights,
            device=device,
            epochs=args.epochs or 20,
            batch=args.batch,
            workers=args.workers,
            logger=logger,
            lr0=args.lr0,
            close_mosaic=args.close_mosaic,
            mosaic=stage2_mosaic,
            freeze=args.freeze,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
