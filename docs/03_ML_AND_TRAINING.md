# 03. ML-архитектура, 2-ступенчатое обучение на M4 Max и заморозка весов

## 1. Выбор моделей и защита по бюджету времени (≤ 1–2 ч)
- **Основная модель:** `yolo26l.pt` (задача `detect`, 24.8M params, ~50 МБ, 55.0% COCO mAP). Быстро работает на CPU жюри (~286 мс).
- **Авто-резерв по времени:** перед Stage 1 скрипт `scripts/train.py --benchmark` прогоняет 2 эпохи на `mps`. Если `yolo26l.pt` > **95 сек/эпоху**, автоматически переключается на **`yolo26m.pt`** (20.4M params, ~40 МБ).
- **Резерв совместимости MPS:** флаг `--fallback-yolo11` переключает базовую модель на `yolo11l.pt` / `yolo11m.pt`.
- **Zero-Shot Baseline:** `yolov8l-oiv7.pt` (фильтруется строго по 4 классам).

## 2. Параметры 2-ступенчатого обучения (`scripts/train.py`)
Всегда задавать `PYTORCH_ENABLE_MPS_FALLBACK=1`, `MPLBACKEND=Agg`, `device="mps"`, `workers=4`, `cache=False`, `seed=42`.

### Stage 1 (`--stage 1`) — Внешние датасеты (~30–45 мин)
- **Старт:** `yolo26l.pt` (или `yolo26m.pt` по бенчмарку).
- **Данные:** `configs/data_stage1.yaml`.
- **Параметры:** `imgsz=640`, `batch=16`, `epochs=35`, `patience=12`, `cos_lr=True`, `close_mosaic=8`, `optimizer="auto"`.
- **Аугментации:** `hsv_v=0.55`, `hsv_s=0.60`, `hsv_h=0.025`, `mosaic=1.0`, `mixup=0.10`, `scale=0.60`, `erasing=0.20`, `translate=0.15`, `degrees=10.0`, `fliplr=0.50`.

### Stage 2 (`--stage 2`) — Дообучение на собственных данных (~10–15 мин)
- **Старт:** `weights/stage1_ext.pt`.
- **Данные:** `configs/data_stage2.yaml` (`own_train` 2× + curated external + hard negatives; val = строго `own_val`).
- **Параметры:** `imgsz=640`, `batch=16`, `epochs=20`, `patience=8`, `lr0=0.0002`, `lrf=0.1`, `warmup_epochs=2`, `mosaic=0.5`, `mixup=0.0`, `close_mosaic=10`, `hsv_v=0.45`.

## 3. Контракт инференса и заморозки (`configs/inference.yaml`)
yaml
model:
architecture: "yolo26l"
weights_path: "weights/best.pt"
weights_sha256: ""
task: "detect"
inference:
imgsz: 640
conf_threshold: 0.40
iou_threshold: 0.50
max_det: 150
device: "auto"


## 4. Контракт класса `FruitDetector` (`src/ml/detector.py`)
- Βыбирает устpoйствο автoмaтичecки (`cuda` → `mps` → `cpu`).‭
- Проверяет `weights_sha256`.︆
- Нa вxοде пpинимaeт `PIL.Image` или путь (обязательно `ImageOps.exif_transpose()` и `RGB`).‪
- Возвращает: `width`,︇ `height`,︇ `counts`,︇ `total_count`,︇ `inference_ms`,︇ `detections[]` — каждый объект coдержит `class_id` (1..4), `class_name`,︂ `confidence`,︂ `bbox_xyxy` (`[x1, y1, x2, y2]` в пикселях).