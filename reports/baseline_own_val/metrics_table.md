# Evaluation Report — `baseline_oiv7`

- **Dataset:** `data\own_val` (`165` images, `33` negatives)
- **Weights:** `yolov8l-oiv7.pt` (SHA-256: `n/a`)
- **Settings:** `conf=0.40`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8225 | 0.7903 | 0.7334 | 0.9102 | 0.6696 | 1.0000 | 0.4848 | 0.1273 | 31.5 | 35.4 | 31.7 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 77 | 6 | 29 | 0.9277 | 0.7264 | 0.8148 | 0.2121 |
| `banana` | 37 | 6 | 25 | 0.8605 | 0.5968 | 0.7048 | 0.1515 |
| `pear` | 31 | 2 | 13 | 0.9394 | 0.7045 | 0.8052 | 0.0909 |
| `orange` | 7 | 1 | 8 | 0.8750 | 0.4667 | 0.6087 | 0.0545 |
