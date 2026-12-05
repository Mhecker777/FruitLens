# Evaluation Report — `final`

- **Dataset:** `data\own_val` (`165` images, `33` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\best.pt` (SHA-256: `4e791fb2249eca720cf7f9b8f2b4db3c3b6e9d738bab72fcac226dd971196a8f`)
- **Settings:** `conf=0.54`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8965 | 0.6075 | 0.8480 | 0.9135 | 0.8370 | 0.9394 | 0.2364 | 0.0742 | 22.8 | 24.6 | 43.8 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 89 | 2 | 17 | 0.9780 | 0.8396 | 0.9036 | 0.1152 |
| `banana` | 51 | 5 | 11 | 0.9107 | 0.8226 | 0.8644 | 0.0727 |
| `pear` | 36 | 3 | 8 | 0.9231 | 0.8182 | 0.8675 | 0.0545 |
| `orange` | 14 | 8 | 1 | 0.6364 | 0.9333 | 0.7568 | 0.0545 |
