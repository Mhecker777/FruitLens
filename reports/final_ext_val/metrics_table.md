# Evaluation Report — `final`

- **Dataset:** `data\_tmp_ext_val` (`679` images, `210` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\best.pt` (SHA-256: `2339e8659ba03f95cf8ff4946488d294c5074217e8ae015fe5cb36367180d61a`)
- **Settings:** `conf=0.54`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7687 | 0.5138 | 0.7049 | 0.8611 | 0.6057 | 0.8952 | 1.2739 | 0.3310 | 20.8 | 25.3 | 48.2 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 440 | 58 | 167 | 0.8835 | 0.7249 | 0.7964 | 0.2754 |
| `banana` | 395 | 70 | 304 | 0.8495 | 0.5651 | 0.6787 | 0.4242 |
| `pear` | 50 | 19 | 29 | 0.7246 | 0.6329 | 0.6757 | 0.0648 |
| `orange` | 404 | 61 | 339 | 0.8688 | 0.5437 | 0.6689 | 0.5596 |
