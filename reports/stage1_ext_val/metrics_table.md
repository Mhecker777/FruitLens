# Evaluation Report — `stage1`

- **Dataset:** `data\_tmp_ext_val` (`679` images, `210` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\stage1_ext.pt` (SHA-256: `384013b93c4a9532c8625bab692f370b5546a5617ef0b5230a126315864a4f11`)
- **Settings:** `conf=0.45`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7886 | 0.5461 | 0.7431 | 0.8253 | 0.6725 | 0.9000 | 1.0869 | 0.2872 | 19.4 | 22.9 | 51.6 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 492 | 90 | 115 | 0.8454 | 0.8105 | 0.8276 | 0.2371 |
| `banana` | 471 | 103 | 228 | 0.8206 | 0.6738 | 0.7400 | 0.2960 |
| `pear` | 62 | 25 | 17 | 0.7126 | 0.7848 | 0.7470 | 0.0589 |
| `orange` | 406 | 85 | 337 | 0.8269 | 0.5464 | 0.6580 | 0.5567 |
