# Evaluation Report — `stage1`

- **Dataset:** `data\own_val` (`165` images, `33` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\stage1_ext.pt` (SHA-256: `384013b93c4a9532c8625bab692f370b5546a5617ef0b5230a126315864a4f11`)
- **Settings:** `conf=0.45`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8778 | 0.5857 | 0.8128 | 0.8448 | 0.8634 | 0.8485 | 0.2485 | 0.0864 | 38.6 | 44.5 | 25.9 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 93 | 2 | 13 | 0.9789 | 0.8774 | 0.9254 | 0.0909 |
| `banana` | 50 | 11 | 12 | 0.8197 | 0.8065 | 0.8130 | 0.0909 |
| `pear` | 39 | 11 | 5 | 0.7800 | 0.8864 | 0.8298 | 0.0970 |
| `orange` | 14 | 12 | 1 | 0.5385 | 0.9333 | 0.6829 | 0.0667 |
