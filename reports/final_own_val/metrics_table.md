# Evaluation Report — `final`

- **Dataset:** `data\own_val` (`165` images, `33` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\best.pt` (SHA-256: `2339e8659ba03f95cf8ff4946488d294c5074217e8ae015fe5cb36367180d61a`)
- **Settings:** `conf=0.54`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9276 | 0.5874 | 0.8717 | 0.9442 | 0.8194 | 1.0000 | 0.2424 | 0.0697 | 26.4 | 29.6 | 37.9 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 89 | 1 | 17 | 0.9889 | 0.8396 | 0.9082 | 0.1091 |
| `banana` | 45 | 2 | 17 | 0.9574 | 0.7258 | 0.8257 | 0.0909 |
| `pear` | 37 | 4 | 7 | 0.9024 | 0.8409 | 0.8706 | 0.0545 |
| `orange` | 15 | 4 | 0 | 0.7895 | 1.0000 | 0.8824 | 0.0242 |
