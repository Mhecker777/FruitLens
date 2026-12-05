# Evaluation Report — `final`

- **Dataset:** `data\_tmp_ext_val` (`679` images, `210` negatives)
- **Weights:** `D:\main\hackAIRI\FruitLens\weights\best.pt` (SHA-256: `4e791fb2249eca720cf7f9b8f2b4db3c3b6e9d738bab72fcac226dd971196a8f`)
- **Settings:** `conf=0.54`, `iou=0.50`, `imgsz=640`, `device=cuda`
- **Hardware:** `Windows-11-10.0.26300-SP0` | CPU cores: `16` | RAM: `31.12 GB` | PyTorch `2.11.0+cu128` | Ultralytics `8.4.227`

## Aggregate Metrics

| mAP50 | mAP50:95 | Macro F1 | Micro P | Micro R | Empty Clean Rate | MAE total | MAE macro class | Mean ms | p95 ms | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7732 | 0.5378 | 0.7219 | 0.8395 | 0.6367 | 0.9048 | 1.2047 | 0.3137 | 17.8 | 20.8 | 56.1 |

## Per-Class Metrics (IoU = 0.50)

| Class | TP | FP | FN | Precision | Recall | F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 462 | 76 | 145 | 0.8587 | 0.7611 | 0.8070 | 0.2607 |
| `banana` | 414 | 94 | 285 | 0.8150 | 0.5923 | 0.6860 | 0.4080 |
| `pear` | 52 | 16 | 27 | 0.7647 | 0.6582 | 0.7075 | 0.0574 |
| `orange` | 427 | 73 | 316 | 0.8540 | 0.5747 | 0.6870 | 0.5287 |
