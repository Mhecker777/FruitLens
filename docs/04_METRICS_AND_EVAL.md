# 04. Метрики качества, подбор порога и CLI под набор организаторов

## 1. Обязательные метрики (`src/ml/metrics.py`)
Оценка выполняется **по предсказанным рамкам против исходных ручных GT-рамок** (классы `1..4`).
1. **COCO `mAP50` и `mAP50:95`:** через **`pycocotools`** (`COCOeval(iouType="bbox")`) по предсказаниям с `conf=0.001`, `max_det=150`.
2. **Рабочая точка (`IoU = 0.50`, замороженный `conf_threshold`):**
   - Детерминированный жадный 1-к-1 матчинг. Пустые кадры участвуют в расчёте (любое предсказание = `FP`).
   - Микро-накопление `TP_c`, `FP_c`, `FN_c` → поклассовые `Precision_c`, `Recall_c`, `F1_c`.
   - **`Macro F1 = (F1_apple + F1_banana + F1_pear + F1_orange) / 4`**.
   - Дополнительно: **`Empty-Scene Clean Rate`**.
3. **Подсчёт объектов (`MAE`):** `MAE_total` и поклассовая `MAE_macro_class`.
4. **Скорость:** 5 прогревочных итераций, синхронизация `torch.mps.synchronize()`, расчёт `mean_ms`, `median_ms`, `p95_ms`, `FPS`.

## 2. Подбор и заморозка порога (`scripts/tune_threshold.py`)
- Запускается **СТРОГО на `own_val`**.
- Перебор `conf_threshold` от `0.15` до `0.85` с шагом `0.01`.
- Выбор: максимум **`Macro F1`** (тай-брейк: минимум `MAE_macro_class`, затем максимум `Empty-Scene Clean Rate`).
- Сохраняет `conf_threshold` и `weights_sha256` в `configs/inference.yaml`.

## 3. «Антипанический» прогон набора организаторов (`scripts/predict_dataset.py`)
- Загружает **СТРОГО замороженный `configs/inference.yaml`** и проверяет совпадение `weights_sha256`.
- Сохраняет в `--out-dir`:
  1. `predictions_coco.json` (+ `images_index.json`),
  2. `predictions_detailed.json` (по файлам: `counts`, `detections` с `bbox_xyxy`),
  3. `predictions_boxes.csv`, `predictions_counts.csv`, `yolo_labels/*.txt`,
  4. `run_metadata.json` и визуализации `visualizations/*.jpg`.