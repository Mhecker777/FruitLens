# 05. Архитектура приложения, БД SQLite, REST API и Docker

## 1. Стек и дерево репозитория
- **Backend:** Python 3.12, `FastAPI`, `Uvicorn`, `Pydantic v2`, стандартный `sqlite3` (WAL mode).
- **Frontend:** `src/app/static/{index.html, styles.css, app.js}` — чистый HTML5 + оффлайн CSS + Vanilla ES6 JS + HTML5 Canvas.
- **Каталоги:** `configs/`, `docs/`, `src/{core,ml,app}/`, `scripts/`, `tests/`, `weights/`, `artifacts/`, `reports/`, `storage/`.

## 2. Схема SQLite (`storage/fruitlens.db`)
```sql
CREATE TABLE IF NOT EXISTS scenes (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, original_filename TEXT NOT NULL,
    image_rel_path TEXT NOT NULL, image_width INTEGER NOT NULL, image_height INTEGER NOT NULL,
    note TEXT NOT NULL DEFAULT '', model_name TEXT NOT NULL, conf_threshold REAL NOT NULL, inference_ms REAL NOT NULL,
    count_apple INTEGER NOT NULL DEFAULT 0, count_banana INTEGER NOT NULL DEFAULT 0,
    count_pear INTEGER NOT NULL DEFAULT 0, count_orange INTEGER NOT NULL DEFAULT 0, total_count INTEGER NOT NULL DEFAULT 0,
    detections_json TEXT NOT NULL, nutrition_json TEXT NOT NULL, total_kcal REAL
);
CREATE INDEX IF NOT EXISTS idx_scenes_created_at ON scenes(created_at DESC);

3. Паттерн Analyze → Atomic Save
POST /api/analyze: принимает file,︇ применяет exif_transpose(),︇ запускает FruitDetector,︇ сохраняет в storage/tmp/<upload_id>.{jpg,json}.‭
POST /api/scenes: принимает {upload_id, note, portion_grams},⁪ читает результат, пepeноcит картинку в storage/images/<scene_id>.jpg,⁬ cчитaeт КБЖУ нa cepвере и aтoмарнo зaпиcывaeт в SQLіte.︉
4. RΕЅΤ АРІ эндпоинты
GET /,‎ GET /media/images/{filename},‎ GET /api/tmp/{upload_id},‎ GET /api/health,‎ GET /api/nutrition/reference.‎
POST /api/analyze,‎ POST /api/scenes,‎ GET /api/scenes,‎ GET /api/scenes/{scene_id},‎ DELETE /api/scenes/{scene_id},‎ GET /api/export.‎

#### 8. `docs/06_TESTING_AND_README.md`
```markdown
# 06. Тестирование, воспроизводимость и шаблон README.md

## 1. Автотесты `pytest` и линтер `ruff`
1. `tests/test_nutrition.py` — загрузка USDA JSON, арифметика per-100g, защита от отрицательной массы.
2. `tests/test_metrics.py` — синтетические рамки: `IoU`, 1-к-1 матчинг `IoU=0.50`, дубликаты (`FP`), пустые сцены, `P/R/F1`, `Macro F1`, `MAE`, `pycocotools`.
3. `tests/test_exporters.py` — COCO JSON (`category_id` 1..4, `[x, y, w, h]`), detailed JSON, YOLO `.txt`, CSV `utf-8-sig`.
4. `tests/test_repository.py` — сохранность истории после закрытия БД, фильтры, удаление.
5. `tests/test_api.py` — `TestClient` + `FakeDetector`: валидные JPEG/PNG (вкл. EXIF), отказ 400, полный цикл `analyze → save → list → detail → export → delete`.
6. `tests/test_smoke_model.py` (`@pytest.mark.slow`) — реальные замороженные `weights/best.pt` + проверка `weights_sha256` + инференс.

## 2. Воспроизводимость и доставка весов
- `requirements.txt` — точные `==` версии. `requirements-train.txt` — доп. пакеты для обучения.
- `scripts/download_weights.py` — скачивает веса по URL из `configs/inference.yaml` и проверяет `SHA-256`.
- `.gitignore` исключает `data/`, `storage/`, `runs/`, `.venv/`.

## 3. Обязательная структура `README.md` (строго 9 разделов PDF)
В шапке указать: **`Tag: v1.0-submission`**, **`Commit: <hash>`**, **`Weights SHA-256`**.
1. Идея и пользователь. 2. Установка и запуск. 3. Структура проекта. 4. Данные (таблицы из `reports/dataset_summary.md`). 5. Модель и обучение (`yolo26l.pt`, параметры Stage 1/2). 6. Проверка качества (таблицы метрик `own_val` и организаторов). 7. Тесты и проверки. 8. Демонстрация и ограничения (скриншоты UI, примеры ошибок). 9. Участники и источники (USDA, COCO, Hydrogen).