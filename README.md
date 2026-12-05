# FruitLens — Локальный визуальный учёт фруктов и анализ КБЖУ

> **Tag:** `v1.0-submission` *(будет зафиксирован после Stage 2 и заморозки весов)*  
> **Commit:** `<commit-hash>`  
> **Frozen Config:** [`configs/inference.yaml`](configs/inference.yaml)  
> **Weights SHA-256:** `<будет обновлён после Stage 2 / tune_threshold.py>`

---

## 1. Идея и пользователь

**FruitLens** — локальное оффлайн-приложение (FastAPI + SQLite + чистый HTML5/CSS/JS Canvas) для распознавания и подсчёта четырёх классов фруктов (`apple`, `banana`, `pear`, `orange`) по ограничивающим рамкам (`task: "detect"`), сохранения истории сцен, экспорта результатов (`CSV` / `JSON`) и расчёта пищевой ценности (КБЖУ) по базе **USDA FoodData Central (SR Legacy)**.

**Целевой пользователь:** домашний пользователь (учёт рациона, подсчёт порций и КБЖУ), а также розница/пищеблок (быстрый аудит выкладки и инвентаризация по фото).

**Реализованные функции:**
- **Обязательные (по критериям приёмки):**
  1. **Загрузка:** приём `JPEG` и `PNG` (до 20 МБ, с автокоррекцией EXIF-ориентации) через Drag & Drop или выбор файла.
  2. **Детекция и подсчёт:** отображение ограничивающих рамок, названий классов, уверенности (`conf`), поклассовой нумерации на связках (`#1`, `#2`, ...), переключение слоёв (`1` / `2` / `3`) и кликабельная подсветка класса.
  3. **Сохранение:** атомарная запись сцены (`Analyze -> Atomic Save`) в локальную SQLite-базу (`storage/fruitlens.db`) и JPEG-файла в `storage/images/`.
  4. **История:** вкладка «История и экспорт», доступная после перезапуска сервера, с фильтрацией по фруктам/пустым сценам, поиском, сортировкой, сводкой и модальным просмотром.
  5. **Экспорт:** выгрузка выбранных сцен или всей истории в `CSV` (`utf-8-sig`) и `JSON`.
- **Дополнительное расширение КБЖУ:**
  - Источник: **USDA FoodData Central (SR Legacy)** ([`configs/nutrition_usda.json`](configs/nutrition_usda.json)), база расчёта — **на 100 г съедобной части**.
  - Массу порции вводит пользователь; для удобства добавлены переключатель калибра (`0.75×` / `1.0×` / `1.25×`), 1-клик подстановка ориентиров USDA, шаговые кнопки `-10 / +10 / +50 г`, полоса баланса Б/Ж/У и копирование текстовой сводки.

---

## 2. Установка и запуск

Приложение запускается **полностью локально без повторного обучения модели и без внешнего интернета** (все стили, скрипты и справочник USDA — оффлайн).

- **Требуемое окружение:** Python `3.12` (`>=3.12,<3.13`), менеджер `uv` (или `pip`).
- **Зависимости:** зафиксированы в [`requirements.txt`](requirements.txt) (плюс [`requirements-train.txt`](requirements-train.txt) для подготовки данных и обучения).

### Установка (macOS / Linux)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

### Установка (Windows + NVIDIA CUDA `cu128`, в т.ч. RTX 5060 Blackwell)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
# Установить остальные зависимости без перезаписи CUDA-версии torch/torchvision:
$lines = Get-Content requirements.txt | Where-Object { $_ -and $_ -notmatch '^(torch|torchvision)==|^uvloop' }
$lines | Set-Content _tmp_req.txt
uv pip install --python .venv\Scripts\python.exe --no-deps -r _tmp_req.txt
Remove-Item _tmp_req.txt
```

### Загрузка весов (если не лежат локально) и запуск сервера
```bash
# Проверка / скачивание весов по configs/inference.yaml с контролем SHA-256:
.venv/bin/python -m scripts.download_weights

# Запуск веб-сервера (на Windows используйте .venv\Scripts\python.exe):
MPLBACKEND=Agg .venv/bin/python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```
После запуска откройте `http://127.0.0.1:8000` в браузере.

---

## 3. Структура проекта

```text
FruitLens/
├── configs/
│   ├── inference.yaml          # Замороженные веса, SHA-256, imgsz, conf_threshold, iou_threshold
│   ├── nutrition_usda.json     # Оффлайн-справочник КБЖУ USDA SR Legacy (на 100 г)
│   ├── data_stage1.yaml        # YAML датасета Stage 1 (внешние данные)
│   └── data_stage2.yaml        # YAML датасета Stage 2 (own_train 2x + curated external; val=own_val)
├── docs/                       # Технические спецификации (00..06)
├── scripts/
│   ├── download_open_images.py # Прямая выкачка Open Images V5 с анти-шум фильтрами
│   ├── prepare_own_raw.py      # Конвертация HEIC/PNG/JPG, EXIF, ресайз <=1600px, dHash дедупликация
│   ├── prelabel_own.py         # Предразметка scene_* (stage1_ext.pt) и пустые .txt для neg_*
│   ├── split_and_audit.py      # Стратифицированный GroupSplit по сценам + аудит минимумов + коллажи
│   ├── build_training_dataset.py # Сборка YOLO датасетов Stage 1 и Stage 2
│   ├── train.py                # Обучение Stage 1 и Stage 2 (YOLO26l)
│   ├── tune_threshold.py       # Подбор conf_threshold строго на own_val и заморозка конфига
│   ├── evaluate.py             # Расчёт COCO mAP, Macro F1, MAE, Clean Rate, latency и галереи ошибок
│   ├── predict_dataset.py      # Прогон замороженной модели на наборе организаторов (5 форматов)
│   └── download_weights.py     # Загрузка весов по weights_url с проверкой SHA-256
├── src/
│   ├── core/                   # Конфиги, единый маппинг классов (0..3 / 1..4), расчёт КБЖУ
│   ├── ml/                     # FruitDetector, метрики (pycocotools + IoU=0.50), экспортёры
│   └── app/                    # FastAPI (routes, services, schemas, SQLite repository) + оффлайн static UI
├── tests/                      # Автотесты pytest (unit + FastAPI integration + smoke)
├── artifacts/training/         # Кривые обучения, results.csv, confusion_matrix
├── reports/                    # Отчёты аудита данных, метрики own_val и прогона организаторов
├── weights/                    # Сохранённые веса модели (best.pt / stage1_ext.pt)
└── storage/                    # Локальная SQLite БД (fruitlens.db) и сохранённые изображения
```

**Схема SQLite (`storage/fruitlens.db`):** таблица `scenes` хранит `id`, `created_at`, `original_filename`, `image_rel_path`, `image_width`, `image_height`, `note`, `model_name`, `conf_threshold`, `inference_ms`, счётчики `count_apple`, `count_banana`, `count_pear`, `count_orange`, `total_count`, `detections_json`, `nutrition_json`, `total_kcal`.

---

## 4. Данные

### Классы и правила разметки
- YOLO `.txt`: `0: apple`, `1: banana`, `2: pear`, `3: orange`.
- COCO / API / экспорт: `1: apple`, `2: banana`, `3: pear`, `4: orange`.
- В связках бананов размечается **каждый различимый экземпляр отдельной рамкой**; обрезанные краем кадра плоды ограничиваются краем кадра; изображения фруктов на экранах и упаковках не размечаются.

### Внешние источники (Stage 1 и дополнительный пул для Stage 2)
1. **Kaggle Fruit Images for Object Detection** (`mbkinaci/fruit-images-for-object-detection`) — `233` кадра после исключения `67` кадров с одиночной рамкой на всю связку бананов.
2. **LVIS Fruits and Vegetables** (`henningheyen/lvis-fruits-and-vegetables-dataset`) — `2200` очищенных позитивов (отфильтрованы микро-боксы `< 0.025` / площадь `< 0.001` и кадры `> 25` объектов) + `900` сбалансированных хард-негативов (`tomato`, `persimmon`, `clementine`, `mandarin orange`, `lemon`, `lime`, `peach`, `bell pepper`, `grape` и др.).
3. **Google Open Images V5** (`scripts/download_open_images.py`) — строгая фильтрация позитивов (`IsGroupOf=0`, `IsDepiction=0`) и хард-негативов (исключение любых кадров с целевыми классами и общим классом `Fruit /m/02xwb`).

### Собственная съёмка (`data/raw_own/`) и разбиение `own_train` / `own_val`
*Заполняется автоматически из `reports/dataset_summary.md` после запуска `scripts.split_and_audit`:*

| Сплит | Кадры всего | Позитивы | Негативы | Сцены | `apple` | `banana` | `pear` | `orange` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `own_train` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `own_val` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| **Всего** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** |

- **Условия съёмки и анти-утечка:** разбиение строго групповое (`GroupSplit` по папкам `scene_*` / `neg_*`) с проверкой `0` пересечения сцен и `0` дубликатов по перцептивному `dHash` между `own_train` и `own_val`. `own_val` не используется для обновления весов модели.

---

## 5. Модель и обучение

- **Архитектура:** `YOLO26l` (`ultralytics`, задача строго `detect` — только ограничивающие рамки).
- **2-ступенчатое обучение:**
  - **Stage 1 (`weights/stage1_ext.pt`):** предобучение/дообучение на внешних данных (`data_stage1.yaml`) с мягкими неразрушающими аугментациями (`mixup=0.0`, `erasing=0.0`, `hsv_h=0.012`, `hsv_s=0.35`, `hsv_v=0.40`, `mosaic=0.30`, `scale=0.35`).
  - **Stage 2 (`weights/best.pt`):** дообучение с `weights/stage1_ext.pt` на `configs/data_stage2.yaml` (`own_train` 2× + очищенные внешние позитивы без связочных бананов + внешние хард-негативы; валидация строго на `own_val`), оптимизатор `AdamW`, `lr0=0.0002`, `lrf=0.1`, `epochs=20`, `patience=8`, `mosaic=0.25`, `close_mosaic=10`, `erasing=0.0`, `mixup=0.0`.

```bash
# Подготовка собственных фото и аудит сплита
MPLBACKEND=Agg .venv/bin/python -m scripts.prepare_own_raw
MPLBACKEND=Agg .venv/bin/python -m scripts.prelabel_own --conf 0.25
MPLBACKEND=Agg .venv/bin/python -m scripts.split_and_audit

# Сборка Stage 2 и дообучение на own_train
MPLBACKEND=Agg .venv/bin/python -m scripts.build_training_dataset --stage 2
MPLBACKEND=Agg .venv/bin/python -m scripts.train --stage 2 --data configs/data_stage2.yaml --batch 8

# Подбор и заморозка порога строго на own_val
MPLBACKEND=Agg .venv/bin/python -m scripts.tune_threshold
```
Журналы и графики обучения: [`artifacts/training/stage1/`](artifacts/training/stage1/) и `artifacts/training/stage2/`.

---

## 6. Проверка качества

### Команды прогона
```bash
# Сравнение моделей на own_val
MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode baseline_oiv7 --dataset-dir data/own_val
MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode stage1 --dataset-dir data/own_val
MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode final --dataset-dir data/own_val

# Финальный прогон на наборе организаторов (без изменения весов и порога)
MPLBACKEND=Agg .venv/bin/python -m scripts.predict_dataset --images-dir <ORGANIZER_DIR> --out-dir reports/organizer_run --also-coco-full
```

### Результаты на собственной проверочной выборке (`own_val`, IoU = 0.50)
*Заполняется после Stage 2 и `scripts/evaluate.py`:*

| Модель | Порог `conf` | `mAP50` | `mAP50:95` | `Macro F1` | `Empty Clean Rate` | `MAE total` | Latency (mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (`yolov8l-oiv7.pt`) | 0.40 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| Stage 1 (`stage1_ext.pt`) | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| **Final Stage 2 (`best.pt`)** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** | **`[TODO]`** |

**Поклассовые метрики Final Stage 2 на `own_val` (`IoU = 0.50`):**

| Класс | `Precision` | `Recall` | `F1` | `MAE` |
|---|---:|---:|---:|---:|
| `apple` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `banana` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `pear` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `orange` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

### Результаты на наборе организаторов (`100` фото)
*Заполняется за 2 часа до защиты после прогона `scripts/predict_dataset.py`:*
- Выборка: `100` изображений (`20` без целевых объектов, `>= 50` экземпляров каждого класса).
- Настройки: замороженные `configs/inference.yaml` (`conf_threshold`, `iou_threshold`, `weights_sha256`).
- Характеристики ПК и скорость: `[TODO]`.
- Таблица метрик: `[TODO]`.

---

## 7. Тесты и проверки

```bash
.venv/bin/python -m ruff check src scripts tests
MPLBACKEND=Agg .venv/bin/python -m pytest -m "not slow"
MPLBACKEND=Agg .venv/bin/python -m pytest
```

- **Линтер `ruff`:** проверка стиля и импортов в `src/`, `scripts/`, `tests/`.
- **Юнит- и интеграционные тесты (`pytest`):**
  - `tests/test_nutrition.py` — загрузка таблицы USDA, расчёт КБЖУ на 100 г, нулевая и отрицательная масса, контракт конфига.
  - `tests/test_metrics.py` — IoU, 1-к-1 матчинг при `IoU=0.50`, пустые сцены (`Empty-Scene Clean Rate`), `Macro F1`, `MAE`, `pycocotools` `mAP`.
  - `tests/test_exporters.py` — экспорт в COCO JSON (`1..4`), detailed JSON, CSV (`utf-8-sig`) и YOLO `.txt` (`0..3`).
  - `tests/test_repository.py` — персистентность SQLite после закрытия и повторного открытия, фильтры, удаление.
  - `tests/test_api.py` — оффлайн-проверка UI/статических ассетов, валидация JPEG/PNG/EXIF, отказы `400`, полный цикл `analyze -> save -> list -> detail -> export -> delete`.
  - `tests/test_smoke_model.py` (`@pytest.mark.slow`) — загрузка замороженных весов с проверкой `SHA-256` и smoke-инференс.

---

## 8. Демонстрация и ограничения

- **Скриншоты интерфейса:** `[TODO — добавить в reports/screenshots/]` (главный экран анализа со связкой и КБЖУ, вкладка истории и экспорта).
- **Примеры ошибок (`reports/own_val/final/errors/`):** `[TODO — добавить top_fp / top_fn / best_hard после evaluate.py]`.
- **Известные ограничения:**
  - Сильно перекрытые плоды в глубине плотных связок/корзин могут иметь сниженную уверенность при `imgsz=640`.
  - Близкие визуально нецелевые плоды (хурма, мандарины, клементины, жёлтые коробки) требуют обязательного покрытия в `neg_*` обучающей выборки и порога `conf_threshold`, откалиброванного на `own_val`.

---

## 9. Участники и источники

- **Автор проекта:** `[Имя / распределение ролей]` — сбор и разметка собственных данных, проектирование пайплайна, обучение, интеграция и защита.
- **Инструменты разработки:** Python 3.12, Ultralytics YOLO26l, PyTorch, FastAPI, Pydantic, SQLite, `pycocotools`, Ruff, Pytest; при разработке использовался AI-ассистент.
- **Внешние датасеты и справочники:**
  - Kaggle *Fruit Images for Object Detection*: `https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection`
  - Kaggle *LVIS Fruits and Vegetables Dataset*: `https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset`
  - Google *Open Images V5*: `https://storage.googleapis.com/openimages/web/index.html`
  - *COCO Detection Evaluation*: `https://cocodataset.org/dataset/detection-eval.htm`
  - *USDA FoodData Central (SR Legacy)*: `https://fdc.nal.usda.gov/api-guide/`
