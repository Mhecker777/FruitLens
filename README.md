# FruitLens — Локальный визуальный учёт фруктов, КБЖУ и аудит витрин

> **Tag:** `v1.0-submission` *(фиксируется после завершения Stage 2 и заморозки `weights/best.pt`)*  
> **Commit:** `c241a92` *(обновляется при финальном теге)*  
> **Frozen Config:** [`configs/inference.yaml`](configs/inference.yaml)  
> **Weights SHA-256:** `384013b93c4a9532c8625bab692f370b5546a5617ef0b5230a126315864a4f11` *(текущий Stage 1 `weights/stage1_ext.pt`; обновится на `weights/best.pt` после `scripts/tune_threshold.py`)*

---

## 1. Идея и пользователь

**FruitLens** — 100% оффлайн-приложение компьютерного зрения (`FastAPI` + `SQLite` + чистый `HTML5/CSS/JS Canvas`) для точной детекции и подсчёта четырёх классов фруктов (`apple`, `banana`, `pear`, `orange`) строго по ограничивающим рамкам (`task: "detect"`), оценки массы и КБЖУ по базе **USDA FoodData Central (SR Legacy)**, ведения истории сцен и экспорта в `CSV` / `JSON`.

### Целевая аудитория и сценарии использования
1. **Домашний пользователь — режим `Дневник (ЗОЖ)`:** контроль рациона, расчёт калорийности, макронутриентов, клетчатки, витамина C и калия за сцену и за день, с детерминированными рекомендациями.
2. **Розница / пищеблок — режим `Витрина (Магазин)`:** аудит выкладки фруктов с одной обзорной камеры. Изображение виртуально делится на зоны полки (`2_rows`, `3_rows`, `grid_2x2`, `full`), для каждой зоны задаётся плановая норма и мгновенно вычисляется процент заполнения и статус дефицита без установки отдельных камер на каждую полку.

### Реализованные функции
- **Обязательный контур:**
  1. **Загрузка:** `JPEG` и `PNG` (до 20 МБ, автокоррекция EXIF-ориентации) через Drag & Drop или выбор файла.
  2. **Детекция и подсчёт:** отображение bbox-рамок, классов, уверенности (`conf`), поклассовой нумерации на связках (`#1`, `#2`, ...), переключение слоёв разметки и интерактивная подсветка выбранного класса на Canvas.
  3. **Сохранение:** атомарная запись анализа (`Analyze -> Atomic Save`) в локальную SQLite-базу (`storage/fruitlens.db`) и JPEG-изображения в `storage/images/`.
  4. **История:** вкладка «История и экспорт», сохраняющаяся между перезапусками, с фильтрацией по классу и пустым сценам (`fruit=empty`), поиском, детальным просмотром и удалением.
  5. **Экспорт:** выгрузка выбранных сцен или всей истории в `CSV` (`utf-8-sig`) и `JSON`.
- **Продуктовые расширения:**
  - **Расчёт КБЖУ и микронутриентов:** по локальному справочнику **USDA FoodData Central (SR Legacy)** ([`configs/nutrition_usda.json`](configs/nutrition_usda.json)) с базой **на 100 г съедобной части**; явная атрибуция источника отображается в интерфейсе (`#usda-source-visible`).
  - **Автооценка массы плода (`src/ml/weight_estimator.py`) и ручная корректировка:** детерминированная оценка массы и калибра (`small` / `medium` / `large`) через Lab+Otsu контуры и `minAreaRect` внутри каждого bbox + 1-клик подстановка средних ориентиров USDA, переключатель калибра (`0.75×` / `1.0×` / `1.25×`) и ручной ввод граммов пользователем.
  - **Трекер дня (`/api/diary/today`):** агрегирует потреблённые за текущие сутки калории, белки/жиры/углеводы, клетчатку, витамин C и калий с детерминированной подсказкой по балансу рациона.
  - **Режим аудита витрины (`Витрина (Магазин)`):** виртуальные зоны на Canvas (`2_rows`, `3_rows`, `grid_2x2`, `full`), учёт нормы по каждой зоне и расчёт заполняемости в `%`.

---

## 2. Установка и запуск

Приложение работает **полностью локально, без повторного обучения модели и без доступа к интернету** (без Node.js/npm и без внешних CDN).

- **Python:** `3.12` (`>=3.12,<3.13`), рекомендуется `uv`.
- **Зависимости:** зафиксированы в [`requirements.txt`](requirements.txt) (runtime, оценка, тесты) и [`requirements-train.txt`](requirements-train.txt) (подготовка фото, `pillow-heif`, `imagehash`).

### Установка и запуск на macOS (Apple Silicon MPS) / Linux
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# Проверка/загрузка замороженных весов с контролем SHA-256 (если не лежат в weights/):
.venv/bin/python -m scripts.download_weights

# Запуск веб-приложения (для macOS MPS рекомендуется PYTORCH_ENABLE_MPS_FALLBACK=1):
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

### Установка на Windows + NVIDIA CUDA `cu128` (в т.ч. RTX 5060 Blackwell)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
$lines = Get-Content requirements.txt | Where-Object { $_ -and $_ -notmatch '^(torch|torchvision)==|^uvloop' }
$lines | Set-Content _tmp_req.txt
uv pip install --python .venv\Scripts\python.exe --no-deps -r _tmp_req.txt
Remove-Item _tmp_req.txt

$env:MPLBACKEND="Agg"
.venv\Scripts\python.exe -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

### Запуск через CPU Docker (опционально для воспроизводимой проверки)
```bash
docker compose up --build
```
Конфигурация в [`Dockerfile`](Dockerfile) (`python:3.12-slim`) и [`docker-compose.yml`](docker-compose.yml) поднимает CPU-сервис `fruitlens` на `http://127.0.0.1:8000` с пробросом `./storage`, `./weights` и `./configs`. *(На macOS для локального инференса/обучения на Apple MPS используется нативный `.venv`, а не Docker.)*

После запуска откройте `http://127.0.0.1:8000` в браузере.

---

## 3. Структура проекта

```text
hackaton_AIRI/
├── Dockerfile                    # CPU-контейнер для воспроизводимого деплоя веб-сервиса
├── .dockerignore                 # Исключения сборки Docker-образа
├── docker-compose.yml            # Сервис fruitlens (8000:8000, ./storage, ./weights, ./configs)
├── pyproject.toml                # Конфигурация ruff (py312, line-length=100) и pytest (маркер slow)
├── requirements.txt              # Фиксированные зависимости приложения, оценки и тестов
├── requirements-train.txt        # Доп. зависимости пайплайна данных и обучения
├── configs/
│   ├── classes.txt               # Названия 4 целевых классов для инструментов разметки
│   ├── inference.yaml            # Активная/замороженная конфигурация модели, SHA-256 и порогов
│   ├── nutrition_usda.json       # Оффлайн-справочник КБЖУ, клетчатки, Vit C и калия USDA SR Legacy
│   ├── data_stage1.yaml          # Конфигурация датасета Stage 1 (внешние датасеты)
│   └── data_stage2.yaml          # Конфигурация датасета Stage 2 (own_train + external; val=own_val)
├── docs/                         # Технические спецификации (00..06)
├── scripts/
│   ├── _common.py                # Общие пути, логгер и вспомогательные утилиты скриптов
│   ├── download_open_images.py   # Выкачка позитивов и хард-негативов из Open Images V5
│   ├── prepare_own_raw.py        # Конвертация HEIC/PNG/JPG -> JPEG, EXIF, <=1600 px, dHash-дедупликация
│   ├── prelabel_own.py           # Предразметка scene_* (stage1_ext.pt / fallback) и пустые .txt для neg_*
│   ├── start_labeling.py         # Вспомогательный запуск подготовки, предразметки и AnyLabeling GUI
│   ├── split_and_audit.py        # GroupSplit по сценам + аудит минимумов + коллажи проверки
│   ├── build_training_dataset.py # Сборка YOLO bbox-датасетов Stage 1 и Stage 2
│   ├── train.py                  # Обучение Stage 1 и Stage 2 (YOLO26l)
│   ├── tune_threshold.py         # Подбор conf_threshold строго на own_val и заморозка configs/inference.yaml
│   ├── evaluate.py               # Расчёт COCO mAP, Macro F1, MAE, Clean Rate, latency и галереи ошибок
│   ├── predict_dataset.py        # Прогон замороженной модели на наборе организаторов (5 форматов)
│   └── download_weights.py       # Загрузка весов по weights_url с проверкой SHA-256
├── src/
│   ├── core/                     # config.py, constants.py (0..3 / 1..4), nutrition.py
│   ├── ml/                       # detector.py, weight_estimator.py, metrics.py, exporters.py
│   └── app/                      # main.py, database.py, repository.py, schemas.py, services.py, routes.py, static/
├── tests/                        # 8 модулей pytest (unit, API, repository, weight, exporters, predict, smoke)
├── artifacts/training/           # Журналы, графики и матрицы ошибок обучения (stage1/, stage2/)
├── reports/                      # dataset_summary.{json,md}, label_audit/, метрики own_val и organizer_run
├── weights/                      # Веса модели (stage1_ext.pt и итоговый best.pt)
└── storage/                      # Локальная SQLite БД (fruitlens.db), tmp/ и images/
```

**Схема SQLite (`storage/fruitlens.db`, таблица `scenes`):**  
`id`, `created_at`, `original_filename`, `image_rel_path`, `image_width`, `image_height`, `note`, `model_name`, `conf_threshold`, `inference_ms`, `count_apple`, `count_banana`, `count_pear`, `count_orange`, `total_count`, `detections_json`, `nutrition_json`, `total_kcal`, `total_mass_g`, `total_protein_g`, `total_fat_g`, `total_carbs_g`, `total_fiber_g`, `total_vitamin_c_mg`, `total_potassium_mg` (индекс `idx_scenes_created_at`).

**Основные REST API эндпоинты (`src/app/routes.py`):**
- `GET /` — оффлайн SPA-интерфейс ([`src/app/static/index.html`](src/app/static/index.html)).
- `GET /api/health` — статус, активная модель, `conf_threshold`, число сохранённых сцен.
- `GET /api/nutrition/reference` — справочник USDA SR Legacy (`per_100g`, `average_fruit_grams`, `reference_area_cm2`).
- `POST /api/analyze` — валидация JPEG/PNG, детекция, оценка массы и калибра, временное сохранение `upload_id`.
- `POST /api/scenes` — атомарное сохранение сцены с пользовательскими/оцененными массами в SQLite + `storage/images/`.
- `GET /api/diary/today` — сводка КБЖУ и микронутриентов за текущие сутки + рекомендация.
- `GET /api/scenes`, `GET /api/scenes/{scene_id}`, `DELETE /api/scenes/{scene_id}` — история, поиск, фильтрация, удаление.
- `GET /api/export?format=csv|json` — экспорт выбранных сцен или всей истории.

---

## 4. Данные

### Правила классов и разметки
- **Внутри YOLO `.txt`:** `0: apple`, `1: banana`, `2: pear`, `3: orange`.
- **В API / COCO JSON / экспорте:** `1: apple`, `2: banana`, `3: pear`, `4: orange`.
- В связках бананов каждый различимый плод размечается **отдельным bounding box**; частично перекрытые и обрезанные краем кадра плоды включаются по видимой части; изображения фруктов на экранах и упаковках не размечаются и относятся к негативным фонам.

### Внешние датасеты (только для `train` / Stage 1 и буфера Stage 2)
1. **Kaggle Fruit Images for Object Detection** (`mbkinaci/fruit-images-for-object-detection`) — `233` кадра (исключены `67` кадров со связкой бананов под одной рамкой).
2. **LVIS Fruits and Vegetables** (`henningheyen/lvis-fruits-and-vegetables-dataset`) — лимиты сборки `<= 2200` очищенных позитивов (фильтр микро-рамок `< 0.025`, площади `< 0.001` и перегруженных кадров `> 25` объектов) и `<= 900` сбалансированных хард-негативов (`tomato`, `persimmon`, `clementine`, `mandarin orange`, `lemon`, `lime`, `peach`, `bell pepper`, `grape` и др.).
3. **Google Open Images V5** (`scripts/download_open_images.py`) — строгая фильтрация позитивов (`IsGroupOf=0`, `IsDepiction=0`) и хард-негативов с исключением целевых классов и зонтичного `Fruit /m/02xwb`.

### Собственная съёмка и разбиение `own_train` / `own_val`
По фактическому отчёту [`reports/dataset_summary.md`](reports/dataset_summary.md) (`GroupSplit` seed `3`, `0` пересечений по сценам, `0` коллизий `dHash` между train и val; проверены визуальные коллажи [`reports/label_audit/own_train_collage_01.jpg`](reports/label_audit/own_train_collage_01.jpg) и [`reports/label_audit/own_val_collage_01.jpg`](reports/label_audit/own_val_collage_01.jpg)):

| Сплит | Кадры всего | Позитивы | Негативы | Сцены | `apple` | `banana` | `pear` | `orange` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `own_train` | 248 | 153 | 95 | 6 | 679 | 115 | 68 | 48 |
| `own_val` | 165 | 132 | 33 | 2 | 106 | 62 | 44 | 15 |
| **Всего** | **413** | **285** | **128** | **8** | **785** | **177** | **112** | **63** |

- **Группы сцен:**
  - `own_train`: `scene_02_bedroom`, `scene_03_shop`, `scene_04_other`, `neg_01_kitchen`, `neg_02_shop`, `neg_03_bedroom`.
  - `own_val`: `scene_01_kitchen`, `neg_04_other`.
- **Защита от утечки:** при подготовке сырья 4 кросс-сценовых дубликата удалены из общего пула (`data/own_duplicates/cross_scene/`), `own_val` изолирован от обучения на всех этапах. Все минимумы ТЗ (`>= 300` фото, `>= 250` позитивов, `>= 50` негативов, `>= 50` плодов каждого класса, доля каждого класса `<= 70%`) — **`PASSED`**.

---

## 5. Модель и обучение

- **Архитектура:** `YOLO26l` (`ultralytics`, задача строго `detect` — чистая детекция рамок без масок и полигонов).
- **Stage 1 (`weights/stage1_ext.pt`):** обучен на внешних данных (`25` эпох, журналы в [`artifacts/training/stage1/`](artifacts/training/stage1/)), итоговые валидационные метрики по [`artifacts/training/stage1/results.csv`](artifacts/training/stage1/results.csv): `mAP50 = 0.72624`, `mAP50-95 = 0.5345`, `Precision = 0.74649`, `Recall = 0.66169`.
- **Stage 2 (`weights/best.pt`):** дообучение с `weights/stage1_ext.pt` на `configs/data_stage2.yaml` (`own_train` + отобранные внешние позитивы и хард-негативы, валидация на `own_val`) — *в процессе обучения на GPU перед финальной заморозкой конфига*.

```bash
# 1. Подготовка собственных фото и групповой аудит/сплит
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.prepare_own_raw
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.prelabel_own --conf 0.25
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.split_and_audit --input-dir data/own_to_review --train-out data/own_train --val-out data/own_val

# 2. Сборка Stage 2 и дообучение от weights/stage1_ext.pt
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.build_training_dataset --stage 2
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.train --stage 2 --data-yaml configs/data_stage2.yaml --batch 8

# 3. Подбор рабочего порога строго на data/own_val и заморозка configs/inference.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.tune_threshold --own-val-dir data/own_val
```

---

## 6. Проверка качества

### Команды оценки и финального прогона
```bash
# Сравнение Baseline OIV7 vs Stage 1 vs Final Stage 2 строго на data/own_val
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode baseline_oiv7 --dataset-dir data/own_val --out-dir reports/baseline_own_val
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode stage1 --dataset-dir data/own_val --out-dir reports/stage1_own_val
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.evaluate --mode final --dataset-dir data/own_val --out-dir reports/final_own_val

# Финальный прогон замороженной модели на наборе организаторов (без подбора порогов и дообучения)
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.predict_dataset --images-dir <ORGANIZER_DIR> --out-dir reports/organizer_run --also-coco-full
```

### Результаты на `own_val` (`165` кадров, `IoU = 0.50`)
*Заполняется по завершении обучения Stage 2 и выполнения `scripts/evaluate.py`:*

| Модель | Порог `conf` | `mAP50` | `mAP50:95` | `Macro F1` | `Empty Clean Rate` | `MAE total` | Latency (mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (`yolov8l-oiv7.pt`) | 0.40 | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` |
| Stage 1 (`weights/stage1_ext.pt`) | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` | `[Pending]` |
| **Final Stage 2 (`weights/best.pt`)** | **`[Pending]`** | **`[Pending]`** | **`[Pending]`** | **`[Pending]`** | **`[Pending]`** | **`[Pending]`** | **`[Pending]`** |

**Поклассовые метрики Final Stage 2 на `own_val` (`IoU = 0.50`):** `[Pending после Stage 2]`.

### Результаты на наборе организаторов
- *Заполняется непосредственно после запуска `scripts/predict_dataset.py` с замороженным [`configs/inference.yaml`](configs/inference.yaml).*
- **Стенды:** MacBook Pro 16" Apple M4 Max (36 GB RAM, MPS) — инференс и разработка; ASUS (NVIDIA RTX 5060, CUDA `cu128`) — обучение Stage 2.

---

## 7. Тесты и проверки

```bash
.venv/bin/ruff check src scripts tests
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/pytest -v -m "not slow"
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/pytest -v
```

### Покрытие тестами (`tests/`)
- [`tests/test_nutrition.py`](tests/test_nutrition.py) — загрузка справочника USDA, арифметика per-100g, нулевая и отрицательная масса, валидация конфигов.
- [`tests/test_weight_estimator.py`](tests/test_weight_estimator.py) — детерминированная оценка веса и калибра (`no random`), различие мелких и крупных плодов, пустые детекции.
- [`tests/test_metrics.py`](tests/test_metrics.py) — расчёт IoU, 1-к-1 матчинг при `IoU=0.50`, `Empty-Scene Clean Rate`, `Macro F1`, `MAE`, `pycocotools mAP`, сбор сведений о железе.
- [`tests/test_exporters.py`](tests/test_exporters.py) — экспорт в COCO JSON (`1..4`, `[x, y, w, h]`), detailed JSON, CSV `utf-8-sig` и YOLO `.txt` (`0..3`).
- [`tests/test_repository.py`](tests/test_repository.py) — сохранность SQLite между закрытиями/перезапусками, автоматическая миграция колонок, фильтры `fruit` и поиск.
- [`tests/test_api.py`](tests/test_api.py) — интеграционные тесты FastAPI (`TestClient`), оффлайн UI и блок `#usda-source-visible`, валидация EXIF JPEG/PNG и отказы `400`, полный жизненный цикл `analyze -> save -> list -> detail -> media -> export -> delete`, расчёт диетологических советов.
- [`tests/test_predict_dataset.py`](tests/test_predict_dataset.py) — отказ `exit 1` при пустом или неверном `weights_sha256`, полный экспорт 5 форматов, `run_metadata.json` и визуализаций.
- [`tests/test_smoke_model.py`](tests/test_smoke_model.py) (`@pytest.mark.slow`) — smoke-тест реального инференса замороженной модели с проверкой `weights_sha256`.

**Последний зафиксированный прогон на MacBook Pro M4 Max:**
- `.venv/bin/ruff check src scripts tests` — **`All checks passed!`**
- `PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/pytest -v -m "not slow"` — **`37 passed, 1 deselected`** *(тест `slow` запускается после заморозки `weights/best.pt`)*.

---

## 8. Демонстрация и ограничения

- **Скриншоты интерфейса:** `[TODO — Блок 3: добавить скриншоты в reports/screenshots/ для режимов «Дневник (ЗОЖ)», «Витрина (Магазин)» и «История и экспорт»]`.
- **Галерея ошибок `own_val` (`top_fp` / `top_fn` / `best_hard`):** `[TODO — будет сгенерирована scripts/evaluate.py --mode final после Stage 2]`.
- **Известные ограничения:**
  - При сильном перекрытии в плотных связках или корзинках при `imgsz=640` глубокие плоды могут детектироваться с пониженной уверенностью.
  - Автооценка массы в `weight_estimator.py` основана на площади контура без физического эталона (монеты/весов) в кадре и носит ориентировочный характер — для точного расчёта КБЖУ пользователь всегда может скорректировать граммы вручную.
  - Визуально близкие нецелевые плоды (хурма, мандарины, клементины) требуют калиброванного порога `conf_threshold` и наличия в `neg_*` обучающей выборки.

---

## 9. Участники и источники

- **Автор проекта:** Марк Воронов — сбор и верификация разметки собственных фотографий, архитектура пайплайна, обучение, интеграция бэкенда и веб-интерфейса, защита проекта.
- **Инструменты и AI-ассистент:** Python 3.12, Ultralytics YOLO26l, PyTorch, OpenCV, FastAPI, Pydantic, SQLite, `pycocotools`, Ruff, Pytest; при разработке использовался AI-ассистент **Hydrogen**.
- **Внешние датасеты и стандарты:**
  - Kaggle *Fruit Images for Object Detection*: https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection
  - Kaggle *LVIS Fruits and Vegetables Dataset*: https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset
  - Google *Open Images V5*: https://storage.googleapis.com/openimages/web/index.html
  - *COCO Detection Evaluation*: https://cocodataset.org/dataset/detection-eval.htm
  - *USDA FoodData Central (SR Legacy)*: https://fdc.nal.usda.gov/api-guide/
