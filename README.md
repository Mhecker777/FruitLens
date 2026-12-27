# FruitLens

Находит на фото яблоки, бананы, груши и апельсины, считает их и прикидывает вес и калории. Работает на обычном компьютере без интернета.

**Призёр II степени хакатона AtomAI Hack в МИФИ, декабрь 2026.** Делали вдвоём: [Марк Воронов](https://github.com/Mhecker777) и Дмитрий Антонов.

![FruitLens нашёл 94 яблока в двух ящиках](reports/screenshots/05_dense_apples_94.jpg)

## Главное

- **Модель:** YOLO26l, обучена в два этапа. Сначала открытые датасеты, потом 361 наше фото. Ещё 165 своих фото отложили для проверки.
- **Проверка без подгонки:** порог уверенности подбирали только на своих отложенных фото. Перед прогоном на наборе организаторов веса и настройки заморозили.
- **Приложение:** подсчёт, вес и калории, дневник, проверка полок в магазине, история, выгрузка в CSV и JSON.
- **Тесты:** 39 штук на pytest.

| Где проверяли | Фото | mAP50 | Macro F1 |
|---|---:|---:|---:|
| Готовая модель на наших отложенных фото | 165 | 0,82 | 0,73 |
| **FruitLens на наших отложенных фото** | 165 | **0,93** | **0,87** |
| **FruitLens на наборе организаторов** | 367 | **0,90** | **0,87** |
| FruitLens на фото из открытых датасетов | 679 | 0,77 | 0,70 |

**Слабое место:** на фото из открытых датасетов модель пропускает около 40% фруктов (последняя строка таблицы). Вес оценивается по площади на снимке, поэтому он приблизительный.

## Быстрый старт

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Веса модели уже лежат в репозитории.

```bash
git clone https://github.com/Mhecker777/FruitLens.git && cd FruitLens
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m uvicorn src.app.main:app --port 8000
```

Приложение откроется на http://localhost:8000. Команды для Windows и видеокарты NVIDIA есть в [разделе 2](#2-установка-и-запуск).

## Версия, сданная на хакатоне

- **Tag:** `v1.0-submission` *(финальная версия к сдаче)*
- **Commit:** `v1.0-submission` *(актуальный коммит релиза привязан к тегу `v1.0-submission`)*
- **Frozen Config:** [`configs/inference.yaml`](configs/inference.yaml)
- **Weights SHA-256:** `2339e8659ba03f95cf8ff4946488d294c5074217e8ae015fe5cb36367180d61a` *(`weights/best.pt`, `yolo26l`, `conf_threshold: 0.54`)*
- **Own Dataset (Google Drive):** https://drive.google.com/drive/folders/1pNZgLs3xUs7UdBoXzpcpoyBsilL4b650?usp=sharing *(собственные фото и разметка `own_train` / `own_val`, `526` кадров)*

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
- **Дополнительное управление и продуктовые расширения:**
  - **Расчёт КБЖУ и микронутриентов:** по локальному справочнику **USDA FoodData Central (SR Legacy)** ([`configs/nutrition_usda.json`](configs/nutrition_usda.json)) с базой **на 100 г съедобной части**; явная атрибуция источника отображается в интерфейсе (`#usda-source-visible`).
  - **Автооценка массы плода (`src/ml/weight_estimator.py`) и ручная корректировка:** детерминированная оценка массы и калибра (`small` / `medium` / `large`) через Lab+Otsu контуры и `minAreaRect` внутри каждого bbox + 1-клик подстановка средних ориентиров USDA, переключатель калибра (`0.75×` / `1.0×` / `1.25×`) и ручной ввод граммов пользователем.
  - **Трекер дня (`/api/diary/today`):** агрегирует потреблённые за текущие сутки калории, белки/жиры/углеводы, клетчатку, витамин C и калий с детерминированной подсказкой по балансу рациона.
  - **Режим аудита витрины (`Витрина (Магазин)`):** быстрые шаблоны (`2_rows`, `3_rows`, `grid_2x2`, `full`) или **ручное рисование полок мышью прямо на Canvas**, индивидуальная норма и привязка каждой полки к целевому фрукту, автоматическая подсветка пересортицы (`⚠ Не там` красной рамкой на фото и в отчёте) и сохранение конфигурации полок в `localStorage`.
  - **Выгрузка кадра с разметкой (`Скачать PNG`):** сохранение снимка Canvas с рамками, зонами полок и предупреждениями одним кликом.
  - **Вкладка «Отладка и проверка» (`Batch Predict` + `GT Eval`):** пакетная загрузка пачки фото/папки с экспортом `Counts CSV` / `Boxes CSV` / `Detailed JSON`, а также загрузка размеченных фото (`YOLO .txt` или `COCO JSON`) с расчётом `mAP50`, `mAP50:95`, `Macro F1`, `Empty Clean Rate`, `MAE`, таблицей по классам и визуальным сравнением `GT` и предсказаний на Canvas.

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
- `POST /api/debug/batch` и `POST /api/debug/evaluate` — пакетный инференс нескольких фото и оценка метрик по загруженной `YOLO .txt` / `COCO JSON` разметке.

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
- **Ссылка на собственный датасет (фото и разметка `own_train` / `own_val`):** https://drive.google.com/drive/folders/1pNZgLs3xUs7UdBoXzpcpoyBsilL4b650?usp=sharing
- По фактическому отчёту [`reports/dataset_summary.md`](reports/dataset_summary.md) (`GroupSplit` seed `3`, `0` пересечений по сценам, `0` коллизий `dHash` между train и val; проверены визуальные коллажи [`reports/label_audit/own_train_collage_01.jpg`](reports/label_audit/own_train_collage_01.jpg) и [`reports/label_audit/own_val_collage_01.jpg`](reports/label_audit/own_val_collage_01.jpg)):

| Сплит | Кадры всего | Позитивы | Негативы | Сцены | `apple` | `banana` | `pear` | `orange` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `own_train` | 361 | 236 | 125 | 8 | 770 | 166 | 91 | 150 |
| `own_val` | 165 | 132 | 33 | 2 | 106 | 62 | 44 | 15 |
| **Всего** | **526** | **368** | **158** | **10** | **876** | **228** | **135** | **165** |

- **Группы сцен:**
  - `own_train`: `scene_02_bedroom`, `scene_03_shop`, `scene_04_other`, `scene_05_extra`, `neg_01_kitchen`, `neg_02_shop`, `neg_03_bedroom`, `neg_05_extra`.
  - `own_val`: `scene_01_kitchen`, `neg_04_other`.
- **Состав `scene_05_extra`:** помимо собственных фото, в `own_train` (`scene_05_extra`) включены `3` дополнительно размеченных нами вручную кадра (`1` фото из интернета и `2` кадра из презентации организаторов); отложенная валидация `own_val` содержит исключительно оригинальные собственные снимки.
- **Защита от утечки:** при подготовке сырья кросс-сценовые и внутрисценовые дубликаты удалены из общего пула (`data/own_duplicates/`, `data/own_duplicates_extra/`), `own_val` изолирован от обучения на всех этапах. Все минимумы ТЗ (`>= 300` фото, `>= 250` позитивов, `>= 50` негативов, `>= 50` плодов каждого класса, доля каждого класса `<= 70%`) — **`PASSED`**.

---

## 5. Модель и обучение

- **Архитектура:** `YOLO26l` (`ultralytics`, задача строго `detect` — чистая детекция рамок без масок и полигонов).
- **Stage 1 (`weights/stage1_ext.pt`):** базовое обучение на внешних данных (`25` эпох, журналы в [`artifacts/training/stage1/`](artifacts/training/stage1/)), итоговые валидационные метрики в [`artifacts/training/stage1/results.csv`](artifacts/training/stage1/results.csv): `mAP50 = 0.72624`, `mAP50-95 = 0.5345`, `Precision = 0.74649`, `Recall = 0.66169`.
- **Stage 2 (`weights/best.pt`, замороженная модель):**
  1. Начальное бережное дообучение от `weights/stage1_ext.pt` (`freeze=10`, `AdamW`, `lr0=5e-05`, `10` эпох) со сбалансированным внешним буфером.
  2. **Noise-hardened дообучение на полном `own_train` (`361` кадр × 2) + `1300` сбалансированных внешних фото (`1000` позитивов + `300` хард-негативов):** добавлены детерминированные сенсорные искажения (`--noise-augment`: ISO/Gaussian шум, blur, сдвиг яркости, JPEG-сжатие при сохранении ~58% чистых кадров), `10` эпох с размороженным бэкбоном (`lr0=4e-05`, `AdamW`, `batch=8`, `mosaic=0.20`, `close_mosaic=4`, `mixup=0.0`, `erasing=0.0`).
  - Кривые и отчёты Stage 2: [`artifacts/training/stage2/results.csv`](artifacts/training/stage2/results.csv), [`results.png`](artifacts/training/stage2/results.png), [`BoxPR_curve.png`](artifacts/training/stage2/BoxPR_curve.png), [`confusion_matrix_normalized.png`](artifacts/training/stage2/confusion_matrix_normalized.png), [`args.yaml`](artifacts/training/stage2/args.yaml).
  - Подбор порога на `own_val`: [`reports/final_own_val/threshold_sweep.png`](reports/final_own_val/threshold_sweep.png) — выбран **`conf_threshold = 0.54`** (зафиксирован вместе с `weights_sha256` в [`configs/inference.yaml`](configs/inference.yaml)).

```bash
# 1. Подготовка собственных фото и групповой аудит/сплит
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.prepare_own_raw
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.prelabel_own --conf 0.25
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.split_and_audit --input-dir data/own_to_review --train-out data/own_train --val-out data/own_val

# 2. Сборка noise-hardened Stage 2 (сбалансированный внешний микс + шум/блюр/JPEG) и дообучение
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.build_training_dataset --stage 2 --stage2-ext-positives 1000 --stage2-ext-negatives 300 --noise-augment
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.train --stage 2 --data-yaml configs/data_stage2.yaml --batch 8 --epochs 10 --lr0 0.00004 --mosaic 0.20 --close-mosaic 4

# 3. Подбор рабочего порога строго на data/own_val и заморозка configs/inference.yaml
PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv/bin/python -m scripts.tune_threshold --own-val-dir data/own_val --out-dir reports/final_own_val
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

### Результаты на собственной отложенной выборке `own_val` (`165` кадров, `33` негатива, `IoU = 0.50`)
Данные из [`reports/baseline_own_val/metrics_table.md`](reports/baseline_own_val/metrics_table.md), [`reports/stage1_own_val/metrics_table.md`](reports/stage1_own_val/metrics_table.md) и [`reports/final_own_val/metrics_table.md`](reports/final_own_val/metrics_table.md) (стенд прогона отчётов: Windows 11, 16 CPU cores, 31.12 GB RAM, `cuda`):

| Модель | Порог `conf` | `mAP50` | `mAP50:95` | `Macro F1` | `Empty Clean Rate` | `MAE total` | Latency (mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (`yolov8l-oiv7.pt`) | 0.40 | 0.8225 | 0.7903 | 0.7334 | 1.0000 | 0.4848 | 31.5 / 35.4 ms (31.7 FPS) |
| Stage 1 (`weights/stage1_ext.pt`) | 0.45 | 0.8778 | 0.5857 | 0.8128 | 0.8485 | 0.2485 | 38.6 / 44.5 ms (25.9 FPS) |
| **Final Stage 2 (`weights/best.pt`)** | **0.54** | **0.9276** | **0.5874** | **0.8717** | **1.0000** | **0.2424** | **26.4 / 29.6 ms (37.9 FPS)** |

**Поклассовые метрики Final Stage 2 на `own_val` (`conf = 0.54`, `IoU = 0.50`, `Micro P = 0.9442`, `Micro R = 0.8194`, `MAE macro class = 0.0697`):**

| Класс | `TP` | `FP` | `FN` | `Precision` | `Recall` | `F1` | `MAE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 89 | 1 | 17 | 0.9889 | 0.8396 | 0.9082 | 0.1091 |
| `banana` | 45 | 2 | 17 | 0.9574 | 0.7258 | 0.8257 | 0.0909 |
| `pear` | 37 | 4 | 7 | 0.9024 | 0.8409 | 0.8706 | 0.0545 |
| `orange` | 15 | 4 | 0 | 0.7895 | 1.0000 | 0.8824 | 0.0242 |

**Устойчивость к зашумлению (детерминированный стресс-тест на `own_val`, `165` кадров, `conf = 0.54`):**
- Умеренный сенсорный шум + JPEG + лёгкий blur: `mAP50 = 0.8262` (`+0.0380` vs baseline Stage 2 без noise-аугментаций), `Macro F1 = 0.7501`, `Empty Clean = 0.9394`.
- Сильный сенсорный шум + blur + низкий свет (`σ=26..40`, `q=22..38`): `mAP50 = 0.7079` (`+0.1155`), `Macro F1 = 0.6675` (`+0.2382`), `Orange F1 = 0.6471` (`+0.4071`).
- Контрольная внешняя выборка [`reports/final_ext_val/metrics_table.md`](reports/final_ext_val/metrics_table.md) (`679` кадров): `mAP50 = 0.7687`, `Macro F1 = 0.7049`, `Micro Precision = 0.8611`, `Empty Clean = 0.8952`.

**Дополнительный замер скорости замороженной модели на MacBook Pro 16" Apple M4 Max** (`36.0 GB RAM`, `14 CPU cores`, `device=mps`, `40` кадров `own_val`, `warmup=5`):  
`mean = 32.05 ms`, `median = 30.08 ms`, `p95 = 31.98 ms` (**`31.2 FPS`**).

### Результаты прогона на наборе организаторов (`data/to_test`, `367` кадров, `626` объектов, `0` фонов, `conf = 0.54`, `IoU = 0.50`)

Прогон выполнен строго замороженной моделью [`weights/best.pt`](weights/best.pt) (`SHA-256: 2339e8659ba03f95cf8ff4946488d294c5074217e8ae015fe5cb36367180d61a`) с зафиксированными настройками [`configs/inference.yaml`](configs/inference.yaml) (`imgsz=640`, `conf=0.54`, `nms_iou=0.6`, `max_det=150`) без дообучения и подбора порога.  
- **Состав и источники в `annotations.json`:** `367` изображений (`.jpg`), `626` эталонных рамок (`apple`: `159`, `banana`: `171`, `pear`: `168`, `orange`: `128`), `0` пустых фонов; источники: `Duhok-FruitVeg16 v1.0` (`123` фото / `252` рамки), `Fruit (zyhwp / hbt123-123)` (`160` фото / `167` рамок), `Open Images V7` (`84` фото / `207` рамок).
- **Стенд прогона:** `Windows 11` (`Windows-11-10.0.26300-SP0`), CPU `AMD64` (`16` потоков), RAM `31.12 GB`, GPU `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.96 GB VRAM`), устройство `cuda`, `Python 3.12.10`, `PyTorch 2.11.0+cu128`, `Ultralytics 8.4.227`.

| `mAP50` | `mAP50:95` | `Macro F1` | `Micro P` | `Micro R` | `Micro F1` | `MAE total` | `MAE macro class` | Latency (mean / median / p95) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.9026** | **0.6172** | **0.8694** | 0.8893 | 0.8594 | 0.8741 | **0.2861** | **0.0933** | 57.6 ms (17.4 FPS) / **25.6 ms (39.0 FPS)** / 142.3 ms |

**Поклассовые метрики на наборе организаторов (`conf = 0.54`, `IoU = 0.50`):**

| Класс | `TP` | `FP` | `FN` | `Precision` | `Recall` | `F1` | `MAE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 146 | 16 | 13 | 0.9012 | 0.9182 | **0.9097** | 0.0736 |
| `banana` | 165 | 24 | 6 | 0.8730 | 0.9649 | **0.9167** | 0.0708 |
| `pear` | 134 | 23 | 34 | 0.8535 | 0.7976 | **0.8246** | 0.1281 |
| `orange` | 93 | 4 | 35 | 0.9588 | 0.7266 | **0.8267** | 0.1008 |

- **Разбивка по источникам внутри `data/to_test`:** `Duhok-FruitVeg16 v1.0` — `mAP50 = 0.9529`, `mAP50:95 = 0.6525`, `Macro F1 = 0.9115`; `Open Images V7` — `mAP50 = 0.9479`, `mAP50:95 = 0.7345`, `Macro F1 = 0.9080`; `Fruit (zyhwp / hbt123-123)` — `mAP50 = 0.7449`, `mAP50:95 = 0.4457`, `Macro F1 = 0.7235` (расхождение вызвано единой групповой рамкой на связку бананов в эталоне этого поднабора, тогда как модель размечает каждый банан поштучно согласно требованиям кейса, а также неполной разметкой части плодов на заднем плане в многообъектных кадрах).

---

## 7. Тесты и проверки

```bash
.venv/bin/ruff check src scripts tests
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
- [`tests/test_smoke_model.py`](tests/test_smoke_model.py) (`@pytest.mark.slow`) — smoke-тест реального инференса замороженных весов [`weights/best.pt`](weights/best.pt) с проверкой `weights_sha256`.

**Последний зафиксированный прогон (ASUS A14, RTX 5060 Laptop, CUDA):**
- `.venv\Scripts\ruff.exe check src scripts tests` — **`All checks passed!`**
- `PYTORCH_ENABLE_MPS_FALLBACK=1 MPLBACKEND=Agg .venv\Scripts\python.exe -m pytest -v` — **`39 passed`** *(включая `tests/test_smoke_model.py` и API-тест пакетной проверки/GT)*.

---

## 8. Демонстрация и ограничения

- **Сценарий демонстрации приложения:**
  1. Загрузка фото на вкладке **«Анализ фото»** → отображение bbox-рамок, счётчиков и детерминированной автооценки массы с возможностью ручной правки под КБЖУ и витамины USDA (`Дневник (ЗОЖ)`).
  2. Переключение в **«Витрина (Магазин)»** → выбор шаблона или ручное рисование полок на Canvas, выбор целевого фрукта на полку, автоматическое выявление пересортицы (`⚠ Не там`), сохранение конфигурации полок в `localStorage` и выгрузка разметки кнопкой **«Скачать PNG»**.
  3. Сохранение сцены в SQLite (`storage/fruitlens.db`) → просмотр во вкладке **«История и экспорт»** (сохраняется после перезапуска), фильтрация и выгрузка в `CSV` / `JSON`.
- **Галерея ошибок `own_val` (`top_fp` / `top_fn` / `best_hard`) в [`reports/final_own_val/errors/`](reports/final_own_val/errors/):**
  - *Сложный успех:* [`best_hard_01_scene_01_kitchen__0097.jpg`](reports/final_own_val/errors/best_hard_01_scene_01_kitchen__0097.jpg) — сложная сцена на кухне с точным распознаванием объектов.
  - *Ложное срабатывание (`FP`):* [`top_fp_01_scene_01_kitchen__0072.jpg`](reports/final_own_val/errors/top_fp_01_scene_01_kitchen__0072.jpg) — граничное/двойное срабатывание на плотной выкладке (на всех `33` негативных кадрах `FP = 0`, `Empty Clean = 1.0000`).
  - *Пропуск (`FN`) при окклюзии:* [`top_fn_01_scene_01_kitchen__0035.jpg`](reports/final_own_val/errors/top_fn_01_scene_01_kitchen__0035.jpg) — перекрытые плоды на сложной сцене.
- **Скриншоты интерфейса ([`reports/screenshots/`](reports/screenshots/)):**
  - *Режим «Дневник (ЗОЖ)»* ([`01_diary.png`](reports/screenshots/01_diary.png) — рамки, счётчики, оценка массы и КБЖУ USDA):

    ![Режим Дневник (ЗОЖ)](reports/screenshots/01_diary.png)

  - *Режим «Витрина (Магазин)»* ([`02_retail.png`](reports/screenshots/02_retail.png) — привязка полок к целевым фруктам `orange` / `banana`, статусы заполнения в % и красная подсветка пересортицы `⚠ Не там`):

    ![Режим Витрина (Магазин)](reports/screenshots/02_retail.png)

  - *Вкладка «История и экспорт»* ([`03_history.png`](reports/screenshots/03_history.png) — баланс рациона за сегодня, фильтры и экспорт CSV / JSON):

    ![Вкладка История и экспорт](reports/screenshots/03_history.png)

  - *Вкладка «Отладка и проверка»* ([`04_debug_eval.png`](reports/screenshots/04_debug_eval.png) — пакетная загрузка фото + YOLO `.txt` разметки, `mAP50`, таблица по классам и визуальное сравнение GT vs Pred на Canvas):

    ![Вкладка Отладка и проверка](reports/screenshots/04_debug_eval.png)

  - *Стресс-тест плотной выкладки (`Витрина · Только рамки`)* ([`05_dense_apples_94.jpg`](reports/screenshots/05_dense_apples_94.jpg) — уверенная детекция и сквозная нумерация **`94` плотных яблок (`#1`–`#94`)** в двух ящиках с контролем заполнения стеллажа):

    ![Стресс-тест плотной выкладки — 94 яблока](reports/screenshots/05_dense_apples_94.jpg)
- **Известные ограничения:**
  - При сильном перекрытии в плотных связках или корзинках при `imgsz=640` глубокие плоды могут детектироваться с пониженной уверенностью.
  - Автооценка массы в `weight_estimator.py` основана на площади контура без физического эталона (монеты/весов) в кадре и носит ориентировочный характер — для точного расчёта КБЖУ пользователь всегда может скорректировать граммы вручную.
  - Гладкие круглые предметы оранжевого цвета и близкие цитрусовые (мандарины, клементины, хурма) являются основным источником `FP` для класса `orange` (`Precision = 0.7895` на `own_val`), что компенсируется калиброванным порогом `conf_threshold = 0.54` и хард-негативами в обучении.

---

## 9. Участники и источники

- **Участники проекта (контрибуторы):**
  - **Марк Воронов** — сбор и верификация разметки собственных фотографий, архитектура пайплайна, обучение, интеграция бэкенда и веб-интерфейса, защита проекта.
  - **Антонов Дмитрий** — второй контрибутор проекта (сбор и верификация разметки собственных фотографий, обучение и валидация модели, тестирование и подготовка релиза).
- **Инструменты и AI-ассистент:** Python 3.12, Ultralytics YOLO26l, PyTorch, OpenCV, FastAPI, Pydantic, SQLite, `pycocotools`, Ruff, Pytest; при разработке использовался AI-ассистент **Hydrogen**.
- **Собственный датасет (`own_train` / `own_val`, 526 фото и разметка):** https://drive.google.com/drive/folders/1pNZgLs3xUs7UdBoXzpcpoyBsilL4b650?usp=sharing
- **Внешние датасеты и стандарты:**
  - Kaggle *Fruit Images for Object Detection*: https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection
  - Kaggle *LVIS Fruits and Vegetables Dataset*: https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset
  - Google *Open Images V5*: https://storage.googleapis.com/openimages/web/index.html
  - *COCO Detection Evaluation*: https://cocodataset.org/dataset/detection-eval.htm
  - *USDA FoodData Central (SR Legacy)*: https://fdc.nal.usda.gov/api-guide/
