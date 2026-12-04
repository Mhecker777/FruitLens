# 02. Пайплайн данных: внешние датасеты (Stage 1) и собственные фото (Stage 2)

## 1. Порядок работы с данными
1. **Фаза 1:** сборка и обучение `Stage 1` строго на внешних источниках → получение рабочей модели `weights/stage1_ext.pt`.
2. **Фаза 2:** препроцессинг `data/raw_own/`, черновая предразметка `scene_*` моделью `weights/stage1_ext.pt`, пустые `.txt` для `neg_*`, ручная проверка в `X-AnyLabeling`, строгий `GroupSplit` на `own_train` и `own_val`, сборка `Stage 2`.

## 2. Внешние источники (только для `train`)
1. **`data/external_raw/kaggle_starter/`** — `mbkinaci/fruit-images-for-object-detection` (Pascal VOC `.xml` → YOLO `0..3`).
2. **`data/external_raw/lvis_fruits/`** — `henningheyen/lvis-fruits-and-vegetables-dataset` (YOLO формат):
   - Отобрать до **~1 000** чистых фото с классами `apple`, `banana`, `pear`, `orange`.
   - Отобрать **~150** **Хард-негативов** (фото с классами `clementine`, `lemon`, `tomato` и **0** целевых классов → записать пустые `.txt`!).
3. **Google Open Images V5/V7** (`scripts/download_open_images.py`):
   - Скачать аннотации, найти MID для 4 классов + негативов.
   - **Жёсткие фильтры:** исключить все позитивные фото, где `IsGroupOf == 1` или `IsDepiction == 1`!
   - Скачать до **~700** позитивных фото + **~100** хард-негативов.

## 3. Собственная съёмка (`data/raw_own/`)
- `scene_01_*/` ... `scene_XX_*/` — независимые сцены с целевыми фруктами.
- `neg_01_*/` ... `neg_XX_*/` — независимые сцены БЕЗ целевых фруктов.

## 4. Спецификация скриптов (`scripts/`)
1. **`download_open_images.py`**: многопоточная выкачка Open Images.
2. **`build_training_dataset.py`**:
   - `--stage 1`: парсит внешние данные, нормализует координаты `[0, 1]`, делит на `ext_train`/`ext_val`, пишет `configs/data_stage1.yaml`.
   - `--stage 2`: объединяет `own_train` (повторение `2x`) + сложные внешние фото + хард-негативы; val = строго `own_val`. Пишет `configs/data_stage2.yaml`.
3. **`prepare_own_raw.py`**: конвертирует `.HEIC/.PNG/.JPG` → `.jpg`, применяет `ImageOps.exif_transpose()`, ресайз `<= 1600 px`, ищет дубликаты через `dHash`.
4. **`prelabel_own.py`**: для `neg_*` создаёт пустые `.txt`; для `scene_*` запускает `weights/stage1_ext.pt` с `conf=0.25` и сохраняет разметку в YOLO `.txt` + X-AnyLabeling `.json`.
5. **`split_and_audit.py`**: стратифицированный **GroupSplit строго по `<scene_folder>`**, проверка минимумов PDF, 0% пересечения, рендер контрольных коллажей.