# 06. Тестирование, воспроизводимость и шаблон README.md

## 1. Автотесты `pytest` и линтер `ruff`
Настройка в `pyproject.toml`: `ruff` (`target-version = "py312"`, `line-length = 100`), маркер `pytest` `slow`.
1. `tests/test_nutrition.py` — загрузка USDA JSON, арифметика per-100g, `0 г`, защита от отрицательной массы, сумма по сцене.
2. `tests/test_metrics.py` — синтетические рамки: `IoU`, 1-к-1 матчинг `IoU=0.50`, дубликаты (`FP`), пустые сцены (`Empty-Scene Clean Rate`), `P/R/F1`, `Macro F1`, `MAE_total`/`MAE_per_class`, `pycocotools` (`1.0` и `0.0`).
3. `tests/test_exporters.py` — COCO JSON (`category_id` `1..4`, `[x, y, w, h]`), detailed JSON, YOLO `.txt` (`0..3`), CSV `utf-8-sig` с кириллицей.
4. `tests/test_repository.py` — сохранность истории после закрытия и повторного открытия SQLite, фильтры `fruit=banana` / `fruit=empty`, поиск, удаление.
5. `tests/test_api.py` — `TestClient` + `FakeDetector` + temp storage: `/api/health`, `/api/nutrition/reference`, валидные JPEG/PNG (вкл. EXIF), отказ `400` на невалидный файл, полный цикл `analyze → save → list → detail → media 200 → export CSV/JSON (выбранные и вся история) → delete`, пустая сцена `0` объектов.
6. `tests/test_smoke_model.py` (`@pytest.mark.slow`) — реальные замороженные `weights/best.pt` + проверка `weights_sha256` + инференс на тестовом изображении.

## 2. Воспроизводимость и доставка весов
- `requirements.txt` — точные `==` версии для запуска приложения, оценки и тестов.
- `requirements-train.txt` — дополнительные пакеты для подготовки данных и обучения (`pillow-heif`, `imagehash`, `matplotlib`).
- `scripts/download_weights.py` — скачивает веса по `weights_url` из `configs/inference.yaml` (если локального файла нет) и проверяет `SHA-256`. Если `weights/best.pt` ≤ 50 МБ — хранится прямо в репо + резервная ссылка в GitHub Release.
- `.gitignore` исключает `data/`, `storage/`, `runs/`, `.venv/`, `.venv-label/`, `__pycache__/`, `.pytest_cache/`, `.DS_Store`.

## 3. Обязательная структура `README.md` (строго 9 разделов PDF)
В шапке указать: **`Tag: v1.0-submission`**, **`Commit: <hash>`**, **`Weights SHA-256`**.
1. **Идея и пользователь** — проблема, ЦА, обязательные функции + точная детекция рамок + КБЖУ (USDA, 100 г, ручная масса).
2. **Установка и запуск** — Python 3.12, точные команды `.venv` / `uvicorn` и опциональный `docker compose`, отметка о запуске без повторного обучения с теми же весами.
3. **Структура проекта** — дерево каталогов, модули, конфиги, схема SQLite.
4. **Данные** — реальные таблицы из `reports/dataset_summary.md` (собственная съёмка, классы, train/val, условия съёмки, разметка, анти-утечка, внешние источники с ссылками).
5. **Модель и обучение** — выбор `YOLO26l` (`detect`), исходные и итоговые веса, параметры Stage 1/2, команды обучения, ссылки на журналы `artifacts/training/`.
6. **Проверка качества** — команды прогона и отдельные таблицы метрик для **`own_val`** (`Baseline OIV7 vs Stage 1 vs Final`) и **набора организаторов** (размеры выборок, `IoU=0.50`, `conf`, скорость + характеристики MacBook Pro 16" M4 Max 36 GB).
7. **Тесты и проверки** — список тестов `pytest` и `ruff`, команды запуска и реальные результаты прогона.
8. **Демонстрация и ограничения** — сценарий работы, скриншоты UI (`reports/screenshots/`), реальные примеры ошибок (`reports/own_val/errors/`) и честные ограничения.
9. **Участники и источники** — вклад автора, все внешние датасеты/веса/USDA/COCO, честное указание AI-ассистента **Hydrogen**, ссылки на результаты прогона и презентацию.