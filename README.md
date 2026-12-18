# MailGuard AI — Система детекции AI-assisted писем

Прототип аналитической системы для автоматизированного выявления использования генеративного ИИ при создании или модификации электронных писем (`.eml`), включая анализ текста с локализацией фрагментов, HTML-разметки и изображений.

## Возможности (3 обученные модели + единый ансамбль)

1. **Модель 1 — Текст и локализация фрагментов (`mailguard/models/text_model.py`):**
   - Нейросетевой бэкенд **RuBERT** (`toiletsandpaper/russian-ai-text-detector-bert`, локально в `artifacts/hf_models/text_bert`) + интерпретируемый стилометрический классификатор (`LogisticRegression`).
   - Фрагментная разметка предложений (ИИ / Человек) с линейно-цепным Viterbi-сглаживанием (аналог CRF), символьными границами `[char_start, char_end]` и подсветкой слов-маркеров прямо в тексте.
2. **Модель 2 — HTML-разметка (`mailguard/models/html_model.py`):**
   - Классификация структуры DOM (последовательности тегов/классов + 20 структурных признаков).
   - Отличает чистые LLM-шаблоны (`email-container`, `cta-button`, `<!-- Header Section -->`) от писем реальных почтовых клиентов и легитимных маркетинговых рассылок (ESP / MSO / таблицы / UTM).
3. **Модель 3 — Изображения (`mailguard/models/image_model.py`):**
   - Предобученная Vision-нейросеть **Swin/ViT** (`Organika/sdxl-detector`, локально в `artifacts/hf_models/image_vit`).
   - Форензик-анализ метаданных (EXIF камеры, маркеры C2PA / Stable Diffusion / Midjourney / DALL-E), 2D FFT-спектр и шумовой остаток Лапласиана (`LogisticRegression + RandomForest`).
4. **Единый ансамбль, объяснимость и интерфейсы:**
   - Адаптивное объединение оценок 3 моделей (с опциональным подключением локальной OpenAI-совместимой LLM через `.env`).
   - Автоматическая генерация объяснения на русском языке для аналитика SOC и машиночитаемый JSON (ТЗ п. 4.1.6).
   - **Веб-сайт + FastAPI (`/docs`)**, **CLI (`python -m mailguard`)**, **Python API** и **Docker**.

## Быстрый старт

### 1. Запуск веб-сайта и FastAPI сервера (для демонстрации)

```bash
.venv/bin/python -m mailguard serve --host 127.0.0.1 --port 8000
```

После запуска откройте в браузере:
- **Веб-интерфейс:** http://127.0.0.1:8000
- **Swagger UI (FastAPI):** http://127.0.0.1:8000/docs

### 2. Полное воспроизведение обучения и метрик (CLI)

```bash
# 1. Генерация и дедупликация датасета (train/val/test)
.venv/bin/python -m mailguard generate-data --n-samples 360 --seed 42

# 2. Обучение 3 моделей и калибровка порога на val
.venv/bin/python -m mailguard train

# 3. Расчёт всех метрик ТЗ на test и построение графиков (reports/)
.venv/bin/python -m mailguard evaluate

# 4. Анализ одного письма EML с сохранением JSON
.venv/bin/python -m mailguard analyze data/samples/demo_ai_partial.eml -o outputs/result.json

# 5. Пакетный анализ каталога писем
.venv/bin/python -m mailguard analyze-dir data/samples -o outputs/batch
```

### 3. Запуск тестов

```bash
.venv/bin/pytest -v
```

### 4. Запуск в Docker

```bash
cp .env.example .env
docker compose up --build
```

## Структура проекта

```text
├── mailguard/                # Ядро системы (Python-библиотека и CLI)
│   ├── config.py             # Конфигурация (.env, пороги, веса ансамбля)
│   ├── schemas.py            # Единая JSON-схема результата (ТЗ п. 4.1.6)
│   ├── eml_parser.py         # Парсер RFC 5322/MIME, зоны, фрагменты, маскировка
│   ├── features/             # Извлечение признаков (текст, HTML, изображения)
│   ├── models/               # 3 модели (RuBERT+ML, HTML, Swin/ViT+ML) и ансамбль
│   ├── explainer.py          # Формирование объяснений на русском языке
│   ├── dataset.py            # Генератор, дедупликатор и разбиение датасета
│   ├── train.py              # Обучение и калибровка порогов на val
│   ├── evaluate.py           # Расчёт метрик ТЗ и графики (reports/)
│   ├── benchmark.py          # Внешний бенчмарк на LLMTrace, RoFT и Defactify
│   └── cli.py                # Командная строка (`python -m mailguard`)
├── api/app.py                # FastAPI бэкенд (/api/analyze/eml, /text, /html, /image)
├── web/                      # Минималистичный веб-интерфейс
├── demo_files/               # Готовые тестовые файлы (eml, text, html, images)
├── artifacts/                # Обученные ML-модели и calibration.json
├── reports/                  # Отчёты metrics.json, metrics_report.md и графики PNG
├── tests/                    # Автотесты pytest
├── Dockerfile                # Docker-образ (непривилегированный пользователь)
├── docker-compose.yml        # Запуск через Docker Compose
├── requirements.txt          # Зависимости Python
└── start.sh                  # Быстрый запуск веб-интерфейса
```

> **Примечание для GitHub:** тяжёлые веса нейросетей HuggingFace (`artifacts/hf_models/`) и сгенерированный обучающий датасет (`data/eml/`) исключены в `.gitignore`, чтобы репозиторий оставался лёгким. При первом запуске после клонирования веса автоматически скачиваются с HuggingFace Hub.
