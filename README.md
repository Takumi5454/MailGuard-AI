# MailGuard AI · Doctor Web DW-1

Локальный прототип для аналитика SOC. По письму EML он оценивает признаки генерации текста, HTML и изображений, выделяет фрагменты и возвращает объяснение на русском. Индекс отражает оценку модели. Для блокировки спама и установления авторства нужны дополнительные основания.

## Запуск

Проверено на macOS с Python 3.13.7. Для сохранённых моделей нужна версия scikit-learn из requirements.txt. При чистой установке используйте Python 3.12 или 3.13.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m mailguard serve --host 127.0.0.1 --port 8000
```

В настроенном окружении достаточно последней команды или `./start.sh` на Mac. [Сайт](http://127.0.0.1:8000) и [Swagger](http://127.0.0.1:8000/docs) работают на одном порту. Сначала прогрейте детекторы на первом демописьме. Веса BERT и Swin загружаются с Hugging Face при отсутствии локального кеша. При ошибке загрузки соответствующий канал продолжает работать на классических моделях. Результаты такого запуска отличаются от отчёта.

```bash
.venv/bin/python -m mailguard analyze demo_files/eml/2_ai_partial_rewritten.eml -o outputs/result.json
.venv/bin/python -m mailguard analyze-dir demo_files/eml -o outputs/batch
.venv/bin/python -m mailguard.case_report
```

Последняя команда требует распакованный архив в `data/case1/emails/`. Она выводит только статистику. Для пакетного анализа с полным текстом используйте `analyze-dir data/case1/emails -o outputs/private`. Результаты содержат данные заказчика. Храните их локально. CLI сохраняет относительные каталоги и добавляет .json к полному имени, сводка лежит в summary.json.

```python
from pathlib import Path
from mailguard.models.ensemble import MailGuardPipeline

pipe = MailGuardPipeline.load()
result = pipe.analyze_eml_file(Path("demo_files/eml/3_human_corporate.eml"))
print(result.ai_index, result.verdict, result.explanation_ru)
```

## Воспроизведение

```bash
.venv/bin/python -m mailguard generate-data --n-samples 400 --seed 42
.venv/bin/python -m mailguard train
.venv/bin/python -m mailguard evaluate
.venv/bin/python -m mailguard.benchmark
.venv/bin/python -m mailguard.mixed
.venv/bin/python -m pytest -v
```

Генератор создаёт шаблонные письма и контрольные изображения, проверяет интервалы, удаляет близкие письма и сохраняет data/synthetic.zip. Состав после дедупликации — 238/79/80. У классов есть общие с обучением шаблоны, поэтому внутренние метрики завышают ожидаемое качество на новой почте. Demo предназначено для иллюстрации.

Для повторения опубликованных чисел нужны именно локальные выгрузки в data/. В Git они исключены. Обучение использует llmtrace_real.jsonl, llmtrace_intervals.jsonl и roft_train.jsonl при их наличии. Внешняя проверка требует llmtrace_test_real.jsonl, roft_test.jsonl, defactify_val.json и defactify_val/. Источники — iitolstykh/LLMTrace, liamdugan/roft и Rajarshi-Roy-research/Defactify_Image_Dataset. Без внешних файлов train перезапишет модели облегчённым вариантом. На чистом клоне для демонстрации используйте готовые артефакты.

## Как читать код

- `eml_parser.py` разбирает MIME и выделяет зоны. Границы [start, end) относятся к нормализованному full_text с темой. `schemas.py` описывает JSON.
- `features/` содержит признаки текста, английского стиля, DOM и изображений. `models/text_model.py` объединяет TF-IDF и логистическую регрессию с RuBERT для русского и градиентным бустингом для длинного английского текста. Витерби с фиксированными переходами помогает на границе решения внутри зоны.
- `models/html_model.py` анализирует теги, классы и комментарии. `models/image_model.py` объединяет Swin, EXIF, метаданные, 2D FFT и шум. Строка C2PA не подтверждает подлинность подписи. `models/neural_backends.py` загружает замороженные сети.
- `models/ensemble.py` нормирует веса доступных каналов (0,55/0,25/0,20). `explainer.py` объясняет индексы. Вклад линейных признаков не является полным разложением ансамбля.
- `dataset.py`, `train.py`, `evaluate.py` отвечают за данные, обучение и Таблицу 3. `benchmark.py`, `mixed.py`, `case_report.py` разделяют внешнюю классификацию, вставки и неразмеченную почту.
- `config.py` читает .env, `cli.py` запускает команды, `api/app.py` обслуживает API и web/. Настройки порогов из calibration.json имеют приоритет. Опциональный --use-llm принимает только loopback на машине процесса. Для режима без нейросетей задайте MAILGUARD_FEATURES_ONLY=1.

## Docker

`docker compose up --build` требует Compose с поддержкой необязательного env_file. Образ исполняется от appuser, слушает локальный порт 8000, не содержит закрытых данных и кеша сетей. При первом запуске нужен доступ к весам или локальный кеш в /app/artifacts/hf_models. Для секретов используйте локальный .env. Docker на машине аудита отсутствовал, сборка не проверена.

См. [метрики](reports/metrics_report.md), [внешнюю оценку](reports/external_benchmarks.md) и [вставки](reports/mixed.json).
