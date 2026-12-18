FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libxml2 libxslt1.1 libjpeg62-turbo zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mailguard ./mailguard
COPY api ./api
COPY web ./web
COPY artifacts/text_model.joblib artifacts/html_model.joblib artifacts/image_model.joblib artifacts/calibration.json artifacts/training_params.json ./artifacts/
COPY reports ./reports
COPY demo_files ./demo_files

# ТЗ п. 4.5.2.2: запуск контейнера от непривилегированного пользователя
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
