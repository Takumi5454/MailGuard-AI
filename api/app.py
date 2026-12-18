"""FastAPI бэкенд + веб-интерфейс для MailGuard AI (EML, текст, HTML, изображения, метрики)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mailguard.config import PROJECT_ROOT, settings
from mailguard.models.ensemble import MailGuardPipeline

app = FastAPI(
    title="MailGuard AI — Детектор AI-assisted писем",
    description=(
        "FastAPI сервис для анализа электронных писем (.eml), текста с разметкой фрагментов, "
        "HTML-разметки и изображений на предмет генерации ИИ."
    ),
    version="1.0.0",
)

_pipeline: MailGuardPipeline | None = None


def get_pipeline() -> MailGuardPipeline:
    global _pipeline
    if _pipeline is None:
        if not _models_ready():
            raise HTTPException(
                status_code=503,
                detail="Модели ещё не обучены. Запустите `python -m mailguard train`.",
            )
        _pipeline = MailGuardPipeline.load()
    return _pipeline


class TextAnalyzeRequest(BaseModel):
    subject: str = Field("", max_length=1000)
    text: str = Field(max_length=50000)


class HtmlAnalyzeRequest(BaseModel):
    html: str = Field(max_length=1000000)


DEMO_SAMPLES = {
    "demo_ai_partial": {
        "file": "2_ai_partial_rewritten.eml",
        "title": "Частично переписано ИИ",
        "badge": "AI Partial",
        "description": "Корпоративное письмо человека с AI-переписанным блоком в середине",
    },
    "demo_ai_full": {
        "file": "1_ai_full_with_html_and_image.eml",
        "title": "Полностью сгенерировано ИИ",
        "badge": "AI Full + HTML + Image",
        "description": "ИИ-текст + шаблонная LLM HTML-вёрстка + сгенерированное изображение",
    },
    "demo_human_corporate": {
        "file": "3_human_corporate.eml",
        "title": "Живое письмо человека",
        "badge": "Human",
        "description": "Обычное рабочее письмо сотрудника с тестовым изображением (EXIF камеры)",
    },
    "demo_marketing_legit": {
        "file": "4_human_marketing_legit.eml",
        "title": "Легитимная рассылка (Маркетинг)",
        "badge": "Marketing",
        "description": "Демонстрационная маркетинговая ESP-рассылка (проверка на ложные срабатывания)",
    },
}

DEMO_EML_DIR = PROJECT_ROOT / "demo_files" / "eml"


def _models_ready() -> bool:
    return all((settings.artifacts_dir / name).is_file() for name in (
        "text_model.joblib", "html_model.joblib", "image_model.joblib", "calibration.json"
    ))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    ready = _models_ready()
    return {"status": "ok" if ready else "incomplete", "models_loaded": ready, "version": "1.0.0"}


# Обработчики файлов синхронные. FastAPI запускает их в пуле потоков,
# поэтому долгий разбор MIME не блокирует ответы сервера на другие запросы.
def _read_upload(upload: UploadFile) -> bytes:
    limit = 16 * 1024 * 1024
    raw = upload.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "Файл больше 16 МБ")
    if not raw:
        raise HTTPException(400, "Загружен пустой файл")
    return raw


@app.post("/api/analyze/eml")
def analyze_eml(file: UploadFile = File(...), use_llm: bool = False) -> Dict[str, Any]:
    """Принимает файл .eml и возвращает полный JSON анализа (ТЗ п. 4.1.6)."""
    raw = _read_upload(file)
    pipe = get_pipeline()
    res = pipe.analyze_eml_bytes(raw, file_id=file.filename or "uploaded.eml", use_llm=use_llm)
    return res.model_dump()


@app.post("/api/analyze/batch")
def analyze_batch(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Пакетный анализ нескольких .eml файлов."""
    pipe = get_pipeline()
    results = []
    errors = []
    for f in files:
        try:
            raw = _read_upload(f)
            res = pipe.analyze_eml_bytes(raw, file_id=f.filename or "email.eml")
            results.append(res.model_dump())
        except Exception as exc:
            errors.append({"file_id": f.filename, "error": str(exc)})
    return {
        "total": len(files),
        "processed": len(results),
        "ai_detected": sum(1 for r in results if r["is_ai_generated"]),
        "results": results,
        "errors": errors,
    }


@app.post("/api/analyze/text")
def analyze_text(req: TextAnalyzeRequest) -> Dict[str, Any]:
    """Анализ произвольного текста с разметкой фрагментов (где ИИ, а где человек)."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")
    pipe = get_pipeline()
    res = pipe.analyze_text(text=req.text, subject=req.subject)
    return res.model_dump()


@app.post("/api/analyze/html")
def analyze_html(req: HtmlAnalyzeRequest) -> Dict[str, Any]:
    """Анализ HTML-кода на признаки генерации языковой моделью."""
    if not req.html.strip():
        raise HTTPException(status_code=400, detail="HTML-код не может быть пустым")
    pipe = get_pipeline()
    res = pipe.analyze_html(req.html)
    return res.model_dump()


@app.post("/api/analyze/image")
def analyze_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Анализ изображения (EXIF/C2PA + 2D FFT + шумовой анализ + ML)."""
    raw = _read_upload(file)
    pipe = get_pipeline()
    try:
        res = pipe.analyze_image(
            raw, filename=file.filename or "image.png",
            content_type=file.content_type or "image/png",
        )
    except ValueError as exc:
        raise HTTPException(422, "Не удалось прочитать изображение") from exc
    return res.model_dump()


@app.get("/api/samples")
def list_samples() -> List[Dict[str, Any]]:
    out = []
    for sid, info in DEMO_SAMPLES.items():
        if (DEMO_EML_DIR / info["file"]).exists():
            out.append({"id": sid, **info})
    return out


@app.post("/api/samples/{sample_id}/analyze")
def analyze_sample(sample_id: str) -> Dict[str, Any]:
    info = DEMO_SAMPLES.get(sample_id)
    if not info:
        raise HTTPException(status_code=404, detail="Демо-пример не найден")
    path = DEMO_EML_DIR / info["file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Файл демо-примера отсутствует")
    pipe = get_pipeline()
    res = pipe.analyze_eml_file(path)
    return res.model_dump()


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    metrics_path = settings.reports_dir / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Отчёт метрик ещё не сформирован")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


# Раздача графиков отчёта и статических файлов веб-интерфейса
if settings.reports_dir.exists():
    app.mount("/reports", StaticFiles(directory=str(settings.reports_dir)), name="reports")

WEB_DIR = PROJECT_ROOT / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Веб-интерфейс не найден")
    return FileResponse(index_path)
