"""Конфигурация системы MailGuard AI (загружается из .env и переменных окружения)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class Settings:
    """Настройки пайплайна, моделей, порогов и опционального LLM API."""

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    artifacts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")

    # Пороги классификации (могут переопределяться из calibration.json)
    decision_threshold: float = float(os.getenv("MAILGUARD_THRESHOLD", "0.50"))
    explanation_threshold: float = float(os.getenv("MAILGUARD_EXPLANATION_THRESHOLD", "0.45"))
    fragment_threshold: float = float(os.getenv("MAILGUARD_FRAGMENT_THRESHOLD", "0.50"))

    # Для письма без вложений или HTML ансамбль пересчитывает сумму весов. (текст, HTML, изображения)
    weight_text: float = float(os.getenv("MAILGUARD_WEIGHT_TEXT", "0.55"))
    weight_html: float = float(os.getenv("MAILGUARD_WEIGHT_HTML", "0.25"))
    weight_image: float = float(os.getenv("MAILGUARD_WEIGHT_IMAGE", "0.20"))

    # Опциональный OpenAI-совместимый API для локальной языковой модели (ТЗ п. 4.5.1)
    llm_base_url: str = os.getenv("MAILGUARD_LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("MAILGUARD_LLM_API_KEY", "")
    llm_model: str = os.getenv("MAILGUARD_LLM_MODEL", "qwen2.5:14b")
    llm_timeout: float = float(os.getenv("MAILGUARD_LLM_TIMEOUT", "60.0"))
    llm_weight: float = float(os.getenv("MAILGUARD_LLM_WEIGHT", "0.30"))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
