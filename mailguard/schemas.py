"""Pydantic-схемы результата анализа письма (ТЗ п. 4.1.6)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EmailMetadata(BaseModel):
    subject: str = ""
    sender: str = ""
    recipient: str = ""
    date: str = ""
    language: str = "ru"
    has_html: bool = False
    image_count: int = 0
    char_count: int = 0
    parse_warnings: List[str] = Field(default_factory=list)


class FeatureContribution(BaseModel):
    feature: str
    label_ru: str
    value: float
    contribution: float
    direction: str  # "ai" | "human"


class FragmentAssessment(BaseModel):
    # Индексы относятся к full_text. Конец диапазона в срез не входит.
    index: int
    zone: str
    text: str
    char_start: int
    char_end: int
    ai_probability: float
    label: str  # "AI-Generated" | "Human-Written"
    key_signals: List[str] = Field(default_factory=list)
    word_highlights: List[Dict[str, Any]] = Field(default_factory=list)


class ZoneAssessment(BaseModel):
    zone: str
    zone_ru: str
    char_start: int
    char_end: int
    ai_probability: float
    is_flagged: bool
    text_preview: str = ""
    reasons: List[str] = Field(default_factory=list)


class HtmlAssessment(BaseModel):
    present: bool = False
    ai_probability: Optional[float] = None
    verdict: str = "Отсутствует"
    reasons: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class ImageAssessment(BaseModel):
    filename: str
    content_type: str = "image/png"
    is_inline: bool = False
    width: int = 0
    height: int = 0
    ai_probability: float
    verdict: str  # "Сгенерировано ИИ (AI-Generated)" | "Написано человеком / Реальное фото (Human)"
    reasons: List[str] = Field(default_factory=list)
    metadata_flags: Dict[str, Any] = Field(default_factory=dict)
    thumbnail_b64: Optional[str] = None


class ModelBreakdown(BaseModel):
    # Для отсутствующих HTML и картинок возвращаем null. Нулевой балл
    # означал бы, что модель действительно проверила содержимое.
    text_probability: float
    html_probability: Optional[float] = None
    image_probability: Optional[float] = None
    llm_probability: Optional[float] = None
    weights_used: Dict[str, float] = Field(default_factory=dict)


class EmailAnalysisResult(BaseModel):
    """Единый формат JSON результата анализа письма (ТЗ п. 4.1.6)."""

    schema_version: str = "1.0"
    file_id: str
    evaluation_method: str = "ensemble_ml_v1"
    email_info: EmailMetadata
    ai_index: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    verdict: str  # "Сгенерировано ИИ (AI-Generated)" | "Написано человеком (Human-Written)"
    is_ai_generated: bool
    model_breakdown: ModelBreakdown
    zone_probabilities: Dict[str, float] = Field(default_factory=dict)
    flagged_zones: List[str] = Field(default_factory=list)
    zones: List[ZoneAssessment] = Field(default_factory=list)
    fragments: List[FragmentAssessment] = Field(default_factory=list)
    html_assessment: HtmlAssessment = Field(default_factory=HtmlAssessment)
    images: List[ImageAssessment] = Field(default_factory=list)
    top_signals: List[FeatureContribution] = Field(default_factory=list)
    masking_signals: List[str] = Field(default_factory=list)
    explanation_ru: str = ""
    full_text: str = ""
    processing_time_ms: float = 0.0
