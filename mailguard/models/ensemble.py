"""Объединённый конвейер MailGuard AI: ансамбль 3 моделей (Текст + HTML + Изображения) + опциональная LLM."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from mailguard.config import Settings, settings
from mailguard.eml_parser import ParsedEmail, parse_eml_bytes, parse_eml_file, parse_raw_text
from mailguard.explainer import build_russian_explanation, build_zone_assessments
from mailguard.models.html_model import HtmlAIDetector
from mailguard.models.image_model import ImageAIDetector
from mailguard.models.text_model import TextAIDetector
from mailguard.schemas import (
    EmailAnalysisResult,
    EmailMetadata,
    HtmlAssessment,
    ImageAssessment,
    ModelBreakdown,
)

logger = logging.getLogger("mailguard")


class MailGuardPipeline:
    """
    Единая точка входа для анализа писем (библиотека Python, CLI, FastAPI).
    Объединяет три обученные модели:
      1) TextAIDetector (документный + фрагментный с Viterbi/CRF-сглаживанием)
      2) HtmlAIDetector (структурный классификатор HTML-разметки)
      3) ImageAIDetector (EXIF/C2PA + 2D FFT + шумовой ML-классификатор изображений)
    А также поддерживает комбинирование с локальной OpenAI-совместимой LLM при наличии в .env.
    """

    def __init__(
        self,
        text_model: TextAIDetector,
        html_model: HtmlAIDetector,
        image_model: ImageAIDetector,
        calibration: Optional[Dict[str, Any]] = None,
        cfg: Settings = settings,
    ) -> None:
        self.text_model = text_model
        self.html_model = html_model
        self.image_model = image_model
        self.cfg = cfg
        self.calibration = calibration or {}
        self.decision_threshold = float(
            self.calibration.get("decision_threshold", cfg.decision_threshold)
        )
        self.fragment_threshold = float(
            self.calibration.get("fragment_threshold", cfg.fragment_threshold)
        )
        self.explanation_threshold = float(
            self.calibration.get("explanation_threshold", cfg.explanation_threshold)
        )

    @classmethod
    def load(cls, artifacts_dir: Optional[Path] = None, cfg: Settings = settings) -> "MailGuardPipeline":
        art = artifacts_dir or cfg.artifacts_dir
        text_model = TextAIDetector.load(art / "text_model.joblib")
        html_model = HtmlAIDetector.load(art / "html_model.joblib")
        image_model = ImageAIDetector.load(art / "image_model.joblib")
        cal_path = art / "calibration.json"
        calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
        return cls(text_model, html_model, image_model, calibration=calibration, cfg=cfg)

    def _query_optional_llm(self, text: str) -> Optional[float]:
        """Опциональная оценка локальной OpenAI-совместимой LLM с ретраями и таймаутом (ТЗ п. 4.2.2)."""
        if not self.cfg.llm_base_url or not text.strip():
            return None
        # Даже при ошибке в .env содержимое письма остаётся на этой машине.
        from urllib.parse import urlsplit
        endpoint = urlsplit(self.cfg.llm_base_url)
        if endpoint.hostname not in {"localhost", "127.0.0.1", "::1"} or endpoint.scheme not in {"http", "https"}:
            return None
        url = self.cfg.llm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.llm_api_key:
            headers["Authorization"] = f"Bearer {self.cfg.llm_api_key}"
        payload = {
            "model": self.cfg.llm_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an AI-generated email detector. Return ONLY a JSON object "
                        '{"ai_probability": <float between 0.0 and 1.0>}.'
                    ),
                },
                {"role": "user", "content": text[:3500]},
            ],
        }
        for attempt in range(2):
            try:
                with httpx.Client(timeout=min(180, self.cfg.llm_timeout), trust_env=False) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = json.loads(content[content.find("{") : content.rfind("}") + 1])
                    score = float(parsed["ai_probability"])
                    if 0 <= score <= 1:
                        return score
            except Exception as exc:
                logger.warning("LLM API attempt %d failed: %s", attempt + 1, exc)
        return None

    def analyze_parsed(
        self,
        parsed: ParsedEmail,
        use_llm: bool = False,
        include_thumbnails: bool = True,
    ) -> EmailAnalysisResult:
        t0 = time.perf_counter()

        # Модель 1: Текст и разметка фрагментов
        text_prob, fragments, zone_probs, top_signals = self.text_model.predict(
            parsed, fragment_threshold=self.fragment_threshold
        )

        # Модель 2: HTML-разметка
        html_assessment = self.html_model.predict(parsed.html_raw)
        html_prob = html_assessment.ai_probability

        # Модель 3: Изображения
        image_assessments: List[ImageAssessment] = []
        for img in parsed.images:
            try:
                im_res = self.image_model.predict(
                    img.data,
                    filename=img.filename,
                    content_type=img.content_type,
                    is_inline=img.is_inline,
                    include_thumbnail=include_thumbnails,
                )
            except ValueError:
                parsed.parse_warnings.append("Пропущено повреждённое изображение")
                continue
            image_assessments.append(im_res)

        img_prob: Optional[float] = None
        if image_assessments:
            # Максимальная + средняя оценка (если хотя бы одна картинка сгенерирована ИИ)
            probs = [im.ai_probability for im in image_assessments]
            img_prob = round(0.65 * max(probs) + 0.35 * (sum(probs) / len(probs)), 4)

        # Адаптивное взвешивание доступных модальностей
        weights: Dict[str, float] = {}
        num = 0.0
        den = 0.0

        if parsed.text_clean.strip():
            weights["text"] = self.cfg.weight_text
            num += self.cfg.weight_text * text_prob
            den += self.cfg.weight_text
        if html_prob is not None:
            weights["html"] = self.cfg.weight_html
            num += self.cfg.weight_html * html_prob
            den += self.cfg.weight_html
        if img_prob is not None:
            weights["image"] = self.cfg.weight_image
            num += self.cfg.weight_image * img_prob
            den += self.cfg.weight_image

        llm_prob: Optional[float] = None
        eval_method = "ensemble_3models_ml"
        if use_llm:
            llm_prob = self._query_optional_llm(parsed.text_clean)
            if llm_prob is not None:
                weights["llm"] = self.cfg.llm_weight
                num += self.cfg.llm_weight * llm_prob
                den += self.cfg.llm_weight
                eval_method = "combined_ml_and_llm"

        ai_index = round(num / den, 4) if den > 0 else 0.0
        # Нормализованные веса для прозрачности в JSON
        norm_weights = {k: round(v / den, 4) for k, v in weights.items()} if den > 0 else {}

        is_ai = ai_index >= self.decision_threshold
        verdict = (
            "Сгенерировано ИИ (AI-Generated)"
            if is_ai
            else "Написано человеком (Human-Written)"
        )

        zones = build_zone_assessments(
            parsed.zones, zone_probs, fragments, self.explanation_threshold
        )
        flagged_zones = [z.zone for z in zones if z.is_flagged]

        explanation_ru = build_russian_explanation(
            ai_index=ai_index,
            threshold=self.decision_threshold,
            verdict=verdict,
            zones=zones,
            fragments=fragments,
            html_assessment=html_assessment,
            images=image_assessments,
            top_signals=top_signals,
            masking_signals=parsed.masking_signals,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return EmailAnalysisResult(
            file_id=parsed.file_id,
            evaluation_method=eval_method,
            email_info=EmailMetadata(
                subject=parsed.subject,
                sender=parsed.sender,
                recipient=parsed.recipient,
                date=parsed.date,
                language=parsed.language,
                has_html=bool(parsed.html_raw.strip()),
                image_count=len(parsed.images),
                char_count=len(parsed.text_clean),
                parse_warnings=parsed.parse_warnings,
            ),
            ai_index=ai_index,
            threshold=self.decision_threshold,
            verdict=verdict,
            is_ai_generated=is_ai,
            model_breakdown=ModelBreakdown(
                text_probability=text_prob,
                html_probability=html_prob,
                image_probability=img_prob,
                llm_probability=llm_prob,
                weights_used=norm_weights,
            ),
            zone_probabilities=zone_probs,
            flagged_zones=flagged_zones,
            zones=zones,
            fragments=fragments,
            html_assessment=html_assessment,
            images=image_assessments,
            top_signals=top_signals,
            masking_signals=parsed.masking_signals,
            explanation_ru=explanation_ru,
            full_text=parsed.text_clean,
            processing_time_ms=elapsed_ms,
        )

    def analyze_eml_bytes(
        self, raw_bytes: bytes, file_id: str = "uploaded.eml", use_llm: bool = False
    ) -> EmailAnalysisResult:
        parsed = parse_eml_bytes(raw_bytes, file_id=file_id)
        return self.analyze_parsed(parsed, use_llm=use_llm)

    def analyze_eml_file(self, path: Path, use_llm: bool = False) -> EmailAnalysisResult:
        parsed = parse_eml_file(path)
        return self.analyze_parsed(parsed, use_llm=use_llm)

    def analyze_text(self, text: str, subject: str = "") -> EmailAnalysisResult:
        parsed = parse_raw_text(text=text, subject=subject, file_id="direct_text")
        return self.analyze_parsed(parsed)

    def analyze_html(self, html_str: str) -> HtmlAssessment:
        return self.html_model.predict(html_str)

    def analyze_image(
        self, image_bytes: bytes, filename: str = "uploaded_image.png", content_type: str = "image/png"
    ) -> ImageAssessment:
        return self.image_model.predict(
            image_bytes, filename=filename, content_type=content_type, include_thumbnail=True
        )
