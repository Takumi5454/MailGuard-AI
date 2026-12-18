"""L3: Модуль формирования текстовых объяснений на русском языке для аналитика SOC (ТЗ п. 4.1.5)."""

from __future__ import annotations

from typing import List

from mailguard.eml_parser import ZONE_LABELS_RU
from mailguard.schemas import (
    FeatureContribution,
    FragmentAssessment,
    HtmlAssessment,
    ImageAssessment,
    ZoneAssessment,
)


def build_russian_explanation(
    ai_index: float,
    threshold: float,
    verdict: str,
    zones: List[ZoneAssessment],
    fragments: List[FragmentAssessment],
    html_assessment: HtmlAssessment,
    images: List[ImageAssessment],
    top_signals: List[FeatureContribution],
    masking_signals: List[str],
) -> str:
    """Формирует связное, предметное объяснение на русском языке."""
    pct = round(ai_index * 100, 1)
    thr_pct = round(threshold * 100, 1)
    parts: List[str] = [
        f"Итоговый индекс AI-генерации составляет {ai_index:.2f} ({pct}%), порог — {threshold:.2f} ({thr_pct}%). "
        f"Вердикт: «{verdict}»."
    ]

    # Зоны с признаками генерации
    # Зона может привлечь внимание даже при низком общем индексе.
    flagged_zones = [z for z in zones if z.is_flagged]
    if flagged_zones:
        zone_desc = ", ".join(
            f"«{z.zone_ru}» ({z.ai_probability:.2f})" for z in flagged_zones
        )
        parts.append(f"Подозрительные зоны письма: {zone_desc}.")
        # Частичная vs полная генерация
        ai_frags = [f for f in fragments if f.label == "AI-Generated"]
        if fragments and 0 < len(ai_frags) < len(fragments):
            parts.append(
                f"Выявлены признаки частичной правки ИИ: {len(ai_frags)} из {len(fragments)} фрагментов "
                f"помечены как сгенерированные или переписанные нейросетью."
            )
        elif fragments and len(ai_frags) == len(fragments):
            parts.append("Признаки генерации распределены равномерно по всему тексту письма.")
    else:
        parts.append("Явных зон с признаками машинной генерации текста не обнаружено.")

    # Ключевые текстовые сигналы
    ai_contribs = [c for c in top_signals if c.direction == "ai" and abs(c.contribution) >= 0.08][:3]
    human_contribs = [c for c in top_signals if c.direction == "human" and abs(c.contribution) >= 0.08][:2]
    if ai_index >= threshold and ai_contribs:
        reasons_txt = "; ".join(c.label_ru.lower() for c in ai_contribs)
        parts.append(f"Ключевые текстовые факторы в пользу ИИ: {reasons_txt}.")
    elif ai_index < threshold and human_contribs:
        reasons_txt = "; ".join(c.label_ru.lower() for c in human_contribs)
        parts.append(f"Ключевые факторы в пользу авторства человека: {reasons_txt}.")

    # HTML-анализ
    if html_assessment.present and html_assessment.ai_probability is not None:
        h_prob = html_assessment.ai_probability
        if h_prob >= 0.50:
            r_str = html_assessment.reasons[0] if html_assessment.reasons else "шаблонная генерация"
            parts.append(f"HTML-разметка оценена как потенциально сгенерированная ({h_prob:.2f}): {r_str}.")
        else:
            parts.append(
                f"HTML-разметка выглядит естественной для почтового клиента/рассылки ({h_prob:.2f})."
            )

    # Анализ изображений
    if images:
        ai_imgs = [im for im in images if im.ai_probability >= 0.50]
        if ai_imgs:
            img_list = ", ".join(f"{im.filename} ({im.ai_probability:.2f})" for im in ai_imgs)
            first_reason = ai_imgs[0].reasons[0] if ai_imgs[0].reasons else "форензик-признаки синтеза"
            parts.append(
                f"Среди вложенных изображений ({len(images)} шт.) признаки ИИ-генерации обнаружены у: "
                f"{img_list} — {first_reason}."
            )
        else:
            parts.append(
                f"Проверено изображений: {len(images)} шт. — признаков синтетической генерации не выявлено."
            )

    # Маскировка
    if masking_signals:
        parts.append("Внимание (маскировка): " + "; ".join(masking_signals) + ".")

    return " ".join(parts)


def build_zone_assessments(
    parsed_zones: dict,
    zone_probs: dict,
    fragments: List[FragmentAssessment],
    explanation_threshold: float,
) -> List[ZoneAssessment]:
    """Строит структурированный список оценок зон письма с символьными границами."""
    assessments: List[ZoneAssessment] = []
    for zname in ["subject", "greeting", "body", "closing", "signature"]:
        zspan = parsed_zones.get(zname)
        if not zspan:
            continue
        prob = float(zone_probs.get(zname, 0.0))
        is_flagged = prob >= explanation_threshold
        z_frags = [f for f in fragments if f.zone == zname]
        reasons: List[str] = []
        for f in z_frags:
            if f.ai_probability >= explanation_threshold:
                reasons.extend(f.key_signals)
        reasons = list(dict.fromkeys(reasons))[:3]
        if not reasons:
            if zname == "greeting" and is_flagged:
                reasons.append("приветствие оформлено формульно и без индивидуальных деталей")
            elif zname == "closing" and is_flagged:
                reasons.append("шаблонная завершающая формула вежливости")
            elif is_flagged:
                reasons.append("высокая статистическая вероятность ИИ-генерации")
            else:
                reasons.append("признаки естественного человеческого текста")

        preview = zspan.text[:140] + ("…" if len(zspan.text) > 140 else "")
        assessments.append(
            ZoneAssessment(
                zone=zname,
                zone_ru=ZONE_LABELS_RU.get(zname, zname),
                char_start=zspan.char_start,
                char_end=zspan.char_end,
                ai_probability=round(prob, 4),
                is_flagged=is_flagged,
                text_preview=preview,
                reasons=reasons,
            )
        )
    return assessments
