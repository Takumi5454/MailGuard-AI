"""Извлечение структурных и шаблонных признаков HTML-разметки письма (Модель 2)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from bs4 import BeautifulSoup, Comment

# Признаки реальных почтовых клиентов / ESP (Outlook, Gmail, Mailchimp, SendGrid, Unisender)
REAL_CLIENT_PATTERNS = re.compile(
    r"(mso-|urn:schemas-microsoft-com|xmlns:v=|xmlns:o=|gmail_quote|gmail_attr|"
    r"yahoo_quoted|mailchimp|list-manage|sendgrid|unisender|unsubscribe|"
    r"utm_source|utm_campaign|pixel|track|apple-mail|webkit-text-size-adjust)",
    re.IGNORECASE,
)

# Типичные AI-сгенерированные имена классов и секций в чистом HTML
AI_CLASS_PATTERNS = re.compile(
    r"\b(email-container|email-wrapper|cta-button|btn-primary|hero-section|"
    r"content-wrapper|main-content|footer-text|header-banner|card-body|"
    r"highlight-box|info-box|feature-list)\b",
    re.IGNORECASE,
)

# Типичные комментарии, которые вставляют LLM при генерации HTML
AI_COMMENT_PATTERNS = re.compile(
    r"^\s*(?:header|footer|hero|cta|logo|banner|content|services|preheader|"
    r"заголовок|кнопка|баннер|логотип|контент|основной блок)\s*[:!?-]?\s*$|"
    r"(header\s*section|main\s*content|footer\s*section|call\s*to\s*action|"
    r"cta\s*button|email\s*container|responsive\s*styles|hero\s*banner|"
    r"шапка|основной\s*контент|подвал|кнопка\s*действия)",
    re.IGNORECASE,
)

HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,6}\b")

HTML_FEATURE_NAMES = [
    "html_len_log",
    "tag_count_log",
    "unique_tag_ratio",
    "tag_entropy",
    "max_dom_depth",
    "avg_dom_depth",
    "table_tag_ratio",
    "div_section_ratio",
    "inline_style_ratio",
    "style_block_present",
    "doctype_present",
    "comment_count_log",
    "ai_comment_hits",
    "ai_class_hits",
    "real_client_hits",
    "indentation_regularity",
    "text_to_html_ratio",
    "link_count_log",
    "img_tag_count_log",
    "color_palette_size",
]

HTML_FEATURE_LABELS_RU: Dict[str, str] = {
    "html_len_log": "Объём HTML-кода (лог.)",
    "tag_count_log": "Количество HTML-тегов (лог.)",
    "unique_tag_ratio": "Разнообразие используемых тегов",
    "tag_entropy": "Энтропия распределения тегов",
    "max_dom_depth": "Максимальная глубина DOM-дерева",
    "avg_dom_depth": "Средняя глубина DOM-дерева",
    "table_tag_ratio": "Доля табличной вёрстки (характерно для реальных рассылок)",
    "div_section_ratio": "Доля современных блочных тегов (div/section/header)",
    "inline_style_ratio": "Доля элементов с inline-стилями",
    "style_block_present": "Наличие встроенного блока <style> в документе",
    "doctype_present": "Наличие строгого <!DOCTYPE html>",
    "comment_count_log": "Количество HTML-комментариев",
    "ai_comment_hits": "Типовые структурные ИИ-комментарии (<!-- Header Section -->)",
    "ai_class_hits": "Шаблонные ИИ-классы CSS (email-container, cta-button)",
    "real_client_hits": "Маркеры реальных почтовых клиентов и ESP (MSO/Gmail/UTM)",
    "indentation_regularity": "Доля строк с чётным отступом",
    "text_to_html_ratio": "Отношение полезного текста к объёму HTML-разметки",
    "link_count_log": "Количество гиперссылок",
    "img_tag_count_log": "Количество тегов <img>",
    "color_palette_size": "Количество уникальных HEX-цветов",
}


def html_to_tag_sequence(html_str: str) -> str:
    """Преобразует HTML в строку последовательности тегов и классов для TF-IDF анализа структуры."""
    if not html_str:
        return ""
    soup = BeautifulSoup(html_str, "lxml")
    tokens: List[str] = []
    for tag in soup.find_all(True):
        tokens.append(f"TAG_{tag.name}")
        cls = tag.get("class")
        if isinstance(cls, list):
            for c in cls[:3]:
                tokens.append(f"CLS_{str(c).lower()}")
        if tag.get("style"):
            tokens.append("ATTR_STYLE")
    return " ".join(tokens[:800])


def _dom_depths(soup: BeautifulSoup) -> Tuple[float, float]:
    depths: List[int] = []
    for tag in soup.find_all(True):
        d = 0
        p = tag.parent
        while p is not None and getattr(p, "name", None):
            d += 1
            p = p.parent
        depths.append(d)
    if not depths:
        return 0.0, 0.0
    return float(max(depths)), float(np.mean(depths))


def extract_html_features(html_str: str) -> Tuple[np.ndarray, Dict[str, float]]:
    """Извлекает 20 структурных признаков HTML."""
    if not html_str or not html_str.strip():
        zeros = {k: 0.0 for k in HTML_FEATURE_NAMES}
        return np.zeros(len(HTML_FEATURE_NAMES), dtype=np.float32), zeros

    soup = BeautifulSoup(html_str, "lxml")
    tags = soup.find_all(True)
    tag_names = [t.name.lower() for t in tags]
    tag_count = max(1, len(tag_names))

    counts = Counter(tag_names)
    unique_tag_ratio = len(counts) / tag_count
    tag_entropy = -sum((c / tag_count) * math.log2(c / tag_count) for c in counts.values())

    max_depth, avg_depth = _dom_depths(soup)

    table_tags = sum(counts.get(t, 0) for t in ("table", "tr", "td", "th", "tbody"))
    table_tag_ratio = table_tags / tag_count

    div_tags = sum(counts.get(t, 0) for t in ("div", "section", "header", "footer", "main", "article"))
    div_section_ratio = div_tags / tag_count

    inline_styles = sum(1 for t in tags if t.get("style"))
    inline_style_ratio = inline_styles / tag_count

    style_block_present = 1.0 if counts.get("style", 0) > 0 else 0.0
    doctype_present = 1.0 if "<!doctype html" in html_str.lower() else 0.0

    comments = soup.find_all(string=lambda s: isinstance(s, Comment))
    comment_count = len(comments)
    # Условные комментарии Outlook и скрытый HTML встречаются в обычных
    # рассылках. Считаем только короткие подписи к секциям.
    ai_comment_hits = sum(
        1 for c in comments if len(c) <= 100 and "<" not in c
        and not c.lstrip().lower().startswith("[if") and AI_COMMENT_PATTERNS.search(str(c))
    )

    ai_class_hits = len(AI_CLASS_PATTERNS.findall(html_str))
    real_client_hits = len(REAL_CLIENT_PATTERNS.findall(html_str))

    # Делимость отступов на два даёт лишь косвенную оценку регулярности.
    lines = [ln for ln in html_str.splitlines() if ln.strip()]
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.startswith(" ")]
    if len(indents) >= 4:
        even_ratio = sum(1 for i in indents if i % 2 == 0) / len(indents)
        indentation_regularity = even_ratio
    else:
        indentation_regularity = 0.0

    visible_text = soup.get_text(" ", strip=True)
    text_to_html_ratio = len(visible_text) / max(1, len(html_str))

    link_count = counts.get("a", 0)
    img_count = counts.get("img", 0)
    color_palette_size = len(set(c.lower() for c in HEX_COLOR_RE.findall(html_str)))

    feat_dict = {
        "html_len_log": math.log1p(len(html_str)),
        "tag_count_log": math.log1p(len(tag_names)),
        "unique_tag_ratio": unique_tag_ratio,
        "tag_entropy": tag_entropy,
        "max_dom_depth": max_depth,
        "avg_dom_depth": avg_depth,
        "table_tag_ratio": table_tag_ratio,
        "div_section_ratio": div_section_ratio,
        "inline_style_ratio": inline_style_ratio,
        "style_block_present": style_block_present,
        "doctype_present": doctype_present,
        "comment_count_log": math.log1p(comment_count),
        "ai_comment_hits": float(ai_comment_hits),
        "ai_class_hits": float(ai_class_hits),
        "real_client_hits": float(real_client_hits),
        "indentation_regularity": indentation_regularity,
        "text_to_html_ratio": text_to_html_ratio,
        "link_count_log": math.log1p(link_count),
        "img_tag_count_log": math.log1p(img_count),
        "color_palette_size": float(min(color_palette_size, 30)),
    }
    vec = np.array([feat_dict[k] for k in HTML_FEATURE_NAMES], dtype=np.float32)
    return vec, feat_dict
