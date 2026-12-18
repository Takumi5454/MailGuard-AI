"""Модель 2: Детекция AI-сгенерированной HTML-разметки писем."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mailguard.features.html_features import (
    HTML_FEATURE_NAMES,
    extract_html_features,
    html_to_tag_sequence,
)
from mailguard.schemas import HtmlAssessment


class HtmlAIDetector:
    """
    Классификатор HTML-разметки: отличает HTML, сгенерированный LLM (чистые семантические
    шаблоны, типовые комментарии и классы, ровные отступы), от HTML реальных почтовых
    клиентов (Gmail/Outlook) и реальных маркетинговых ESP-рассылок (таблицы, MSO, трекинг).
    """

    def __init__(self) -> None:
        self.tag_tfidf = TfidfVectorizer(ngram_range=(1, 3), max_features=2000, sublinear_tf=True)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(alpha=1 / 1.5, max_iter=1000, class_weight="balanced")
        self.is_fitted: bool = False

    def fit(self, html_samples: List[str], labels: List[int]) -> Dict[str, float]:
        tag_seqs = [html_to_tag_sequence(h) for h in html_samples]
        X_tags = self.tag_tfidf.fit_transform(tag_seqs)
        num_feats = np.vstack([extract_html_features(h)[0] for h in html_samples])
        X_num = self.scaler.fit_transform(num_feats)
        X = hstack([X_tags, csr_matrix(X_num * 1.5)]).tocsr()
        self.clf.fit(X, np.asarray(labels, dtype=int))
        self.is_fitted = True
        return {
            "html_samples": float(len(html_samples)),
            "tag_vocab_size": float(len(self.tag_tfidf.vocabulary_)),
        }

    def predict(self, html_str: str, threshold: float = 0.50) -> HtmlAssessment:
        if not html_str or not html_str.strip():
            return HtmlAssessment(
                present=False,
                ai_probability=None,
                verdict="HTML-часть отсутствует",
                reasons=[],
                metrics={},
            )

        tag_seq = html_to_tag_sequence(html_str)
        X_tags = self.tag_tfidf.transform([tag_seq])
        num_vec, feat_dict = extract_html_features(html_str)
        # Десятки повторов одного атрибута в большой рассылке не должны
        # давать больший вклад, чем все остальные признаки вместе.
        X_num = np.clip(self.scaler.transform(num_vec.reshape(1, -1)), -3, 3)
        X = hstack([X_tags, csr_matrix(X_num * 1.5)]).tocsr()
        prob = float(self.clf.predict_proba(X)[0, 1])

        # Несколько подписанных секций дают дополнительный сигнал, даже
        # если письмо свёрстано таблицами. Одна подпись ничего не решает.
        hits = feat_dict["ai_comment_hits"]
        if hits >= 3 and feat_dict["indentation_regularity"] >= 0.85:
            prob = max(prob, min(0.80, 0.50 + hits * 0.04))

        reasons: List[str] = []
        if feat_dict["ai_comment_hits"] > 0:
            reasons.append("Обнаружены типовые структурные комментарии LLM (Header/Main/CTA/Footer)")
        if feat_dict["ai_class_hits"] > 0:
            reasons.append("Использованы шаблонные CSS-классы генерации (email-container, cta-button и т.п.)")
        if feat_dict["indentation_regularity"] >= 0.85 and feat_dict["real_client_hits"] == 0:
            reasons.append("Идеально регулярные отступы и чистая вёрстка без следов почтовых клиентов")
        if feat_dict["div_section_ratio"] > 0.25 and feat_dict["table_tag_ratio"] < 0.05:
            reasons.append("Современная div/section-вёрстка без традиционных email-таблиц")
        if feat_dict["real_client_hits"] >= 2:
            reasons.append("Присутствуют маркеры реального почтового клиента или ESP-рассылки (MSO/UTM/tracking)")
        if feat_dict["table_tag_ratio"] >= 0.25 and feat_dict["real_client_hits"] >= 1:
            reasons.append("Табличная вёрстка легитимной маркетинговой рассылки")

        if not reasons:
            reasons.append(
                "Структура DOM и атрибутов соответствует сгенерированному HTML-шаблону"
                if prob >= threshold
                else "Структура HTML соответствует ручной или клиентской вёрстке"
            )

        verdict = (
            "Сгенерировано ИИ (AI-Generated)"
            if prob >= threshold
            else "Человек / Штатный почтовый клиент (Human)"
        )

        return HtmlAssessment(
            present=True,
            ai_probability=round(prob, 4),
            verdict=verdict,
            reasons=reasons[:4],
            metrics={
                "tag_count": int(round(np.expm1(feat_dict["tag_count_log"]))),
                "max_dom_depth": int(feat_dict["max_dom_depth"]),
                "table_tag_ratio": round(feat_dict["table_tag_ratio"], 3),
                "div_section_ratio": round(feat_dict["div_section_ratio"], 3),
                "ai_comment_hits": int(feat_dict["ai_comment_hits"]),
                "ai_class_hits": int(feat_dict["ai_class_hits"]),
                "real_client_hits": int(feat_dict["real_client_hits"]),
                "indentation_regularity": round(feat_dict["indentation_regularity"], 3),
            },
        )

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "HtmlAIDetector":
        return joblib.load(path)
