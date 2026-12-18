"""Модель 1: Детекция ИИ-текста (документный уровень + последовательная разметка фрагментов и слов)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from mailguard.features.english import english_features
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mailguard.eml_parser import ParsedEmail, TextSpan
from mailguard.features.text_features import (
    MISSING_COMMA_RU_RE,
    TEXT_FEATURE_LABELS_RU,
    TEXT_FEATURE_NAMES,
    WORD_RE,
    extract_fragment_features,
    extract_text_features,
    find_word_level_highlights,
)
from mailguard.models.neural_backends import get_neural_text_backend
from mailguard.schemas import FeatureContribution, FragmentAssessment


class TextAIDetector:
    """Оценивает документ и его предложения. Для зон собирает оценки предложений."""

    NUM_SCALE = 1.8
    TFIDF_SCALE = 1.0

    def __init__(self) -> None:
        self.doc_word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2), max_features=8000, sublinear_tf=True, min_df=2
        )
        self.doc_char_tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=8000, sublinear_tf=True, min_df=2
        )
        self.doc_scaler = StandardScaler()
        self.doc_clf = LogisticRegression(alpha=1 / 1.0, max_iter=1000, class_weight="balanced")

        self.frag_word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2), max_features=6000, sublinear_tf=True, min_df=2
        )
        self.frag_char_tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True, min_df=2
        )
        self.frag_scaler = StandardScaler()
        self.frag_clf = LogisticRegression(alpha=1 / 0.9, max_iter=1000, class_weight="balanced")

        # Если английского корпуса нет, остаётся общая линейная модель.
        self.english = None
        self.is_fitted: bool = False

    def fit_english(self, texts: List[str], labels: List[int]) -> None:
        # Небольшие деревья учитывают сочетания признаков, например повторы
        # вместе с однообразной длиной предложений. Словарь конкретной темы не нужен.
        self.english = GradientBoostingClassifier(
            n_estimators=90, max_depth=2, min_samples_leaf=10, random_state=42
        ).fit([english_features(t) for t in texts], labels)

    def fit(
        self,
        doc_texts: List[str],
        doc_labels: List[int],
        doc_masking: List[Tuple[int, int]],
        frag_texts: List[str],
        frag_labels: List[int],
    ) -> Dict[str, float]:
        # 1. Документная модель
        X_w = self.doc_word_tfidf.fit_transform(doc_texts) * self.TFIDF_SCALE
        X_c = self.doc_char_tfidf.fit_transform(doc_texts) * self.TFIDF_SCALE
        num_feats = np.vstack(
            [
                extract_text_features(t, inv, mix)[0]
                for t, (inv, mix) in zip(doc_texts, doc_masking)
            ]
        )
        X_num = self.doc_scaler.fit_transform(num_feats)
        X_doc = hstack([X_w, X_c, csr_matrix(X_num * self.NUM_SCALE)]).tocsr()
        self.doc_clf.fit(X_doc, np.asarray(doc_labels, dtype=int))

        # 2. Фрагментная модель
        Xf_w = self.frag_word_tfidf.fit_transform(frag_texts) * self.TFIDF_SCALE
        Xf_c = self.frag_char_tfidf.fit_transform(frag_texts) * self.TFIDF_SCALE
        f_num = np.vstack([extract_fragment_features(t)[0] for t in frag_texts])
        Xf_num = self.frag_scaler.fit_transform(f_num)
        X_frag = hstack([Xf_w, Xf_c, csr_matrix(Xf_num * self.NUM_SCALE)]).tocsr()
        self.frag_clf.fit(X_frag, np.asarray(frag_labels, dtype=int))

        self.is_fitted = True
        return {
            "doc_samples": float(len(doc_texts)),
            "frag_samples": float(len(frag_texts)),
            "doc_vocab_size": float(len(self.doc_word_tfidf.vocabulary_)),
        }

    def _viterbi_smooth(self, emission_probs: List[float]) -> Tuple[List[float], List[int]]:
        """Сглаживаем близкие оценки внутри одной зоны, затем выбираем путь Витерби."""
        n = len(emission_probs)
        if n == 0:
            return [], []
        if n == 1:
            p = emission_probs[0]
            return [p], [1 if p >= 0.5 else 0]

        smoothed = []
        for i in range(n):
            p = emission_probs[i]
            close_nbs = []
            if i > 0 and abs(emission_probs[i - 1] - p) < 0.25:
                close_nbs.append(emission_probs[i - 1])
            if i < n - 1 and abs(emission_probs[i + 1] - p) < 0.25:
                close_nbs.append(emission_probs[i + 1])
            if close_nbs:
                p_smooth = 0.90 * p + 0.10 * (sum(close_nbs) / len(close_nbs))
            else:
                p_smooth = p
            smoothed.append(float(np.clip(p_smooth, 0.0, 1.0)))

        # Переходы фиксированы. Витерби помогает только вблизи порога.
        stay = math.log(0.60)
        switch = math.log(0.40)
        eps = 1e-6

        dp = np.zeros((n, 2), dtype=np.float64)
        back = np.zeros((n, 2), dtype=np.int32)

        p0 = float(np.clip(smoothed[0], eps, 1.0 - eps))
        dp[0, 0] = math.log(1.0 - p0)
        dp[0, 1] = math.log(p0)

        for t in range(1, n):
            pt = float(np.clip(smoothed[t], eps, 1.0 - eps))
            em = [math.log(1.0 - pt), math.log(pt)]
            for s in (0, 1):
                c0 = dp[t - 1, 0] + (stay if s == 0 else switch)
                c1 = dp[t - 1, 1] + (stay if s == 1 else switch)
                if c1 > c0:
                    dp[t, s] = c1 + em[s]
                    back[t, s] = 1
                else:
                    dp[t, s] = c0 + em[s]
                    back[t, s] = 0

        states = [0] * n
        states[-1] = int(np.argmax(dp[-1]))
        for t in range(n - 2, -1, -1):
            states[t] = int(back[t + 1, states[t + 1]])

        return smoothed, states

    @staticmethod
    def _human_edit_penalty(frag_text: str, fdict: Dict[str, float]) -> float:
        """Снижаем оценку за разговорную лексику и пропуски пунктуации в прозе."""
        penalty = 0.0
        casual = fdict.get("casual_marker_density", 0.0)
        # Разговорное слово в цитате может принадлежать другому автору.
        quoted_citation = ("«" in frag_text and "»" in frag_text) or "→" in frag_text
        if casual > 0.0 and not quoted_citation:
            penalty += min(0.45, 0.24 * casual)

        words = WORD_RE.findall(frag_text)
        has_llm_typo = any(ch in frag_text for ch in ("—", "«", "»", "→"))
        if len(words) >= 5 and not has_llm_typo:
            stripped = frag_text.strip()
            is_bullet_or_header = (
                stripped.startswith(("-", "•", "*"))
                or stripped.endswith((":", "—", ")", "»"))
            )
            if stripped and not is_bullet_or_header and stripped[-1] not in ".!?:;…»\"')":
                penalty += 0.20
            if MISSING_COMMA_RU_RE.search(frag_text):
                penalty += 0.22
        return min(0.65, penalty)

    @staticmethod
    def _llm_formatting_boost(text: str, feat_dict: Dict[str, float]) -> float:
        """
        Учитывает характерное форматирование ответов современных LLM (GPT-4/Gemini/Claude):
        сочетание длинных тире (—), ёлочек («»), стрелок (→), скобочных пояснений и структурированных двоеточий.
        """
        signals = 0
        if "—" in text:
            signals += 1
        if "«" in text and "»" in text:
            signals += 1
        if "→" in text:
            signals += 1
        if feat_dict.get("parenthetical_ratio", 0.0) >= 0.25:
            signals += 1
        if feat_dict.get("colon_semicolon_ratio", 0.0) >= 0.35:
            signals += 1
        if signals >= 3 and feat_dict.get("casual_marker_density", 0.0) < 0.25:
            return 0.28 if signals >= 4 else 0.18
        return 0.0

    def predict(
        self,
        parsed: ParsedEmail,
        fragment_threshold: float = 0.50,
    ) -> Tuple[float, List[FragmentAssessment], Dict[str, float], List[FeatureContribution]]:
        text = parsed.text_clean or ""
        if not text.strip():
            return 0.0, [], {}, []

        # 1. Документная оценка (интерпретируемый ML + нейросеть RuBERT)
        X_w = self.doc_word_tfidf.transform([text]) * self.TFIDF_SCALE
        X_c = self.doc_char_tfidf.transform([text]) * self.TFIDF_SCALE
        num_vec, feat_dict = extract_text_features(
            text, parsed.invisible_char_count, parsed.mixed_script_words
        )
        X_num = self.doc_scaler.transform(num_vec.reshape(1, -1))
        X_doc = hstack([X_w, X_c, csr_matrix(X_num * self.NUM_SCALE)]).tocsr()
        ml_doc_prob = float(self.doc_clf.predict_proba(X_doc)[0, 1])

        raw_frags: List[TextSpan] = parsed.fragments
        is_ru = parsed.language != "en"
        neural = get_neural_text_backend() if is_ru else None
        neural_doc_prob: float | None = None
        neural_frag_probs: List[float] = []
        if neural is not None:
            # Для коротких предложений (< 8 слов) дополнительно считаем контекстную пару с соседом
            pair_indices: List[int] = []
            pair_texts: List[str] = []
            for idx, f in enumerate(raw_frags):
                if len(WORD_RE.findall(f.text)) < 8 and len(raw_frags) > 1:
                    neighbors = [j for j in (idx + 1, idx - 1)
                                 if 0 <= j < len(raw_frags) and raw_frags[j].zone == f.zone]
                    if not neighbors:
                        continue
                    nb_text = raw_frags[neighbors[0]].text
                    pair_indices.append(idx)
                    pair_texts.append(f"{f.text} {nb_text}")

            batch_inputs = [text] + [f.text for f in raw_frags] + pair_texts
            all_probs = neural.predict_probs(batch_inputs)
            neural_doc_prob = all_probs[0]
            neural_frag_probs = list(all_probs[1 : 1 + len(raw_frags)])
            pair_probs = all_probs[1 + len(raw_frags) :]

            for idx, p_pair in zip(pair_indices, pair_probs):
                # Подмешиваем контекст соседа только если короткое предложение написано чисто (без разговорного сленга)
                _, fdict_short = extract_fragment_features(raw_frags[idx].text)
                if self._human_edit_penalty(raw_frags[idx].text, fdict_short) == 0.0:
                    neural_frag_probs[idx] = 0.75 * neural_frag_probs[idx] + 0.25 * p_pair

        w_neural = 0.72
        doc_prob = (
            (w_neural * neural_doc_prob + (1.0 - w_neural) * ml_doc_prob)
            if neural_doc_prob is not None
            else ml_doc_prob
        )
        doc_boost = self._llm_formatting_boost(text, feat_dict)
        if doc_boost > 0.0:
            doc_prob = min(0.97, doc_prob + doc_boost)

        # Вклад интерпретируемых числовых признаков (coef * scaled_x) + нейросеть
        n_text_cols = X_w.shape[1] + X_c.shape[1]
        num_coefs = self.doc_clf.coef_[0][n_text_cols:]
        scaled_vals = X_num[0] * self.NUM_SCALE
        contribs: List[FeatureContribution] = []
        if neural_doc_prob is not None:
            contribs.append(
                FeatureContribution(
                    feature="rubert_neural_detector",
                    label_ru="Нейросеть RuBERT (детектор ИИ-текста)",
                    value=round(neural_doc_prob, 4),
                    contribution=round((neural_doc_prob - 0.5) * 4.0, 4),
                    direction="ai" if neural_doc_prob >= 0.5 else "human",
                )
            )
        for idx, fname in enumerate(TEXT_FEATURE_NAMES):
            c_val = float(num_coefs[idx] * scaled_vals[idx])
            contribs.append(
                FeatureContribution(
                    feature=fname,
                    label_ru=TEXT_FEATURE_LABELS_RU[fname],
                    value=round(float(feat_dict[fname]), 4),
                    contribution=round(c_val, 4),
                    direction="ai" if c_val >= 0 else "human",
                )
            )
        contribs.sort(key=lambda x: abs(x.contribution), reverse=True)

        # 2. Фрагментная оценка (предложения) + Viterbi-сглаживание + подсветка слов
        frag_assessments: List[FragmentAssessment] = []
        if raw_frags:
            f_texts = [f.text for f in raw_frags]
            Xf_w = self.frag_word_tfidf.transform(f_texts) * self.TFIDF_SCALE
            Xf_c = self.frag_char_tfidf.transform(f_texts) * self.TFIDF_SCALE
            f_vecs_and_dicts = [extract_fragment_features(t) for t in f_texts]
            f_num = np.vstack([v for v, _ in f_vecs_and_dicts])
            Xf_num = self.frag_scaler.transform(f_num)
            X_frag = hstack([Xf_w, Xf_c, csr_matrix(Xf_num * self.NUM_SCALE)]).tocsr()
            ml_frag_probs = [float(p) for p in self.frag_clf.predict_proba(X_frag)[:, 1]]

            if neural_frag_probs and len(neural_frag_probs) == len(ml_frag_probs):
                w_frag_neural = 0.75
                raw_probs = []
                for fspan, np_p, ml_p, (_, fdict) in zip(
                    raw_frags, neural_frag_probs, ml_frag_probs, f_vecs_and_dicts
                ):
                    # На теме и подписи мало контекста для документного BERT.
                    # Здесь больше доверяем модели, обученной на коротких зонах.
                    weight = w_frag_neural if fspan.zone == "body" else 0.30
                    p_mix = weight * np_p + (1.0 - weight) * ml_p
                    p_adj = p_mix - self._human_edit_penalty(fspan.text, fdict)
                    if doc_boost > 0.0 and any(ch in fspan.text for ch in ("—", "«", "»", "→", ":")):
                        p_adj += doc_boost * 0.85
                    raw_probs.append(float(np.clip(p_adj, 0.01, 0.99)))
            else:
                raw_probs = ml_frag_probs

            # Граница зоны разрывает цепочку. Подпись не должна менять
            # авторство последней фразы в теле письма.
            smoothed_probs, viterbi_states = [], []
            start = 0
            for stop in range(1, len(raw_frags) + 1):
                if stop == len(raw_frags) or raw_frags[stop].zone != raw_frags[start].zone:
                    probs, states = self._viterbi_smooth(raw_probs[start:stop])
                    smoothed_probs.extend(probs)
                    viterbi_states.extend(states)
                    start = stop

            for idx, (fspan, prob, state, (_, fdict)) in enumerate(
                zip(raw_frags, smoothed_probs, viterbi_states, f_vecs_and_dicts)
            ):
                signals = self._fragment_signals(fdict, prob)
                word_hl = find_word_level_highlights(fspan.text)
                is_ai = prob >= fragment_threshold or (state == 1 and prob >= fragment_threshold - 0.03)
                frag_assessments.append(
                    FragmentAssessment(
                        index=idx,
                        zone=fspan.zone,
                        text=fspan.text,
                        char_start=fspan.char_start,
                        char_end=fspan.char_end,
                        ai_probability=round(prob, 4),
                        label="AI-Generated" if is_ai else "Human-Written",
                        key_signals=signals,
                        word_highlights=word_hl,
                    )
                )

        # 3. Агрегация вероятностей по зонам
        zone_probs: Dict[str, float] = {}
        for zname in parsed.zones:
            z_frags = [f for f in frag_assessments if f.zone == zname]
            if z_frags:
                weights = [max(1, len(f.text)) for f in z_frags]
                w_mean = sum(f.ai_probability * w for f, w in zip(z_frags, weights)) / sum(weights)
                z_max = max(f.ai_probability for f in z_frags)
                zone_probs[zname] = round(float(0.65 * w_mean + 0.35 * z_max), 4)
            else:
                zone_probs[zname] = round(doc_prob, 4)

        if frag_assessments:
            # Короткое приветствие должно влиять на индекс меньше основного абзаца.
            f_weights = [max(1, len(f.text)) for f in frag_assessments]
            char_weighted_mean = sum(
                f.ai_probability * w for f, w in zip(frag_assessments, f_weights)
            ) / sum(f_weights)
            combined_text_prob = 0.40 * doc_prob + 0.60 * char_weighted_mean
        else:
            combined_text_prob = doc_prob

        # На длинных EN-текстах есть достаточно материала для оценки повторов.
        if not is_ru and getattr(self, "english", None) and len(WORD_RE.findall(text)) >= 40:
            en_score = float(self.english.predict_proba([english_features(text)])[0, 1])
            combined_text_prob = 0.65 * en_score + 0.35 * combined_text_prob
            contribs.insert(0, FeatureContribution(
                feature="english_style", label_ru="Английский текст, оценка по стилю",
                value=round(en_score, 4), contribution=round(0.65 * (en_score - 0.5), 4),
                direction="ai" if en_score >= 0.5 else "human",
            ))

        if parsed.invisible_char_count > 0 or parsed.mixed_script_words > 0:
            combined_text_prob = min(0.99, combined_text_prob + 0.15)

        return round(float(np.clip(combined_text_prob, 0.0, 1.0)), 4), frag_assessments, zone_probs, contribs[:8]

    @staticmethod
    def _fragment_signals(fdict: Dict[str, float], prob: float) -> List[str]:
        signals: List[str] = []
        if fdict.get("ai_phrase_density", 0.0) > 0.15:
            signals.append("ИИ-обороты / дискурсивные связки")
        if fdict.get("formal_suffix_ratio", 0.0) > 0.18:
            signals.append("книжно-формальная лексика")
        if fdict.get("em_dash_ratio", 0.0) >= 0.5:
            signals.append("типографское тире / кавычки")
        if fdict.get("bullet_line_ratio", 0.0) > 0.3 or fdict.get("colon_header_ratio", 0.0) > 0.2:
            signals.append("структурированное перечисление")
        if fdict.get("casual_marker_density", 0.0) > 0.15:
            signals.append("разговорная лексика человека")
        if not signals:
            signals.append("статистика стиля ИИ" if prob >= 0.5 else "естественный стиль человека")
        return signals[:3]

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TextAIDetector":
        return joblib.load(path)
