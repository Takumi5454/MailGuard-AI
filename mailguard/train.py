"""L2/L5: Обучение 3 моделей (текст + фрагменты, HTML, изображения) и калибровка порогов на val."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import f1_score

from mailguard.config import settings
from mailguard.eml_parser import parse_eml_file, parse_raw_text, preprocess_text
from mailguard.models.ensemble import MailGuardPipeline
from mailguard.models.html_model import HtmlAIDetector
from mailguard.models.image_model import ImageAIDetector
from mailguard.models.text_model import TextAIDetector


def _load_split(split_name: str, data_dir: Path) -> List[Dict[str, Any]]:
    path = data_dir / "splits" / f"{split_name}.jsonl"
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def train_all_models(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Обучает все 3 модели на обучающей выборке (train) и подбирает оптимальные
    пороги исключительно на валидационной выборке (val) — ТЗ п. 4.1.3.
    """
    t0 = time.perf_counter()
    d_dir = data_dir or settings.data_dir
    a_dir = artifacts_dir or settings.artifacts_dir
    a_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_split("train", d_dir)
    val_rows = _load_split("val", d_dir)

    doc_texts: List[str] = []
    doc_labels: List[int] = []
    doc_masking: List[Tuple[int, int]] = []
    frag_texts: List[str] = []
    frag_labels: List[int] = []

    html_samples: List[str] = []
    html_labels: List[int] = []

    img_bytes_list: List[bytes] = []
    img_labels: List[int] = []

    for row in train_rows:
        eml_path = d_dir / row["eml_path"]
        parsed = parse_eml_file(eml_path)
        doc_texts.append(parsed.text_clean)
        doc_labels.append(int(row["label"]))
        doc_masking.append((parsed.invisible_char_count, parsed.mixed_script_words))

        f_labels = row.get("fragment_labels", [])
        for frag, flab in zip(parsed.fragments, f_labels):
            frag_texts.append(frag.text)
            frag_labels.append(int(flab))

        if parsed.html_raw.strip() and row.get("html_label") is not None:
            html_samples.append(parsed.html_raw)
            html_labels.append(int(row["html_label"]))

        if parsed.images and row.get("image_label") is not None:
            for im in parsed.images:
                img_bytes_list.append(im.data)
                img_labels.append(int(row["image_label"]))

    # Дополняем обучение реальными открытыми датасетами: LLMTrace (RU) и RoFT (EN)
    # В RoFT нет почтовых приветствий и подписей. Оставляем в обучении
    # английские письма из train, чтобы модель видела и этот жанр.
    english = {text: label for text, label, row in zip(doc_texts, doc_labels, train_rows)
               if row["language"] == "en"}
    seen = set()
    for ext_name in ("llmtrace_real.jsonl", "roft_train.jsonl"):
        ext_path = d_dir / ext_name
        if not ext_path.exists():
            continue
        with ext_path.open("r", encoding="utf-8") as lf:
            for line in lf:
                if not line.strip():
                    continue
                item = json.loads(line)
                txt = item.get("text", "").strip()
                lbl = int(item.get("label", 0))
                key = " ".join(txt.casefold().split())
                if key in seen:
                    continue
                seen.add(key)
                if ext_name == "roft_train.jsonl":
                    txt = txt.replace("_SEP_", "\n")
                    english[txt] = lbl
                if len(txt) < 40:
                    continue
                doc_texts.append(txt)
                doc_labels.append(lbl)
                doc_masking.append((0, 0))
                p_real = parse_raw_text(txt)
                for frag in p_real.fragments[:6]:
                    if len(frag.text) >= 20:
                        frag_texts.append(frag.text)
                        frag_labels.append(lbl)

    # Реальные смешанные тексты с символьными интервалами ИИ (LLMTrace_detection)
    llmtrace_int_path = d_dir / "llmtrace_intervals.jsonl"
    if llmtrace_int_path.exists():
        with llmtrace_int_path.open("r", encoding="utf-8") as df:
            for line in df:
                if not line.strip():
                    continue
                item = json.loads(line)
                txt = item.get("text") or ""
                intervals = item.get("ai_char_intervals") or []
                key = " ".join(txt.casefold().split())
                if key in seen:
                    continue
                seen.add(key)
                if len(txt) < 40:
                    continue
                # Интервалы в корпусе относятся к исходной строке. Переносим
                # обе границы в ту же систему координат, что и парсер.
                def offset(i):
                    prefix = txt[:i]
                    if not prefix.strip():
                        return 0
                    return len(preprocess_text(prefix + "X")[0]) - 1
                intervals = [(offset(a), offset(b)) for a, b in intervals]
                p_int = parse_raw_text(txt)
                for frag in p_int.fragments:
                    if len(frag.text) < 15:
                        continue
                    # Вычисляем долю пересечения фрагмента с истинными ИИ-интервалами
                    f_len = max(1, frag.char_end - frag.char_start)
                    overlap = 0
                    for a_st, a_en in intervals:
                        ov = min(frag.char_end, a_en) - max(frag.char_start, a_st)
                        if ov > 0:
                            overlap += ov
                    frag_texts.append(frag.text)
                    frag_labels.append(1 if (overlap / f_len) >= 0.4 else 0)

    # Обучение 3 моделей
    text_model = TextAIDetector()
    text_stats = text_model.fit(doc_texts, doc_labels, doc_masking, frag_texts, frag_labels)

    if len(set(english.values())) == 2:
        text_model.fit_english(list(english), list(english.values()))
        text_stats["english_samples"] = len(english)

    # Письмо может быть свёрстано таблицами даже после генерации.
    # Даём модели пары с одним и тем же оформлением. Меняются только
    # комментарии к секциям. Все исходные шаблоны взяты из train.
    for source, label in list(zip(html_samples, html_labels)):
        if label or "<table" not in source:
            continue
        table = "<!DOCTYPE html>\n" + source.replace("<tr>", "\n  <tr>")
        html_samples.append(table.replace("<table", "<!--[if mso]><![endif]--><table"))
        html_labels.append(0)
        sections = iter(["Header", "Main Content", "CTA", "Footer"])
        html_samples.append(re.sub("<tr>", lambda _: f"<!-- {next(sections)} --><tr>", table, count=4))
        html_labels.append(1)

    html_model = HtmlAIDetector()
    html_stats = html_model.fit(html_samples, html_labels)

    image_model = ImageAIDetector()
    image_stats = image_model.fit(img_bytes_list, img_labels)

    # Калибровка порога на валидационной выборке (val) — тестовая не используется!
    temp_pipe = MailGuardPipeline(text_model, html_model, image_model)
    val_scores: List[float] = []
    val_true: List[int] = []
    val_cats: List[str] = []

    for row in val_rows:
        parsed = parse_eml_file(d_dir / row["eml_path"])
        res = temp_pipe.analyze_parsed(parsed, include_thumbnails=False)
        val_scores.append(res.ai_index)
        val_true.append(int(row["label"]))
        val_cats.append(row["category"])

    y_true = np.asarray(val_true, dtype=int)
    scores = np.asarray(val_scores, dtype=float)

    best_thr = 0.50
    best_f1 = -1.0
    candidates: List[Tuple[float, float]] = []
    for thr in np.linspace(0.30, 0.75, 46):
        preds = (scores >= thr).astype(int)
        # Проверяем ограничение FPR <= 0.20 на человеческих и маркетинговых письмах
        human_mask = y_true == 0
        fpr = float(np.mean(preds[human_mask] == 1)) if np.any(human_mask) else 0.0
        cur_f1 = float(f1_score(y_true, preds, zero_division=0))
        marketing = np.asarray(val_cats) == "human_marketing"
        if fpr <= 0.20 and (not marketing.any() or preds[marketing].mean() <= 0.20):
            candidates.append((float(round(thr, 3)), cur_f1))
            if cur_f1 > best_f1:
                best_f1 = cur_f1

    if candidates:
        # Среди порогов с максимальным F1 выбираем ближайший к 0.50 (максимальный запас прочности)
        top_thrs = [t for t, f in candidates if f >= best_f1 - 1e-4]
        best_thr = min(top_thrs, key=lambda t: abs(t - 0.50))
    else:
        # Фолбэк: просто максимум F1
        for thr in np.linspace(0.30, 0.75, 46):
            cur_f1 = float(f1_score(y_true, (scores >= thr).astype(int), zero_division=0))
            if cur_f1 > best_f1:
                best_f1 = cur_f1
                best_thr = float(round(thr, 3))

    # Сохраняем модели и параметры калибровки (JSON)
    text_model.save(a_dir / "text_model.joblib")
    html_model.save(a_dir / "html_model.joblib")
    image_model.save(a_dir / "image_model.joblib")

    calibration = {
        "decision_threshold": best_thr,
        "fragment_threshold": 0.50,
        "explanation_threshold": round(max(0.35, best_thr - 0.05), 3),
        "val_f1_at_threshold": round(best_f1, 4),
        "val_samples": len(val_rows),
        "weights": {
            "text": settings.weight_text,
            "html": settings.weight_html,
            "image": settings.weight_image,
        },
    }
    (a_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "training_time_sec": elapsed,
        "classifiers": {
            name: model.get_params(deep=False)
            for name, model in {
                "document": text_model.doc_clf, "fragment": text_model.frag_clf,
                "english": text_model.english, "html": html_model.clf,
                "image_lr": image_model.lr, "image_rf": image_model.rf,
            }.items() if model is not None
        },
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "text_model": text_stats,
        "html_model": html_stats,
        "image_model": image_stats,
        "calibration": calibration,
    }
    (a_dir / "training_params.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
