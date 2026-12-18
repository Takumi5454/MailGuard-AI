"""L5: Расчёт всех метрик качества из ТЗ (Таблица 3), сценарий маскировки, отчёты JSON/Markdown/PNG."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from mailguard.config import settings
from mailguard.eml_parser import parse_eml_bytes, parse_eml_file
from mailguard.models.ensemble import MailGuardPipeline


def _char_level_f1(
    text_len: int,
    true_spans: List[List[int]],
    pred_spans: List[Tuple[int, int]],
) -> float:
    """F1-мера локализации сгенерированных фрагментов на уровне символов (ТЗ Таблица 3)."""
    if text_len <= 0:
        return 1.0 if (not true_spans and not pred_spans) else 0.0
    t_mask = np.zeros(text_len, dtype=bool)
    p_mask = np.zeros(text_len, dtype=bool)
    for s, e in true_spans:
        t_mask[max(0, s) : min(text_len, e)] = True
    for s, e in pred_spans:
        p_mask[max(0, s) : min(text_len, e)] = True

    tp = int(np.sum(t_mask & p_mask))
    fp = int(np.sum(~t_mask & p_mask))
    fn = int(np.sum(t_mask & ~p_mask))
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _bootstrap_roc_auc_ci(
    y_true: np.ndarray, scores: np.ndarray, n_iter: int = 1000, seed: int = 42
) -> Tuple[float, float, float]:
    """95% доверительный интервал ROC-AUC методом бутстрепа (1000 итераций — ТЗ Таблица 3)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: List[float] = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, scores[idx])))
    if not aucs:
        return 0.0, 0.0, 0.0
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4), round(float(hi - lo), 4)


def _apply_masking_attack(raw_bytes: bytes) -> bytes:
    """Меняем видимый текст обеих MIME-альтернатив, сохраняя вложения."""
    from email import policy
    from email.parser import BytesParser
    from mailguard.eml_parser import _decode_payload_bytes

    message = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    for part in message.walk():
        if part.get_content_type() not in ("text/plain", "text/html") or part.is_attachment():
            continue
        data = part.get_payload(decode=True)
        if not data:
            continue
        text = _decode_payload_bytes(data, part.get_content_charset())
        masked = text.translate(str.maketrans('—«»', '-""'))
        # Вставка вне тегов работает и для английских писем.
        if part.get_content_subtype() == "html":
            masked = masked.replace(">", ">\u200b", 1)
        else:
            masked = "\u200b" + masked
        part.set_content(masked, subtype=part.get_content_subtype(), charset="utf-8")
    return message.as_bytes()


def _save_plots(
    y_true: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    model_aucs: Dict[str, float],
    reports_dir: Path,
) -> None:
    plt.style.use("dark_background")

    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc_val = roc_auc_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.plot(fpr, tpr, color="#38bdf8", lw=2.5, label=f"MailGuard Ensemble (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], color="#64748b", lw=1.2, linestyle="--", label="Random baseline")
    ax.fill_between(fpr, tpr, alpha=0.18, color="#38bdf8")
    ax.set_xlabel("False Positive Rate (FPR)", color="#cbd5e1")
    ax.set_ylabel("True Positive Rate (TPR)", color="#cbd5e1")
    ax.set_title("ROC-кривая на тестовой выборке", color="#f8fafc", fontsize=12, pad=10)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155")
    ax.grid(alpha=0.2, color="#94a3b8")
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curve.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Human (0)", "AI (1)"], color="#e2e8f0")
    ax.set_yticklabels(["Human (0)", "AI (1)"], color="#e2e8f0")
    ax.set_xlabel("Предсказание модели", color="#cbd5e1")
    ax.set_ylabel("Истинная метка", color="#cbd5e1")
    ax.set_title("Матрица ошибок (Test)", color="#f8fafc", fontsize=12, pad=10)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=16, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Per-model comparison bar chart
    labels = list(model_aucs.keys())
    vals = [model_aucs[k] for k in labels]
    colors = ["#38bdf8", "#a78bfa", "#34d399", "#f59e0b"][: len(labels)]
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#0f172a")
    ax.set_ylim(0.0, 1.08)
    ax.axhline(0.70, color="#f43f5e", linestyle="--", lw=1.4, label="Порог ТЗ (0.70)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", color="#f8fafc", fontweight="bold")
    ax.set_ylabel("ROC-AUC", color="#cbd5e1")
    ax.set_title("Сравнение качества 3 моделей и ансамбля", color="#f8fafc", fontsize=12, pad=10)
    ax.legend(facecolor="#0f172a", edgecolor="#334155")
    ax.grid(axis="y", alpha=0.2, color="#94a3b8")
    fig.tight_layout()
    fig.savefig(reports_dir / "model_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_models(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> Dict[str, Any]:
    """Полная оценка системы на тестовой выборке с генерацией JSON, Markdown и PNG отчётов."""
    d_dir = data_dir or settings.data_dir
    a_dir = artifacts_dir or settings.artifacts_dir
    r_dir = reports_dir or settings.reports_dir
    r_dir.mkdir(parents=True, exist_ok=True)

    pipe = MailGuardPipeline.load(artifacts_dir=a_dir)
    test_path = d_dir / "splits" / "test.jsonl"
    test_rows = [json.loads(ln) for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    y_true: List[int] = []
    scores: List[float] = []
    preds: List[int] = []
    cats: List[str] = []

    text_scores: List[float] = []
    html_true: List[int] = []
    html_scores: List[float] = []
    img_true: List[int] = []
    img_scores: List[float] = []
    char_f1s: List[float] = []
    masked_scores: List[float] = []
    latencies_ms: List[float] = []

    zone_hits = {}
    partial_f1s = []
    for row in test_rows:
        started = time.perf_counter()
        eml_path = d_dir / row["eml_path"]
        raw_bytes = eml_path.read_bytes()
        parsed = parse_eml_bytes(raw_bytes, file_id=row["file_id"])
        res = pipe.analyze_parsed(parsed, include_thumbnails=False)

        y_true.append(int(row["label"]))
        scores.append(res.ai_index)
        preds.append(1 if res.is_ai_generated else 0)
        cats.append(row["category"])
        text_scores.append(res.model_breakdown.text_probability)
        latencies_ms.append((time.perf_counter() - started) * 1000)

        if row.get("html_label") is not None and res.model_breakdown.html_probability is not None:
            html_true.append(int(row["html_label"]))
            html_scores.append(res.model_breakdown.html_probability)

        if row.get("image_label") is not None and res.model_breakdown.image_probability is not None:
            img_true.append(int(row["image_label"]))
            img_scores.append(res.model_breakdown.image_probability)

        # Символьная локализация на частично и полностью сгенерированных письмах
        if row["category"] in ("ai_partial", "ai_full"):
            pred_spans = [
                (f.char_start, f.char_end) for f in res.fragments if f.label == "AI-Generated"
            ]
            cf1 = _char_level_f1(len(parsed.text_clean), row.get("ai_char_spans", []), pred_spans)
            char_f1s.append(cf1)
            if row["category"] == "ai_partial":
                partial_f1s.append(cf1)
            for zone in row["ai_zones"]:
                zone_hits.setdefault(zone, []).append(zone in res.flagged_zones)

        # Сценарий маскировки
        masked_parsed = parse_eml_bytes(_apply_masking_attack(raw_bytes), file_id=row["file_id"])
        masked_res = pipe.analyze_parsed(masked_parsed, include_thumbnails=False)
        masked_scores.append(masked_res.ai_index)

    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    p_arr = np.asarray(preds, dtype=int)
    cat_arr = np.asarray(cats)

    roc_auc = float(roc_auc_score(y_arr, s_arr))
    prec = float(precision_score(y_arr, p_arr, zero_division=0))
    rec = float(recall_score(y_arr, p_arr, zero_division=0))
    f1 = float(f1_score(y_arr, p_arr, zero_division=0))

    human_mask = y_arr == 0
    fpr_human = float(np.mean(p_arr[human_mask] == 1)) if np.any(human_mask) else 0.0

    mkt_mask = cat_arr == "human_marketing"
    fpr_marketing = float(np.mean(p_arr[mkt_mask] == 1)) if np.any(mkt_mask) else 0.0

    # Частично сгенерированные против написанных человеком
    partial_vs_human_mask = (cat_arr == "ai_partial") | (y_arr == 0)
    partial_auc = float(
        roc_auc_score(
            (cat_arr[partial_vs_human_mask] == "ai_partial").astype(int),
            s_arr[partial_vs_human_mask],
        )
    )

    char_f1_mean = float(np.mean(char_f1s)) if char_f1s else 0.0
    ci_lo, ci_hi, ci_width = _bootstrap_roc_auc_ci(y_arr, s_arr, n_iter=1000)
    masked_auc = float(roc_auc_score(y_arr, np.asarray(masked_scores, dtype=float)))

    text_auc = float(roc_auc_score(y_arr, np.asarray(text_scores, dtype=float)))
    html_auc = float(roc_auc_score(html_true, html_scores)) if len(set(html_true)) > 1 else 0.0
    img_auc = float(roc_auc_score(img_true, img_scores)) if len(set(img_true)) > 1 else 0.0

    model_aucs = {
        "Ансамбль\n(3 модели)": round(roc_auc, 4),
        "Модель 1:\nТекст": round(text_auc, 4),
        "Модель 2:\nHTML": round(html_auc, 4),
        "Модель 3:\nКартинки": round(img_auc, 4),
    }
    _save_plots(y_arr, s_arr, p_arr, model_aucs, r_dir)

    # Каждая зона весит одинаково, даже если подписей меньше, чем тел писем.
    recall_by_zone = {name: float(np.mean(values)) for name, values in zone_hits.items()}
    metrics = {
        "test_samples": len(test_rows),
        "calibrated_threshold": pipe.decision_threshold,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "overall": {
            "roc_auc": round(roc_auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr_human": round(fpr_human, 4),
            "fpr_marketing": round(fpr_marketing, 4),
            "partial_vs_human_roc_auc": round(partial_auc, 4),
            "char_localization_f1": round(char_f1_mean, 4),
            "zone_recall": recall_by_zone,
            "macro_zone_recall": round(float(np.mean(list(recall_by_zone.values()))), 4),
            "partial_char_f1": round(float(np.mean(partial_f1s)), 4),
            "masked_auc_ratio": round(masked_auc / roc_auc, 4) if roc_auc else None,
            "masked_roc_auc": round(masked_auc, 4),
            "bootstrap_95ci": {"low": ci_lo, "high": ci_hi, "width": ci_width},
        },
        "per_model_roc_auc": {
            "text_model": round(text_auc, 4),
            "html_model": round(html_auc, 4),
            "image_model": round(img_auc, 4),
        },
        "tz_compliance": {
            "roc_auc_ge_0_70": roc_auc >= 0.70,
            "f1_ge_0_70": f1 >= 0.70,
            "fpr_human_le_0_20": fpr_human <= 0.20,
            "fpr_marketing_le_0_20": fpr_marketing <= 0.20,
            "partial_auc_ge_0_70": partial_auc >= 0.70,
            "char_f1_ge_0_60": char_f1_mean >= 0.60,
            "latency_le_1000ms": float(np.mean(latencies_ms)) <= 1000.0,
        },
    }

    (r_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = f"""# Отчёт о качестве моделей MailGuard AI (Test)

- **Тестовая выборка:** {metrics['test_samples']} шаблонных писем EML (RU + EN). Шаблоны общие с train.
- **Калиброванный порог (по val):** `{metrics['calibrated_threshold']}`
- **Среднее время анализа 1 письма с разбором MIME:** `{metrics['avg_latency_ms']} мс` (требование ТЗ: ≤ 1000 мс)

## Выполнение требований ТЗ (Таблица 3)

| Метрика | Требование ТЗ | Результат | Статус |
|---|---:|---:|:---:|
| ROC-AUC (бинарная метка) | ≥ 0.70 | **{metrics['overall']['roc_auc']:.4f}** | {'✅' if metrics['tz_compliance']['roc_auc_ge_0_70'] else '❌'} |
| Precision / Recall / **F1-мера** | F1 ≥ 0.70 | {metrics['overall']['precision']:.3f} / {metrics['overall']['recall']:.3f} / **{metrics['overall']['f1']:.4f}** | {'✅' if metrics['tz_compliance']['f1_ge_0_70'] else '❌'} |
| FPR на письмах человека | ≤ 0.20 | **{metrics['overall']['fpr_human']:.4f}** | {'✅' if metrics['tz_compliance']['fpr_human_le_0_20'] else '❌'} |
| FPR на легитимном маркетинге | ≤ 0.20 | **{metrics['overall']['fpr_marketing']:.4f}** | {'✅' if metrics['tz_compliance']['fpr_marketing_le_0_20'] else '❌'} |
| ROC-AUC (частичный ИИ vs человек) | ≥ 0.70 | **{metrics['overall']['partial_vs_human_roc_auc']:.4f}** | {'✅' if metrics['tz_compliance']['partial_auc_ge_0_70'] else '❌'} |
| Локализация фрагментов (F1 по символам) | ≥ 0.60 | **{metrics['overall']['char_localization_f1']:.4f}** | {'✅' if metrics['tz_compliance']['char_f1_ge_0_60'] else '❌'} |
| Полнота по зонам (макро) | — | {metrics['overall']['macro_zone_recall']} | — |
| F1 по символам только на смешанных | — | {metrics['overall']['partial_char_f1']} | — |
| Доля сохранённого ROC-AUC | — | {metrics['overall']['masked_auc_ratio']} | — |
| ROC-AUC при маскировке | — | **{metrics['overall']['masked_roc_auc']:.4f}** | — |
| 95% ДИ ROC-AUC (бутстреп, 1000 итер.) | — | `[{ci_lo:.4f}, {ci_hi:.4f}]` (ширина `{ci_width:.4f}`) | — |

## Качество отдельных моделей ансамбля (ROC-AUC)

- **Модель 1 (Текст + фрагменты):** `{metrics['per_model_roc_auc']['text_model']:.4f}`
- **Модель 2 (HTML-разметка):** `{metrics['per_model_roc_auc']['html_model']:.4f}`
- **Модель 3 (Изображения — EXIF/C2PA + FFT + шум):** `{metrics['per_model_roc_auc']['image_model']:.4f}`
"""
    (r_dir / "metrics_report.md").write_text(md, encoding="utf-8")
    return metrics
