"""Бенчмарк моделей MailGuard AI на реальных открытых датасетах (LLMTrace, RoFT, Defactify)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from mailguard.config import settings
from mailguard.models.ensemble import MailGuardPipeline


def _test_rows(path: Path):
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Отсеиваем пересечения только здесь. Обучение не читает тестовые файлы.
    sources = ["roft_train.jsonl"] if path.name.startswith("roft") else [
        "llmtrace_real.jsonl", "llmtrace_intervals.jsonl"
    ]
    def key(row):
        return " ".join(row["text"].casefold().split())

    seen = set()
    for source in sources:
        train = path.with_name(source)
        if train.exists():
            seen.update(key(json.loads(line)) for line in train.read_text().splitlines() if line.strip())
    clean = []
    for r in rows:
        if key(r) in seen:
            continue
        seen.add(key(r))
        clean.append({**r, "text": r["text"].replace("_SEP_", "\n")})
    return clean, len(rows) - len(clean)


def _eval_text_jsonl(pipe: MailGuardPipeline, path: Path, name: str) -> Dict[str, Any]:
    rows, excluded = _test_rows(path)
    y_true, scores = [], []
    for r in rows:
        res = pipe.analyze_text(r["text"])
        y_true.append(int(r["label"]))
        scores.append(res.ai_index)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    p = (s >= pipe.decision_threshold).astype(int)
    return {
        "dataset": name,
        "samples": len(y_true),
        "excluded": excluded,
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "f1": round(float(f1_score(y, p, zero_division=0)), 4),
        "precision": round(float(precision_score(y, p, zero_division=0)), 4),
        "recall": round(float(recall_score(y, p, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, p)), 4),
    }


def _eval_defactify_images(pipe: MailGuardPipeline, meta_path: Path) -> Dict[str, Any]:
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    y_true: List[int] = []
    scores: List[float] = []
    for it in items:
        fpath = meta_path.parent.parent / it["file"]
        if not fpath.exists():
            continue
        res = pipe.analyze_image(fpath.read_bytes(), filename=fpath.name)
        y_true.append(int(it["label"]))
        scores.append(res.ai_probability)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    p = (s >= 0.50).astype(int)
    auc = round(float(roc_auc_score(y, s)), 4) if len(set(y_true)) > 1 else None
    return {
        "dataset": "Rajarshi-Roy-research/Defactify_Image_Dataset (validation)",
        "samples": len(y_true),
        "roc_auc": auc,
        "f1": round(float(f1_score(y, p, zero_division=0)), 4),
        "precision": round(float(precision_score(y, p, zero_division=0)), 4),
        "recall": round(float(recall_score(y, p, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, p)), 4),
    }


def run_external_benchmarks() -> Dict[str, Any]:
    pipe = MailGuardPipeline.load()
    d_dir = settings.data_dir
    r_dir = settings.reports_dir
    r_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    llm_test = d_dir / "llmtrace_test_real.jsonl"
    if llm_test.exists():
        results.append(_eval_text_jsonl(pipe, llm_test, "iitolstykh/LLMTrace_classification (RU, test)"))

    roft_test = d_dir / "roft_test.jsonl"
    if roft_test.exists():
        results.append(_eval_text_jsonl(pipe, roft_test, "liamdugan/roft (EN, test)"))

    def_meta = d_dir / "defactify_val.json"
    if def_meta.exists():
        results.append(_eval_defactify_images(pipe, def_meta))

    payload = {"threshold": pipe.decision_threshold, "benchmarks": results}
    (r_dir / "external_benchmarks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Внешний бенчмарк на реальных открытых датасетах",
        "",
        f"- **Калиброванный порог:** `{pipe.decision_threshold}`",
        "",
        "Из текста исключены повторы внутри test и точные совпадения с локальным train после нормализации регистра и пробелов. Разделитель RoFT заменён переносом строки.",
        "",
        "| Датасет | Примеров | ROC-AUC | F1 | Precision | Recall | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b in results:
        auc_s = f"{b['roc_auc']:.4f}" if b["roc_auc"] is not None else "—"
        lines.append(
            f"| {b['dataset']} | {b['samples']} | **{auc_s}** | **{b['f1']:.4f}** | "
            f"{b['precision']:.4f} | {b['recall']:.4f} | {b['accuracy']:.4f} |"
        )
    (r_dir / "external_benchmarks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_external_benchmarks()
    print(json.dumps(out, ensure_ascii=False, indent=2))
