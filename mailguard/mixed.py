"""Проверка локализации на искусственных вставках из отложенных текстов RU и EN."""

import json
from statistics import mean

from mailguard.benchmark import _test_rows
from mailguard.config import settings
from mailguard.eml_parser import parse_raw_text
from mailguard.evaluate import _char_level_f1
from mailguard.models.ensemble import MailGuardPipeline


def measure(pipe, path):
    groups = {0: [], 1: []}
    for row in _test_rows(path)[0]:
        parts = [f.text for f in parse_raw_text(row["text"]).fragments if len(f.text) >= 30]
        if len(parts) >= 4:
            groups[int(row["label"])].append(parts[:4])

    # Из одной пары составляем два документа с обратным порядком авторов.
    # Эталон задаём до вызова модели, по длинам вставленных строк.
    result = {}
    for base in (0, 1):
        scores = []
        for outer, inner in zip(groups[base], groups[1 - base]):
            lines = outer[:2] + inner[:2] + outer[2:]
            spans = []
            cursor = 0
            for line, label in zip(lines, [base, base, 1-base, 1-base, base, base]):
                if label:
                    spans.append([cursor, cursor + len(line)])
                cursor += len(line) + 1
            text = "\n".join(lines)
            res = pipe.analyze_text(text)
            assert res.full_text == text
            predicted = [(f.char_start, f.char_end) for f in res.fragments if f.label == "AI-Generated"]
            scores.append(_char_level_f1(len(text), spans, predicted))
        result["human_inside_ai" if base else "ai_inside_human"] = {
            "n": len(scores), "ai_char_f1": round(mean(scores), 4) if scores else None
        }
    return result


if __name__ == "__main__":
    pipeline = MailGuardPipeline.load()
    summary = {lang: measure(pipeline, settings.data_dir / source)
               for lang, source in [("ru", "llmtrace_test_real.jsonl"), ("en", "roft_test.jsonl")]}
    settings.reports_dir.mkdir(exist_ok=True)
    report = json.dumps(summary, indent=2)
    (settings.reports_dir / "mixed.json").write_text(report, encoding="utf-8")
    print(report)
