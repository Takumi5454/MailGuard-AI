"""Локальная проверка архива DW-1. В отчёте остаются только счётчики по папкам."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from mailguard.config import settings
from mailguard.eml_parser import parse_eml_file
from mailguard.models.ensemble import MailGuardPipeline


@lru_cache(maxsize=1)
def _load():
    return MailGuardPipeline.load()


def _inspect(path: Path):
    # Один экземпляр ансамбля на процесс. В главный процесс не возвращаем
    # ни текст, ни адрес отправителя, ни имя файла.
    try:
        parsed = parse_eml_file(path)
        res = _load().analyze_parsed(parsed, include_thumbnails=False)
        html = res.html_assessment
        return Counter(
            processed=1, ai=int(res.is_ai_generated),
            html_ai=int((html.ai_probability or 0) >= 0.5),
            section_comments=int(html.metrics.get("ai_comment_hits", 0) > 0),
            ru=int(parsed.language == "ru"), en=int(parsed.language == "en"),
        )
    except Exception as exc:
        return Counter(errors=1, **{type(exc).__name__: 1})


def run(root: Path, workers: int = 4):
    paths = sorted(p for p in root.rglob("*") if p.is_file()
                   and not p.name.startswith(".") and p.suffix.lower() in ("", ".eml"))
    if not paths:
        raise FileNotFoundError("Нет писем для проверки")
    counts = defaultdict(Counter)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (path, row) in enumerate(zip(paths, pool.map(_inspect, paths, chunksize=8)), 1):
            counts[path.parent.name if path.parent != root else "root"].update(row)
            if i % 250 == 0:
                print(f"Обработано {i} из {len(paths)}", flush=True)
    return dict(total=len(paths), seconds=round(perf_counter() - started, 2), groups=dict(counts))


if __name__ == "__main__":
    report = run(settings.data_dir / "case1" / "emails")
    print(json.dumps(report, indent=2))
    if any(group["errors"] for group in report["groups"].values()):
        raise SystemExit(1)
