"""L4: Интерфейс командной строки (CLI) MailGuard AI (ТЗ п. 4.8.1)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from mailguard.config import settings
from mailguard.models.ensemble import MailGuardPipeline

app = typer.Typer(
    name="mailguard",
    help="MailGuard AI — CLI-утилита и сервер для выявления AI-assisted происхождения писем (EML).",
    add_completion=False,
)
console = Console()
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


@app.command("generate-data")
def cmd_generate_data(
    n_samples: int = typer.Option(400, min=20, help="Количество генерируемых писем EML"),
    seed: int = typer.Option(42, help="Фиксированное зерно случайности"),
) -> None:
    """Генерирует размеченный датасет (EML + HTML + изображения), дедуплицирует и разбивает на train/val/test."""
    from mailguard.dataset import generate_dataset

    console.print(f"[cyan]Генерация датасета ({n_samples} писем, seed={seed})...[/cyan]")
    schema = generate_dataset(n_samples=n_samples, seed=seed)
    console.print(Panel.fit(json.dumps(schema["splits"], ensure_ascii=False, indent=2), title="Разбиение датасета"))
    console.print(f"[green]Готово![/green] Схема сохранена в {settings.data_dir / 'schema.json'}")


@app.command("train")
def cmd_train() -> None:
    """Обучает 3 модели (Текст+фрагменты, HTML, Изображения) и калибрует порог на val."""
    from mailguard.train import train_all_models

    console.print("[cyan]Обучение 3 моделей и калибровка порогов на val...[/cyan]")
    summary = train_all_models()
    console.print(
        f"[green]Обучение завершено за {summary['training_time_sec']} с![/green] "
        f"Калиброванный порог: [bold]{summary['calibration']['decision_threshold']}[/bold]"
    )


@app.command("evaluate")
def cmd_evaluate() -> None:
    """Рассчитывает все метрики ТЗ на test и сохраняет отчёты JSON, Markdown и PNG."""
    from mailguard.evaluate import evaluate_models

    console.print("[cyan]Расчёт метрик на тестовой выборке и генерация графиков...[/cyan]")
    metrics = evaluate_models()
    ov = metrics["overall"]
    table = Table(title="Метрики качества (Test)")
    table.add_column("Метрика", style="cyan")
    table.add_column("Значение", style="bold green")
    table.add_row("ROC-AUC (общий)", f"{ov['roc_auc']:.4f}")
    table.add_row("F1-мера (калибр. порог)", f"{ov['f1']:.4f}")
    table.add_row("Precision / Recall", f"{ov['precision']:.4f} / {ov['recall']:.4f}")
    table.add_row("FPR (человек)", f"{ov['fpr_human']:.4f}")
    table.add_row("FPR (маркетинг)", f"{ov['fpr_marketing']:.4f}")
    table.add_row("ROC-AUC (частичный ИИ)", f"{ov['partial_vs_human_roc_auc']:.4f}")
    table.add_row("Локализация (char F1)", f"{ov['char_localization_f1']:.4f}")
    table.add_row("ROC-AUC при маскировке", f"{ov['masked_roc_auc']:.4f}")
    table.add_row("Среднее время (мс)", f"{metrics['avg_latency_ms']:.2f} мс")
    console.print(table)
    console.print(f"[green]Отчёты сохранены в {settings.reports_dir}[/green]")


@app.command("analyze")
def cmd_analyze(
    eml_path: Path = typer.Argument(..., exists=True, help="Путь к файлу письма .eml"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Путь для сохранения JSON"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Использовать локальную LLM (если задана в .env)"),
) -> None:
    """Анализирует одно письмо EML, выводит индекс, вердикт, объяснение и опционально сохраняет JSON."""
    pipe = MailGuardPipeline.load()
    res = pipe.analyze_eml_file(eml_path, use_llm=use_llm)

    color = "red" if res.is_ai_generated else "green"
    console.print(
        Panel(
            f"[bold {color}]Вердикт:[/bold {color}] {res.verdict}\n"
            f"[bold]Индекс AI-генерации:[/bold] {res.ai_index:.4f} (порог: {res.threshold:.2f})\n"
            f"[bold]Модели:[/bold] Текст={res.model_breakdown.text_probability:.3f}, "
            f"HTML={res.model_breakdown.html_probability}, "
            f"Картинки={res.model_breakdown.image_probability}\n\n"
            f"[bold]Объяснение:[/bold]\n{res.explanation_ru}",
            title=f"Анализ {eml_path.name}",
        )
    )

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Не пишем base64-превью в CLI JSON, чтобы файл был компактным
        data = res.model_dump()
        for im in data.get("images", []):
            im["thumbnail_b64"] = None
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]JSON сохранён:[/green] {output}")


@app.command("analyze-dir")
def cmd_analyze_dir(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Каталог с файлами писем EML (включая вложенные папки и файлы без расширения)"),
    output_dir: Path = typer.Option(Path("outputs/batch"), "--output-dir", "-o", help="Каталог для JSON-отчётов"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Комбинировать с локальной LLM"),
) -> None:
    """Пакетный анализ каталога писем EML с пропуском повреждённых файлов и сохранением сводного JSON."""
    pipe = MailGuardPipeline.load()
    output_dir.mkdir(parents=True, exist_ok=True)
    eml_files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and "__MACOSX" not in p.parts
        and p.suffix.lower() in ("", ".eml")
    )
    if not eml_files:
        console.print(f"[yellow]Файлы писем не найдены в {input_dir}[/yellow]")
        raise typer.Exit(code=1)

    summary_items = []
    errors = []
    for number, fpath in enumerate(eml_files, 1):
        if number % 100 == 0:
            logging.info("Обработка письма %d из %d", number, len(eml_files))
        try:
            res = pipe.analyze_eml_file(fpath, use_llm=use_llm)
            data = res.model_dump()
            for im in data.get("images", []):
                im["thumbnail_b64"] = None
            # В разных каталогах могут лежать письма с одинаковым именем.
            relative = fpath.relative_to(input_dir)
            target = output_dir / relative.parent / (relative.name + ".json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary_items.append(
                {
                    "file_id": res.file_id,
                    "source": relative.as_posix(),
                    "ai_index": res.ai_index,
                    "verdict": res.verdict,
                    "is_ai_generated": res.is_ai_generated,
                    "flagged_zones": res.flagged_zones,
                    "image_count": res.email_info.image_count,
                    "processing_time_ms": res.processing_time_ms,
                }
            )
        except Exception as exc:
            logging.warning("Пропущен повреждённый файл %s: %s", fpath.name, exc)
            errors.append({"file_id": fpath.name, "error": str(exc)})

    summary = {
        "total_files": len(eml_files),
        "processed": len(summary_items),
        "errors": len(errors),
        "ai_detected": sum(1 for x in summary_items if x["is_ai_generated"]),
        "human_detected": sum(1 for x in summary_items if not x["is_ai_generated"]),
        "items": summary_items,
        "failed_files": errors,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(
        f"[green]Обработано {summary['processed']}/{summary['total_files']} писем.[/green] "
        f"ИИ: {summary['ai_detected']}, Человек: {summary['human_detected']}, Ошибок: {summary['errors']}. "
        f"Сводка: {output_dir / 'summary.json'}"
    )


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", help="Хост сервера"),
    port: int = typer.Option(8000, help="Порт сервера"),
) -> None:
    """Запускает FastAPI веб-сервер и графический интерфейс MailGuard AI."""
    import uvicorn

    console.print(f"[green]Запуск MailGuard AI Web + API на http://{host}:{port}[/green]")
    uvicorn.run("api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
