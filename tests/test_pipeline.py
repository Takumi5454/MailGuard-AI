"""Автотесты для MailGuard AI: парсер EML, 3 модели, ансамбль, устойчивость и FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app
from mailguard.config import PROJECT_ROOT
from mailguard.eml_parser import parse_eml_bytes
from mailguard.models.ensemble import MailGuardPipeline

DEMO_EML_DIR = PROJECT_ROOT / "demo_files" / "eml"


def test_malformed_eml_does_not_crash() -> None:
    """ТЗ п. 4.2.1: повреждённые и неполные письма обрабатываются без падения."""
    broken = b"\xff\xfeNot a valid RFC822 email\nSubject: =?unknown-charset?B?abc?=\n\nBody"
    parsed = parse_eml_bytes(broken, file_id="broken.eml")
    assert parsed.file_id == "broken.eml"
    pipe = MailGuardPipeline.load()
    res = pipe.analyze_parsed(parsed)
    assert 0.0 <= res.ai_index <= 1.0
    assert res.explanation_ru


def test_demo_samples_classification() -> None:
    """Проверка корректной классификации демо-писем (AI full, AI partial, Human, Marketing)."""
    pipe = MailGuardPipeline.load()

    res_ai = pipe.analyze_eml_file(DEMO_EML_DIR / "1_ai_full_with_html_and_image.eml")
    assert res_ai.is_ai_generated is True
    assert res_ai.ai_index >= res_ai.threshold

    res_human = pipe.analyze_eml_file(DEMO_EML_DIR / "3_human_corporate.eml")
    assert res_human.is_ai_generated is False

    res_mkt = pipe.analyze_eml_file(DEMO_EML_DIR / "4_human_marketing_legit.eml")
    assert res_mkt.is_ai_generated is False

    res_partial = pipe.analyze_eml_file(DEMO_EML_DIR / "2_ai_partial_rewritten.eml")
    assert len(res_partial.fragments) >= 3
    assert any(f.label == "AI-Generated" for f in res_partial.fragments)
    assert any(f.label == "Human-Written" for f in res_partial.fragments)


def test_fastapi_endpoints() -> None:
    """Проверка FastAPI эндпоинтов: /api/health, /api/analyze/eml, /api/analyze/text, /api/analyze/html."""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["models_loaded"] is True

    r_text = client.post(
        "/api/analyze/text",
        json={
            "subject": "Оптимизация процессов",
            "text": "В современном мире цифровых технологий важно оптимизировать процессы. Кроме того, наш комплексный подход гарантирует результат.",
        },
    )
    assert r_text.status_code == 200
    body = r_text.json()
    assert "ai_index" in body and "fragments" in body and "explanation_ru" in body

    r_html = client.post(
        "/api/analyze/html",
        json={
            "html": '<!DOCTYPE html><html><body><!-- Header Section --><div class="email-container"><a class="cta-button">OK</a></div></body></html>'
        },
    )
    assert r_html.status_code == 200
    assert r_html.json()["present"] is True

    sample_eml = (DEMO_EML_DIR / "1_ai_full_with_html_and_image.eml").read_bytes()
    r_eml = client.post(
        "/api/analyze/eml",
        files={"file": ("1_ai_full_with_html_and_image.eml", sample_eml, "message/rfc822")},
    )
    assert r_eml.status_code == 200
    eml_json = r_eml.json()
    assert eml_json["file_id"] == "1_ai_full_with_html_and_image.eml"
    assert eml_json["is_ai_generated"] is True


def test_real_chat_ai_and_human_generalization() -> None:
    """Проверка обобщения на реальный текст из чата LLM и живой текст человека."""
    pipe = MailGuardPipeline.load()

    ai_chat_text = (
        "Проект полностью собран, обучен и протестирован. "
        "Основные компоненты включают автоматизированный парсер писем, извлечение признаков "
        "и три специализированные модели классификации. "
        "При этом модульная архитектура обеспечивает воспроизводимость экспериментов и "
        "формирование детализированного объяснения на русском языке."
    )
    res_ai = pipe.analyze_text(ai_chat_text)
    assert res_ai.ai_index >= 0.65, f"Expected AI >= 0.65, got {res_ai.ai_index}"
    assert any(f.label == "AI-Generated" for f in res_ai.fragments)
    assert any(len(f.word_highlights) > 0 for f in res_ai.fragments)

    human_chat_text = (
        "Блин, это выглядит очень странно. Мне кажется много лишних вкладок, "
        "сделай попроще и по делу. Короче, я скопировал текст и оно показало не то, "
        "давай поправим, чтобы нормально выделяло где ИИ а где человек."
    )
    res_human = pipe.analyze_text(human_chat_text)
    assert res_human.ai_index <= 0.40, f"Expected Human <= 0.40, got {res_human.ai_index}"
