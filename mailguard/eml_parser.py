"""L1: Модуль разбора писем EML (RFC 5322, MIME), предобработки, выделения зон и фрагментов."""

from __future__ import annotations

import email
import re
import unicodedata
from dataclasses import dataclass, field
from email import policy
from email.header import decode_header
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

# Невидимые / zero-width символы, которые могут использоваться для маскировки ИИ-текста
INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")

# Пары кириллица <-> латиница для обнаружения гомоглифов
CYRILLIC_RANGE = re.compile(r"[А-Яа-яЁё]")
LATIN_RANGE = re.compile(r"[A-Za-z]")
MIXED_SCRIPT_WORD_RE = re.compile(
    r"\b(?=[А-Яа-яЁёA-Za-z]*[А-Яа-яЁё])(?=[А-Яа-яЁёA-Za-z]*[A-Za-z])[А-Яа-яЁёA-Za-z]{3,}\b"
)

ZONE_LABELS_RU = {
    "subject": "Тема письма",
    "greeting": "Приветствие",
    "body": "Основной текст",
    "closing": "Заключение",
    "signature": "Подпись",
}

GREETING_RE = re.compile(
    r"^\s*(добрый\s+(день|вечер|утро)|здравствуйте|привет(ствую)?|уважаем\w+|коллеги|"
    r"dear\s+\w+|hello|hi\s+\w+|good\s+(morning|afternoon|evening)|greetings|hey\b)",
    re.IGNORECASE,
)

CLOSING_RE = re.compile(
    r"(с\s+уважением|всего\s+доброго|хорошего\s+дня|до\s+связи|благодарю\s+за\s+внимание|"
    r"заранее\s+спасибо|надеюсь\s+на\s+дальнейшее|буду\s+рад\w*|жду\s+обратной\s+связи|"
    r"best\s+regards|kind\s+regards|sincerely|warm\s+regards|looking\s+forward|"
    r"thank\s+you\s+for\s+your\s+time|cheers|yours\s+truly|regards,)",
    re.IGNORECASE,
)

SIGNATURE_RE = re.compile(
    r"(^--\s*$|тел\.|телефон|phone:|mob:|email:|e-mail:|https?://|отдел\s+\w+|менеджер|"
    r"директор|специалист|команда\s+\w+|sent\s+from\s+my|ceo|cto|manager|team\b)",
    re.IGNORECASE,
)


@dataclass
class ExtractedImage:
    filename: str
    content_type: str
    data: bytes
    is_inline: bool = False
    content_id: Optional[str] = None


@dataclass
class TextSpan:
    zone: str
    text: str
    char_start: int
    char_end: int


@dataclass
class ParsedEmail:
    file_id: str
    subject: str = ""
    sender: str = ""
    recipient: str = ""
    date: str = ""
    headers: Dict[str, str] = field(default_factory=dict)
    text_plain: str = ""
    html_raw: str = ""
    text_clean: str = ""
    language: str = "ru"
    images: List[ExtractedImage] = field(default_factory=list)
    zones: Dict[str, TextSpan] = field(default_factory=dict)
    fragments: List[TextSpan] = field(default_factory=list)
    masking_signals: List[str] = field(default_factory=list)
    invisible_char_count: int = 0
    mixed_script_words: int = 0
    parse_warnings: List[str] = field(default_factory=list)


def _decode_mime_header(raw_val: Optional[str]) -> str:
    if not raw_val:
        return ""
    try:
        parts = decode_header(str(raw_val))
        decoded = []
        for chunk, enc in parts:
            if isinstance(chunk, bytes):
                for codec in [enc, "utf-8", "cp1251", "koi8-r", "latin-1"]:
                    if not codec:
                        continue
                    try:
                        decoded.append(chunk.decode(codec, errors="replace"))
                        break
                    except LookupError:
                        continue
            else:
                decoded.append(str(chunk))
        return "".join(decoded).strip()
    except Exception:
        return str(raw_val).strip()


def _decode_payload_bytes(payload: bytes, charset: Optional[str]) -> str:
    candidates = [charset, "utf-8", "cp1251", "koi8-r", "iso-8859-1", "latin-1"]
    for enc in candidates:
        if not enc:
            continue
        try:
            return payload.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return payload.decode("utf-8", errors="replace")


def html_to_text(html_str: str) -> str:
    """Извлекает чистый читаемый текст из HTML, удаляя скрипты и стили."""
    if not html_str:
        return ""
    soup = BeautifulSoup(html_str, "lxml")
    for tag in soup(["script", "style", "head", "title", "meta", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def detect_language(text: str) -> str:
    cyr = len(CYRILLIC_RANGE.findall(text))
    lat = len(LATIN_RANGE.findall(text))
    if cyr == 0 and lat == 0:
        return "unknown"
    return "ru" if cyr >= lat * 0.4 else "en"


def preprocess_text(raw_text: str) -> Tuple[str, int, int, List[str]]:
    """Предобработка текста: обнаружение маскировки, удаление невидимых символов, нормализация."""
    masking_signals: List[str] = []
    invisible_matches = INVISIBLE_CHARS_RE.findall(raw_text)
    inv_count = len(invisible_matches)
    if inv_count > 0:
        masking_signals.append(f"Обнаружены невидимые/zero-width символы ({inv_count} шт.)")

    cleaned = INVISIBLE_CHARS_RE.sub("", raw_text)
    mixed_words = MIXED_SCRIPT_WORD_RE.findall(cleaned)
    mixed_count = len(mixed_words)
    if mixed_count > 0:
        masking_signals.append(
            f"Обнаружена подмена символов (гомоглифы кириллица/латиница в {mixed_count} словах)"
        )

    # Нормализация переводов строк и лишних пробелов с сохранением структуры абзацев
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()
    return cleaned, inv_count, mixed_count, masking_signals


def segment_zones_and_fragments(
    subject: str, body_text: str
) -> Tuple[str, Dict[str, TextSpan], List[TextSpan]]:
    """
    Строит единый канонический текст письма, размечает зоны (subject, greeting, body, closing, signature)
    и разбивает его на предложения/фрагменты с точными символьными границами [char_start, char_end].
    """
    parts: List[str] = []
    zones: Dict[str, TextSpan] = {}

    full_text = ""
    cursor = 0

    if subject.strip():
        subj_clean = subject.strip()
        zones["subject"] = TextSpan(
            zone="subject",
            text=subj_clean,
            char_start=0,
            char_end=len(subj_clean),
        )
        full_text = subj_clean + "\n\n"
        cursor = len(full_text)

    body_clean = body_text.strip()
    if body_clean:
        body_start_offset = cursor
        full_text += body_clean

        # Разбиваем тело на строки/абзацы с сохранением точных смещений
        line_spans: List[Tuple[str, int, int]] = []
        for match in re.finditer(r"[^\n]+", body_clean):
            s = match.group(0).strip()
            if not s:
                continue
            # Точная позиция с учётом strip
            lead = len(match.group(0)) - len(match.group(0).lstrip())
            start = body_start_offset + match.start() + lead
            end = start + len(s)
            line_spans.append((s, start, end))

        if line_spans:
            greeting_idx: Optional[int] = None
            closing_idx: Optional[int] = None
            sig_start_idx: Optional[int] = None

            # Проверяем первую строку на приветствие
            first_line = line_spans[0][0]
            if len(first_line) <= 120 and GREETING_RE.search(first_line):
                greeting_idx = 0

            # Ищем заключение и подпись с конца
            for idx in range(len(line_spans) - 1, max(-1, len(line_spans) - 6), -1):
                ln = line_spans[idx][0]
                if closing_idx is None and len(ln) <= 160 and CLOSING_RE.search(ln):
                    closing_idx = idx
                    if idx + 1 < len(line_spans):
                        sig_start_idx = idx + 1
                    break
                if sig_start_idx is None and len(ln) <= 120 and SIGNATURE_RE.search(ln):
                    sig_start_idx = idx

            # Собираем зоны с символьными границами
            if greeting_idx is not None:
                t, st, en = line_spans[greeting_idx]
                zones["greeting"] = TextSpan(zone="greeting", text=t, char_start=st, char_end=en)

            body_first = (greeting_idx + 1) if greeting_idx is not None else 0
            body_last = len(line_spans) - 1
            if closing_idx is not None and closing_idx >= body_first:
                body_last = closing_idx - 1
            elif sig_start_idx is not None and sig_start_idx >= body_first:
                body_last = sig_start_idx - 1

            if body_first <= body_last:
                b_start = line_spans[body_first][1]
                b_end = line_spans[body_last][2]
                zones["body"] = TextSpan(
                    zone="body",
                    text=full_text[b_start:b_end],
                    char_start=b_start,
                    char_end=b_end,
                )

            if closing_idx is not None:
                t, st, en = line_spans[closing_idx]
                zones["closing"] = TextSpan(zone="closing", text=t, char_start=st, char_end=en)

            if sig_start_idx is not None and sig_start_idx < len(line_spans):
                s_start = line_spans[sig_start_idx][1]
                s_end = line_spans[-1][2]
                zones["signature"] = TextSpan(
                    zone="signature",
                    text=full_text[s_start:s_end],
                    char_start=s_start,
                    char_end=s_end,
                )

    # Разбиение каждой зоны на предложения/фрагменты с точными символьными индексами
    # Не разрываем нумерованные списки ("1. Текст", "2. Текст") и отбрасываем пустую пунктуацию
    fragments: List[TextSpan] = []
    sent_splitter = re.compile(r"(?<!\b\d)(?<!\b\d\d)(?<=[.!?…])\s+|\n+")
    has_word_re = re.compile(r"[A-Za-zА-Яа-яЁё0-9]")

    zone_order = ["subject", "greeting", "body", "closing", "signature"]
    for zname in zone_order:
        zspan = zones.get(zname)
        if not zspan or not zspan.text.strip():
            continue
        if zname in ("subject", "greeting", "signature"):
            if has_word_re.search(zspan.text):
                fragments.append(
                    TextSpan(
                        zone=zname,
                        text=zspan.text,
                        char_start=zspan.char_start,
                        char_end=zspan.char_end,
                    )
                )
            continue

        # Разбиваем body / closing на предложения
        pos = 0
        ztext = zspan.text
        for m in sent_splitter.finditer(ztext):
            chunk = ztext[pos : m.start()]
            if chunk.strip() and has_word_re.search(chunk):
                lead = len(chunk) - len(chunk.lstrip())
                stripped = chunk.strip()
                c_start = zspan.char_start + pos + lead
                c_end = c_start + len(stripped)
                fragments.append(
                    TextSpan(zone=zname, text=stripped, char_start=c_start, char_end=c_end)
                )
            pos = m.end()
        tail = ztext[pos:]
        if tail.strip() and has_word_re.search(tail):
            lead = len(tail) - len(tail.lstrip())
            stripped = tail.strip()
            c_start = zspan.char_start + pos + lead
            c_end = c_start + len(stripped)
            fragments.append(
                TextSpan(zone=zname, text=stripped, char_start=c_start, char_end=c_end)
            )

    return full_text, zones, fragments


def parse_eml_bytes(raw_bytes: bytes, file_id: str = "uploaded.eml") -> ParsedEmail:
    """Разбирает байты EML-файла в структурированный объект ParsedEmail."""
    parsed = ParsedEmail(file_id=file_id)

    try:
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    except Exception as exc:
        parsed.parse_warnings.append(f"Ошибка разбора MIME: {exc}")
        fallback_text = _decode_payload_bytes(raw_bytes, "utf-8")
        cleaned, inv_c, mix_c, mask = preprocess_text(fallback_text)
        parsed.text_plain = cleaned
        full_text, zones, frags = segment_zones_and_fragments("", cleaned)
        parsed.text_clean = full_text
        parsed.zones = zones
        parsed.fragments = frags
        parsed.invisible_char_count = inv_c
        parsed.mixed_script_words = mix_c
        parsed.masking_signals = mask
        parsed.language = detect_language(full_text)
        return parsed

    parsed.subject = _decode_mime_header(msg.get("Subject"))
    parsed.sender = _decode_mime_header(msg.get("From"))
    parsed.recipient = _decode_mime_header(msg.get("To"))
    parsed.date = _decode_mime_header(msg.get("Date"))

    for k in msg.keys():
        try:
            parsed.headers[k.lower()] = _decode_mime_header(msg.get(k))
        except Exception:
            continue

    plain_parts: List[str] = []
    html_parts: List[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            ctype = (part.get_content_type() or "").lower()
            disp = (part.get_content_disposition() or "").lower()
            filename = _decode_mime_header(part.get_filename()) if part.get_filename() else ""

            try:
                payload = part.get_payload(decode=True)
            except Exception as exc:
                parsed.parse_warnings.append(f"Не удалось декодировать часть {ctype}: {exc}")
                continue

            if payload is None:
                continue

            if ctype.startswith("image/"):
                cid = part.get("Content-ID")
                is_inline = disp == "inline" or bool(cid)
                img_name = filename or f"image_{len(parsed.images) + 1}.{ctype.split('/')[-1]}"
                parsed.images.append(
                    ExtractedImage(
                        filename=img_name,
                        content_type=ctype,
                        data=payload,
                        is_inline=is_inline,
                        content_id=cid.strip("<>") if cid else None,
                    )
                )
            elif ctype == "text/plain" and disp != "attachment":
                plain_parts.append(_decode_payload_bytes(payload, part.get_content_charset()))
            elif ctype == "text/html" and disp != "attachment":
                html_parts.append(_decode_payload_bytes(payload, part.get_content_charset()))
    else:
        ctype = (msg.get_content_type() or "text/plain").lower()
        try:
            payload = msg.get_payload(decode=True)
        except Exception as exc:
            payload = None
            parsed.parse_warnings.append(f"Ошибка декодирования тела: {exc}")
        if payload:
            decoded = _decode_payload_bytes(payload, msg.get_content_charset())
            if ctype == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)

    parsed.text_plain = "\n".join(p.strip() for p in plain_parts if p.strip())
    parsed.html_raw = "\n".join(h.strip() for h in html_parts if h.strip())

    raw_body = parsed.text_plain
    if not raw_body and parsed.html_raw:
        raw_body = html_to_text(parsed.html_raw)
    elif not raw_body:
        parsed.parse_warnings.append("Письмо не содержит текстовой части")

    subj_clean, s_inv, s_mix, s_mask = preprocess_text(parsed.subject)
    body_clean, b_inv, b_mix, b_mask = preprocess_text(raw_body)

    parsed.subject = subj_clean
    parsed.invisible_char_count = s_inv + b_inv
    parsed.mixed_script_words = s_mix + b_mix
    parsed.masking_signals = list(dict.fromkeys(s_mask + b_mask))

    full_text, zones, frags = segment_zones_and_fragments(subj_clean, body_clean)
    parsed.text_clean = full_text
    parsed.zones = zones
    parsed.fragments = frags
    parsed.language = detect_language(full_text)
    return parsed


def parse_eml_file(path: Path) -> ParsedEmail:
    """Читает и разбирает EML-файл с диска."""
    raw = path.read_bytes()
    return parse_eml_bytes(raw, file_id=path.name)


def parse_raw_text(text: str, subject: str = "", file_id: str = "text_input") -> ParsedEmail:
    """Создаёт ParsedEmail напрямую из текста (для веб-интерфейса / API)."""
    parsed = ParsedEmail(file_id=file_id)
    subj_clean, s_inv, s_mix, s_mask = preprocess_text(subject)
    body_clean, b_inv, b_mix, b_mask = preprocess_text(text)
    parsed.subject = subj_clean
    parsed.text_plain = body_clean
    parsed.invisible_char_count = s_inv + b_inv
    parsed.mixed_script_words = s_mix + b_mix
    parsed.masking_signals = list(dict.fromkeys(s_mask + b_mask))
    full_text, zones, frags = segment_zones_and_fragments(subj_clean, body_clean)
    parsed.text_clean = full_text
    parsed.zones = zones
    parsed.fragments = frags
    parsed.language = detect_language(full_text)
    return parsed
