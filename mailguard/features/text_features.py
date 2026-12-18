"""Извлечение инвариантных к длине стилометрических, морфологических и маскировочных признаков текста (RU + EN)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

# Универсальные ИИ-маркеры и дискурсивные связки (RU + EN)
AI_PHRASES_RU = [
    "надеюсь, это письмо застало вас",
    "надеюсь, у вас всё хорошо",
    "в современном мире",
    "в заключение",
    "подводя итог",
    "таким образом",
    "кроме того",
    "более того",
    "стоит отметить",
    "важно подчеркнуть",
    "необходимо отметить",
    "следует отметить",
    "в частности",
    "при этом",
    "в свою очередь",
    "в рамках",
    "на основе",
    "в результате",
    "позволяет",
    "обеспечивает",
    "представляет собой",
    "включает в себя",
    "поддерживает",
    "реализовано",
    "реализован",
    "выполнено",
    "комплексный подход",
    "эффективное решение",
    "взаимовыгодное сотрудничество",
    "ключевым аспектом",
    "ключевые",
    "основные",
    "следующие",
    "индивидуальный подход",
    "высочайший уровень",
    "рады сообщить",
    "благодарим за внимание",
    "благодарим за понимание",
    "не стесняйтесь обращаться",
    "будем рады ответить",
    "в кратчайшие сроки",
    "повысить эффективность",
    "оптимизировать процессы",
    "гарантируем высокое качество",
    "автоматизированн",
    "интеграц",
    "аналитическ",
    "структурирован",
    "воспроизводим",
    "классификац",
    "рекомендац",
    "дискурсивн",
    "формальн",
    "типографик",
    "вероятност",
    "архитектур",
    "конфигурац",
]

AI_PHRASES_EN = [
    "i hope this email finds you well",
    "i hope this message finds you well",
    "in conclusion",
    "furthermore",
    "moreover",
    "additionally",
    "it is important to note",
    "it is worth noting",
    "comprehensive",
    "leverage",
    "delve into",
    "streamline",
    "seamless",
    "please do not hesitate",
    "should you have any questions",
    "thank you for your time",
    "looking forward to hearing from you",
    "mutually beneficial",
    "cutting-edge",
    "tailored to",
    "unlock the full potential",
    "elevate your",
    "key features",
    "in summary",
    "specifically",
    "consequently",
    "effectively",
    "significantly",
    "ensure that",
]

HUMAN_CASUAL_MARKERS = [
    "ок", "окей", "спс", "плиз", "плз", "норм", "нормик", "кстати", "короче", "короч", "ладно",
    "сори", "извини", "скинь", "глянь", "посмотри", "созвонимся", "напиши", "привет", "хз",
    "вроде", "прям", "ага", "угу", "лол", "блин", "честно говоря", "если что", "в общем",
    "пока", "типо", "типа", "неоч", "ваще", "щас", "прост", "препод", "ребята", "фигня",
    "фиг", "инфа", "инет", "чё", "че", "чет", "чёто", "ну", "вот", "тут", "там", "ща",
    "давай", "слушай", "смотри", "кажется", "забыл", "успел", "зато", "реально", "вообще",
    "попроще", "газявы", "газяву", "газява", "хрумками", "хрумки", "вайба", "вайб", "вайбе",
    "кайф", "кайфа", "чисто", "имба", "кринж", "чел", "чувак", "жиза", "рофл", "топчик",
    "прикол", "вкусняшки", "прикинь", "залип",
    "hey", "thanks", "thx", "btw", "asap", "fyi", "gonna", "wanna", "kinda", "lol", "nope",
    "sorry", "quick question", "can u", "pls", "lmk", "ping me", "cheers", "honestly", "yeah",
]

# Типичные человеческие небрежности пунктуации/регистра (LLM почти никогда так не ошибается)
MISSING_COMMA_RU_RE = re.compile(
    r"[а-яё]{3,}\s+(?:что|чтобы|который|которая|которое|которые|потому\s+что|когда|если)\b",
    re.IGNORECASE,
)
MID_SENT_RANDOM_CAP_RE = re.compile(r"(?<=[а-яё]\s)[А-ЯЁ][а-яё]{3,}(?=$|[\s.,!?])")

# Книжно-формальные суффиксы (очень частотны в LLM-текстах)
FORMAL_SUFFIX_RE = re.compile(
    r"\b\w+(?:ение|ения|ений|ание|ания|ость|ости|остью|ация|ации|иция|ство|ства|еский|ический|ивные|ивный|tion|ment|ness|ity|ive|ally)\b",
    re.IGNORECASE,
)

# Пассивные, возвратные и причастные конструкции (характерны для LLM-описаний: выделяются, признанные, подсвечиваются, обеспечивается)
PASSIVE_PARTICIPLE_RE = re.compile(
    r"\b\w+(?:ается|яется|аются|яются|ится|ятся|уется|уются|нн(?:ый|ая|ое|ые|ых|ым)|аем(?:ый|ая|ое|ые)|им(?:ый|ая|ое|ые))\b",
    re.IGNORECASE,
)

PAREN_RE = re.compile(r"\([^()]{3,120}\)")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
BULLET_RE = re.compile(r"(?m)^\s*(?:[-•*–—]|\d+[.)])\s+")
HEADER_COLON_RE = re.compile(r"(?m)^\s*(?:\*\*|#{1,4}\s*)?[А-ЯA-Z][^.!?\n]{2,60}:\s*")

# Только инвариантные к длине и реально содержательные признаки (без смещения по длине/цифрам/аббревиатурам)
TEXT_FEATURE_NAMES = [
    "avg_word_len",
    "std_word_len",
    "type_token_ratio",
    "avg_sent_len",
    "sent_len_burstiness",
    "ai_phrase_density",
    "casual_marker_density",
    "formal_suffix_ratio",
    "passive_participle_ratio",
    "parenthetical_ratio",
    "em_dash_ratio",
    "bullet_line_ratio",
    "colon_header_ratio",
    "punctuation_cleanliness",
    "comma_per_word",
    "exclam_ratio",
    "question_ratio",
    "colon_semicolon_ratio",
    "masking_signal_score",
]

TEXT_FEATURE_LABELS_RU: Dict[str, str] = {
    "avg_word_len": "Средняя длина слова (книжная vs разговорная лексика)",
    "std_word_len": "Разброс длины слов",
    "type_token_ratio": "Лексическое разнообразие (TTR)",
    "avg_sent_len": "Средняя длина предложения",
    "sent_len_burstiness": "Вариативность длин предложений (burstiness)",
    "ai_phrase_density": "Плотность шаблонных ИИ-оборотов и дискурсивных связок",
    "casual_marker_density": "Разговорные / живые человеческие маркеры",
    "formal_suffix_ratio": "Доля книжно-формальной лексики (-ение/-ость/-ация)",
    "passive_participle_ratio": "Пассивные и причастные конструкции (выделяются, обеспечивается, признанные)",
    "parenthetical_ratio": "Пояснительные вставки в скобках (...)",
    "em_dash_ratio": "Типографское длинное тире (—) и кавычки-ёлочки («»)",
    "bullet_line_ratio": "Доля маркированных / нумерованных списков",
    "colon_header_ratio": "Структурированные заголовки с двоеточием",
    "punctuation_cleanliness": "Безупречность капитализации и пунктуации",
    "comma_per_word": "Плотность запятых (сложноподчинённые конструкции)",
    "exclam_ratio": "Эмоциональность (восклицательные знаки)",
    "question_ratio": "Доля вопросительных предложений",
    "colon_semicolon_ratio": "Частота двоеточий и точек с запятой",
    "masking_signal_score": "Признаки маскировки (невидимые символы / гомоглифы)",
}


def _count_phrases(text_lower: str, phrases: List[str]) -> int:
    total = 0
    for ph in phrases:
        if ph in text_lower:
            total += text_lower.count(ph)
    return total


def find_word_level_highlights(text: str) -> List[Dict[str, object]]:
    """Находит конкретные слова и обороты ИИ ('ai') и человека ('human') с точными позициями."""
    hits: List[Dict[str, object]] = []
    lower = text.lower()

    for ph in AI_PHRASES_RU + AI_PHRASES_EN:
        start = 0
        while True:
            idx = lower.find(ph, start)
            if idx == -1:
                break
            hits.append({"start": idx, "end": idx + len(ph), "type": "ai", "reason": "ИИ-оборот"})
            start = idx + len(ph)

    for m in FORMAL_SUFFIX_RE.finditer(text):
        if len(m.group(0)) >= 8:
            hits.append({"start": m.start(), "end": m.end(), "type": "ai", "reason": "формальная лексика"})

    for m in PASSIVE_PARTICIPLE_RE.finditer(text):
        if len(m.group(0)) >= 7:
            hits.append({"start": m.start(), "end": m.end(), "type": "ai", "reason": "пассивная/причастная форма"})

    for m in re.finditer(r"[—«»]", text):
        hits.append({"start": m.start(), "end": m.end(), "type": "ai", "reason": "типографика ИИ"})

    for marker in HUMAN_CASUAL_MARKERS:
        pat = re.compile(r"\b" + re.escape(marker) + r"\b", re.IGNORECASE)
        for m in pat.finditer(text):
            hits.append({"start": m.start(), "end": m.end(), "type": "human", "reason": "разговорная лексика"})

    hits.sort(key=lambda x: (int(x["start"]), -(int(x["end"]) - int(x["start"]))))
    merged: List[Dict[str, object]] = []
    last_end = -1
    for h in hits:
        if int(h["start"]) >= last_end:
            merged.append(h)
            last_end = int(h["end"])
    return merged


def extract_text_features(
    text: str,
    invisible_chars: int = 0,
    mixed_script_words: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Извлекает 19 инвариантных к длине стилометрических признаков текста."""
    text = text or ""
    text_lower = text.lower()
    words = WORD_RE.findall(text_lower)
    word_count = len(words)

    if word_count == 0:
        zeros = {k: 0.0 for k in TEXT_FEATURE_NAMES}
        return np.zeros(len(TEXT_FEATURE_NAMES), dtype=np.float32), zeros

    word_lens = [len(w) for w in words]
    avg_word_len = float(np.mean(word_lens))
    std_word_len = float(np.std(word_lens))

    word_counts = Counter(words)
    ttr = len(word_counts) / word_count

    sentences = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    sent_count = max(1, len(sentences))
    sent_word_lens = [max(1, len(WORD_RE.findall(s))) for s in sentences]
    avg_sent_len = float(np.mean(sent_word_lens))
    std_sent_len = float(np.std(sent_word_lens))
    sent_len_burstiness = std_sent_len / (avg_sent_len + 1e-5)

    ai_hits = _count_phrases(text_lower, AI_PHRASES_RU) + _count_phrases(text_lower, AI_PHRASES_EN)
    ai_phrase_density = ai_hits / max(1.0, word_count / 15.0)

    casual_hits = 0
    word_set = set(words)
    for m in HUMAN_CASUAL_MARKERS:
        if " " in m:
            if m in text_lower:
                casual_hits += 1
        elif m in word_set:
            casual_hits += word_counts[m]
    casual_marker_density = casual_hits / max(1.0, word_count / 15.0)

    formal_suffix_ratio = len(FORMAL_SUFFIX_RE.findall(text_lower)) / word_count
    passive_participle_ratio = len(PASSIVE_PARTICIPLE_RE.findall(text_lower)) / word_count
    parenthetical_ratio = len(PAREN_RE.findall(text)) / sent_count

    em_dash_count = text.count("—") + text.count("«") + text.count("»")
    em_dash_ratio = em_dash_count / sent_count

    lines = [ln for ln in text.splitlines() if ln.strip()]
    bullet_line_ratio = len(BULLET_RE.findall(text)) / max(1, len(lines))
    colon_header_ratio = len(HEADER_COLON_RE.findall(text)) / max(1, len(lines))

    clean_sents = 0
    for s in sentences:
        s_strip = re.sub(r"^[\s\-•*–—\d.)#`]+", "", s).strip()
        if not s_strip:
            continue
        if s_strip[0].isupper() and s_strip[-1] in ".!?:;)":
            clean_sents += 1
    punctuation_cleanliness = clean_sents / sent_count

    comma_per_word = text.count(",") / word_count
    exclam_ratio = text.count("!") / sent_count
    question_ratio = text.count("?") / sent_count
    colon_semicolon_ratio = (text.count(":") + text.count(";")) / sent_count
    masking_signal_score = min(1.0, (invisible_chars * 0.25) + (mixed_script_words * 0.35))

    feat_dict = {
        "avg_word_len": avg_word_len,
        "std_word_len": std_word_len,
        "type_token_ratio": ttr,
        "avg_sent_len": avg_sent_len,
        "sent_len_burstiness": sent_len_burstiness,
        "ai_phrase_density": ai_phrase_density,
        "casual_marker_density": casual_marker_density,
        "formal_suffix_ratio": formal_suffix_ratio,
        "passive_participle_ratio": passive_participle_ratio,
        "parenthetical_ratio": parenthetical_ratio,
        "em_dash_ratio": em_dash_ratio,
        "bullet_line_ratio": bullet_line_ratio,
        "colon_header_ratio": colon_header_ratio,
        "punctuation_cleanliness": punctuation_cleanliness,
        "comma_per_word": comma_per_word,
        "exclam_ratio": exclam_ratio,
        "question_ratio": question_ratio,
        "colon_semicolon_ratio": colon_semicolon_ratio,
        "masking_signal_score": masking_signal_score,
    }
    vec = np.array([feat_dict[k] for k in TEXT_FEATURE_NAMES], dtype=np.float32)
    return vec, feat_dict


def extract_fragment_features(fragment_text: str) -> Tuple[np.ndarray, Dict[str, float]]:
    """Извлекает вектор признаков для одного фрагмента/предложения."""
    return extract_text_features(fragment_text, invisible_chars=0, mixed_script_words=0)
