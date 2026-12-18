"""Дополнительные признаки английского текста для отдельного классификатора."""

import re

from mailguard.features.text_features import extract_text_features


def english_features(text: str) -> list[float]:
    # RoFT хранит границы предложений в служебном поле внутри строки.
    # Не даём классификатору использовать его как признак авторства.
    text = text.replace("_SEP_", "\n").strip()
    # Конец отрывка в корпусе мог обрезать составитель. Выравниваем
    # пунктуацию на правой границе и не передаём длину отрывка в деревья.
    text = text.rstrip(".!?… ") + "."
    values = extract_text_features(text)[0].tolist()
    words = re.findall(r"[a-z']+", text.lower())
    # Повтор фразы информативнее повтора отдельного артикля.
    for n in (2, 3, 4):
        grams = list(zip(*(words[i:] for i in range(n))))
        values.append((len(grams) - len(set(grams))) / max(1, len(grams)))
    for pattern in (r"\d", r"[A-Z]", r"\b[A-Z]{2,}\b", r"\n", r"['’]", r"[;:]", r'["“”]', r"\."):
        values.append(len(re.findall(pattern, text)) / max(1, len(text)))
    return values
