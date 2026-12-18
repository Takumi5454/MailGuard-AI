"""L1: Генератор, дедупликатор и валидатор размеченного датасета EML (RU + EN, HTML, изображения)."""

from __future__ import annotations

import csv
import io
import json
import random
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, PngImagePlugin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from mailguard.config import settings
from mailguard.eml_parser import parse_eml_bytes

# --- Пулы текстов (RU + EN) для богатой, разнообразной генерации ---

RU_HUMAN_SUBJECTS = [
    "По поводу завтрашнего созвона",
    "Отчёт за квартал — глянь правки",
    "Скидываю макеты по проекту",
    "Вопрос по доступу к серверу",
    "Re: Встреча в пятницу",
    "Небольшая задержка с поставкой",
    "Договор с подрядчиком, проверь плз",
    "Кто сегодня забирает документы?",
    "Баг в личном кабинете на проде",
    "Итоги планёрки 14.12",
]

RU_AI_SUBJECTS = [
    "Стратегическое предложение о взаимовыгодном сотрудничестве",
    "Оптимизация бизнес-процессов: комплексное решение для вашей компании",
    "Важное обновление: повышение эффективности корпоративной коммуникации",
    "Персонализированное предложение по внедрению инновационных технологий",
    "Итоговый аналитический отчёт и ключевые рекомендации по проекту",
    "Приглашение к обсуждению перспективного партнёрства",
    "Автоматизация рабочих процессов: выведите бизнес на новый уровень",
    "Информационное уведомление о модернизации инфраструктуры",
]

RU_MARKETING_SUBJECTS = [
    "Скидки до 40% только до воскресенья — успейте забрать!",
    "Новая коллекция зима 2026 уже в каталоге",
    "Дайджест недели: 5 главных новостей индустрии",
    "Ваш персональный промокод на бесплатную доставку",
    "Вебинар в четверг в 19:00: регистрируйтесь сейчас",
    "Сезонная распродажа техники и аксессуаров",
]

RU_HUMAN_GREETINGS = [
    "Привет!",
    "Коллеги, добрый день,",
    "Андрей, привет,",
    "Добрый день!",
    "Привет, Лена!",
    "Здравствуй, Максим,",
]

RU_AI_GREETINGS = [
    "Уважаемый партнёр, надеюсь, это письмо застало вас в добром здравии!",
    "Здравствуйте! Надеюсь, у вас всё хорошо и рабочая неделя проходит продуктивно.",
    "Уважаемые коллеги, рад обратиться к вам с важным предложением.",
    "Добрый день! Надеюсь, это письмо застало вас в отличном настроении.",
]

RU_HUMAN_SENTENCES = [
    "Глянь, пожалуйста, файл во вложении - я там поправил цифры в третьей таблице, вроде теперь всё сходится.",
    "Вчера не успел докинуть графики, потому что база отвалилась в 6 вечера, но сегодня с утра всё перезапустили.",
    "Если будут замечания по срокам, напиши мне в телегу или просто ответь тут, поправим на ходу.",
    "Кстати, бухгалтерия просила закрывающие акты до среды, иначе оплата уедет на следующую неделю.",
    "На созвоне в 15:00 обсудим два пункта: релиз мобилки и баг с авторизацией.",
    "Сори за задержку с ответом, был на выезде у клиента весь день.",
    "Посмотри, ок ли такой вариант формулировки для договора, мне кажется пункт 4.2 лучше вообще убрать.",
    "Дима сказал, что тестовый стенд поднимется ближе к вечеру, как только админы откроют порт.",
    "В общем, если всё устраивает, давай фиксировать и отдавать в разработку завтра с утра.",
    "Забыл упомянуть: макеты от дизайнера лежат в общей папке, но там ещё нет финального логотипа.",
    "Можешь скинуть контакты менеджера из логистики? Старый номер почему-то не отвечает.",
    "Короче, бюджет немного поехал из-за срочной печати, но в лимит мы вроде укладываемся.",
    "Я проверил логи за последние 3 дня - ошибок почти нет, только пару раз таймаутнул внешний шлюз.",
    "Давай перенесём встречу на час позже, а то я не успеваю доехать с другого конца города.",
    "Спасибо, что оперативно подхватил задачу, очень выручил!",
    "Слушай, я пропустил прошлую встречу, скинь плз коротко о чём договорились",
    "блин, забыл прикрепить скан, щас отправлю отдельным письмом",
    "Короче, препод сказал сделать проще, без лишних наворотов, главное чтобы работало.",
    "Мне кажется, этот вариант вообще неоч, давай переделаем попроще и по делу.",
    "Привет, а ты сегодня в офисе или из дома? Хотел зайти обсудить правки по макету.",
    "Ок, понял тебя, вечером гляну код и отпишусь, если найду какие-то косяки.",
    "Ну вроде всё починили, по крайней мере у меня на ноуте перестало падать при загрузке.",
]

RU_AI_SENTENCES = [
    "В современном мире цифровых технологий крайне важно своевременно оптимизировать ключевые бизнес-процессы (включая аналитику и автоматизацию) для достижения устойчивого преимущества.",
    "Кроме того, наш комплексный подход позволяет не только повысить эффективность взаимодействия внутри команды, но и существенно сократить операционные издержки.",
    "Стоит отметить, что внедрение данного решения обеспечивает высочайший уровень надёжности, масштабируемости и прозрачности на каждом этапе работы.",
    "Более того, мы предлагаем индивидуальный подход — каждая конфигурация адаптируется под уникальные потребности вашей организации.",
    "Таким образом, объединение передовых аналитических инструментов с проверенными практиками гарантирует предсказуемый результат в кратчайшие сроки.",
    "Важно подчеркнуть, что наша команда экспертов готова обеспечить всестороннюю поддержку на всех этапах интеграции и дальнейшего сопровождения.",
    "Ключевым аспектом успешного партнёрства является открытый диалог — взаимное доверие и стремление к достижению общих стратегических целей.",
    "Подводя итог, можно с уверенностью утверждать, что реализация предложенной инициативы откроет перед вашей компанией новые горизонты роста.",
    "Необходимо отметить следующие преимущества предложения: прозрачное ценообразование, гибкая архитектура и гарантированное соблюдение сроков.",
    "Мы будем рады организовать персональную демонстрацию — это позволит вам наглядно оценить весь потенциал «умной» платформы.",
    "Основные возможности системы включают автоматизированный разбор входящих данных (текст, разметка, вложения) и формирование структурированного отчёта.",
    "При этом модульная архитектура обеспечивается за счёт разделения компонентов — это гарантирует воспроизводимость экспериментов и простоту расширения.",
    "В частности, данный алгоритм анализирует статистические закономерности (распределение терминов, синтаксис, типографику) и формирует итоговую оценку.",
    "В результате применения описанной методики достигается оптимальный баланс между точностью классификации и скоростью обработки запросов.",
    "Реализация данного компонента позволяет своевременно выявлять аномалии, снижать уровень ложных срабатываний и повышать качество аналитики.",
    "Красным фоном выделяются фрагменты, признанные ИИ (с указанием вероятности), зелёным — естественные фрагменты, написанные человеком.",
    "Внутри предложений подсвечиваются конкретные слова-маркеры (формальная лексика, дискурсивные связки, типографика) — при наведении отображается причина.",
    "Следует отметить, что представленная конфигурация поддерживает как одиночный режим обработки, так и пакетный анализ каталогов.",
    "- Автоматическая нормализация и предобработка текстовых данных с сохранением исходной структуры документа.",
    "- Формирование детализированного объяснения на русском языке с указанием ключевых факторов принятия решения.",
]

RU_MARKETING_SENTENCES = [
    "Только до 21 декабря действует скидка 35% на весь ассортимент зимней коллекции по промокоду winter35.",
    "Закажите сегодня до 18:00 и курьер доставит посылку бесплатно уже завтра в удобный интервал!",
    "Мы собрали для вас подборку самых популярных товаров месяца по отзывам более 12 000 покупателей.",
    "Подписывайтесь на наш канал, чтобы первыми узнавать о закрытых распродажах и новых поступлениях.",
    "Нажмите на кнопку ниже, чтобы активировать бонусные 500 рублей на следующую покупку в личном кабинете.",
    "Вы получили это письмо, так как подписаны на новости магазина. Отписаться можно в один клик внизу письма.",
]

RU_HUMAN_CLOSINGS = [
    "Спасибо, на связи!\nИгорь",
    "Заранее спс,\nОльга, отдел разработки",
    "До связи!\nДмитрий (тел. +7 913 555-12-34)",
    "Хорошего дня,\nАнна",
]

RU_AI_CLOSINGS = [
    "Благодарим за внимание и будем рады ответить на любые вопросы. Не стесняйтесь обращаться к нам в удобное для вас время.\nС уважением,\nКоманда по развитию бизнеса",
    "В заключение позвольте выразить искреннюю надежду на плодотворное и взаимовыгодное сотрудничество.\nС наилучшими пожеланиями,\nОтдел стратегического партнёрства",
]

EN_HUMAN_SUBJECTS = [
    "Quick question about Friday's deploy",
    "Re: Updated slides for client call",
    "Can you check the staging logs?",
    "Lunch tomorrow + Q4 budget notes",
    "Invoice #4082 — small typo in address",
]

EN_AI_SUBJECTS = [
    "Unlocking Operational Excellence: A Comprehensive Proposal for Your Team",
    "Strategic Partnership Opportunity to Elevate Your Business",
    "Streamlining Your Workflow with Cutting-Edge Solutions",
    "Executive Summary and Key Strategic Recommendations",
]

EN_HUMAN_SENTENCES = [
    "Hey, quick heads-up: I pushed the hotfix to staging, can you give it a quick smoke test before 4pm?",
    "Sorry I missed your call earlier, was stuck in traffic on the way back from the warehouse.",
    "Btw, Sarah mentioned the client wants to move the deadline to Tuesday — not ideal, but doable if we cut scope.",
    "Attached the raw CSV from yesterday's run; ignore row 14, that was a duplicate test entry.",
    "Let me know if Thursday 10:30 works for a 15-min sync, otherwise we can just handle it in Slack.",
    "Thanks a ton for catching that bug in the checkout form before it hit prod!",
    "Honestly, I think option B is way simpler and saves us at least two days of QA.",
]

EN_AI_SENTENCES = [
    "I hope this email finds you well and that your team is having a highly productive week.",
    "Furthermore, leveraging our comprehensive solution enables organizations to seamlessly streamline workflows and elevate overall performance.",
    "It is important to note that our tailored approach addresses the unique challenges of modern enterprises while ensuring measurable ROI.",
    "Moreover, by integrating cutting-edge analytics into your daily operations, you can unlock the full potential of your existing infrastructure.",
    "In conclusion, we are confident that this mutually beneficial partnership will deliver exceptional value in the shortest possible timeframe.",
    "Please do not hesitate to reach out should you have any questions — we are looking forward to hearing from you soon.",
]


def _make_synthetic_image(is_ai: bool, rng: random.Random, np_rng: np.random.Generator) -> Tuple[bytes, str, str]:
    """
    Генерирует реалистичное тестовое изображение:
    - Real (Human): нестандартные фото-размеры, естественные текстуры + высокочастотный шум сенсора,
      реалистичные EXIF-теги фотокамеры (Make, Model, ExposureTime, ISO).
    - AI-Generated: типовые диффузионные размеры (512x512 / 768x768 / 1024x1024), гладкие градиенты
      и низкий шум сенсора (сглаженный 2D FFT), отсутствие EXIF камеры, и в ~55% случаев PNG/C2PA AI-метаданные.
    """
    if is_ai:
        w, h = rng.choice([(512, 512), (768, 768), (512, 768), (768, 512), (256, 256)])
        # Создаём гладкий синтетический градиент + мягкие геометрические фигуры (низкий высокочастотный шум)
        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        rad = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / max(w, h)

        c1 = np_rng.uniform(0.15, 0.95, size=3)
        c2 = np_rng.uniform(0.15, 0.95, size=3)
        wave = 0.5 + 0.5 * np.sin(rad * rng.uniform(4.0, 10.0) + rng.uniform(0, 3.14))
        img_arr = np.zeros((h, w, 3), dtype=np.float32)
        for ch in range(3):
            img_arr[:, :, ch] = c1[ch] * wave + c2[ch] * (1.0 - wave)
        # Очень слабый диффузионный шум
        img_arr += np_rng.normal(0, rng.uniform(0.002, 0.008), size=img_arr.shape)
        img_arr = np.clip(img_arr * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.2)))

        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(2, 5)):
            x0 = rng.randint(0, w // 2)
            y0 = rng.randint(0, h // 2)
            x1 = min(w, x0 + rng.randint(40, w // 2))
            y1 = min(h, y0 + rng.randint(40, h // 2))
            col = tuple(int(v) for v in np_rng.integers(60, 245, size=3))
            draw.ellipse([x0, y0, x1, y1], fill=col)
        img = img.filter(ImageFilter.GaussianBlur(radius=1.4))

        buf = io.BytesIO()
        pnginfo = PngImagePlugin.PngInfo()
        # В части AI-картинок есть явные метаданные/C2PA, в части — очищены (чтобы модель училась на спектре!)
        if rng.random() < 0.55:
            gen_name = rng.choice(["Stable Diffusion XL 1.0", "Midjourney v6", "DALL-E 3", "Flux.1-dev"])
            pnginfo.add_text("Software", gen_name)
            pnginfo.add_text("parameters", f"prompt: corporate banner, steps: 30, generator: {gen_name}")
            if rng.random() < 0.5:
                pnginfo.add_text("c2pa", "trainedAlgorithmicMedia: true")
        img.save(buf, format="PNG", pnginfo=pnginfo)
        return buf.getvalue(), f"ai_banner_{rng.randint(100,999)}.png", "image/png"
    else:
        # Реальное фото: естественные пропорции, текстуры, шум сенсора, EXIF камеры
        w = rng.choice([480, 640, 720, 800])
        h = rng.choice([360, 420, 480, 540, 600])
        base = np_rng.uniform(40, 210, size=(3,))
        img_arr = np.tile(base, (h, w, 1)).astype(np.float32)

        # Реалистичные высокочастотные текстуры + зерно матрицы камеры
        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (x_grid / w) * rng.uniform(-35, 35) + (y_grid / h) * rng.uniform(-35, 35)
        img_arr += grad[:, :, None]
        # Реалистичный сенсорный шум
        img_arr += np_rng.normal(0, rng.uniform(14.0, 26.0), size=img_arr.shape)
        img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr, mode="RGB")

        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(8, 18)):
            x0, y0 = rng.randint(0, w - 20), rng.randint(0, h - 20)
            x1, y1 = min(w, x0 + rng.randint(15, 140)), min(h, y0 + rng.randint(15, 120))
            col = tuple(int(v) for v in np_rng.integers(20, 235, size=3))
            draw.rectangle([x0, y0, x1, y1], outline=col, width=rng.randint(1, 3))
            draw.line([x0, y0, x1, y1], fill=col, width=1)

        buf = io.BytesIO()
        exif = img.getexif()
        if rng.random() < 0.85:
            make, model = rng.choice([
                ("Apple", "iPhone 15 Pro"),
                ("Canon", "Canon EOS R6"),
                ("Sony", "ILCE-7M4"),
                ("Samsung", "SM-S928B"),
                ("Nikon", "NIKON Z6_2"),
            ])
            exif[271] = make        # Make
            exif[272] = model       # Model
            exif[306] = "2026:12:14 14:22:10"  # DateTime
            exif[36867] = "2026:12:14 14:22:10"  # DateTimeOriginal
            exif[34855] = rng.choice([100, 200, 400, 800])  # ISO
        img.save(buf, format="JPEG", quality=rng.randint(78, 92), exif=exif)
        return buf.getvalue(), f"IMG_{rng.randint(1000,9999)}.jpg", "image/jpeg"


def _make_html(category: str, subject: str, body_lines: List[str], rng: random.Random) -> str:
    """Генерирует HTML-часть письма, соответствующую категории (LLM vs реальный клиент vs ESP)."""
    paragraphs_html = "\n".join(f"      <p>{ln}</p>" for ln in body_lines)

    if category == "ai_full":
        accent = rng.choice(["#2563eb", "#4f46e5", "#0f766e", "#1d4ed8"])
        return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <style>
    body {{ font-family: Arial, sans-serif; background-color: #f4f6f9; margin: 0; padding: 20px; }}
    .email-container {{ max-width: 600px; margin: 0 auto; background: #ffffff; border-radius: 8px; overflow: hidden; }}
    .header-banner {{ background-color: {accent}; color: #ffffff; padding: 24px; text-align: center; }}
    .main-content {{ padding: 24px; color: #333333; line-height: 1.6; }}
    .cta-button {{ display: inline-block; background: {accent}; color: #fff; padding: 12px 24px; border-radius: 6px; text-decoration: none; }}
    .footer-text {{ padding: 16px; font-size: 12px; color: #777777; text-align: center; }}
  </style>
</head>
<body>
  <!-- Email Container -->
  <div class="email-container">
    <!-- Header Section -->
    <div class="header-banner">
      <h1>{subject}</h1>
    </div>
    <!-- Main Content -->
    <div class="main-content">
{paragraphs_html}
      <!-- Call to Action -->
      <p><a href="https://example.com/demo" class="cta-button">Узнать подробнее</a></p>
    </div>
    <!-- Footer Section -->
    <div class="footer-text">
      <p>© 2026 Корпоративные решения. Все права защищены.</p>
    </div>
  </div>
</body>
</html>"""

    if category == "human_marketing":
        # Реалистичная табличная вёрстка ESP (Mailchimp/Unisender/SendGrid + MSO + UTM + unsubscribe)
        rows = "".join(
            f'<tr><td style="padding:8px 16px;font-family:Tahoma,sans-serif;font-size:14px;color:#222;">{ln}</td></tr>'
            for ln in body_lines
        )
        return (
            '<html xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office">'
            '<body style="-webkit-text-size-adjust:100%;mso-line-height-rule:exactly;margin:0;padding:0;">'
            '<table width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#efefef"><tr><td align="center">'
            '<table width="600" cellpadding="0" cellspacing="0" border="0" bgcolor="#ffffff">'
            f'<tr><td style="padding:16px;background:#e63946;color:#fff;font-weight:bold;font-size:18px;">{subject}</td></tr>'
            f"{rows}"
            '<tr><td style="padding:16px;"><a href="https://shop.example.ru/sale?utm_source=email&utm_campaign=winter26" '
            'style="background:#e63946;color:#fff;padding:10px 18px;text-decoration:none;">Перейти в каталог</a></td></tr>'
            '<tr><td style="padding:12px;font-size:11px;color:#888;">Отправлено через Unisender. '
            '<a href="https://shop.example.ru/unsubscribe?id=9921">Отписаться от рассылки</a>'
            '<img src="https://track.example.ru/pixel.gif?id=9921" width="1" height="1" alt=""/></td></tr>'
            "</table></td></tr></table></body></html>"
        )

    # human_corporate или ai_partial (HTML как из обычного Gmail / Outlook)
    divs = "".join(f"<div>{ln}</div><div><br></div>" for ln in body_lines)
    return (
        '<html><head><meta http-equiv="Content-Type" content="text/html; charset=utf-8"></head>'
        f'<body style="font-family:Calibri,sans-serif;font-size:11pt;"><div class="gmail_attr">{divs}</div></body></html>'
    )


def _build_eml_bytes(
    subject: str,
    sender: str,
    recipient: str,
    date_str: str,
    plain_text: str,
    html_text: str | None = None,
    image_tuple: Tuple[bytes, str, str] | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg["Date"] = date_str
    msg.set_content(plain_text, charset="utf-8")

    if html_text:
        msg.add_alternative(html_text, subtype="html", charset="utf-8")

    if image_tuple:
        img_bytes, fname, ctype = image_tuple
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(img_bytes, maintype=maintype, subtype=subtype, filename=fname)

    return msg.as_bytes()


def _generate_one_record(
    idx: int,
    category: str,
    lang: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Dict[str, Any]:
    """Генерирует одно письмо с полной разметкой (бинарная метка, зоны, символьные спаны ИИ, HTML, картинка)."""
    is_en = lang == "en"
    sender_names = ["ivan.petrov@company.ru", "olga.s@techcorp.ru", "alex.k@devstudio.io", "info@promo-shop.ru"]
    sender = rng.choice(sender_names)
    recipient = "analyst@soc-lab.ru"
    date_str = f"Thu, {rng.randint(1, 17)} Dec 2026 {rng.randint(9, 19):02d}:{rng.randint(10, 59):02d}:00 +0700"

    ai_sentence_texts: List[str] = []
    ai_zones: List[str] = []

    if category == "human_corporate":
        subject = rng.choice(EN_HUMAN_SUBJECTS if is_en else RU_HUMAN_SUBJECTS) + f" #{idx}"
        greeting = rng.choice(["Hi there,", "Hey team,"] if is_en else RU_HUMAN_GREETINGS)
        pool = EN_HUMAN_SENTENCES if is_en else RU_HUMAN_SENTENCES
        sents = rng.sample(pool, k=rng.randint(3, 5))
        closing = rng.choice(["Cheers,\nAlex", "Thanks,\nMike"] if is_en else RU_HUMAN_CLOSINGS)
        label = 0
        gen_method = "human"
        gen_model = "none"
        has_html = rng.random() < 0.65
        has_image = rng.random() < 0.45
        image_is_ai = False

    elif category == "human_marketing":
        subject = rng.choice(RU_MARKETING_SUBJECTS) + f" ({idx})"
        greeting = "Добрый день!"
        sents = rng.sample(RU_MARKETING_SENTENCES, k=rng.randint(3, 4))
        closing = "Команда интернет-магазина «ТехноМаркет»"
        label = 0
        gen_method = "human_marketing"
        gen_model = "none"
        has_html = True
        has_image = rng.random() < 0.55
        image_is_ai = False

    elif category == "ai_full":
        subject = rng.choice(EN_AI_SUBJECTS if is_en else RU_AI_SUBJECTS)
        greeting = (
            "Dear Valued Partner, I hope this email finds you well."
            if is_en
            else rng.choice(RU_AI_GREETINGS)
        )
        pool = EN_AI_SENTENCES if is_en else RU_AI_SENTENCES
        sents = rng.sample(pool, k=rng.randint(4, 5))
        closing = (
            "Thank you for your time and consideration.\nBest regards,\nBusiness Development Team"
            if is_en
            else rng.choice(RU_AI_CLOSINGS)
        )
        label = 1
        gen_method = "full_ai"
        # Сохраняем последовательность выборок старого генератора при seed=42.
        rng.randrange(3)
        gen_model = "template"
        ai_sentence_texts = [subject, greeting] + sents + [closing]
        ai_zones = ["subject", "greeting", "body", "closing"]
        has_html = rng.random() < 0.80
        has_image = rng.random() < 0.50
        image_is_ai = True

    else:  # ai_partial
        subject = rng.choice(EN_HUMAN_SUBJECTS if is_en else RU_HUMAN_SUBJECTS)
        greeting = rng.choice(["Hey,", "Hi team,"] if is_en else RU_HUMAN_GREETINGS)
        h_pool = EN_HUMAN_SENTENCES if is_en else RU_HUMAN_SENTENCES
        a_pool = EN_AI_SENTENCES if is_en else RU_AI_SENTENCES
        h_sents = rng.sample(h_pool, k=rng.randint(2, 3))
        a_sents = rng.sample(a_pool, k=rng.randint(2, 3))
        # Вставляем ИИ-блок в середину или конец тела письма
        insert_pos = rng.randint(1, len(h_sents))
        sents = h_sents[:insert_pos] + a_sents + h_sents[insert_pos:]
        closing = rng.choice(["Thanks,\nSam"] if is_en else RU_HUMAN_CLOSINGS)
        label = 1
        gen_method = "partial_ai_edit"
        # Сохраняем последовательность выборок старого генератора при seed=42.
        rng.randrange(3)
        gen_model = "template"
        ai_sentence_texts = list(a_sents)
        ai_zones = ["body"]
        has_html = rng.random() < 0.60
        has_image = rng.random() < 0.35
        image_is_ai = rng.random() < 0.5

    body_lines = [greeting] + sents + [closing]
    plain_text = f"{greeting}\n\n" + " ".join(sents) + f"\n\n{closing}"

    html_text = _make_html(category, subject, body_lines, rng) if has_html else None
    img_tuple = _make_synthetic_image(image_is_ai, rng, np_rng) if has_image else None

    eml_bytes = _build_eml_bytes(
        subject=subject,
        sender=sender,
        recipient=recipient,
        date_str=date_str,
        plain_text=plain_text,
        html_text=html_text,
        image_tuple=img_tuple,
    )

    # Разбираем через наш же парсер, чтобы получить точные символьные интервалы ИИ-фрагментов
    parsed = parse_eml_bytes(eml_bytes, file_id=f"email_{idx:04d}.eml")
    ai_char_spans: List[List[int]] = []
    fragment_labels: List[int] = []

    ai_norm_set = [s.strip().lower() for s in ai_sentence_texts]
    for frag in parsed.fragments:
        ft = frag.text.strip().lower()
        is_frag_ai = False
        if category == "ai_full":
            is_frag_ai = True
        elif category == "ai_partial":
            for a_txt in ai_norm_set:
                if len(ft) >= 12 and (ft in a_txt or a_txt in ft):
                    is_frag_ai = True
                    break
        fragment_labels.append(1 if is_frag_ai else 0)
        if is_frag_ai:
            ai_char_spans.append([frag.char_start, frag.char_end])

    return {
        "id": f"email_{idx:04d}",
        "file_id": f"email_{idx:04d}.eml",
        "label": label,
        "category": category,
        "generation_method": gen_method,
        "generator_model": gen_model,
        "language": lang,
        "ai_zones": ai_zones,
        "ai_char_spans": ai_char_spans,
        "fragment_labels": fragment_labels,
        "has_html": bool(html_text),
        "html_label": 1 if (category == "ai_full" and html_text) else (0 if html_text else None),
        "has_image": bool(img_tuple),
        "image_label": (1 if image_is_ai else 0) if img_tuple else None,
        "text_clean": parsed.text_clean,
        "eml_bytes": eml_bytes,
    }


def _deduplicate_records(records: List[Dict[str, Any]], sim_threshold: float = 0.96) -> List[Dict[str, Any]]:
    """Дедупликация почти идентичных писем через TF-IDF косинусную близость (ТЗ п. 4.1.2.2)."""
    texts = [r["text_clean"] for r in records]
    vec = TfidfVectorizer(max_features=2000)
    X = vec.fit_transform(texts)
    sim = cosine_similarity(X)

    keep_indices: List[int] = []
    dropped = set()
    for i in range(len(records)):
        if i in dropped:
            continue
        keep_indices.append(i)
        for j in range(i + 1, len(records)):
            if j not in dropped and sim[i, j] >= sim_threshold:
                dropped.add(j)
    return [records[i] for i in keep_indices]


def generate_dataset(
    n_samples: int = 360,
    seed: int = 42,
    data_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Генерирует сбалансированный датасет (human_corporate, human_marketing, ai_full, ai_partial),
    выполняет дедупликацию, разбивает на train/val/test без утечек и сохраняет:
      - EML файлы (data/eml/)
      - Демо-примеры (data/samples/)
      - JSONL разбиения (data/splits/{train,val,test}.jsonl)
      - CSV сводку (data/dataset.csv)
      - Схему разметки (data/schema.json)
    """
    out_dir = data_dir or settings.data_dir
    eml_dir = out_dir / "eml"
    splits_dir = out_dir / "splits"
    samples_dir = out_dir / "samples"
    for d in (out_dir, eml_dir, splits_dir, samples_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    categories = ["human_corporate", "human_marketing", "ai_full", "ai_partial"]
    raw_records: List[Dict[str, Any]] = []
    for i in range(n_samples):
        cat = categories[i % len(categories)]
        lang = "en" if (cat != "human_marketing" and i % 5 == 0) else "ru"
        rec = _generate_one_record(i + 1, cat, lang, rng, np_rng)
        spans = rec["ai_char_spans"]
        if bool(spans) != bool(rec["label"]) or any(
            not 0 <= a < b <= len(rec["text_clean"]) for a, b in spans
        ):
            raise ValueError(f"Ошибка разметки {rec['file_id']}")
        raw_records.append(rec)

    dedup_records = _deduplicate_records(raw_records, sim_threshold=0.97)
    rng.shuffle(dedup_records)

    # Стратифицированное разбиение 60% train / 20% val / 20% test
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in categories}
    for r in dedup_records:
        by_cat[r["category"]].append(r)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for cat, items in by_cat.items():
        n = len(items)
        n_train = int(n * 0.60)
        n_val = int(n * 0.20)
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    for sname in splits:
        rng.shuffle(splits[sname])

    # Сохраняем EML файлы и JSONL метаданные
    csv_rows: List[Dict[str, Any]] = []
    for split_name, items in splits.items():
        jsonl_path = splits_dir / f"{split_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as jf:
            for item in items:
                eml_path = eml_dir / item["file_id"]
                eml_path.write_bytes(item["eml_bytes"])

                meta = {k: v for k, v in item.items() if k not in ("eml_bytes", "text_clean")}
                meta["split"] = split_name
                meta["eml_path"] = str(eml_path.relative_to(out_dir))
                jf.write(json.dumps(meta, ensure_ascii=False) + "\n")

                csv_rows.append(
                    {
                        "id": meta["id"],
                        "file_id": meta["file_id"],
                        "split": split_name,
                        "label": meta["label"],
                        "category": meta["category"],
                        "generation_method": meta["generation_method"],
                        "generator_model": meta["generator_model"],
                        "language": meta["language"],
                        "has_html": meta["has_html"],
                        "has_image": meta["has_image"],
                    }
                )

    # CSV сводка
    csv_path = out_dir / "dataset.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    # Сохраняем 4 показательных демо-примера из test-выборки для 1-клик демонстрации на защите
    demo_map = {
        "human_corporate": "demo_human_corporate.eml",
        "human_marketing": "demo_marketing_legit.eml",
        "ai_full": "demo_ai_full.eml",
        "ai_partial": "demo_ai_partial.eml",
    }
    for cat, demo_name in demo_map.items():
        candidates = [r for r in splits["test"] if r["category"] == cat and r["language"] == "ru" and r["has_image"]]
        if not candidates:
            candidates = [r for r in splits["test"] if r["category"] == cat]
        if candidates:
            (samples_dir / demo_name).write_bytes(candidates[0]["eml_bytes"])

    # Схема разметки (ТЗ п. 4.1.2.4)
    schema = {
        "dataset_version": "1.0.1",
        "seed": seed,
        "total_generated": len(raw_records),
        "total_after_deduplication": len(dedup_records),
        "splits": {k: len(v) for k, v in splits.items()},
        "categories": categories,
        "fields": {
            "label": "Бинарная метка: 0 = Human-Written, 1 = AI-Generated",
            "category": "human_corporate | human_marketing | ai_full | ai_partial",
            "generation_method": "human | human_marketing | full_ai | partial_ai_edit",
            "generator_model": "template для имитации ИИ, none для контрольных шаблонов",
            "language": "ru | en",
            "ai_zones": "Перечень сгенерированных зон письма",
            "ai_char_spans": "Символьные интервалы [start, end) сгенерированных фрагментов",
            "html_label": "0/1/null — метка HTML-разметки",
            "image_label": "0/1/null — метка изображения",
        },
    }
    (out_dir / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    # В архив попадают только созданные в этом запуске письма. Обходить
    # весь data/ нельзя, там же могут находиться материалы заказчика.
    from zipfile import ZipFile, ZIP_DEFLATED
    with ZipFile(out_dir / "synthetic.zip", "w", ZIP_DEFLATED) as archive:
        files = [csv_path, out_dir / "schema.json"]
        files.extend(splits_dir / f"{name}.jsonl" for name in splits)
        files.extend(eml_dir / item["file_id"] for item in dedup_records)
        for path in files:
            archive.write(path, path.relative_to(out_dir).as_posix())
    return schema
