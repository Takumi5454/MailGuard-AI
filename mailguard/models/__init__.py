"""L2: Три специализированные модели (текст + фрагменты, HTML, изображения) и ансамбль."""

from mailguard.models.html_model import HtmlAIDetector
from mailguard.models.image_model import ImageAIDetector
from mailguard.models.text_model import TextAIDetector

__all__ = ["TextAIDetector", "HtmlAIDetector", "ImageAIDetector"]
