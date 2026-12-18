"""Локальные нейросетевые бэкенды (HuggingFace Transformers: RuBERT для текста и Swin/ViT для изображений)."""

from __future__ import annotations

import io
import os
from threading import RLock
from functools import wraps
import logging
from pathlib import Path
from typing import List, Optional

from PIL import Image

from mailguard.config import settings

logger = logging.getLogger("mailguard.neural")

TEXT_HF_REPO = "toiletsandpaper/russian-ai-text-detector-bert"
IMAGE_HF_REPO = "Organika/sdxl-detector"


class NeuralTextBackend:
    """Предобученная нейросеть детекции русского/многоязычного ИИ-текста (RuBERT, обучена на LLMTrace)."""

    def __init__(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if (model_dir / "config.json").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir), local_files_only=True
            )
        else:
            logger.info("Downloading %s to %s ...", TEXT_HF_REPO, model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)
            self.tokenizer = AutoTokenizer.from_pretrained(TEXT_HF_REPO)
            self.model = AutoModelForSequenceClassification.from_pretrained(TEXT_HF_REPO)
            self.tokenizer.save_pretrained(str(model_dir))
            self.model.save_pretrained(str(model_dir))

        self.model.to(self.device)
        self.model.eval()
        self.ai_idx = self._detect_ai_index(self.model.config.id2label)
        logger.info("Loaded NeuralTextBackend on %s (ai_idx=%d)", self.device, self.ai_idx)

    @staticmethod
    def _detect_ai_index(id2label: dict) -> int:
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if any(k in low for k in ("ai", "artificial", "fake", "generated", "machine", "bot")):
                return int(idx)
        return 1 if len(id2label) > 1 else 0

    def predict_probs(self, texts: List[str], batch_size: int = 32) -> List[float]:
        if not texts:
            return []
        out: List[float] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.no_grad():
                logits = self.model(**enc).logits
                probs = self.torch.softmax(logits, dim=-1)[:, self.ai_idx]
            out.extend(float(p) for p in probs.cpu().tolist())
        return out


class NeuralImageBackend:
    """Предобученная Vision-нейросеть детекции AI-изображений (Swin/ViT SDXL detector)."""

    def __init__(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if (model_dir / "config.json").exists():
            self.processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
            self.model = AutoModelForImageClassification.from_pretrained(
                str(model_dir), local_files_only=True
            )
        else:
            logger.info("Downloading %s to %s ...", IMAGE_HF_REPO, model_dir)
            model_dir.mkdir(parents=True, exist_ok=True)
            self.processor = AutoImageProcessor.from_pretrained(IMAGE_HF_REPO)
            self.model = AutoModelForImageClassification.from_pretrained(IMAGE_HF_REPO)
            self.processor.save_pretrained(str(model_dir))
            self.model.save_pretrained(str(model_dir))

        self.model.to(self.device)
        self.model.eval()
        self.ai_idx = self._detect_ai_index(self.model.config.id2label)
        logger.info("Loaded NeuralImageBackend on %s (ai_idx=%d)", self.device, self.ai_idx)

    @staticmethod
    def _detect_ai_index(id2label: dict) -> int:
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if any(k in low for k in ("artificial", "ai", "fake", "sdxl", "generated", "synthetic")):
                return int(idx)
        return 0

    def predict_prob(self, image_bytes: bytes) -> Optional[float]:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            inputs = self.processor(images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                logits = self.model(**inputs).logits
                prob = self.torch.softmax(logits, dim=-1)[0, self.ai_idx].item()
            return float(prob)
        except Exception as exc:
            logger.warning("NeuralImageBackend failed: %s", exc)
            return None


# Веб-запросы могут прийти одновременно. Второй запрос должен дождаться
# загрузки весов, иначе он получит другой состав ансамбля.
_lock = RLock()


def _serialized(loader):
    @wraps(loader)
    def load(*args, **kwargs):
        if os.getenv("MAILGUARD_FEATURES_ONLY") == "1":
            return None
        with _lock:
            return loader(*args, **kwargs)
    return load


_text_backend: Optional[NeuralTextBackend] = None
_image_backend: Optional[NeuralImageBackend] = None
_text_checked = False
_image_checked = False


@_serialized
def get_neural_text_backend(artifacts_dir: Optional[Path] = None) -> Optional[NeuralTextBackend]:
    global _text_backend, _text_checked
    if _text_checked:
        return _text_backend
    _text_checked = True
    art = artifacts_dir or settings.artifacts_dir
    mdir = art / "hf_models" / "text_bert"
    try:
        _text_backend = NeuralTextBackend(mdir)
    except Exception as exc:
        logger.warning("Could not load NeuralTextBackend: %s", exc)
    return _text_backend


@_serialized
def get_neural_image_backend(artifacts_dir: Optional[Path] = None) -> Optional[NeuralImageBackend]:
    global _image_backend, _image_checked
    if _image_checked:
        return _image_backend
    _image_checked = True
    art = artifacts_dir or settings.artifacts_dir
    mdir = art / "hf_models" / "image_vit"
    try:
        _image_backend = NeuralImageBackend(mdir)
    except Exception as exc:
        logger.warning("Could not load NeuralImageBackend: %s", exc)
    return _image_backend
