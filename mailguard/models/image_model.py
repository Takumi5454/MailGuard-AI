"""Модель 3: Детекция AI-сгенерированных изображений (EXIF/C2PA + 2D FFT + шумовой анализ + ML)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mailguard.features.image_features import extract_image_features
from mailguard.models.neural_backends import get_neural_image_backend
from mailguard.schemas import ImageAssessment


def _make_thumbnail_b64(image_bytes: bytes, max_size: int = 220) -> str | None:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


class ImageAIDetector:
    """
    Комбинированный детектор AI-изображений:
    - Ансамбль LogisticRegression + RandomForest поверх 16 форензик-признаков
      (EXIF камеры, C2PA/AI-метаданные, 2D FFT спектр, дисперсия шума Лапласиана, цвет, границы).
    - Детерминированные правила для явных C2PA / Stable Diffusion / Midjourney / DALL-E метаданных.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(alpha=1 / 1.5, max_iter=1000, class_weight="balanced")
        self.rf = RandomForestClassifier(
            n_estimators=120, max_depth=8, random_state=42, class_weight="balanced"
        )
        self.is_fitted: bool = False

    def fit(self, image_bytes_list: List[bytes], labels: List[int]) -> Dict[str, float]:
        feats = np.vstack([extract_image_features(b)[0] for b in image_bytes_list])
        X_scaled = self.scaler.fit_transform(feats)
        y = np.asarray(labels, dtype=int)
        self.lr.fit(X_scaled, y)
        self.rf.fit(feats, y)
        self.is_fitted = True
        return {"image_samples": float(len(image_bytes_list))}

    def predict(
        self,
        image_bytes: bytes,
        filename: str = "image.png",
        content_type: str = "image/png",
        is_inline: bool = False,
        threshold: float = 0.50,
        include_thumbnail: bool = True,
    ) -> ImageAssessment:
        vec, feat_dict, meta_info, (width, height) = extract_image_features(image_bytes)

        if not width or not height:
            raise ValueError("Не удалось прочитать изображение")
        X_scaled = self.scaler.transform(vec.reshape(1, -1))
        p_lr = float(self.lr.predict_proba(X_scaled)[0, 1])
        p_rf = float(self.rf.predict_proba(vec.reshape(1, -1))[0, 1])
        forensic_prob = 0.55 * p_lr + 0.45 * p_rf

        neural_img = get_neural_image_backend()
        neural_prob = neural_img.predict_prob(image_bytes) if neural_img is not None else None
        prob = (0.72 * neural_prob + 0.28 * forensic_prob) if neural_prob is not None else forensic_prob

        reasons: List[str] = []
        if neural_prob is not None:
            reasons.append(
                f"Нейросеть Swin/ViT оценила вероятность ИИ-генерации в {round(neural_prob * 100)}%"
            )
        # Детерминированное усиление при явных криптографических/метаданных маркерах ИИ
        if meta_info["c2pa_detected"]:
            reasons.append("Найден маркер C2PA. Подлинность подписи и происхождение не проверялись")
        if meta_info["ai_markers_found"]:
            prob = max(prob, 0.94)
            markers_str = ", ".join(meta_info["ai_markers_found"][:4])
            reasons.append(f"В метаданных файла найдены следы генератора ИИ ({markers_str})")

        if not meta_info["camera_exif_present"]:
            if prob >= 0.45:
                reasons.append("Отсутствуют EXIF-метаданные реальной фотокамеры")
        else:
            cam = meta_info.get("camera_model") or "камеры"
            reasons.append(f"Обнаружен корректный EXIF-профиль реальной камеры ({cam})")

        if feat_dict["is_ai_standard_size"] > 0.5:
            reasons.append(f"Типовое разрешение диффузионной модели ({width}×{height})")
        if feat_dict["fft_high_freq_ratio"] < 0.52 and prob >= 0.45:
            reasons.append("Сглаженный высокочастотный 2D FFT-спектр (признак диффузионного синтеза)")
        if feat_dict["laplacian_noise_var"] < 1.2 and prob >= 0.45:
            reasons.append("Аномально низкий уровень естественного шума сенсора (Лапласиан)")
        elif feat_dict["laplacian_noise_var"] >= 2.0 and prob < 0.5:
            reasons.append("Естественное распределение высокочастотного шума фотосенсора")

        if not reasons:
            reasons.append(
                "Частотно-цветовые характеристики указывают на синтетическую генерацию"
                if prob >= threshold
                else "Статистики изображения соответствуют реальной фотографии/графике"
            )

        verdict = (
            "Сгенерировано ИИ (AI-Generated)"
            if prob >= threshold
            else "Реальное изображение / Человек (Human)"
        )

        return ImageAssessment(
            filename=filename,
            content_type=content_type,
            is_inline=is_inline,
            width=width,
            height=height,
            ai_probability=round(float(np.clip(prob, 0.0, 1.0)), 4),
            verdict=verdict,
            reasons=reasons[:4],
            metadata_flags={
                "format": meta_info["format"],
                "c2pa_detected": meta_info["c2pa_detected"],
                "camera_exif_present": meta_info["camera_exif_present"],
                "camera_model": meta_info["camera_model"],
                "ai_markers_found": meta_info["ai_markers_found"],
                "fft_high_freq_ratio": round(feat_dict["fft_high_freq_ratio"], 3),
                "laplacian_noise_var": round(feat_dict["laplacian_noise_var"], 3),
            },
            thumbnail_b64=_make_thumbnail_b64(image_bytes) if include_thumbnail else None,
        )

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "ImageAIDetector":
        return joblib.load(path)
