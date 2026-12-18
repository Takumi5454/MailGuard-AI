"""Извлечение форензик-признаков и метаданных изображений (EXIF, C2PA, FFT-спектр, шум) — Модель 3."""

from __future__ import annotations

import io
import math
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import ExifTags, Image

AI_METADATA_KEYWORDS = re.compile(
    r"(stable\s*diffusion|midjourney|dall-?e|comfyui|automatic1111|invokeai|leonardo\.ai|"
    r"firefly|flux\.1|c2pa|jumbf|ai[_\s-]?generated|trainedalgorithmicmedia|sdxl|novelai|"
    r"openai|gemini\s*imagen|kandinsky|shedevrum|dreamstudio|parameters\x00|negative\s*prompt)",
    re.IGNORECASE,
)

CAMERA_EXIF_KEYS = {"Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "LensModel", "DateTimeOriginal"}

# Типичные разрешения генеративных диффузионных моделей
AI_COMMON_SIZES = {
    (512, 512), (768, 768), (1024, 1024), (1024, 1792), (1792, 1024),
    (896, 1152), (1152, 896), (768, 1024), (1024, 768), (1344, 768), (768, 1344),
    (512, 768), (768, 512), (256, 256),
}

IMAGE_FEATURE_NAMES = [
    "has_ai_metadata_marker",
    "has_c2pa_marker",
    "has_camera_exif",
    "exif_tag_count_log",
    "is_ai_standard_size",
    "aspect_is_square",
    "fft_high_freq_ratio",
    "fft_radial_slope",
    "laplacian_noise_var",
    "noise_residual_kurtosis",
    "color_corr_rg",
    "color_corr_rb",
    "saturation_mean",
    "saturation_std",
    "brightness_entropy",
    "edge_density",
]

IMAGE_FEATURE_LABELS_RU: Dict[str, str] = {
    "has_ai_metadata_marker": "Наличие AI-маркеров в метаданных (PNG/XMP/EXIF)",
    "has_c2pa_marker": "Наличие подписи Content Credentials / C2PA",
    "has_camera_exif": "Наличие EXIF-данных реальной камеры",
    "exif_tag_count_log": "Количество EXIF-тегов",
    "is_ai_standard_size": "Типовое разрешение генеративных моделей (512/768/1024)",
    "aspect_is_square": "Квадратное соотношение сторон 1:1",
    "fft_high_freq_ratio": "Доля высокочастотной энергии в 2D FFT-спектре",
    "fft_radial_slope": "Наклон радиального спектра мощности (1/f^α)",
    "laplacian_noise_var": "Дисперсия высокочастотного шума сенсора (Лапласиан)",
    "noise_residual_kurtosis": "Эксцесс шумового остатка",
    "color_corr_rg": "Межканальная корреляция R–G",
    "color_corr_rb": "Межканальная корреляция R–B",
    "saturation_mean": "Средняя насыщенность цвета (HSV)",
    "saturation_std": "Разброс насыщенности цвета",
    "brightness_entropy": "Энтропия гистограммы яркости",
    "edge_density": "Плотность резких границ",
}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def extract_image_features(
    image_bytes: bytes,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, Any], Tuple[int, int]]:
    """
    Извлекает форензик-признаки изображения:
    - метаданные (EXIF камеры, PNG chunks, C2PA/JUMBF, AI software tags)
    - частотный анализ (2D FFT)
    - анализ шумового остатка (Лапласиан)
    - цветовые и градиентные статистики
    """
    meta_info: Dict[str, Any] = {
        "ai_markers_found": [],
        "c2pa_detected": False,
        "camera_exif_present": False,
        "camera_model": None,
        "exif_tags_count": 0,
        "format": "UNKNOWN",
    }

    # 1. Поиск сырых байтовых маркеров C2PA / JUMBF / AI в заголовках файла
    raw_head_tail = image_bytes[:65536] + image_bytes[-32768:]
    raw_text_probe = raw_head_tail.decode("latin-1", errors="ignore")
    raw_matches = set(m.group(0).lower() for m in AI_METADATA_KEYWORDS.finditer(raw_text_probe))
    if "c2pa" in raw_matches or "jumbf" in raw_matches:
        meta_info["c2pa_detected"] = True

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception:
        zeros = {k: 0.0 for k in IMAGE_FEATURE_NAMES}
        return np.zeros(len(IMAGE_FEATURE_NAMES), dtype=np.float32), zeros, meta_info, (0, 0)

    width, height = img.size
    meta_info["format"] = img.format or "UNKNOWN"

    # 2. Проверка текстовых полей PNG / info
    for k, v in (img.info or {}).items():
        kv_str = f"{k}: {str(v)[:500]}"
        for m in AI_METADATA_KEYWORDS.finditer(kv_str):
            raw_matches.add(m.group(0).lower())
            if m.group(0).lower() in ("c2pa", "jumbf"):
                meta_info["c2pa_detected"] = True

    # 3. Проверка EXIF
    exif_dict: Dict[str, Any] = {}
    try:
        exif_obj = img.getexif()
        if exif_obj:
            for tag_id, val in exif_obj.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_dict[tag_name] = str(val)[:200]
                for m in AI_METADATA_KEYWORDS.finditer(f"{tag_name} {val}"):
                    raw_matches.add(m.group(0).lower())
    except Exception:
        pass

    meta_info["exif_tags_count"] = len(exif_dict)
    camera_hits = CAMERA_EXIF_KEYS.intersection(exif_dict.keys())
    meta_info["camera_exif_present"] = len(camera_hits) >= 2
    if "Model" in exif_dict or "Make" in exif_dict:
        meta_info["camera_model"] = f"{exif_dict.get('Make', '')} {exif_dict.get('Model', '')}".strip()
    # Контейнер происхождения встречается и в фотографиях с камеры.
    raw_matches.difference_update({"c2pa", "jumbf"})
    meta_info["ai_markers_found"] = sorted(raw_matches)

    # 4. Анализ пикселей (масштабируем до 256x256 для быстрого и стабильного FFT)
    rgb = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 2D FFT спектр
    fft2 = np.fft.fftshift(np.fft.fft2(gray - np.mean(gray)))
    mag = np.log1p(np.abs(fft2))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    low_mask = (rr >= 2) & (rr < 32)
    high_mask = (rr >= 64) & (rr < 120)
    low_energy = float(np.mean(mag[low_mask])) + 1e-6
    high_energy = float(np.mean(mag[high_mask]))
    fft_high_freq_ratio = high_energy / low_energy

    # Радиальный наклон спектра мощности
    radii = np.linspace(4, 110, 16)
    radial_vals = []
    for i in range(len(radii) - 1):
        m = (rr >= radii[i]) & (rr < radii[i + 1])
        radial_vals.append(float(np.mean(mag[m])))
    log_r = np.log(radii[:-1])
    slope = float(np.polyfit(log_r, radial_vals, 1)[0])

    # Высокочастотный шумовой остаток (дискретный Лапласиан 3x3)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    lap_std = math.sqrt(lap_var) + 1e-6
    lap_kurt = float(np.mean(((lap - np.mean(lap)) / lap_std) ** 4))
    lap_kurt = min(lap_kurt, 50.0)

    # Межканальные корреляции
    corr_rg = _safe_corr(arr[:, :, 0], arr[:, :, 1])
    corr_rb = _safe_corr(arr[:, :, 0], arr[:, :, 2])

    # Насыщенность (HSV)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    sat_mean = float(np.mean(hsv[:, :, 1]))
    sat_std = float(np.std(hsv[:, :, 1]))

    # Энтропия яркости
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0), density=False)
    probs = hist / max(1, np.sum(hist))
    brightness_entropy = -float(sum(p * math.log2(p) for p in probs if p > 0))

    # Плотность границ (градиент)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    edge_density = float(np.mean(edge_mag > 0.08))

    is_ai_size = 1.0 if (width, height) in AI_COMMON_SIZES else 0.0
    aspect_is_square = 1.0 if (height > 0 and abs(width / height - 1.0) < 0.03) else 0.0

    feat_dict = {
        "has_ai_metadata_marker": 1.0 if len(raw_matches) > 0 else 0.0,
        "has_c2pa_marker": 1.0 if meta_info["c2pa_detected"] else 0.0,
        "has_camera_exif": 1.0 if meta_info["camera_exif_present"] else 0.0,
        "exif_tag_count_log": math.log1p(meta_info["exif_tags_count"]),
        "is_ai_standard_size": is_ai_size,
        "aspect_is_square": aspect_is_square,
        "fft_high_freq_ratio": fft_high_freq_ratio,
        "fft_radial_slope": slope,
        "laplacian_noise_var": lap_var * 1000.0,
        "noise_residual_kurtosis": lap_kurt,
        "color_corr_rg": corr_rg,
        "color_corr_rb": corr_rb,
        "saturation_mean": sat_mean,
        "saturation_std": sat_std,
        "brightness_entropy": brightness_entropy,
        "edge_density": edge_density,
    }
    vec = np.array([feat_dict[k] for k in IMAGE_FEATURE_NAMES], dtype=np.float32)
    return vec, feat_dict, meta_info, (width, height)
