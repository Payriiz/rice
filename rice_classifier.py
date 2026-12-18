"""Modul segmentasi butir beras dan klasifikasi CNN (Arborio, Basmati, Ipsala, Jasmine, Karacadag)."""

from __future__ import annotations

import base64
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from rice_info import RICE_INFO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model_Klasifikasi_Beras.h5"
CLASSES_PATH = BASE_DIR / "nama_kelas.npy"
INPUT_SIZE = (100, 100)
LONG_GRAIN_CLASSES = {"Basmati", "Jasmine"}
SHORT_MEDIUM_CLASSES = {"Arborio", "Ipsala", "Karacadag"}
ASPECT_RATIO_THRESHOLD = 2.75

CLASS_COLORS_BGR = {
    "Arborio": (80, 175, 76),     # hijau
    "Basmati": (243, 150, 33),    # biru
    "Ipsala": (0, 152, 255),      # oranye
    "Jasmine": (176, 39, 156),    # ungu
    "Karacadag": (180, 130, 70),  # teal
}

_model: tf.keras.Model | None = None
_labels: dict[int, str] | None = None


def load_model_and_labels() -> tuple[tf.keras.Model, dict[int, str]]:
    """Memuat model CNN dan mapping label kelas secara lazy (singleton)."""
    global _model, _labels
    if _model is None or _labels is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
        if not CLASSES_PATH.exists():
            raise FileNotFoundError(f"File kelas tidak ditemukan: {CLASSES_PATH}")
        _model = tf.keras.models.load_model(str(MODEL_PATH))
        class_indices = np.load(str(CLASSES_PATH), allow_pickle=True).item()
        _labels = {int(v): str(k) for k, v in class_indices.items()}
    return _model, _labels


def _compute_border_median(gray: np.ndarray) -> float:
    """Menghitung median intensitas piksel di tepi gambar untuk mendeteksi latar gelap/terang."""
    h, w = gray.shape
    pad = max(3, min(h, w) // 25)
    borders = np.concatenate([
        gray[:pad, :].ravel(),
        gray[-pad:, :].ravel(),
        gray[:, :pad].ravel(),
        gray[:, -pad:].ravel(),
    ])
    return float(np.median(borders))


def _build_grain_mask(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Membuat mask biner butir beras (255 = beras, 0 = latar) dan status latar gelap."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Gunakan median seluruh gambar agar kebal terhadap bingkai tipis putih/hitam di tepi foto
    bg_med = float(np.median(blurred))
    is_dark_bg = bg_med < 115

    thresh_flag = cv2.THRESH_BINARY if is_dark_bg else cv2.THRESH_BINARY_INV
    _, mask = cv2.threshold(blurred, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    # Buang bingkai putih di tepi luar jika latar gelap (mis. border foto stok)
    if is_dark_bg:
        h, w = mask.shape
        for sy, sx in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]:
            if mask[sy, sx] == 255:
                cv2.floodFill(mask, None, (sx, sy), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask, is_dark_bg


def _split_touching_grains(
    img_bgr: np.ndarray, region_mask: np.ndarray
) -> list[np.ndarray]:
    """Memisahkan butir beras yang saling bersentuhan menggunakan Distance Transform + Watershed."""
    dist = cv2.distanceTransform(region_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 0:
        return [region_mask]

    _, sure_fg = cv2.threshold(dist, 0.48 * max_dist, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    num_markers, markers = cv2.connectedComponents(sure_fg)
    if num_markers <= 2:
        return [region_mask]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(region_mask, kernel, iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img_bgr.copy(), markers)

    submasks: list[np.ndarray] = []
    for label_id in range(2, num_markers + 1):
        sub = np.where(markers == label_id, 255, 0).astype(np.uint8)
        sub = cv2.bitwise_and(sub, region_mask)
        if cv2.countNonZero(sub) > 20:
            submasks.append(sub)
    return submasks if submasks else [region_mask]


def _extract_grain_canvas(
    img_rgb: np.ndarray, grain_mask: np.ndarray, bbox: tuple[int, int, int, int]
) -> np.ndarray:
    """Memotong satu butir beras dan menempatkannya di tengah kanvas hitam persegi (100x100)."""
    x, y, bw, bh = bbox
    crop_rgb = img_rgb[y : y + bh, x : x + bw]
    crop_mask = grain_mask[y : y + bh, x : x + bw]

    # Bersihkan latar belakang di luar butir menjadi hitam murni sesuai data latih
    isolated = cv2.bitwise_and(crop_rgb, crop_rgb, mask=crop_mask)

    side = max(int(max(bw, bh) * 1.38), 20)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    y_off = (side - bh) // 2
    x_off = (side - bw) // 2
    canvas[y_off : y_off + bh, x_off : x_off + bw] = isolated

    resized = cv2.resize(canvas, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    return resized.astype("float32") / 255.0


def _measure_mask_aspect_ratio(grain_mask: np.ndarray) -> float | None:
    """Mengukur rasio panjang/lebar butir menggunakan minAreaRect."""
    contours, _ = cv2.findContours(grain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    (_, (rw, rh), _) = cv2.minAreaRect(cnt)
    short_side = min(rw, rh)
    if short_side <= 1.0:
        return None
    return float(max(rw, rh) / short_side)


def _collect_grain_samples(
    img_bgr: np.ndarray, img_rgb: np.ndarray
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]], list[float], str, str | None]:
    """Mengekstrak sampel butir beras siap-CNN beserta bounding box, rasio bentuk, dan mode deteksi."""
    h, w = img_rgb.shape[:2]
    img_area = h * w
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    border_med = _compute_border_median(gray)

    mask, is_dark_bg = _build_grain_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(30, int(0.0004 * img_area))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    valid_contours = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        # Filter kontur non-beras (mis. kertas berwarna/kayu gelap) jika bukan gambar dataset
        if border_med >= 15:
            roi_hsv = hsv[y : y + bh, x : x + bw]
            mean_s = float(np.mean(roi_hsv[:, :, 1]))
            mean_v = float(np.mean(roi_hsv[:, :, 2]))
            if mean_s > 95 or mean_v < 110:
                continue
        valid_contours.append(c)

    # Kasus 1: Gambar bergaya dataset (1 butir di tengah latar belakang hitam murni)
    if len(valid_contours) == 1 and is_dark_bg and cv2.contourArea(valid_contours[0]) < 0.45 * img_area and 0.75 <= (w / max(h, 1)) <= 1.33:
        x, y, bw, bh = cv2.boundingRect(valid_contours[0])
        (_, (rw, rh), _) = cv2.minAreaRect(valid_contours[0])
        ratios = [float(max(rw, rh) / max(min(rw, rh), 1.0))]
        direct_resized = cv2.resize(img_rgb, INPUT_SIZE, interpolation=cv2.INTER_AREA)
        sample = direct_resized.astype("float32") / 255.0
        return [sample], [(x, y, bw, bh)], ratios, "single_dataset", None

    # Kasus 2: Tumpukan sangat padat (blob besar menutupi area luas dan bukan butir tunggal)
    max_cnt_area = max((cv2.contourArea(c) for c in valid_contours), default=0)
    if (len(valid_contours) == 1 and max_cnt_area > 0.45 * img_area) or (
        len(valid_contours) <= 8 and max_cnt_area > 0.18 * img_area and not is_dark_bg
    ):
        samples, boxes = _dense_pile_fallback(img_rgb, mask)
        warning = (
            "Foto tampak seperti tumpukan beras yang sangat rapat. Untuk akurasi paling tinggi, "
            "sebarkan beberapa butir beras di atas alas gelap polos agar setiap butir terlihat terpisah."
        )
        return samples, boxes, [], "dense_fallback", warning

    # Kasus 3: Segmentasi per butir (1 atau banyak butir tersebar)
    areas = [cv2.contourArea(c) for c in valid_contours]
    median_area = float(np.median(areas)) if areas else 0.0

    samples: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []
    ratios: list[float] = []

    for cnt, area in zip(valid_contours, areas):
        x, y, bw, bh = cv2.boundingRect(cnt)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 0 else 1.0
        is_merged = (len(valid_contours) >= 3 and area > 2.2 * median_area) or solidity < 0.72

        if is_merged:
            roi_bgr = img_bgr[y : y + bh, x : x + bw]
            roi_rgb = img_rgb[y : y + bh, x : x + bw]
            roi_mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted_cnt = cnt - np.array([[x, y]])
            cv2.drawContours(roi_mask, [shifted_cnt], -1, 255, thickness=-1)

            for submask in _split_touching_grains(roi_bgr, roi_mask):
                sx, sy, sbw, sbh = cv2.boundingRect(submask)
                if sbw * sbh < min_area:
                    continue
                samples.append(_extract_grain_canvas(roi_rgb, submask, (sx, sy, sbw, sbh)))
                boxes.append((x + sx, y + sy, sbw, sbh))
                r = _measure_mask_aspect_ratio(submask)
                if r is not None:
                    ratios.append(r)
        else:
            single_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(single_mask, [cnt], -1, 255, thickness=-1)
            samples.append(_extract_grain_canvas(img_rgb, single_mask, (x, y, bw, bh)))
            boxes.append((x, y, bw, bh))
            (_, (rw, rh), _) = cv2.minAreaRect(cnt)
            if min(rw, rh) > 1.0:
                ratios.append(float(max(rw, rh) / min(rw, rh)))

    if not samples:
        samples, boxes = _dense_pile_fallback(img_rgb, mask)
        warning = (
            "Butir beras individual tidak terdeteksi jelas; menggunakan analisis area penuh. "
            "Coba foto dengan latar kontras (gelap polos) dan jarak lebih dekat."
        )
        return samples, boxes, [], "dense_fallback", warning

    tip = None
    if not is_dark_bg:
        tip = "Terdeteksi latar belakang terang — sistem otomatis mengisolasi butir ke latar gelap agar sesuai model CNN."
    return samples, boxes, ratios, "grain_segmentation", tip


def _dense_pile_fallback(
    img_rgb: np.ndarray, mask: np.ndarray
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Fallback untuk tumpukan beras rapat: ekstrak patch area beras (cerah, saturasi rendah) di ROI tengah."""
    h, w = img_rgb.shape[:2]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    # Mask piksel beras: cukup terang (V >= 120) dan tidak terlalu berwarna (S <= 105)
    rice_color_mask = ((hsv[:, :, 2] >= 120) & (hsv[:, :, 1] <= 105)).astype(np.uint8) * 255

    # Fokus di ROI tengah (menghindari tepi mangkuk/meja/watermark) jika gambar cukup besar
    y_start, y_end = int(h * 0.12), int(h * 0.88)
    x_start, x_end = int(w * 0.12), int(w * 0.88)

    samples: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []

    for scale in (0.20, 0.32):
        patch_size = max(48, int(min(h, w) * scale))
        step = max(24, int(patch_size * 0.65))
        for y in range(y_start, max(y_start + 1, y_end - patch_size + 1), step):
            for x in range(x_start, max(x_start + 1, x_end - patch_size + 1), step):
                patch_rice_ratio = np.mean(rice_color_mask[y : y + patch_size, x : x + patch_size] > 0)
                if patch_rice_ratio >= 0.68:
                    crop = img_rgb[y : y + patch_size, x : x + patch_size]
                    resized = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_AREA)
                    samples.append(resized.astype("float32") / 255.0)
                    boxes.append((x, y, patch_size, patch_size))

    # Jika tidak ada patch yang lolos filter warna, ambil grid tengah standar
    if not samples:
        patch_size = max(48, int(min(h, w) * 0.28))
        cx, cy = max(0, (w - patch_size) // 2), max(0, (h - patch_size) // 2)
        crop = img_rgb[cy : cy + patch_size, cx : cx + patch_size]
        resized = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_AREA)
        samples.append(resized.astype("float32") / 255.0)
        boxes.append((cx, cy, patch_size, patch_size))

    return samples, boxes


def classify_rice_image(image_bytes: bytes) -> dict[str, Any]:
    """Menerima bytes gambar, menjalankan deteksi & klasifikasi CNN, lalu mengembalikan hasil lengkap."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("File gambar tidak valid atau gagal dibaca.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    model, labels = load_model_and_labels()

    samples, boxes, ratios, mode, tip = _collect_grain_samples(img_bgr, img_rgb)
    batch = np.stack(samples, axis=0)
    preds = model.predict(batch, verbose=0)

    # Agregasi probabilitas rata-rata antar seluruh butir/area terdeteksi
    avg_probs = np.mean(preds, axis=0)

    # Hybrid Morfologi + CNN: prioritaskan kelompok bentuk (Long-Grain vs Short/Medium-Grain)
    median_ratio = round(float(np.median(ratios)), 2) if ratios else None
    if median_ratio is not None and mode in {"single_dataset", "grain_segmentation"}:
        if median_ratio >= ASPECT_RATIO_THRESHOLD:
            shape_group = "Bulir Panjang & Ramping (Long-Grain)"
            allowed = LONG_GRAIN_CLASSES
        else:
            shape_group = "Bulir Pendek–Sedang & Berisi (Short/Medium-Grain)"
            allowed = SHORT_MEDIUM_CLASSES
        for i, cls_name in labels.items():
            if cls_name not in allowed:
                avg_probs[i] *= 0.20
            elif median_ratio >= 3.65 and cls_name == "Jasmine":
                avg_probs[i] *= 0.72
            elif 2.75 <= median_ratio < 3.45 and cls_name == "Basmati":
                avg_probs[i] *= 0.72
    else:
        shape_group = "Analisis Area Tumpukan"

    avg_probs = avg_probs / np.sum(avg_probs)

    best_idx = int(np.argmax(avg_probs))
    predicted_class = labels[best_idx]
    confidence = float(avg_probs[best_idx] * 100.0)

    grain_preds = [labels[int(np.argmax(p))] for p in preds]
    class_counts = dict(Counter(grain_preds))

    probabilities = [
        {
            "kelas": labels[i],
            "persentase": round(float(avg_probs[i] * 100.0), 2),
            "jumlah_butir": class_counts.get(labels[i], 0),
        }
        for i in range(len(labels))
    ]
    probabilities.sort(key=lambda item: item["persentase"], reverse=True)

    # Anotasi visual hasil deteksi
    annotated = img_bgr.copy()
    thickness = max(2, min(annotated.shape[:2]) // 180)
    font_scale = max(0.45, min(annotated.shape[:2]) / 650.0)

    for (x, y, bw, bh), p in zip(boxes, preds):
        idx = int(np.argmax(p))
        cls_name = labels[idx]
        cls_conf = float(p[idx] * 100.0)
        color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 0))
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, thickness)

        label_text = f"{cls_name} {cls_conf:.0f}%"
        text_y = max(18, y - 6)
        cv2.putText(
            annotated,
            label_text,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Gagal mengenkode gambar hasil anotasi.")
    annotated_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "grain_count": len(samples),
        "mode": mode,
        "shape_group": shape_group,
        "aspect_ratio": median_ratio,
        "tip": tip,
        "probabilities": probabilities,
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "rice_info": RICE_INFO[predicted_class],
    }
