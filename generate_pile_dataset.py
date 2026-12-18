"""Generator dataset gabungan (butir tunggal + tumpukan beras sintetis) untuk melatih CNN v2."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SRC_DATASET = BASE_DIR / "Rice_Image_Dataset_OD"
OUT_DATASET = BASE_DIR / "Rice_Dataset_Combined"

CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
SINGLE_PER_CLASS = 500
PILES_PER_CLASS = 600
CANVAS_SIZE = 250
OUTPUT_SIZE = (100, 100)


def _extract_grain_rgba(img_bgr: np.ndarray) -> np.ndarray | None:
    """Mengekstrak 1 butir beras dengan alpha mask agar bisa ditempel tumpang-tindih."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    if w < 10 or h < 10:
        return None

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [cnt], -1, 255, thickness=-1)
    # Feather tipis di tepi agar tampak natural saat ditumpuk
    alpha = cv2.GaussianBlur(clean_mask[y : y + h, x : x + w], (3, 3), 0)
    crop_bgr = img_bgr[y : y + h, x : x + w]
    return np.dstack([crop_bgr, alpha])


def _make_synthetic_pile(grain_pool: list[np.ndarray], rng: random.Random) -> np.ndarray:
    """Membuat 1 citra tumpukan beras rapat dengan variasi skala, rotasi, dan bayangan."""
    # Warna dasar celah bayangan antar butir beras
    base_val = rng.randint(55, 110)
    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), (base_val - 8, base_val - 2, base_val + 4), dtype=np.float32)

    scale_group = rng.uniform(0.55, 1.35)
    num_grains = int(rng.randint(75, 130) / max(scale_group, 0.7))

    for _ in range(num_grains):
        g = rng.choice(grain_pool)
        gh, gw = g.shape[:2]

        # Skala dan rotasi acak
        s = scale_group * rng.uniform(0.85, 1.15)
        nw = max(8, int(gw * s))
        nh = max(8, int(gh * s))
        g_resized = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)

        angle = rng.uniform(0, 360)
        diag = int(np.hypot(nw, nh)) + 4
        rot_canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
        y0 = (diag - nh) // 2
        x0 = (diag - nw) // 2
        rot_canvas[y0 : y0 + nh, x0 : x0 + nw] = g_resized

        M = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle, 1.0)
        rotated = cv2.warpAffine(rot_canvas, M, (diag, diag), flags=cv2.INTER_LINEAR)

        # Variasi kecerahan/warmth tiap butir agar tidak flat
        bright = rng.uniform(0.82, 1.12)
        bgr = np.clip(rotated[:, :, :3].astype(np.float32) * bright, 0, 255)
        alpha = (rotated[:, :, 3:4].astype(np.float32)) / 255.0

        cx = rng.randint(-diag // 3, CANVAS_SIZE - diag // 2)
        cy = rng.randint(-diag // 3, CANVAS_SIZE - diag // 2)

        x1, y1 = max(0, cx), max(0, cy)
        x2, y2 = min(CANVAS_SIZE, cx + diag), min(CANVAS_SIZE, cy + diag)
        if x2 <= x1 or y2 <= y1:
            continue

        gx1, gy1 = x1 - cx, y1 - cy
        gx2, gy2 = gx1 + (x2 - x1), gy1 + (y2 - y1)

        a_slice = alpha[gy1:gy2, gx1:gx2]
        b_slice = bgr[gy1:gy2, gx1:gx2]
        canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1.0 - a_slice) + b_slice * a_slice

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    # Sedikit variasi tone hangat seperti foto kamera biasa
    warmth = rng.uniform(-8, 12)
    out = np.clip(out.astype(np.int16) + np.array([-warmth * 0.4, warmth * 0.2, warmth], dtype=np.int16), 0, 255).astype(np.uint8)
    return cv2.resize(out, OUTPUT_SIZE, interpolation=cv2.INTER_AREA)


def main() -> None:
    rng = random.Random(42)
    if OUT_DATASET.exists():
        shutil.rmtree(OUT_DATASET)
    OUT_DATASET.mkdir(parents=True, exist_ok=True)

    for cls_name in CLASSES:
        src_dir = SRC_DATASET / cls_name
        dst_dir = OUT_DATASET / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)

        jpgs = sorted(p for p in src_dir.iterdir() if p.suffix.lower() == ".jpg")
        rng.shuffle(jpgs)

        # 1. Salin sebagian citra butir tunggal asli
        single_files = jpgs[:SINGLE_PER_CLASS]
        for idx, p in enumerate(single_files):
            img = cv2.imread(str(p))
            if img is None:
                continue
            resized = cv2.resize(img, OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst_dir / f"single_{idx:04d}.jpg"), resized)

        # 2. Bangun pool butir RGBA dari 400 sampel acak untuk membuat tumpukan sintetis
        grain_pool: list[np.ndarray] = []
        for p in jpgs[SINGLE_PER_CLASS : SINGLE_PER_CLASS + 450]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            g = _extract_grain_rgba(img)
            if g is not None:
                grain_pool.append(g)

        for idx in range(PILES_PER_CLASS):
            pile_img = _make_synthetic_pile(grain_pool, rng)
            cv2.imwrite(str(dst_dir / f"pile_{idx:04d}.jpg"), pile_img)

        print(f"[OK] {cls_name}: {SINGLE_PER_CLASS} single + {PILES_PER_CLASS} pile = {SINGLE_PER_CLASS + PILES_PER_CLASS} gambar")


if __name__ == "__main__":
    main()
