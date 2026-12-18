"""Skrip pengujian desktop/CLI yang menggunakan pipeline segmentasi butir + CNN dan menampilkan informasi beras."""

from pathlib import Path
import base64
import tkinter as tk
from tkinter import filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np

from rice_classifier import classify_rice_image


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    path_gambar = filedialog.askopenfilename(
        title="Pilih foto beras",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")],
    )

    if not path_gambar:
        print("Tidak ada gambar yang dipilih.")
        return

    image_bytes = Path(path_gambar).read_bytes()
    result = classify_rice_image(image_bytes)
    info = result["rice_info"]

    print("\n" + "=" * 60)
    print(f"HASIL KLASIFIKASI UTAMA : {info['nama'].upper()}")
    print(f"TINGKAT KEYAKINAN       : {result['confidence']:.2f}%")
    print(f"JUMLAH BUTIR/AREA       : {result['grain_count']} ({result['mode']})")
    if result["tip"]:
        print(f"CATATAN                 : {result['tip']}")

    print("\nDistribusi Probabilitas:")
    for item in result["probabilities"]:
        print(f" - {item['kelas']:10s}: {item['persentase']:6.2f}% ({item['jumlah_butir']} butir)")

    print("\n--- SISTEM INFORMASI BERAS ---")
    print(f"Asal                : {info['asal']}")
    print(f"Karakteristik       : {info['karakteristik_visual']}")
    print(f"Tekstur Masak       : {info['tekstur_masak']}")
    print("Kandungan Gizi      :")
    for k, v in info["kandungan_gizi"].items():
        print(f"  * {k.replace('_', ' ').title()}: {v}")
    print("Manfaat             :")
    for m in info["manfaat"]:
        print(f"  * {m}")
    print("Kecocokan Masakan   :")
    for c in info["kecocokan_masakan"]:
        print(f"  * {c}")
    print("=" * 60)

    # Tampilkan gambar hasil anotasi
    b64_data = result["annotated_image"].split(",", 1)[1]
    img_arr = np.frombuffer(base64.b64decode(b64_data), dtype=np.uint8)
    annotated_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(9, 7))
    plt.imshow(annotated_rgb)
    plt.title(f"Hasil: {info['nama']} ({result['confidence']:.1f}% | {result['grain_count']} butir)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
