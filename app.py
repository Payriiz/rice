"""Backend FastAPI untuk Sistem Klasifikasi dan Informasi Jenis Beras Menggunakan Algoritma CNN."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rice_classifier import classify_rice_image, load_model_and_labels
from rice_info import RICE_INFO

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATASET_DIR = BASE_DIR / "Rice_Image_Dataset_OD"

app = FastAPI(
    title="Sistem Klasifikasi & Informasi Jenis Beras (CNN)",
    description="Klasifikasi 5 jenis beras (Arborio, Basmati, Ipsala, Jasmine, Karacadag) beserta informasi gizi, manfaat, dan kecocokan masakan.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def _warmup_model() -> None:
    """Memuat model CNN saat server menyala agar request pertama langsung cepat."""
    load_model_and_labels()


@app.get("/")
def read_root() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Halaman utama belum tersedia.")
    return FileResponse(str(index_path))


@app.get("/api/info")
def get_all_rice_info() -> dict:
    return {"varieties": RICE_INFO}


@app.get("/api/samples")
def list_samples() -> dict:
    samples = []
    for variety in RICE_INFO.keys():
        folder = DATASET_DIR / variety
        if folder.exists():
            jpgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if jpgs:
                samples.append({
                    "variety": variety,
                    "nama": RICE_INFO[variety]["nama"],
                    "url": f"/api/samples/{variety}",
                    "filename": jpgs[0].name,
                })
    return {"samples": samples}


@app.get("/api/samples/{variety}")
def get_sample_image(variety: str) -> FileResponse:
    if variety not in RICE_INFO:
        raise HTTPException(status_code=404, detail="Jenis beras tidak ditemukan.")
    folder = DATASET_DIR / variety
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Folder dataset tidak ditemukan.")
    jpgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not jpgs:
        raise HTTPException(status_code=404, detail="Gambar sampel tidak tersedia.")
    return FileResponse(str(jpgs[0]))


@app.post("/api/predict")
async def predict_rice(file: UploadFile = File(...)) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Harap unggah file gambar (JPG, PNG, atau WEBP).")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    try:
        result = classify_rice_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses gambar: {exc}") from exc

    return result
