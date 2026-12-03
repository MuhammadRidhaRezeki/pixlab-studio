from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from algorithms.utils import ensure_gray, ensure_rgb
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _grayscale_histogram(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    bins = int(params.get("bins", 256))
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).ravel()
    peak_bin = int(np.argmax(hist))
    peak_count = int(hist[peak_bin])

    metrics = {
        "Dimensi": f"{gray.shape[1]} x {gray.shape[0]} px",
        "Total Piksel": f"{gray.size:,}",
        "Rata-rata Intensitas": f"{gray.mean():.2f}",
        "Std Deviasi": f"{gray.std():.2f}",
        "Min / Max": f"{int(gray.min())} / {int(gray.max())}",
        "Puncak Histogram": f"Intensitas {peak_bin} ({peak_count:,} piksel)",
    }
    return ProcessResult(
        image=ensure_rgb(gray),
        metrics=metrics,
        summary=f"Konversi grayscale & histogram {bins} bin berhasil dihitung. Puncak di intensitas {peak_bin}.",
        plot_data={"type": "histogram", "gray": gray, "bins": bins, "title": "Histogram Grayscale (Pertemuan 1)"},
    )


def _dicom_reader(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    auto_contrast = bool(params.get("auto_contrast", True))
    if auto_contrast:
        mn, mx = float(gray.min()), float(gray.max())
        if mx > mn:
            out = np.clip((gray.astype(np.float64) - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)
        else:
            out = gray.copy()
    else:
        out = gray.copy()

    meta = params.get("_dicom_metadata") or {}
    metrics = {
        "Dimensi Citra": f"{out.shape[1]} x {out.shape[0]} px",
        "Auto Contrast": "Aktif" if auto_contrast else "Nonaktif",
        "Nama Pasien": meta.get("PatientName", "Bukan file .dcm (gunakan sample DICOM)"),
        "ID Pasien": meta.get("PatientID", "-"),
        "Modalitas": meta.get("Modality", "-"),
        "Pabrikan Alat": meta.get("Manufacturer", "-"),
    }
    summary = (
        f"Citra DICOM ({meta.get('Modality', 'Medis')}) berhasil dibaca."
        if meta
        else "Menampilkan mode inspeksi citra medis grayscale. Muat file .dcm (sample P1) untuk melihat metadata DICOM penuh."
    )
    return ProcessResult(image=ensure_rgb(out), metrics=metrics, summary=summary)


def _window_level(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    level = float(params.get("level", 128.0))
    width = max(1.0, float(params.get("width", 120.0)))
    low = level - width / 2.0
    high = level + width / 2.0

    clipped = np.clip(gray, low, high)
    out = np.clip(np.rint((clipped - low) / (high - low) * 255.0), 0, 255).astype(np.uint8)
    in_window_pct = float(np.mean((gray >= low) & (gray <= high)) * 100.0)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Window Level (Center)": f"{level:.1f}",
            "Window Width": f"{width:.1f}",
            "Rentang Aktif [Low, High]": f"[{low:.1f}, {high:.1f}]",
            "Piksel Dalam Jendela": f"{in_window_pct:.1f}%",
        },
        summary=f"Window & Level (L={level:.0f}, W={width:.0f}) memetakan rentang [{low:.0f}, {high:.0f}] ke [0, 255].",
    )


def register_fundamentals() -> None:
    registry.register(
        AlgorithmSpec(
            id="p1_grayscale_histogram",
            name="Grayscale & Histogram 256-Level",
            pertemuan=1,
            category="Image Fundamentals",
            description="Mengonversi citra ke skala keabuan (8-bit) dan menghitung distribusi frekuensi piksel 0-255.",
            func=_grayscale_histogram,
            params=[
                ParamSpec("bins", "Jumlah Bin Histogram", "choice", "256", choices=["64", "128", "256"]),
            ],
            default_sample="pertemuan2/greyscale.png",
            source_file="pertemuan2/histogramgrayscale.py",
            learning=LearningInfo(
                pengertian="Konversi citra ke grayscale (0-255) disertai perhitungan histogram frekuensi kemunculan tiap tingkat keabuan.",
                tujuan="Memahami representasi matriks piksel dan distribusi pencahayaan/kontras pada citra digital.",
                cara_kerja="Setiap piksel RGB dikonversi ke 1 kanal luminansi, lalu cv2.calcHist menghitung jumlah piksel pada tiap bin intensitas 0-255.",
                rumus="H(k) = sum_{x,y} I[f(x,y) = k],   k in [0, 255]",
                langkah=[
                    "Baca gambar dan ubah menjadi citra grayscale 8-bit.",
                    "Hitung frekuensi kemunculan setiap nilai intensitas dengan cv2.calcHist().",
                    "Identifikasi statistik dasar (mean, std, min, max, dan puncak intensitas).",
                ],
                contoh_input="Citra grayscale atau RGB (misal pertemuan2/greyscale.png).",
                hasil_output="Citra grayscale beserta kurva histogram 256 tingkat keabuan.",
                analisis_perbedaan="Histogram yang menumpuk di kiri menandakan citra gelap, di kanan berarti terang, sedangkan tersebar merata menandakan kontras baik.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p1_dicom_reader",
            name="DICOM Medical Image Reader (.dcm)",
            pertemuan=1,
            category="Image Fundamentals",
            description="Membaca citra radiologi berformat DICOM (.dcm), menormalisasi piksel medis, dan menampilkan metadata pasien.",
            func=_dicom_reader,
            params=[
                ParamSpec("auto_contrast", "Normalisasi Kontras 0-255", "bool", True),
            ],
            default_sample="ct-lung-screening-nlst-instance.dcm",
            source_file="pertemuan2/dcm.py & Teori/Dicom.py",
            learning=LearningInfo(
                pengertian="DICOM (Digital Imaging and Communications in Medicine) adalah standar internasional penyimpanan citra medis (CT, MRI, X-Ray) beserta metadata pasien.",
                tujuan="Mengakuisisi data piksel medis 12/16-bit menggunakan pydicom dan memetakannya ke tampilan 8-bit.",
                cara_kerja="pydicom.dcmread() membaca header metadata (PatientName, Modality, Manufacturer) dan matriks ds.pixel_array, lalu menormalisasi rentangnya ke 0-255.",
                rumus="I_norm = ((I - I_min) / (I_max - I_min)) * 255",
                langkah=[
                    "Muat file .dcm menggunakan pydicom.dcmread().",
                    "Ekstrak metadata pasien dan modalitas alat radiologi.",
                    "Normalisasi array piksel ke rentang 8-bit agar dapat divisualisasikan.",
                ],
                contoh_input="File CT Scan DICOM (pertemuan2/dcm1.dcm atau gambar1.dcm).",
                hasil_output="Citra medis grayscale terkalibrasi beserta ringkasan metadata DICOM.",
                analisis_perbedaan="Tanpa normalisasi, citra medis 12/16-bit tampak terlalu gelap atau jenuh pada layar 8-bit standar.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch3_window_level",
            name="Window & Level Contrast Adjustment",
            pertemuan=1,
            category="Image Fundamentals",
            description="Memetakan rentang intensitas [Level - Width/2, Level + Width/2] ke 0-255 untuk menonjolkan struktur tertentu pada citra medis maupun umum.",
            func=_window_level,
            params=[
                ParamSpec("level", "Window Level (Center)", "float", 128.0, 0.0, 255.0, 1.0),
                ParamSpec("width", "Window Width", "float", 120.0, 10.0, 255.0, 2.0),
            ],
            default_sample="ct-lung-screening-nlst-instance.dcm",
            source_file="ModulUtama.pdf (Ch. 3.2.4 Window & Level)",
            learning=LearningInfo(
                pengertian="Window & Level adalah teknik pemetaan intensitas linier terbatas (clipped) yang umum dipakai dalam radiologi (CT/MRI) untuk memfokuskan kontras pada jaringan tertentu.",
                tujuan="Meningkatkan visibilitas rentang intensitas spesifik (misalnya paru-paru, tulang, atau jaringan lunak) tanpa terganggu rentang di luarnya.",
                cara_kerja="Piksel di bawah (Level - Width/2) dijadikan 0, di atas (Level + Width/2) dijadikan 255, dan sisanya direntangkan linear ke [0, 255].",
                rumus="I_out = clip((I - (L - W/2)) / W, 0, 1) * 255",
                langkah=[
                    "Tentukan pusat intensitas (Window Level L) dan lebar rentang (Window Width W).",
                    "Hitung batas bawah L - W/2 dan batas atas L + W/2.",
                    "Lakukan clipping dan normalisasi linear ke 0-255.",
                ],
                contoh_input="Citra DICOM CT atau grayscale dengan Level=128, Width=120.",
                hasil_output="Citra grayscale dengan kontras tinggi khusus pada jendela intensitas pilihan.",
                analisis_perbedaan="Window Width sempit menghasilkan kontras tajam namun rentan saturasi; Window Width lebar mempertahankan detail luas.",
            ),
        )
    )
