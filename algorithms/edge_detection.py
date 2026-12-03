from __future__ import annotations

from typing import Any
import cv2
import numpy as np
from skimage import filters

from algorithms.utils import ensure_gray, ensure_rgb, make_grid, normalize_to_uint8
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _canny_edge(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    t1 = int(params.get("threshold1", 100))
    t2 = int(params.get("threshold2", 200))
    if t2 < t1:
        t1, t2 = t2, t1
    edges = cv2.Canny(rgb, t1, t2)
    edge_px = int(np.count_nonzero(edges))
    return ProcessResult(
        image=ensure_rgb(edges),
        metrics={
            "Threshold 1 (Low)": t1,
            "Threshold 2 (High)": t2,
            "Piksel Tepi": f"{edge_px:,} ({edge_px / edges.size * 100:.2f}%)",
        },
        summary=f"Canny Edge Detection (T1={t1}, T2={t2}) mendeteksi {edge_px:,} piksel tepi.",
    )


def _sobel_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    res = filters.sobel(gray)
    out = normalize_to_uint8(res)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Operator": "Sobel (skimage.filters.sobel)",
            "Respon Maks": f"{float(res.max()):.4f}",
            "Respon Rata-rata": f"{float(res.mean()):.4f}",
        },
        summary="Deteksi tepi Sobel berhasil menghitung magnitudo gradien horizontal & vertikal.",
    )


def _prewitt_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    res = filters.prewitt(gray)
    out = normalize_to_uint8(res)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Operator": "Prewitt (skimage.filters.prewitt)",
            "Respon Maks": f"{float(res.max()):.4f}",
            "Respon Rata-rata": f"{float(res.mean()):.4f}",
        },
        summary="Deteksi tepi Prewitt berhasil menghitung gradien tepi citra.",
    )


def _sobel_vs_prewitt(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    sobel_out = normalize_to_uint8(filters.sobel(gray))
    prewitt_out = normalize_to_uint8(filters.prewitt(gray))
    grid = make_grid(
        [
            ("Gambar Asli (Grayscale)", gray),
            ("Sobel Filter", sobel_out),
            ("Prewitt Filter", prewitt_out),
        ],
        cols=3,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "Mean Sobel (u8)": f"{sobel_out.mean():.2f}",
            "Mean Prewitt (u8)": f"{prewitt_out.mean():.2f}",
        },
        summary="Perbandingan Sobel vs Prewitt selesai dibuat berdampingan.",
    )


def _directional_edges(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    operator = str(params.get("operator", "Sobel"))
    direction = str(params.get("direction", "Bandingkan H & V"))

    if operator == "Prewitt":
        resp_h = filters.prewitt_h(gray)
        resp_v = filters.prewitt_v(gray)
    else:
        resp_h = filters.sobel_h(gray)
        resp_v = filters.sobel_v(gray)

    out_h = normalize_to_uint8(np.abs(resp_h))
    out_v = normalize_to_uint8(np.abs(resp_v))

    if direction == "Horizontal (Gx / H)":
        return ProcessResult(
            image=ensure_rgb(out_h),
            metrics={
                "Operator": f"{operator} Horizontal",
                "Respon Maks": f"{float(np.abs(resp_h).max()):.4f}",
                "Mean (u8)": f"{out_h.mean():.2f}",
            },
            summary=f"Deteksi tepi {operator} Horizontal selesai menonjolkan tepi mendatar.",
        )
    if direction == "Vertikal (Gy / V)":
        return ProcessResult(
            image=ensure_rgb(out_v),
            metrics={
                "Operator": f"{operator} Vertikal",
                "Respon Maks": f"{float(np.abs(resp_v).max()):.4f}",
                "Mean (u8)": f"{out_v.mean():.2f}",
            },
            summary=f"Deteksi tepi {operator} Vertikal selesai menonjolkan tepi tegak.",
        )

    grid = make_grid(
        [
            ("Grayscale Asli", gray),
            (f"{operator} Horizontal", out_h),
            (f"{operator} Vertikal", out_v),
        ],
        cols=3,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "Operator": f"{operator} (H & V)",
            "Mean Horizontal (u8)": f"{out_h.mean():.2f}",
            "Mean Vertikal (u8)": f"{out_v.mean():.2f}",
        },
        summary=f"Perbandingan tepi {operator} Horizontal dan Vertikal selesai dibuat.",
    )


def register_edge_detection() -> None:
    registry.register(
        AlgorithmSpec(
            id="p4_canny",
            name="Canny Edge Detection",
            pertemuan=4,
            category="Edge Detection",
            description="Deteksi tepi multi-tahap (Gaussian smoothing, gradien, non-maximum suppression, dan hysteresis thresholding).",
            func=_canny_edge,
            params=[
                ParamSpec("threshold1", "Threshold Bawah (T1)", "int", 100, 0, 500, 5),
                ParamSpec("threshold2", "Threshold Atas (T2)", "int", 250, 10, 800, 5),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan4.py",
            learning=LearningInfo(
                pengertian="Algoritma Canny adalah detektor tepi optimal multi-tahap untuk menghasilkan tepi tipis selebar 1 piksel.",
                tujuan="Mengekstrak batas kontur objek secara presisi dengan tingkat noise rendah.",
                cara_kerja="Menghaluskan citra, menghitung gradien, menipiskan tepi (NMS), lalu menyambung tepi lemah yang terhubung tepi kuat (hysteresis).",
                rumus="G = sqrt(Gx^2 + Gy^2),   T_low <= G <= T_high (Hysteresis)",
                langkah=["Tentukan T1 dan T2.", "Jalankan cv2.Canny().", "Amati sensitivitas detail tepi terhadap T1 dan T2."],
                contoh_input="Citra RGB/Grayscale dengan T1=100, T2=250 (atau 700 sesuai eksperimen).",
                hasil_output="Citra biner tepi tipis berwarna putih di atas latar hitam.",
                analisis_perbedaan="Nilai T1/T2 makin tinggi menyisakan hanya tepi paling kontras; nilai kecil menampilkan tekstur halus.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p6_sobel",
            name="Sobel Edge Filter",
            pertemuan=6,
            category="Edge Detection",
            description="Mendeteksi tepi menggunakan kernel gradien Sobel 3x3 berbobot 2 pada piksel tengah.",
            func=_sobel_filter,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan6.py",
            learning=LearningInfo(
                pengertian="Operator Sobel menghitung aproksimasi turunan pertama citra dengan bobot lebih besar di tengah kernel untuk meredam noise.",
                tujuan="Menonjolkan perubahan intensitas tajam pada batas objek secara horizontal dan vertikal.",
                cara_kerja="Mengkonvolusi citra grayscale dengan kernel Gx dan Gy lalu menghitung magnitudo gradien.",
                rumus="G = sqrt(Gx^2 + Gy^2),  Gx=[[-1,0,1],[-2,0,2],[-1,0,1]]",
                langkah=["Konversi ke grayscale.", "Hitung gradien Sobel dengan skimage.filters.sobel.", "Normalisasi hasil ke 0-255."],
                contoh_input="assets/images.jpg.",
                hasil_output="Peta intensitas gradien tepi grayscale.",
                analisis_perbedaan="Lebih tahan terhadap noise ringan dibanding Prewitt karena bobot tengah bernilai 2.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p6_prewitt",
            name="Prewitt Edge Filter",
            pertemuan=6,
            category="Edge Detection",
            description="Mendeteksi tepi menggunakan kernel gradien Prewitt 3x3 berbobot seragam.",
            func=_prewitt_filter,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan6.py",
            learning=LearningInfo(
                pengertian="Operator Prewitt adalah detektor tepi turunan pertama dengan bobot seragam (-1, 0, +1).",
                tujuan="Mengidentifikasi tepi horizontal dan vertikal dengan komputasi sederhana.",
                cara_kerja="Konvolusi kernel Prewitt horizontal dan vertikal diikuti penghitungan magnitudo.",
                rumus="G = sqrt(Gx^2 + Gy^2),  Gx=[[-1,0,1],[-1,0,1],[-1,0,1]]",
                langkah=["Konversi ke grayscale.", "Terapkan skimage.filters.prewitt.", "Visualisasikan peta magnitudo."],
                contoh_input="assets/images.jpg.",
                hasil_output="Citra gradien tepi Prewitt.",
                analisis_perbedaan="Respon tepi diagonal sedikit berbeda dan lebih sensitif terhadap noise dibanding Sobel.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p6_sobel_prewitt",
            name="Perbandingan Sobel vs Prewitt",
            pertemuan=6,
            category="Edge Detection",
            description="Menampilkan citra asli, hasil Sobel, dan hasil Prewitt secara berdampingan.",
            func=_sobel_vs_prewitt,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan6.py",
            learning=LearningInfo(
                pengertian="Komparasi langsung dua operator gradien orde pertama dari praktikum Pertemuan 6.",
                tujuan="Membandingkan ketajaman tepi dan sensitivitas noise antara Sobel dan Prewitt.",
                cara_kerja="Menjalankan filters.sobel dan filters.prewitt pada citra grayscale yang sama lalu menyusunnya dalam 3 panel.",
                rumus="Sobel (bobot tengah 2) vs Prewitt (bobot seragam 1)",
                langkah=["Konversi ke grayscale.", "Hitung Sobel dan Prewitt.", "Tampilkan berdampingan."],
                contoh_input="assets/images.jpg.",
                hasil_output="Grid 3 panel (Original, Sobel, Prewitt).",
                analisis_perbedaan="Sobel sedikit lebih menekankan tepi utama dengan peredaman noise lebih baik.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_directional_edges",
            name="Sobel & Prewitt Directional (H / V)",
            pertemuan=6,
            category="Edge Detection",
            description="Mendeteksi tepi terarah secara terpisah pada arah horizontal (sobel_h/prewitt_h) dan vertikal (sobel_v/prewitt_v).",
            func=_directional_edges,
            params=[
                ParamSpec("operator", "Operator Gradien", "choice", "Sobel", choices=["Sobel", "Prewitt"]),
                ParamSpec(
                    "direction",
                    "Arah Tepi",
                    "choice",
                    "Bandingkan H & V",
                    choices=["Bandingkan H & V", "Horizontal (Gx / H)", "Vertikal (Gy / V)"],
                ),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.7.2-4.7.3 Prewitt & Sobel H/V)",
            learning=LearningInfo(
                pengertian="Deteksi tepi directional memisahkan komponen gradien horizontal dan vertikal untuk menganalisis orientasi garis pada citra.",
                tujuan="Mengisolasi tepi mendatar (horizontal) atau tegak (vertikal) secara spesifik.",
                cara_kerja="Menggunakan skimage.filters.sobel_h / sobel_v atau prewitt_h / prewitt_v, lalu menormalisasi nilai absolutnya ke 0-255.",
                rumus="G_h = I * K_h,   G_v = I * K_v",
                langkah=[
                    "Pilih operator (Sobel atau Prewitt) dan arah (Horizontal, Vertikal, atau keduanya).",
                    "Hitung konvolusi gradien searah pada citra grayscale.",
                    "Visualisasikan magnitudo absolutnya.",
                ],
                contoh_input="assets/images.jpg dengan mode Bandingkan H & V.",
                hasil_output="Peta tepi horizontal, vertikal, atau grid perbandingan 3 panel.",
                analisis_perbedaan="Filter horizontal hanya merespons perubahan intensitas vertikal (garis mendatar), sedangkan filter vertikal merespons garis tegak.",
            ),
        )
    )
