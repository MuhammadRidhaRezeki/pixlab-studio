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
