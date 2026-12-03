from __future__ import annotations

from typing import Any
import numpy as np
from scipy import fft

from algorithms.utils import ensure_gray, ensure_rgb, make_grid, normalize_to_uint8
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _distance_matrix(rows: int, cols: int) -> np.ndarray:
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    return np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)


def _apply_freq_mask(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    f_shift = fft.fftshift(fft.fft2(gray.astype(np.float32)))
    f_filtered = f_shift * mask
    rec = np.abs(fft.ifft2(fft.ifftshift(f_filtered)))
    return np.clip(np.rint(rec), 0, 255).astype(np.uint8)


def _fft_spectrum(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float32)
    f_shift = fft.fftshift(fft.fft2(gray))
    mag = 20.0 * np.log(np.abs(f_shift) + 1.0)
    out = normalize_to_uint8(mag)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Dimensi Spektrum": f"{gray.shape[1]} x {gray.shape[0]}",
            "DC Component (Pusat)": f"{float(np.abs(f_shift[gray.shape[0]//2, gray.shape[1]//2])):,.1f}",
            "Skala Magnitudo": "20 * log(|F_shift| + 1)",
        },
        summary="Spektrum magnitudo FFT 2D berhasil dihitung dan digeser ke pusat frekuensi.",
    )


def _ifft_reconstruct(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float32)
    f_shift = fft.fftshift(fft.fft2(gray))
    rec = np.abs(fft.ifft2(fft.ifftshift(f_shift)))
    out = np.clip(np.rint(rec), 0, 255).astype(np.uint8)
    mse = float(np.mean((gray - out.astype(np.float32)) ** 2))
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={"MSE Rekonstruksi": f"{mse:.6f}", "Status": "Lossless Round-trip"},
        summary=f"Rekonstruksi Inverse FFT 2D selesai dengan MSE = {mse:.6f}.",
    )


def _make_lpf_mask(shape: tuple[int, int], kind: str, d0: float, order: int = 2) -> np.ndarray:
    d = _distance_matrix(shape[0], shape[1])
    if kind == "ideal":
        mask = np.zeros(shape, dtype=np.float32)
        mask[d <= d0] = 1.0
        return mask
    if kind == "butterworth":
        return (1.0 / (1.0 + (d / (d0 + 1e-8)) ** (2 * order))).astype(np.float32)
    return np.exp(-(d ** 2) / (2.0 * ((d0 + 1e-8) ** 2))).astype(np.float32)


def _freq_filter(mode: str, kind: str):
    def _run(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
        gray = ensure_gray(image)
        d0 = max(1.0, float(params.get("d0", 30.0)))
        order = max(1, int(params.get("order", 2)))

        if kind == "compare":
            m_i = _make_lpf_mask(gray.shape, "ideal", d0, order)
            m_b = _make_lpf_mask(gray.shape, "butterworth", d0, order)
            m_g = _make_lpf_mask(gray.shape, "gaussian", d0, order)
            if mode == "hpf":
                m_i, m_b, m_g = 1.0 - m_i, 1.0 - m_b, 1.0 - m_g
            r_i = _apply_freq_mask(gray, m_i)
            r_b = _apply_freq_mask(gray, m_b)
            r_g = _apply_freq_mask(gray, m_g)
            tag = "HPF" if mode == "hpf" else "LPF"
            grid = make_grid(
                [
                    ("Citra Asli", gray),
                    (f"Ideal {tag} (D0={d0:.0f})", r_i),
                    (f"Butterworth {tag} (n={order})", r_b),
                    (f"Gaussian {tag} (D0={d0:.0f})", r_g),
                ],
                cols=2,
            )
            return ProcessResult(
                image=grid,
                metrics={"Mode": tag, "Cut-off D0": f"{d0:.1f}", "Orde Butterworth": order},
                summary=f"Perbandingan Ideal, Butterworth, dan Gaussian {tag} (D0={d0:.1f}) selesai.",
            )

        mask = _make_lpf_mask(gray.shape, kind, d0, order)
        if mode == "hpf":
            mask = 1.0 - mask
        out = _apply_freq_mask(gray, mask)
        return ProcessResult(
            image=ensure_rgb(out),
            metrics={
                "Filter": f"{kind.capitalize()} {'HPF' if mode == 'hpf' else 'LPF'}",
                "Radius Cut-off (D0)": f"{d0:.1f}",
                "Orde (n)": order if kind == "butterworth" else "-",
            },
            summary=f"{kind.capitalize()} {'High-Pass' if mode == 'hpf' else 'Low-Pass'} Filter (D0={d0:.1f}) selesai.",
        )

    return _run


def _bandpass_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    d_low = max(1.0, float(params.get("d_low", 10.0)))
    d_high = max(d_low + 2.0, float(params.get("d_high", 45.0)))
    kind = str(params.get("filter_type", "Gaussian"))
    order = max(1, int(params.get("order", 2)))

    kind_key = kind.lower()
    h_outer = _make_lpf_mask(gray.shape, kind_key, d_high, order)
    h_inner = _make_lpf_mask(gray.shape, kind_key, d_low, order)
    mask = np.clip(h_outer * (1.0 - h_inner), 0.0, 1.0).astype(np.float32)

    out = _apply_freq_mask(gray, mask)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Tipe Bandpass": f"{kind} Bandpass",
            "Cut-off Dalam (D_low)": f"{d_low:.1f}",
            "Cut-off Luar (D_high)": f"{d_high:.1f}",
            "Orde Butterworth": order if kind_key == "butterworth" else "-",
        },
        summary=f"{kind} Bandpass Filter meloloskan frekuensi pada pita [{d_low:.1f}, {d_high:.1f}].",
    )


def register_frequency() -> None:
    freq_specs = [
        ("p8_lpf_compare", "Perbandingan Semua Low-Pass Filter", "lpf", "compare", "Membandingkan ILPF, BLPF, dan GLPF secara berdampingan pada D0 yang sama.", "ILPF vs BLPF vs GLPF", True),
        ("p8_hpf_compare", "Perbandingan Semua High-Pass Filter", "hpf", "compare", "Membandingkan IHPF, BHPF, dan GHPF secara berdampingan pada D0 yang sama.", "IHPF vs BHPF vs GHPF", True),
    ]

    for aid, title, mode, kind, desc, formula, has_order in freq_specs:
        p_list = [ParamSpec("d0", "Radius Cut-off (D0)", "float", 30.0, 5.0, 150.0, 1.0)]
        if has_order:
            p_list.append(ParamSpec("order", "Orde Butterworth (n)", "int", 2, 1, 8, 1))
        registry.register(
            AlgorithmSpec(
                id=aid,
                name=title,
                pertemuan=8,
                category="Frequency Domain (FFT)",
                description=desc,
                func=_freq_filter(mode, kind),
                params=p_list,
                default_sample="assets/images.jpg",
                source_file="pertemuan8.py",
                learning=LearningInfo(
                    pengertian=f"{title} adalah penyaringan citra pada domain frekuensi Fourier.",
                    tujuan=desc,
                    cara_kerja="Spektrum F_shift dikalikan elemen-demi-elemen dengan mask H(u,v), kemudian dikembalikan ke domain spasial via IFFT2.",
                    rumus=formula,
                    langkah=["Hitung FFT2 & fftshift.", "Bangun matriks jarak D(u,v) dan mask H(u,v).", "Kalikan F_shift * H lalu lakukan IFFT2."],
                    contoh_input="assets/images.jpg dengan D0 = 30.",
                    hasil_output="Citra halus/blur (LPF) atau citra tepi/detail tinggi (HPF).",
                    analisis_perbedaan="Filter Ideal menimbulkan efek gelombang (ringing), Butterworth lebih halus, dan Gaussian bebas ringing.",
                ),
            )
        )
