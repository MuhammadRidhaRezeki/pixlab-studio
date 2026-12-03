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
    registry.register(
        AlgorithmSpec(
            id="p8_fft_spectrum",
            name="2D FFT & Magnitude Spectrum",
            pertemuan=8,
            category="Frequency Domain (FFT)",
            description="Mengubah citra ke domain frekuensi menggunakan scipy.fft.fft2 dan menampilkan spektrum magnitudo logaritmik.",
            func=_fft_spectrum,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan8.py",
            learning=LearningInfo(
                pengertian="Fast Fourier Transform 2D mendekomposisi citra spasial menjadi komponen frekuensi sinus dan kosinus.",
                tujuan="Menganalisis distribusi energi frekuensi rendah (area halus) dan frekuensi tinggi (tepi/noise).",
                cara_kerja="Menghitung fft2, menggeser frekuensi nol ke tengah dengan fftshift, lalu menerapkan skala log 20*log(|F|+1).",
                rumus="M(u, v) = 20 * log(|F_shift(u, v)| + 1)",
                langkah=["Konversi ke grayscale float32.", "Hitung fft.fft2 dan fft.fftshift.", "Hitung magnitudo skala logaritmik."],
                contoh_input="assets/images.jpg.",
                hasil_output="Citra spektrum frekuensi dengan titik paling terang di pusat (komponen DC).",
                analisis_perbedaan="Titik terang di pusat mewakili rata-rata intensitas; pola garis di luar pusat mewakili orientasi tepi pada citra.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p8_ifft",
            name="Inverse FFT Reconstruction (IFFT)",
            pertemuan=8,
            category="Frequency Domain (FFT)",
            description="Mengembalikan spektrum frekuensi FFT 2D ke domain spasial menggunakan ifftshift dan ifft2.",
            func=_ifft_reconstruct,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan8.py",
            learning=LearningInfo(
                pengertian="Inverse FFT adalah transformasi balik dari domain frekuensi kembali ke domain spasial.",
                tujuan="Memverifikasi sifat invertibel Transformasi Fourier 2D tanpa kehilangan informasi.",
                cara_kerja="Menerapkan fft2 -> fftshift -> ifftshift -> ifft2 lalu mengambil nilai absolutnya.",
                rumus="f(x, y) = |IFFT2(ifftshift(F_shift(u, v)))|",
                langkah=["Lakukan Forward FFT2.", "Kembalikan kuadran dengan ifftshift.", "Rekonstruksi citra dengan ifft2 dan hitung MSE."],
                contoh_input="assets/images.jpg.",
                hasil_output="Citra spasial identik dengan citra asli (MSE mendekati 0).",
                analisis_perbedaan="Kesalahan rekonstruksi mendekati nol karena belum ada mask filter yang memotong spektrum.",
            ),
        )
    )

    freq_specs = [
        ("p8_ilpf", "Ideal Low-Pass Filter (ILPF)", "lpf", "ideal", "Meloloskan seluruh frekuensi dengan jarak D(u,v) <= D0 dan memotong tajam di atasnya.", "H(u,v) = 1 jika D <= D0, 0 selainnya", False),
        ("p8_blpf", "Butterworth Low-Pass Filter (BLPF)", "lpf", "butterworth", "Filter low-pass dengan transisi halus terkontrol orde n untuk mengurangi efek ringing.", "H(u,v) = 1 / (1 + (D / D0)^(2n))", True),
        ("p8_glpf", "Gaussian Low-Pass Filter (GLPF)", "lpf", "gaussian", "Filter low-pass berbentuk kurva Gaussian tanpa efek ringing sama sekali.", "H(u,v) = exp(-D^2 / (2 * D0^2))", False),
        ("p8_lpf_compare", "Perbandingan Semua Low-Pass Filter", "lpf", "compare", "Membandingkan ILPF, BLPF, dan GLPF secara berdampingan pada D0 yang sama.", "ILPF vs BLPF vs GLPF", True),
        ("p8_ihpf", "Ideal High-Pass Filter (IHPF)", "hpf", "ideal", "Menahan frekuensi rendah (D <= D0) dan meloloskan detail tepi frekuensi tinggi.", "H_IHPF = 1 - H_ILPF", False),
        ("p8_bhpf", "Butterworth High-Pass Filter (BHPF)", "hpf", "butterworth", "Filter high-pass halus dengan orde n untuk penajaman tepi minim ringing.", "H_BHPF = 1 - H_BLPF", True),
        ("p8_ghpf", "Gaussian High-Pass Filter (GHPF)", "hpf", "gaussian", "Filter high-pass Gaussian murni tanpa artefak ringing.", "H_GHPF = 1 - H_GLPF", False),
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

    registry.register(
        AlgorithmSpec(
            id="ch6_bandpass_filter",
            name="Bandpass Filter (IBPF / BBPF / GBPF)",
            pertemuan=8,
            category="Frequency Domain (FFT)",
            description="Meloloskan hanya pita frekuensi menengah antara radius D_low dan D_high serta meredam frekuensi sangat rendah maupun sangat tinggi.",
            func=_bandpass_filter,
            params=[
                ParamSpec("filter_type", "Tipe Filter", "choice", "Gaussian", choices=["Ideal", "Butterworth", "Gaussian"]),
                ParamSpec("d_low", "Cut-off Dalam (D_low)", "float", 10.0, 1.0, 100.0, 1.0),
                ParamSpec("d_high", "Cut-off Luar (D_high)", "float", 45.0, 5.0, 180.0, 1.0),
                ParamSpec("order", "Orde Butterworth (n)", "int", 2, 1, 8, 1),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 6.5.7 Bandpass Filters)",
            learning=LearningInfo(
                pengertian="Bandpass Filter adalah kombinasi High-Pass Filter (D_low) dan Low-Pass Filter (D_high) pada domain frekuensi.",
                tujuan="Mengekstrak struktur/tepi berukuran menengah sekaligus menghilangkan perubahan pencahayaan lambat dan noise frekuensi tinggi.",
                cara_kerja="Membangun mask H_BP = H_LPF(D_high) * (1 - H_LPF(D_low)), mengalikannya dengan spektrum FFT, lalu mengembalikannya via IFFT2.",
                rumus="H_BP(u, v) = H_LPF(u, v; D_high) * (1 - H_LPF(u, v; D_low))",
                langkah=[
                    "Hitung FFT2 dan fftshift citra grayscale.",
                    "Bangun mask LPF luar (D_high) dan HPF dalam (D_low).",
                    "Kalikan spektrum dengan mask gabungan lalu lakukan IFFT2.",
                ],
                contoh_input="assets/images.jpg dengan D_low=10, D_high=45.",
                hasil_output="Citra yang hanya mempertahankan detail tepi dan tekstur pada pita frekuensi pilihan.",
                analisis_perbedaan="Menghilangkan komponen DC (latar rata) sekaligus meredam bintik noise halus frekuensi tinggi.",
            ),
        )
    )
