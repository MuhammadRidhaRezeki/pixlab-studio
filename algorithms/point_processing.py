from __future__ import annotations

from typing import Any
import numpy as np

from algorithms.utils import ensure_gray, ensure_rgb, make_grid
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _image_inverse(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    out = (255 - gray).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Rumus": "t(i,j) = 255 - I(i,j)",
            "Range Input": f"{int(gray.min())} - {int(gray.max())}",
            "Range Output": f"{int(out.min())} - {int(out.max())}",
        },
        summary="Transformasi Image Inverse (Negatif) berhasil diterapkan.",
    )


def _brightness(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    delta = int(params.get("delta", 50))
    out = np.clip(gray.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Nilai Tambah (c)": f"{delta:+d}",
            "Mean Sebelum -> Sesudah": f"{gray.mean():.1f} -> {out.mean():.1f}",
            "Range Output": f"{int(out.min())} - {int(out.max())}",
        },
        summary=f"Brightness T(x) = clip(x {delta:+d}, 0, 255) berhasil diterapkan.",
    )


def _power_law(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    gamma = max(0.05, float(params.get("gamma", 0.5)))
    c = max(0.05, float(params.get("c", 1.0)))
    norm_mode = str(params.get("norm_mode", "255"))

    arr = gray.astype(np.float64)
    denom = float(arr.max()) if norm_mode == "max" and arr.max() > 0 else 255.0
    r = arr / denom
    s = c * np.power(r, gamma) * 255.0
    out = np.clip(np.rint(s), 0, 255).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Gamma": f"{gamma:.2f}",
            "Konstanta c": f"{c:.2f}",
            "Normalisasi": f"r / {denom:.0f}",
            "Mean Sebelum -> Sesudah": f"{gray.mean():.1f} -> {out.mean():.1f}",
        },
        summary=f"Power-Law / Gamma Correction (gamma={gamma:.2f}, c={c:.2f}) selesai.",
    )


def _compare_point_ops(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    delta = int(params.get("delta", 50))
    g1 = max(0.05, float(params.get("gamma_1", 0.5)))
    g2 = max(0.05, float(params.get("gamma_2", 2.5)))

    inv = (255 - gray).astype(np.uint8)
    br = np.clip(gray.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    r = gray.astype(np.float64) / 255.0
    out_g1 = np.clip(np.rint(np.power(r, g1) * 255.0), 0, 255).astype(np.uint8)
    out_g2 = np.clip(np.rint(np.power(r, g2) * 255.0), 0, 255).astype(np.uint8)

    grid = make_grid(
        [
            ("Input Grayscale", gray),
            ("Image Inverse (255 - I)", inv),
            (f"Brightness (x {delta:+d})", br),
            (f"Gamma = {g1:.2f} (Lebih Terang)", out_g1),
            (f"Gamma = {g2:.2f} (Lebih Gelap)", out_g2),
        ],
        cols=3,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "Brightness": f"{delta:+d}",
            "Gamma 1": f"{g1:.2f}",
            "Gamma 2": f"{g2:.2f}",
        },
        summary="Perbandingan Inverse, Brightness, dan Dual Gamma selesai dibuat.",
    )


def _log_transform(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    mode = str(params.get("mode", "Log Transformation"))
    scale = max(0.1, float(params.get("scale", 1.0)))

    if mode == "Inverse Log Transformation":
        r_norm = gray / 255.0
        raw = np.expm1(r_norm * np.log(256.0) * scale)
        mx = float(raw.max()) if raw.max() > 0 else 1.0
        out = np.clip(np.rint(raw / mx * 255.0), 0, 255).astype(np.uint8)
        formula_used = "s = exp(r / c) - 1 (dinormalisasi ke 0-255)"
    else:
        c = (255.0 / np.log(1.0 + max(1.0, float(gray.max())))) * scale
        out = np.clip(np.rint(c * np.log1p(gray)), 0, 255).astype(np.uint8)
        formula_used = f"s = {c:.2f} * log(1 + r)"

    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Mode": mode,
            "Skala": f"{scale:.2f}",
            "Rumus": formula_used,
            "Mean Sebelum -> Sesudah": f"{gray.mean():.1f} -> {out.mean():.1f}",
        },
        summary=f"{mode} (skala={scale:.2f}) berhasil diterapkan.",
    )


def _histogram_equalization(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
    cdf = hist.cumsum().astype(np.float64)
    cdf_masked = np.ma.masked_equal(cdf, 0)
    if cdf_masked.max() > cdf_masked.min():
        cdf_norm = (cdf_masked - cdf_masked.min()) * 255.0 / (cdf_masked.max() - cdf_masked.min())
        lut = np.ma.filled(cdf_norm, 0).astype(np.uint8)
    else:
        lut = np.arange(256, dtype=np.uint8)
    out = lut[gray]
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Mean Sebelum -> Sesudah": f"{gray.mean():.1f} -> {out.mean():.1f}",
            "Std Dev Sebelum -> Sesudah": f"{gray.std():.1f} -> {out.std():.1f}",
            "Rentang Output": f"{int(out.min())} - {int(out.max())}",
        },
        summary="Histogram Equalization berbasis CDF berhasil meratakan distribusi intensitas citra.",
        plot_data={"type": "histogram", "gray": out, "bins": 256, "title": "Histogram Setelah Equalization"},
    )


def _contrast_stretching(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    p_low = float(params.get("p_low", 2.0))
    p_high = float(params.get("p_high", 98.0))
    if p_high <= p_low:
        p_high = min(100.0, p_low + 1.0)

    a = float(np.percentile(gray, p_low))
    b = float(np.percentile(gray, p_high))
    if b > a:
        stretched = (gray - a) * (255.0 / (b - a))
        out = np.clip(np.rint(stretched), 0, 255).astype(np.uint8)
    else:
        out = gray.astype(np.uint8)

    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Persentil [Low, High]": f"[{p_low:.1f}%, {p_high:.1f}%]",
            "Intensitas [a, b]": f"[{a:.1f}, {b:.1f}]",
            "Std Dev Sebelum -> Sesudah": f"{gray.std():.1f} -> {out.std():.1f}",
            "Rentang Output": f"{int(out.min())} - {int(out.max())}",
        },
        summary=f"Contrast Stretching memetakan [{a:.1f}, {b:.1f}] ke [0, 255].",
        plot_data={"type": "histogram", "gray": out, "bins": 256, "title": "Histogram Setelah Contrast Stretching"},
    )


def register_point_processing() -> None:
    registry.register(
        AlgorithmSpec(
            id="p7_inverse",
            name="Image Inverse (Negative)",
            pertemuan=7,
            category="Point Processing",
            description="Membalik seluruh nilai intensitas keabuan piksel menggunakan t(i,j) = L - 1 - I(i,j).",
            func=_image_inverse,
            params=[],
            default_sample="pertemuan7/image.png",
            source_file="pertemuan7/imageinverse.py",
            learning=LearningInfo(
                pengertian="Image Inverse (citra negatif) membalik piksel terang menjadi gelap dan gelap menjadi terang.",
                tujuan="Memperjelas detail terang/putih yang tertanam dalam area dominan gelap (seperti citra radiologi/medis).",
                cara_kerja="Mengurangkan setiap nilai piksel grayscale 8-bit terhadap nilai maksimum 255.",
                rumus="t(i, j) = L - 1 - I(i, j) = 255 - I(i, j)",
                langkah=["Ubah citra ke grayscale 8-bit.", "Hitung 255 - I untuk setiap piksel.", "Konversi ke uint8."],
                contoh_input="pertemuan7/image.png atau pertemuan7/otak.png.",
                hasil_output="Citra negatif seperti film rontgen terbalik.",
                analisis_perbedaan="Histogram citra terbalik sempurna secara horizontal terhadap titik tengah 127.5.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p7_brightness",
            name="Brightness Transformation (T(x) = x + c)",
            pertemuan=7,
            category="Point Processing",
            description="Menggeser tingkat kecerahan seluruh piksel dengan konstanta c dan clipping aman 0-255.",
            func=_brightness,
            params=[
                ParamSpec("delta", "Nilai Brightness (c)", "int", 50, -255, 255, 5),
            ],
            default_sample="pertemuan7/image.png",
            source_file="pertemuan7/50pixel.py & gabungan_transformasi.py",
            learning=LearningInfo(
                pengertian="Transformasi titik linear yang menambah atau mengurangi nilai intensitas setiap piksel sebesar konstanta c.",
                tujuan="Memperbaiki citra yang terlalu gelap (underexposed) atau terlalu terang (overexposed).",
                cara_kerja="Konversi ke int16 untuk mencegah integer overflow, tambahkan nilai delta, lalu batasi (clip) ke [0, 255].",
                rumus="T(x) = clip(x + c, 0, 255)",
                langkah=["Ubah citra ke int16.", "Tambahkan konstanta brightness c.", "Lakukan np.clip(0, 255) dan ubah ke uint8."],
                contoh_input="pertemuan7/image.png dengan c = +50.",
                hasil_output="Citra lebih terang (c > 0) atau lebih gelap (c < 0).",
                analisis_perbedaan="Histogram bergeser ke kanan saat c positif dan ke kiri saat c negatif; nilai ekstrim mengalami saturasi di 0 atau 255.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p7_gamma",
            name="Power-Law / Gamma Correction",
            pertemuan=7,
            category="Point Processing",
            description="Transformasi non-linear s = c * r^gamma untuk mengatur rentang dinamis area gelap atau terang.",
            func=_power_law,
            params=[
                ParamSpec("gamma", "Gamma", "float", 0.5, 0.1, 5.0, 0.05),
                ParamSpec("c", "Konstanta c", "float", 1.0, 0.1, 2.5, 0.05),
                ParamSpec("norm_mode", "Normalisasi r", "choice", "255", choices=["255", "max"]),
            ],
            default_sample="pertemuan7/otak.png",
            source_file="pertemuan7/gamma.py & gabungan_transformasi.py",
            learning=LearningInfo(
                pengertian="Transformasi Power-Law (koreksi gamma) memetakan intensitas piksel secara non-linear menggunakan pangkat gamma.",
                tujuan="Memperluas detail di area gelap (gamma < 1) atau menekan area terlalu terang/washed-out (gamma > 1).",
                cara_kerja="Normalisasi piksel ke [0,1], pangkatkan dengan gamma, kalikan c dan 255, lalu clip ke [0,255].",
                rumus="s = c * (r / r_norm)^gamma * 255",
                langkah=["Normalisasi intensitas r ke [0, 1].", "Hitung c * (r ^ gamma) * 255.", "Bulatkan dan clip ke uint8."],
                contoh_input="pertemuan7/otak.png dengan gamma = 0.5.",
                hasil_output="Citra terkoreksi gamma.",
                analisis_perbedaan="Gamma < 1 mencerahkan bayangan secara halus tanpa saturasi ekstrem; gamma > 1 menggelapkan dan meningkatkan kontras highlight.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p7_compare_all",
            name="Perbandingan Transformasi Point Processing",
            pertemuan=7,
            category="Point Processing",
            description="Menampilkan Input, Inverse, Brightness, Gamma < 1, dan Gamma > 1 dalam satu grid perbandingan.",
            func=_compare_point_ops,
            params=[
                ParamSpec("delta", "Brightness (c)", "int", 50, -150, 150, 5),
                ParamSpec("gamma_1", "Gamma 1 (< 1)", "float", 0.5, 0.1, 1.5, 0.05),
                ParamSpec("gamma_2", "Gamma 2 (> 1)", "float", 2.5, 1.0, 5.0, 0.1),
            ],
            default_sample="pertemuan7/image.png",
            source_file="Teori/pertemuan8..py & pertemuan7/gabungan_transformasi.py",
            learning=LearningInfo(
                pengertian="Perbandingan visual seluruh transformasi titik dari materi Pertemuan 7.",
                tujuan="Memahami perbedaan dampak visual antara Inverse, Brightness linear, dan Gamma non-linear.",
                cara_kerja="Menjalankan ketiga fungsi secara paralel pada citra grayscale yang sama lalu menampilkannya dalam grid.",
                rumus="Inverse, T(x)=x+c, dan s=r^gamma",
                langkah=["Konversi ke grayscale.", "Hitung Inverse, Brightness, Gamma 1, dan Gamma 2.", "Susun berdampingan."],
                contoh_input="pertemuan7/image.png.",
                hasil_output="Grid 5 panel perbandingan point processing.",
                analisis_perbedaan="Memperlihatkan perbedaan pergeseran linear (Brightness) vs kompresi/ekspansi kurva (Gamma).",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch5_log_transform",
            name="Log & Inverse Log Transformation",
            pertemuan=7,
            category="Point Processing",
            description="Transformasi logaritmik untuk memperluas detail area gelap (Log) atau memperluas detail area terang (Inverse Log).",
            func=_log_transform,
            params=[
                ParamSpec(
                    "mode",
                    "Mode Transformasi",
                    "choice",
                    "Log Transformation",
                    choices=["Log Transformation", "Inverse Log Transformation"],
                ),
                ParamSpec("scale", "Faktor Skala", "float", 1.0, 0.3, 2.0, 0.05),
            ],
            default_sample="pertemuan7/otak.png",
            source_file="ModulUtama.pdf (Ch. 5.5 Log Transformation)",
            learning=LearningInfo(
                pengertian="Transformasi logaritmik memetakan rentang sempit piksel gelap menjadi rentang lebih lebar sambil memampatkan piksel terang.",
                tujuan="Memperlihatkan detail halus pada area gelap (atau sebaliknya pada area terang dengan Inverse Log).",
                cara_kerja="Menerapkan s = c * log(1 + r) untuk mode Log atau fungsi eksponensial ternormalisasi untuk Inverse Log.",
                rumus="Log: s = c * log(1 + r),   c = 255 / log(1 + max(r))",
                langkah=[
                    "Konversi citra ke grayscale float64.",
                    "Hitung konstanta skala c berdasarkan intensitas maksimum.",
                    "Terapkan log(1 + r) atau inverse log lalu clip ke uint8.",
                ],
                contoh_input="pertemuan7/otak.png atau spektrum FFT.",
                hasil_output="Citra dengan rentang dinamis area gelap/terang yang diperluas.",
                analisis_perbedaan="Log Transformation mencerahkan area gelap secara drastis; Inverse Log menekan area gelap dan menonjolkan highlight.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch5_hist_equalization",
            name="Histogram Equalization (CDF)",
            pertemuan=7,
            category="Point Processing",
            description="Meratakan distribusi histogram citra secara otomatis menggunakan Cumulative Distribution Function (CDF) untuk meningkatkan kontras global.",
            func=_histogram_equalization,
            params=[],
            default_sample="pertemuan2/greyscale.png",
            source_file="ModulUtama.pdf (Ch. 5.6 Histogram Equalization)",
            learning=LearningInfo(
                pengertian="Histogram Equalization adalah teknik peningkatan kontras global yang memetakan intensitas piksel agar histogram output mendekati distribusi seragam.",
                tujuan="Meningkatkan kontras secara otomatis pada citra yang terlalu gelap, terlalu terang, atau berkontras rendah (washed-out).",
                cara_kerja="Menghitung histogram 256-bin, menghitung CDF kumulatif, menormalisasi CDF ke [0, 255] sebagai Look-Up Table (LUT), lalu memetakan setiap piksel.",
                rumus="s_k = round((CDF(r_k) - CDF_min) / (N - CDF_min) * 255)",
                langkah=[
                    "Hitung histogram frekuensi 256 level.",
                    "Hitung Cumulative Distribution Function (CDF).",
                    "Normalisasi CDF ke [0, 255] dan petakan ulang seluruh piksel citra.",
                ],
                contoh_input="pertemuan2/greyscale.png atau citra berkontras rendah.",
                hasil_output="Citra berkontras tinggi dengan histogram yang lebih merata.",
                analisis_perbedaan="Kontras global meningkat signifikan (standar deviasi naik), namun pada area latar seragam noise bisa ikut terangkat.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch5_contrast_stretching",
            name="Contrast Stretching (Linear / Percentile)",
            pertemuan=7,
            category="Point Processing",
            description="Merentangkan rentang intensitas aktif [a, b] berbasis persentil secara linear ke seluruh rentang [0, 255].",
            func=_contrast_stretching,
            params=[
                ParamSpec("p_low", "Persentil Bawah (%)", "float", 2.0, 0.0, 30.0, 0.5),
                ParamSpec("p_high", "Persentil Atas (%)", "float", 98.0, 70.0, 100.0, 0.5),
            ],
            default_sample="pertemuan7/image.png",
            source_file="ModulUtama.pdf (Ch. 5.7 Contrast Stretching)",
            learning=LearningInfo(
                pengertian="Contrast Stretching (normalisasi rentang dinamis) memperluas jangkauan intensitas piksel citra agar memanfaatkan penuh rentang 0-255.",
                tujuan="Memperbaiki citra berkontras sempit tanpa mengubah bentuk kurva histogram secara non-linear.",
                cara_kerja="Menentukan batas intensitas bawah (a) dan atas (b) berdasarkan persentil (misal 2% dan 98%), lalu memetakan [a, b] ke [0, 255].",
                rumus="s = clip((r - a) * 255 / (b - a), 0, 255)",
                langkah=[
                    "Hitung nilai intensitas persentil bawah a dan atas b.",
                    "Terapkan penskalaan linear (r - a) * 255 / (b - a).",
                    "Clip hasil ke [0, 255] uint8.",
                ],
                contoh_input="Citra berkontras rendah dengan persentil 2% - 98% (atau 0% - 100% untuk min-max murni).",
                hasil_output="Citra lebih kontras dengan warna hitam dan putih yang lebih tegas.",
                analisis_perbedaan="Berbeda dengan Histogram Equalization, Contrast Stretching mempertahankan proporsi kecerahan relatif antar wilayah.",
            ),
        )
    )
