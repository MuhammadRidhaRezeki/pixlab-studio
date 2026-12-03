from __future__ import annotations

from typing import Any
import numpy as np
from scipy import ndimage as ndi

from algorithms.utils import ensure_gray, ensure_odd, ensure_rgb, normalize_to_uint8
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _mean_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    ksize = ensure_odd(int(params.get("kernel_size", 5)), minimum=3)
    kernel = np.ones((ksize, ksize), dtype=np.float64) / float(ksize * ksize)
    filtered = ndi.convolve(gray, kernel, mode="reflect")
    out = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Kernel": f"{ksize} x {ksize} (bobot 1/{ksize * ksize})",
            "Std Dev Sebelum -> Sesudah": f"{gray.std():.2f} -> {out.std():.2f}",
            "Mean": f"{out.mean():.2f}",
        },
        summary=f"Mean Filter ({ksize}x{ksize}) berhasil menghaluskan citra.",
    )


def _median_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    ksize = ensure_odd(int(params.get("kernel_size", 5)), minimum=3)
    out = ndi.median_filter(gray, size=ksize).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Ukuran Jendela": f"{ksize} x {ksize}",
            "Std Dev Sebelum -> Sesudah": f"{gray.std():.2f} -> {out.std():.2f}",
            "Median Global": f"{float(np.median(out)):.1f}",
        },
        summary=f"Median Filter ({ksize}x{ksize}) berhasil meredam noise impuls tanpa mengaburkan tepi.",
    )


def _max_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    ksize = ensure_odd(int(params.get("kernel_size", 5)), minimum=3)
    out = ndi.maximum_filter(gray, size=ksize).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Ukuran Jendela": f"{ksize} x {ksize}",
            "Mean Sebelum -> Sesudah": f"{gray.mean():.2f} -> {out.mean():.2f}",
            "Min / Max Output": f"{int(out.min())} / {int(out.max())}",
        },
        summary=f"Max Filter ({ksize}x{ksize}) berhasil menonjolkan piksel paling terang (meredam pepper noise).",
    )


def _min_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    ksize = ensure_odd(int(params.get("kernel_size", 5)), minimum=3)
    out = ndi.minimum_filter(gray, size=ksize).astype(np.uint8)
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Ukuran Jendela": f"{ksize} x {ksize}",
            "Mean Sebelum -> Sesudah": f"{gray.mean():.2f} -> {out.mean():.2f}",
            "Min / Max Output": f"{int(out.min())} / {int(out.max())}",
        },
        summary=f"Min Filter ({ksize}x{ksize}) berhasil menonjolkan piksel paling gelap (meredam salt noise).",
    )


def _laplacian_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    mode = str(params.get("output_mode", "Respon Tepi (Absolut)"))
    alpha = float(params.get("sharpen_weight", 0.5))

    lap = ndi.laplace(gray)
    if mode == "Penajaman (Sharpening)":
        sharp = gray - alpha * lap
        out = np.clip(np.rint(sharp), 0, 255).astype(np.uint8)
    elif mode == "Normalisasi Bertanda":
        out = normalize_to_uint8(lap)
    else:
        out = normalize_to_uint8(np.abs(lap))

    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Mode Output": mode,
            "Min / Max Respon": f"{lap.min():.1f} / {lap.max():.1f}",
            "Bobot Sharpening": f"{alpha:.2f}" if mode == "Penajaman (Sharpening)" else "-",
        },
        summary=f"Laplacian Filter ({mode}) berhasil menghitung turunan orde kedua citra.",
    )


def _log_filter(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image).astype(np.float64)
    sigma = max(0.2, float(params.get("sigma", 1.5)))
    mode = str(params.get("output_mode", "Respon Tepi (Absolut)"))

    log_resp = ndi.gaussian_laplace(gray, sigma=sigma)
    if mode == "Normalisasi Bertanda":
        out = normalize_to_uint8(log_resp)
    else:
        out = normalize_to_uint8(np.abs(log_resp))

    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Sigma Gaussian": f"{sigma:.2f}",
            "Mode Output": mode,
            "Min / Max Respon": f"{log_resp.min():.2f} / {log_resp.max():.2f}",
        },
        summary=f"Laplacian of Gaussian (LoG, sigma={sigma:.2f}) selesai diterapkan.",
    )


def register_spatial_filters() -> None:
    registry.register(
        AlgorithmSpec(
            id="ch4_mean_filter",
            name="Mean Filter (Averaging)",
            pertemuan=6,
            category="Spatial Filtering",
            description="Menghaluskan citra dengan mengganti setiap piksel dengan nilai rata-rata lingkungan kernel k x k.",
            func=_mean_filter,
            params=[
                ParamSpec("kernel_size", "Ukuran Kernel (ganjil)", "int", 5, 3, 21, 2, odd_only=True),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.3 Mean Filter)",
            learning=LearningInfo(
                pengertian="Mean filter adalah filter spasial linear low-pass yang menghitung rata-rata aritmetika piksel di dalam jendela konvolusi.",
                tujuan="Meredam noise acak (Gaussian noise) dan menghaluskan variasi intensitas halus pada citra.",
                cara_kerja="Mengkonvolusi citra dengan kernel berukuran k x k yang seluruh elemennya bernilai 1 / (k^2).",
                rumus="g(x, y) = (1 / k^2) * sum_{s,t} f(x + s, y + t)",
                langkah=[
                    "Buat kernel rata-rata berukuran k x k dengan bobot 1/k^2.",
                    "Lakukan konvolusi 2D (scipy.ndimage.convolve) pada citra grayscale.",
                    "Konversi hasil ke rentang uint8 [0, 255].",
                ],
                contoh_input="Citra grayscale dengan kernel 5x5.",
                hasil_output="Citra lebih halus dengan penurunan standar deviasi noise.",
                analisis_perbedaan="Makin besar ukuran kernel, noise makin halus namun ketajaman tepi juga ikut mengabur.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_median_filter",
            name="Median Filter",
            pertemuan=6,
            category="Spatial Filtering",
            description="Filter non-linear yang mengganti setiap piksel dengan nilai tengah (median) dari tetangganya untuk menghapus salt-and-pepper noise.",
            func=_median_filter,
            params=[
                ParamSpec("kernel_size", "Ukuran Jendela (ganjil)", "int", 5, 3, 21, 2, odd_only=True),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.4 Median Filter)",
            learning=LearningInfo(
                pengertian="Median filter adalah filter urutan statistik non-linear yang mengurutkan piksel tetangga lalu memilih nilai tengahnya.",
                tujuan="Menghilangkan noise impuls (salt-and-pepper) secara efektif sambil mempertahankan ketajaman tepi objek.",
                cara_kerja="Pada setiap piksel, seluruh intensitas dalam jendela k x k diurutkan dan nilai median menggantikan piksel pusat.",
                rumus="g(x, y) = median{ f(x + s, y + t) | (s, t) in W }",
                langkah=[
                    "Tentukan ukuran jendela k x k ganjil.",
                    "Jalankan scipy.ndimage.median_filter pada citra grayscale.",
                    "Amati berkurangnya bintik noise tanpa blurring berlebih pada tepi.",
                ],
                contoh_input="Citra grayscale dengan jendela 5x5.",
                hasil_output="Citra bersih dari noise impuls dengan tepi tetap terjaga.",
                analisis_perbedaan="Berbeda dari Mean Filter, nilai ekstrem (0 atau 255) tidak menggeser nilai median sehingga tepi tetap tajam.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_max_filter",
            name="Max Filter",
            pertemuan=6,
            category="Spatial Filtering",
            description="Filter urutan statistik yang memilih intensitas maksimum di dalam jendela k x k untuk menonjolkan fitur terang dan meredam pepper noise.",
            func=_max_filter,
            params=[
                ParamSpec("kernel_size", "Ukuran Jendela (ganjil)", "int", 5, 3, 21, 2, odd_only=True),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.5 Max Filter)",
            learning=LearningInfo(
                pengertian="Max filter adalah filter non-linear yang mengganti setiap piksel dengan nilai maksimum di lingkungan sekitarnya.",
                tujuan="Menemukan titik paling terang pada citra dan menghilangkan noise gelap (pepper noise).",
                cara_kerja="Menggeser jendela k x k di seluruh citra dan mengambil nilai piksel terbesar menggunakan scipy.ndimage.maximum_filter.",
                rumus="g(x, y) = max{ f(x + s, y + t) | (s, t) in W }",
                langkah=[
                    "Konversi citra ke grayscale.",
                    "Terapkan scipy.ndimage.maximum_filter dengan ukuran k x k.",
                    "Bandingkan kenaikan rata-rata intensitas sebelum dan sesudah.",
                ],
                contoh_input="Citra grayscale dengan jendela 5x5.",
                hasil_output="Citra lebih terang dengan area objek cerah melebar.",
                analisis_perbedaan="Bintik gelap kecil hilang, namun objek terang terlihat membesar (ekuivalen dilasi grayscale).",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_min_filter",
            name="Min Filter",
            pertemuan=6,
            category="Spatial Filtering",
            description="Filter urutan statistik yang memilih intensitas minimum di dalam jendela k x k untuk menonjolkan fitur gelap dan meredam salt noise.",
            func=_min_filter,
            params=[
                ParamSpec("kernel_size", "Ukuran Jendela (ganjil)", "int", 5, 3, 21, 2, odd_only=True),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.6 Min Filter)",
            learning=LearningInfo(
                pengertian="Min filter adalah filter non-linear yang mengganti setiap piksel dengan nilai minimum di lingkungan sekitarnya.",
                tujuan="Menemukan titik paling gelap pada citra dan menghilangkan noise terang (salt noise).",
                cara_kerja="Menggeser jendela k x k di seluruh citra dan mengambil nilai piksel terkecil menggunakan scipy.ndimage.minimum_filter.",
                rumus="g(x, y) = min{ f(x + s, y + t) | (s, t) in W }",
                langkah=[
                    "Konversi citra ke grayscale.",
                    "Terapkan scipy.ndimage.minimum_filter dengan ukuran k x k.",
                    "Bandingkan penurunan rata-rata intensitas sebelum dan sesudah.",
                ],
                contoh_input="Citra grayscale dengan jendela 5x5.",
                hasil_output="Citra lebih gelap dengan area gelap melebar.",
                analisis_perbedaan="Bintik putih kecil hilang, namun objek gelap terlihat membesar (ekuivalen erosi grayscale).",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_laplacian_filter",
            name="Laplacian Filter (2nd Derivative)",
            pertemuan=6,
            category="Spatial Filtering",
            description="Filter turunan orde kedua isotropik untuk deteksi tepi segala arah atau penajaman (sharpening) citra.",
            func=_laplacian_filter,
            params=[
                ParamSpec(
                    "output_mode",
                    "Mode Visualisasi",
                    "choice",
                    "Respon Tepi (Absolut)",
                    choices=["Respon Tepi (Absolut)", "Normalisasi Bertanda", "Penajaman (Sharpening)"],
                ),
                ParamSpec("sharpen_weight", "Bobot Penajaman (alpha)", "float", 0.5, 0.1, 2.0, 0.1),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.7.4 Laplacian Filter)",
            learning=LearningInfo(
                pengertian="Operator Laplacian adalah filter turunan spasial orde kedua yang bersifat isotropik (invarian terhadap rotasi).",
                tujuan="Mendeteksi tepi dari segala arah sekaligus atau mempertajam detail citra.",
                cara_kerja="Menghitung jumlah turunan kedua terhadap sumbu x dan y menggunakan scipy.ndimage.laplace.",
                rumus="nabla^2 f = d^2f/dx^2 + d^2f/dy^2,   g_sharp = f - alpha * nabla^2 f",
                langkah=[
                    "Konversi citra ke grayscale float64.",
                    "Hitung respon Laplacian dengan scipy.ndimage.laplace().",
                    "Visualisasikan magnitudo tepi atau kurangkan dari citra asli untuk sharpening.",
                ],
                contoh_input="Citra grayscale dengan mode Respon Tepi atau Penajaman.",
                hasil_output="Peta tepi turunan kedua atau citra yang lebih tajam.",
                analisis_perbedaan="Sangat sensitif terhadap noise karena menggunakan turunan kedua; untuk citra bernoise lebih baik memakai LoG.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch4_log_filter",
            name="Laplacian of Gaussian (LoG)",
            pertemuan=6,
            category="Spatial Filtering",
            description="Menggabungkan penghalusan Gaussian (sigma) dengan operator Laplacian untuk deteksi tepi orde kedua yang tahan noise.",
            func=_log_filter,
            params=[
                ParamSpec("sigma", "Sigma Gaussian", "float", 1.5, 0.3, 6.0, 0.1),
                ParamSpec(
                    "output_mode",
                    "Mode Visualisasi",
                    "choice",
                    "Respon Tepi (Absolut)",
                    choices=["Respon Tepi (Absolut)", "Normalisasi Bertanda"],
                ),
            ],
            default_sample="assets/images.jpg",
            source_file="ModulUtama.pdf (Ch. 4.7.5 Laplacian of Gaussian)",
            learning=LearningInfo(
                pengertian="Laplacian of Gaussian (LoG) menerapkan Gaussian smoothing sebelum operator Laplacian dalam satu kernel terpadu (Mexican Hat).",
                tujuan="Mendeteksi tepi orde kedua sambil meredam sensitivitas Laplacian terhadap noise frekuensi tinggi.",
                cara_kerja="Menggunakan scipy.ndimage.gaussian_laplace dengan parameter standar deviasi sigma.",
                rumus="LoG(x, y) = -(1 / (pi * sigma^4)) * [1 - (x^2+y^2)/(2*sigma^2)] * exp(-(x^2+y^2)/(2*sigma^2))",
                langkah=[
                    "Pilih nilai sigma Gaussian (makin besar makin halus).",
                    "Jalankan scipy.ndimage.gaussian_laplace(gray, sigma).",
                    "Normalisasi hasil ke rentang 0-255 untuk visualisasi.",
                ],
                contoh_input="Citra grayscale dengan sigma = 1.5.",
                hasil_output="Peta respon tepi LoG yang jauh lebih bersih dari noise dibanding Laplacian murni.",
                analisis_perbedaan="Sigma kecil menangkap detail tepi halus; sigma besar hanya menonjolkan kontur struktur utama.",
            ),
        )
    )
