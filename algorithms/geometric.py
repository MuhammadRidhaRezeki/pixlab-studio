from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from algorithms.utils import ensure_rgb, make_grid
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry

INTERP_MAP = {
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}


def _zoom_image(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    scale = max(1.0, float(params.get("scale", 2.0)))
    interp_name = str(params.get("interpolation", "INTER_LINEAR"))
    h, w = rgb.shape[:2]
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    out = cv2.resize(rgb, (nw, nh), interpolation=INTERP_MAP.get(interp_name, cv2.INTER_LINEAR))
    return ProcessResult(
        image=out,
        metrics={
            "Dimensi Awal": f"{w} x {h} px",
            "Dimensi Hasil": f"{nw} x {nh} px",
            "Faktor Skala": f"{scale:.2f}x",
            "Interpolasi": interp_name,
        },
        summary=f"Citra diperbesar {scale:.2f}x menjadi {nw}x{nh} px ({interp_name}).",
    )


def _scale_image(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    scale = min(1.0, max(0.05, float(params.get("scale", 0.5))))
    interp_name = str(params.get("interpolation", "INTER_AREA"))
    h, w = rgb.shape[:2]
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    out = cv2.resize(rgb, (nw, nh), interpolation=INTERP_MAP.get(interp_name, cv2.INTER_AREA))
    return ProcessResult(
        image=out,
        metrics={
            "Dimensi Awal": f"{w} x {h} px",
            "Dimensi Hasil": f"{nw} x {nh} px",
            "Faktor Skala": f"{scale:.2f}x",
            "Interpolasi": interp_name,
        },
        summary=f"Citra diperkecil {scale:.2f}x menjadi {nw}x{nh} px ({interp_name}).",
    )


def _dual_scale(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    s1 = max(0.1, float(params.get("scale_1", 1.5)))
    s2 = max(0.05, float(params.get("scale_2", 0.5)))
    h, w = rgb.shape[:2]
    z1 = cv2.resize(rgb, (max(1, int(w * s1)), max(1, int(h * s1))), interpolation=cv2.INTER_CUBIC)
    z2 = cv2.resize(rgb, (max(1, int(w * s2)), max(1, int(h * s2))), interpolation=cv2.INTER_AREA)
    grid = make_grid(
        [
            (f"Original ({w}x{h})", rgb),
            (f"Zoomed {s1:.2f}x CUBIC ({z1.shape[1]}x{z1.shape[0]})", z1),
            (f"Scaled {s2:.2f}x AREA ({z2.shape[1]}x{z2.shape[0]})", z2),
        ],
        cols=3,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "Original": f"{w} x {h}",
            "Zoomed (CUBIC)": f"{z1.shape[1]} x {z1.shape[0]}",
            "Scaled (AREA)": f"{z2.shape[1]} x {z2.shape[0]}",
        },
        summary=f"Perbandingan 2 skala (CUBIC {s1:.2f}x vs AREA {s2:.2f}x) berhasil dibuat.",
    )


def _rotate_image(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    angle = float(params.get("angle", 45.0))
    scale = float(params.get("scale", 1.0))
    h, w = rgb.shape[:2]
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    out = cv2.warpAffine(rgb, mat, (w, h))
    return ProcessResult(
        image=out,
        metrics={
            "Sudut Rotasi": f"{angle:.1f} derajat",
            "Pusat Rotasi": f"({center[0]}, {center[1]})",
            "Skala": f"{scale:.2f}",
        },
        summary=f"Citra dirotasi sebesar {angle:.1f} derajat pada pusat {center}.",
    )


def _translate_image(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    tx = float(params.get("tx", 50.0))
    ty = float(params.get("ty", 30.0))
    h, w = rgb.shape[:2]
    mat = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
    out = cv2.warpAffine(rgb, mat, (w, h))
    return ProcessResult(
        image=out,
        metrics={"Geser X (tx)": f"{tx:.1f} px", "Geser Y (ty)": f"{ty:.1f} px"},
        summary=f"Citra ditranslasi sebesar (tx={tx:.1f}, ty={ty:.1f}).",
    )


def _shear_image(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    shx = float(params.get("shear_x", 0.2))
    shy = float(params.get("shear_y", 0.0))
    h, w = rgb.shape[:2]
    mat = np.array([[1.0, shx, 0.0], [shy, 1.0, 0.0]], dtype=np.float32)
    out = cv2.warpAffine(rgb, mat, (w, h))
    return ProcessResult(
        image=out,
        metrics={"Shear X": f"{shx:.2f}", "Shear Y": f"{shy:.2f}"},
        summary=f"Transformasi shearing diterapkan (shearX={shx:.2f}, shearY={shy:.2f}).",
    )


def _normalize_rgb(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    r, g, b = cv2.split(rgb)
    r_n = cv2.normalize(r.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    g_n = cv2.normalize(g.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    b_n = cv2.normalize(b.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    merged = cv2.merge((r_n, g_n, b_n))
    out = np.clip(merged * 255.0, 0, 255).astype(np.uint8)
    return ProcessResult(
        image=out,
        metrics={
            "R (min..max awal)": f"{int(r.min())}..{int(r.max())}",
            "G (min..max awal)": f"{int(g.min())}..{int(g.max())}",
            "B (min..max awal)": f"{int(b.min())}..{int(b.max())}",
            "Rentang Normalisasi": "0.0 - 1.0 (dipetakan ke 0-255)",
        },
        summary="Normalisasi Min-Max per kanal RGB (R, G, B) berhasil dilakukan.",
    )


def register_geometric() -> None:
    registry.register(
        AlgorithmSpec(
            id="p3_zoom",
            name="Image Zooming (Perbesaran)",
            pertemuan=3,
            category="Geometric Transformation",
            description="Memperbesar dimensi citra dengan faktor skala > 1 menggunakan interpolasi piksel.",
            func=_zoom_image,
            params=[
                ParamSpec("scale", "Faktor Zoom", "float", 2.0, 1.0, 4.0, 0.1),
                ParamSpec("interpolation", "Interpolasi", "choice", "INTER_LINEAR", choices=["INTER_LINEAR", "INTER_CUBIC", "INTER_NEAREST"]),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan3.py",
            learning=LearningInfo(
                pengertian="Zooming adalah transformasi penskalaan ke atas (upscaling) untuk memperbesar resolusi spasial citra.",
                tujuan="Memperbesar ukuran objek/citra sembari menjaga kehalusan tepi melalui interpolasi.",
                cara_kerja="Dimensi baru dihitung (w*s, h*s), lalu piksel baru diestimasi menggunakan interpolasi Bilinear atau Bicubic.",
                rumus="w' = floor(w * s),  h' = floor(h * s),  s > 1",
                langkah=["Tentukan faktor skala > 1.", "Hitung dimensi target.", "Terapkan cv2.resize dengan interpolasi pilihan."],
                contoh_input="Citra RGB dengan scale = 2.0.",
                hasil_output="Citra berdimensi 2x lebih besar pada lebar dan tinggi.",
                analisis_perbedaan="INTER_CUBIC menghasilkan tepi lebih halus daripada INTER_NEAREST yang cenderung kotak-kotak (pixelated).",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p3_scale",
            name="Image Scaling (Pengecilan)",
            pertemuan=3,
            category="Geometric Transformation",
            description="Memperkecil dimensi citra dengan faktor skala < 1 menggunakan interpolasi INTER_AREA.",
            func=_scale_image,
            params=[
                ParamSpec("scale", "Faktor Skala", "float", 0.5, 0.1, 1.0, 0.05),
                ParamSpec("interpolation", "Interpolasi", "choice", "INTER_AREA", choices=["INTER_AREA", "INTER_LINEAR", "INTER_CUBIC"]),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan3.py",
            learning=LearningInfo(
                pengertian="Scaling ke bawah (downscaling) mengurangi jumlah piksel citra secara proporsional.",
                tujuan="Mengurangi resolusi untuk efisiensi komputasi tanpa menimbulkan efek aliasing.",
                cara_kerja="cv2.resize dengan INTER_AREA merata-ratakan area piksel sumber untuk tiap piksel target.",
                rumus="w' = floor(w * s),  h' = floor(h * s),  0 < s < 1",
                langkah=["Pilih faktor skala 0.1–1.0.", "Hitung ukuran baru.", "Lakukan resampling piksel dengan INTER_AREA."],
                contoh_input="Citra RGB dengan scale = 0.5.",
                hasil_output="Citra beresolusi setengah dari ukuran awal.",
                analisis_perbedaan="INTER_AREA mencegah artefak moire saat mengecilkan gambar dibanding sampling titik biasa.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p3_dual_scale",
            name="Dual Scale Comparison (CUBIC vs AREA)",
            pertemuan=3,
            category="Geometric Transformation",
            description="Membandingkan citra asli, hasil zoom (INTER_CUBIC), dan hasil pengecilan (INTER_AREA) secara bersamaan.",
            func=_dual_scale,
            params=[
                ParamSpec("scale_1", "Scale Factor 1 (Zoom)", "float", 1.5, 1.0, 3.0, 0.1),
                ParamSpec("scale_2", "Scale Factor 2 (Shrink)", "float", 0.5, 0.1, 1.0, 0.05),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan3.py",
            learning=LearningInfo(
                pengertian="Eksperimen perbandingan dua faktor penskalaan sekaligus sesuai praktikum Pertemuan 3.",
                tujuan="Melihat perbandingan visual dan dimensi antara upscaling (CUBIC) dan downscaling (AREA).",
                cara_kerja="Menghitung dua versi resize dengan metode interpolasi masing-masing lalu menggabungkannya dalam satu tampilan.",
                rumus="I_1 = resize(I, s_1, CUBIC);  I_2 = resize(I, s_2, AREA)",
                langkah=["Tentukan scale_1 dan scale_2.", "Lakukan kedua resize.", "Susun Original, Zoomed, dan Scaled berdampingan."],
                contoh_input="assets/images.jpg dengan s1=1.5, s2=0.5.",
                hasil_output="Grid 3 panel perbandingan dimensi dan ketajaman.",
                analisis_perbedaan="Memperlihatkan perubahan rasio dimensi dan perbedaan karakter interpolasi CUBIC vs AREA.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p3_rotate",
            name="Image Rotation (Rotasi)",
            pertemuan=3,
            category="Geometric Transformation",
            description="Memutar citra sebesar sudut tertentu terhadap titik pusat gambar menggunakan matriks rotasi afin.",
            func=_rotate_image,
            params=[
                ParamSpec("angle", "Sudut Rotasi (derajat)", "float", 45.0, -360.0, 360.0, 1.0),
                ParamSpec("scale", "Skala Rotasi", "float", 1.0, 0.2, 2.0, 0.05),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan3.py",
            learning=LearningInfo(
                pengertian="Rotasi memutar koordinat piksel mengelilingi titik pusat (cx, cy) sebesar sudut theta.",
                tujuan="Mengoreksi kemiringan gambar atau melakukan augmentasi orientasi objek.",
                cara_kerja="Membentuk matriks rotasi 2x3 dengan cv2.getRotationMatrix2D lalu memetakan piksel lewat cv2.warpAffine.",
                rumus="[x'; y'] = [cos(t) -sin(t); sin(t) cos(t)] * [x-cx; y-cy] + [cx; cy]",
                langkah=["Hitung pusat (w//2, h//2).", "Buat matriks rotasi 2x3.", "Terapkan warpAffine."],
                contoh_input="Sudut rotasi 45 derajat.",
                hasil_output="Citra terputar berlawanan arah jarum jam untuk sudut positif.",
                analisis_perbedaan="Bagian sudut gambar yang keluar dari batas kanvas awal akan terpotong dan area kosong diisi warna hitam.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p4_translate",
            name="Image Translation (Translasi)",
            pertemuan=4,
            category="Geometric Transformation",
            description="Menggeser posisi seluruh piksel citra secara horizontal (tx) dan vertikal (ty).",
            func=_translate_image,
            params=[
                ParamSpec("tx", "Pergeseran X (tx)", "float", 50.0, -300.0, 300.0, 5.0),
                ParamSpec("ty", "Pergeseran Y (ty)", "float", 30.0, -300.0, 300.0, 5.0),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan4.py",
            learning=LearningInfo(
                pengertian="Translasi memindahkan setiap piksel (x, y) ke posisi baru (x + tx, y + ty).",
                tujuan="Menggeser posisi objek pada bidang citra tanpa mengubah bentuk atau ukurannya.",
                cara_kerja="Membentuk matriks transformasi afin 2x3 [[1, 0, tx], [0, 1, ty]] lalu diterapkan lewat cv2.warpAffine.",
                rumus="x' = x + tx,   y' = y + ty",
                langkah=["Tentukan pergeseran tx dan ty.", "Bangun matriks 2x3 float32.", "Jalankan cv2.warpAffine."],
                contoh_input="tx = 50, ty = 30.",
                hasil_output="Citra bergeser ke kanan dan ke bawah dengan area kosong berwarna hitam.",
                analisis_perbedaan="Geometri dan intensitas objek tetap utuh, hanya posisi spasialnya yang berpindah.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p4_shear",
            name="Image Shearing (Geseran Miring)",
            pertemuan=4,
            category="Geometric Transformation",
            description="Memiringkan bentuk citra pada sumbu X dan/atau Y menggunakan matriks shear afin.",
            func=_shear_image,
            params=[
                ParamSpec("shear_x", "Shear X", "float", 0.2, -1.0, 1.0, 0.05),
                ParamSpec("shear_y", "Shear Y", "float", 0.0, -1.0, 1.0, 0.05),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan4.py",
            learning=LearningInfo(
                pengertian="Shearing adalah distorsi geometris yang menggeser setiap baris atau kolom secara proporsional terhadap koordinat sumbu lainnya.",
                tujuan="Mengoreksi kemiringan perspektif teks/objek atau melakukan augmentasi geometri.",
                cara_kerja="Menggunakan matriks afin [[1, shx, 0], [shy, 1, 0]] pada cv2.warpAffine.",
                rumus="x' = x + sh_x * y,   y' = sh_y * x + y",
                langkah=["Tentukan nilai shear_x dan shear_y.", "Susun matriks shear 2x3.", "Terapkan warpAffine."],
                contoh_input="shear_x = 0.2, shear_y = 0.0.",
                hasil_output="Citra tampak miring berbentuk jajaran genjang.",
                analisis_perbedaan="Garis sejajar tetap sejajar, namun sudut antar sumbu berubah dari 90 derajat.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p4_normalize_rgb",
            name="Min-Max RGB Channel Normalization",
            pertemuan=4,
            category="Geometric Transformation",
            description="Memisahkan kanal R, G, B dan menormalisasi masing-masing kanal ke rentang [0, 1] secara independen.",
            func=_normalize_rgb,
            params=[],
            default_sample="assets/images.jpg",
            source_file="pertemuan4.py",
            learning=LearningInfo(
                pengertian="Normalisasi Min-Max merentangkan rentang intensitas tiap kanal warna agar nilai minimumnya 0 dan maksimumnya 1 (255).",
                tujuan="Meningkatkan kontras dinamis dan menstandarkan skala piksel sebelum tahap analisis lanjutan.",
                cara_kerja="Citra dipecah dengan cv2.split, tiap kanal dinormalisasi dengan cv2.NORM_MINMAX, lalu digabung kembali dengan cv2.merge.",
                rumus="I_norm = (I - min(I)) / (max(I) - min(I))",
                langkah=["Pisahkan kanal R, G, B.", "Normalisasi tiap kanal ke [0, 1].", "Gabungkan kembali menjadi citra RGB."],
                contoh_input="Citra RGB dengan kontras rendah/terbatas.",
                hasil_output="Citra dengan rentang dinamis penuh pada setiap kanal warna.",
                analisis_perbedaan="Meningkatkan kontras kanal yang sempit; pada citra yang sudah memiliki piksel 0 dan 255 di semua kanal, perubahan akan minimal.",
            ),
        )
    )
