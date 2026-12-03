from __future__ import annotations

from typing import Any
import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_local, threshold_otsu

from algorithms.utils import ensure_gray, ensure_odd, ensure_rgb, make_grid
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def renyi_entropy_threshold(im: np.ndarray, alpha: float = 3.0) -> int:
    if alpha <= 0 or abs(alpha - 1.0) < 1e-6:
        alpha = 3.0
    hist, _ = np.histogram(im, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = float(hist.sum())
    if total == 0:
        return 128
    pdf = hist / total
    best_t = 128
    max_ent = -np.inf
    eps = np.finfo(float).eps

    for t in range(1, 255):
        p1 = pdf[: t + 1]
        p2 = pdf[t + 1 :]
        s1, s2 = float(p1.sum()), float(p2.sum())
        if s1 <= eps or s2 <= eps:
            continue
        p1c = p1 / s1
        p2c = p2 / s2
        p1c = p1c[p1c > 0]
        p2c = p2c[p2c > 0]
        if len(p1c) == 0 or len(p2c) == 0:
            continue
        h1 = np.log(np.sum(p1c ** alpha)) / (1.0 - alpha)
        h2 = np.log(np.sum(p2c ** alpha)) / (1.0 - alpha)
        if (h1 + h2) > max_ent:
            max_ent = h1 + h2
            best_t = t
    return int(best_t)


def _otsu_seg(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    invert = bool(params.get("invert", False))
    thresh = int(threshold_otsu(gray))
    binary = (gray <= thresh) if invert else (gray > thresh)
    out = (binary.astype(np.uint8)) * 255
    white = int(np.count_nonzero(out))
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Threshold Otsu (T)": thresh,
            "Mode": "Inverted (<= T)" if invert else "Normal (> T)",
            "Piksel Putih": f"{white:,} ({white / out.size * 100:.2f}%)",
        },
        summary=f"Otsu's Thresholding menemukan ambang optimal T = {thresh}.",
        plot_data={"type": "threshold_hist", "gray": gray, "lines": [(f"Otsu T={thresh}", thresh, "#EF4444")]},
    )


def _renyi_seg(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    alpha = float(params.get("alpha", 3.0))
    if abs(alpha - 1.0) < 0.05:
        alpha = 1.1
    invert = bool(params.get("invert", False))
    thresh = renyi_entropy_threshold(gray, alpha=alpha)
    binary = (gray <= thresh) if invert else (gray > thresh)
    out = (binary.astype(np.uint8)) * 255
    white = int(np.count_nonzero(out))
    return ProcessResult(
        image=ensure_rgb(out),
        metrics={
            "Parameter Alpha": f"{alpha:.2f}",
            "Threshold Renyi (T)": thresh,
            "Mode": "Inverted (<= T)" if invert else "Normal (> T)",
            "Piksel Putih": f"{white:,} ({white / out.size * 100:.2f}%)",
        },
        summary=f"Renyi Entropy (alpha={alpha:.2f}) menghasilkan threshold optimal T = {thresh}.",
        plot_data={"type": "threshold_hist", "gray": gray, "lines": [(f"Renyi T={thresh}", thresh, "#3B82F6")]},
    )


def _otsu_vs_renyi(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    alpha = float(params.get("alpha", 3.0))
    if abs(alpha - 1.0) < 0.05:
        alpha = 1.1
    invert = bool(params.get("invert", False))
    t_o = int(threshold_otsu(gray))
    t_r = renyi_entropy_threshold(gray, alpha=alpha)
    b_o = ((gray <= t_o) if invert else (gray > t_o)).astype(np.uint8) * 255
    b_r = ((gray <= t_r) if invert else (gray > t_r)).astype(np.uint8) * 255

    grid = make_grid(
        [
            ("Grayscale Asli", gray),
            (f"Otsu (T={t_o})", b_o),
            (f"Renyi alpha={alpha:.1f} (T={t_r})", b_r),
        ],
        cols=3,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "Threshold Otsu": t_o,
            "Threshold Renyi": t_r,
            "Selisih |T_Otsu - T_Renyi|": abs(t_o - t_r),
        },
        summary=f"Perbandingan Otsu (T={t_o}) vs Renyi (T={t_r}), selisih = {abs(t_o - t_r)}.",
        plot_data={
            "type": "threshold_hist",
            "gray": gray,
            "lines": [(f"Otsu T={t_o}", t_o, "#EF4444"), (f"Renyi T={t_r}", t_r, "#3B82F6")],
        },
    )


def _adaptive_thresh(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    block_size = ensure_odd(int(params.get("block_size", 21)), minimum=3)
    offset = float(params.get("offset", 10.0))
    method = str(params.get("method", "gaussian"))
    local_t = threshold_local(gray, block_size=block_size, method=method, offset=offset)
    binary = (gray > local_t).astype(np.uint8) * 255
    return ProcessResult(
        image=ensure_rgb(binary),
        metrics={"Block Size": block_size, "Offset": f"{offset:.1f}", "Metode": method},
        summary=f"Adaptive Thresholding ({method}, block={block_size}, offset={offset:.1f}) selesai.",
    )


def _region_growing(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    h, w = gray.shape
    sx = int(np.clip(int(params.get("seed_x", w // 2)), 0, w - 1))
    sy = int(np.clip(int(params.get("seed_y", h // 2)), 0, h - 1))
    tol = int(np.clip(int(params.get("toleransi", 25)), 0, 255))
    show_overlay = bool(params.get("overlay", True))

    seed_val = int(gray[sy, sx])
    mask = np.abs(gray.astype(np.int16) - seed_val) <= tol
    seed = np.zeros_like(gray, dtype=bool)
    seed[sy, sx] = True
    grown = ndimage.binary_propagation(seed, structure=np.ones((3, 3), dtype=bool), mask=mask)

    if show_overlay:
        out = ensure_rgb(gray)
        out[grown] = [239, 68, 68]
        cv2.drawMarker(out, (sx, sy), (250, 204, 21), cv2.MARKER_CROSS, 14, 2)
    else:
        out = ensure_rgb(grown.astype(np.uint8) * 255)

    px_count = int(np.sum(grown))
    return ProcessResult(
        image=out,
        metrics={
            "Koordinat Seed": f"({sx}, {sy})",
            "Intensitas Seed": seed_val,
            "Toleransi": tol,
            "Piksel Tersegmentasi": f"{px_count:,} ({px_count / gray.size * 100:.2f}%)",
        },
        summary=f"Region Growing dari seed ({sx}, {sy}) dengan toleransi {tol} mencakup {px_count:,} piksel.",
    )


def _watershed(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    erode_iter = max(0, int(params.get("erode_iter", 2)))
    dist_pct = float(np.clip(float(params.get("dist_percent", 50.0)), 1.0, 99.0))
    show_stages = bool(params.get("show_stages", False))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, b1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b2 = cv2.erode(b1, None, iterations=erode_iter) if erode_iter > 0 else b1.copy()
    dist_trans = cv2.distanceTransform(b2, cv2.DIST_L2, 3)
    ambang = float(dist_trans.max()) * dist_pct / 100.0
    dt = (dist_trans > ambang).astype(np.uint8) * 255
    labelled, ncc = ndimage.label(dt > 0)
    markers = labelled.astype(np.int32)
    cv2.watershed(bgr, markers)

    hasil_rgb = rgb.copy()
    hasil_rgb[markers == -1] = [255, 40, 40]

    if show_stages:
        dt_vis = np.clip((dist_trans / max(1e-6, dist_trans.max())) * 255, 0, 255).astype(np.uint8)
        out = make_grid(
            [
                ("1. Input", rgb),
                ("2. Grayscale", gray),
                ("3. Otsu Inv", b1),
                (f"4. Erosi ({erode_iter}x)", b2),
                ("5. Distance Transform", dt_vis),
                ("6. Watershed Boundaries", hasil_rgb),
            ],
            cols=3,
        )
    else:
        out = hasil_rgb

    return ProcessResult(
        image=out,
        metrics={
            "Komponen Marker Awal": int(ncc),
            "Iterasi Erosi": erode_iter,
            "Ambang DT (%)": f"{dist_pct:.1f}%",
            "Nilai Ambang Aktual": f"{ambang:.2f}",
        },
        summary=f"Watershed Segmentation selesai dengan {ncc} marker awal.",
    )


def _kmeans_seg(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    k = int(np.clip(int(params.get("k", 3)), 2, 8))
    space = str(params.get("color_space", "RGB"))

    if space == "HSV":
        feat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    elif space == "Lab":
        feat = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    else:
        feat = rgb

    data = np.float32(feat.reshape((-1, 3)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
    centers_u8 = np.uint8(centers)
    clustered = centers_u8[labels.flatten()].reshape(feat.shape)

    if space == "HSV":
        out = cv2.cvtColor(clustered, cv2.COLOR_HSV2RGB)
    elif space == "Lab":
        out = cv2.cvtColor(clustered, cv2.COLOR_Lab2RGB)
    else:
        out = clustered

    return ProcessResult(
        image=out,
        metrics={"Jumlah Klaster (K)": k, "Ruang Warna": space},
        summary=f"K-Means Clustering (K={k}, ruang warna {space}) selesai.",
    )


def _grabcut_seg(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = rgb.shape[:2]
    margin_pct = float(np.clip(float(params.get("margin_pct", 10.0)), 1.0, 40.0)) / 100.0
    iters = max(1, int(params.get("iterations", 5)))
    bg_mode = str(params.get("bg_mode", "Hitam"))

    mx = max(1, int(w * margin_pct))
    my = max(1, int(h * margin_pct))
    rw = max(2, w - 2 * mx)
    rh = max(2, h - 2 * my)
    rect = (mx, my, rw, rh)

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    if bg_mode == "Putih":
        out = rgb.copy()
        out[fg_mask == 0] = [255, 255, 255]
    elif bg_mode == "Mask Biner":
        out = ensure_rgb(fg_mask * 255)
    else:
        out = rgb * fg_mask[:, :, np.newaxis]

    fg_px = int(np.sum(fg_mask == 1))
    return ProcessResult(
        image=out,
        metrics={
            "Bounding Box": f"x={mx}, y={my}, w={rw}, h={rh}",
            "Iterasi": iters,
            "Luas Foreground": f"{fg_px:,} px ({fg_px / (h * w) * 100:.2f}%)",
        },
        summary=f"GrabCut ({iters} iterasi) mengekstrak {fg_px / (h * w) * 100:.1f}% area foreground.",
    )


def register_segmentation() -> None:
    registry.register(
        AlgorithmSpec(
            id="p9_otsu",
            name="Otsu's Thresholding",
            pertemuan=9,
            category="Segmentation",
            description="Menemukan nilai ambang global optimal secara otomatis dengan memaksimalkan variansi antar-kelas.",
            func=_otsu_seg,
            params=[ParamSpec("invert", "Invert (Objek <= T)", "bool", False)],
            default_sample="assets/images2.jpg",
            source_file="pertemuan9.py & 1.py",
            learning=LearningInfo(
                pengertian="Metode Otsu menghitung satu nilai threshold optimal secara otomatis berdasarkan histogram keabuan citra.",
                tujuan="Memisahkan objek dan latar belakang pada citra bimodal tanpa menebak angka threshold secara manual.",
                cara_kerja="Mengevaluasi semua kemungkinan ambang t in [0..255] dan memilih t yang memaksimalkan variansi antar-kelas (between-class variance).",
                rumus="sigma_B^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2",
                langkah=["Ubah citra ke grayscale.", "Hitung threshold optimal dengan threshold_otsu().", "Bentuk citra biner dan tampilkan posisi T di histogram."],
                contoh_input="assets/images2.jpg.",
                hasil_output="Citra biner hitam-putih serta nilai threshold optimal T.",
                analisis_perbedaan="Sangat efektif saat pencahayaan merata; kurang optimal jika terdapat bayangan kuat.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p9_renyi",
            name="Renyi Entropy Thresholding",
            pertemuan=9,
            category="Segmentation",
            description="Menentukan ambang global optimal dengan memaksimalkan jumlah entropi Rényi orde alpha pada dua kelas.",
            func=_renyi_seg,
            params=[
                ParamSpec("alpha", "Parameter Alpha (a != 1)", "float", 3.0, 0.2, 8.0, 0.2),
                ParamSpec("invert", "Invert (Objek <= T)", "bool", False),
            ],
            default_sample="assets/images2.jpg",
            source_file="pertemuan9.py",
            learning=LearningInfo(
                pengertian="Segmentasi berbasis teori informasi yang memaksimalkan entropi Rényi orde alpha dari distribusi probabilitas latar dan objek.",
                tujuan="Menghasilkan ambang batas lebih fleksibel untuk citra dengan histogram tidak simetris.",
                cara_kerja="Menghitung PDF histogram, membagi kelas pada tiap t=1..254, menghitung H1(alpha)+H2(alpha), lalu memilih t dengan entropi maksimum.",
                rumus="H_a = (1 / (1 - a)) * ln(sum(p_i^a)),   T* = argmax_t (H1(t) + H2(t))",
                langkah=["Hitung PDF 256 bin.", "Evaluasi entropi Rényi dua kelas untuk t=1..254.", "Pilih threshold dengan total entropi tertinggi."],
                contoh_input="assets/images2.jpg dengan alpha = 3.0.",
                hasil_output="Citra biner hasil segmentasi Rényi.",
                analisis_perbedaan="Mengubah parameter alpha menggeser sensitivitas terhadap puncak histogram dibanding ekor distribusi.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p9_otsu_vs_renyi",
            name="Perbandingan Otsu vs Renyi Entropy",
            pertemuan=9,
            category="Segmentation",
            description="Membandingkan hasil segmentasi dan nilai threshold Otsu melawan Renyi Entropy secara berdampingan.",
            func=_otsu_vs_renyi,
            params=[
                ParamSpec("alpha", "Parameter Alpha Renyi", "float", 3.0, 0.2, 8.0, 0.2),
                ParamSpec("invert", "Invert Biner", "bool", False),
            ],
            default_sample="assets/images2.jpg",
            source_file="pertemuan9.py",
            learning=LearningInfo(
                pengertian="Komparasi langsung metode berbasis variansi (Otsu) vs teori informasi (Renyi Entropy).",
                tujuan="Mengevaluasi selisih ambang batas dan kualitas pemisahan objek dari kedua metode.",
                cara_kerja="Menghitung T_Otsu dan T_Renyi pada citra yang sama lalu menyusun hasil biner berdampingan.",
                rumus="Selisih = |T_Otsu - T_Renyi|",
                langkah=["Hitung T_Otsu dan T_Renyi.", "Bentuk kedua citra biner.", "Bandingkan visual dan selisih threshold."],
                contoh_input="assets/images2.jpg.",
                hasil_output="Grid 3 panel + garis perbandingan pada histogram.",
                analisis_perbedaan="Renyi sering lebih peka pada objek kecil/ekor histogram dibandingkan Otsu.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p10_adaptive",
            name="Adaptive Thresholding (Lokal)",
            pertemuan=10,
            category="Segmentation",
            description="Menghitung nilai ambang lokal berbeda di setiap blok piksel untuk mengatasi pencahayaan tidak merata.",
            func=_adaptive_thresh,
            params=[
                ParamSpec("block_size", "Ukuran Blok (ganjil)", "int", 21, 3, 99, 2, odd_only=True),
                ParamSpec("offset", "Offset", "float", 10.0, -40.0, 40.0, 1.0),
                ParamSpec("method", "Metode Lokal", "choice", "gaussian", choices=["gaussian", "mean", "median"]),
            ],
            default_sample="assets/images.jpg",
            source_file="pertemuan10.py",
            learning=LearningInfo(
                pengertian="Adaptive Thresholding menentukan ambang secara lokal pada jendela ukuran block_size x block_size.",
                tujuan="Memisahkan objek pada gambar yang memiliki gradasi cahaya atau bayangan tidak merata.",
                cara_kerja="skimage.filters.threshold_local menghitung statistik lokal (gaussian/mean/median) dikurangi offset untuk tiap piksel.",
                rumus="T(x, y) = LocalStat(x, y, block_size) - offset",
                langkah=["Konversi ke grayscale.", "Hitung matriks threshold lokal.", "Bandingkan piksel > T(x, y)."],
                contoh_input="block_size = 21, offset = 10, method = gaussian.",
                hasil_output="Citra biner yang mempertahankan detail di area terang maupun gelap.",
                analisis_perbedaan="Tidak gagal pada bayangan seperti global thresholding, namun block_size terlalu kecil dapat menimbulkan noise.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p10_region_growing",
            name="Region Growing (Seed-Based)",
            pertemuan=10,
            category="Segmentation",
            description="Mengembangkan wilayah objek dari titik awal (seed) berdasarkan toleransi kemiripan intensitas. Klik gambar untuk memindahkan seed.",
            func=_region_growing,
            params=[
                ParamSpec("seed_x", "Seed X", "int", 120, 0, 2000, 5),
                ParamSpec("seed_y", "Seed Y", "int", 120, 0, 2000, 5),
                ParamSpec("toleransi", "Toleransi Intensitas", "int", 25, 0, 255, 1),
                ParamSpec("overlay", "Tampilkan Overlay Merah", "bool", True),
            ],
            default_sample="assets/images2.jpg",
            supports_seed_click=True,
            source_file="pertemuan10.py",
            learning=LearningInfo(
                pengertian="Region Growing mengelompokkan piksel bertetangga dari titik awal (seed) yang intensitasnya masih dalam batas toleransi.",
                tujuan="Mengisolasi satu wilayah/objek spesifik yang terhubung secara spasial.",
                cara_kerja="Membuat mask |I - I_seed| <= toleransi, lalu menjalankan ndimage.binary_propagation dengan konektivitas 8-tetangga.",
                rumus="|I(x, y) - I(x_seed, y_seed)| <= toleransi",
                langkah=["Pilih koordinat seed (klik langsung pada gambar).", "Tentukan toleransi intensitas.", "Lakukan propagasi wilayah 8-tetangga."],
                contoh_input="Klik objek kipas pada images2.jpg dengan toleransi 25.",
                hasil_output="Mask wilayah tersegmentasi atau overlay merah pada citra grayscale.",
                analisis_perbedaan="Toleransi terlalu kecil memutus wilayah objek; terlalu besar membuat segmentasi bocor ke latar belakang.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p10_watershed",
            name="Watershed Segmentation",
            pertemuan=10,
            category="Segmentation",
            description="Segmentasi topografi berbasis Distance Transform dan marker untuk memisahkan objek yang berdekatan.",
            func=_watershed,
            params=[
                ParamSpec("erode_iter", "Iterasi Erosi", "int", 2, 0, 10, 1),
                ParamSpec("dist_percent", "Ambang Distance Transform (%)", "float", 50.0, 5.0, 95.0, 2.0),
                ParamSpec("show_stages", "Tampilkan 6 Tahap Sekaligus", "bool", False),
            ],
            default_sample="assets/images2.jpg",
            source_file="pertemuan10.py",
            learning=LearningInfo(
                pengertian="Watershed memandang citra seperti permukaan topografi dengan lembah (marker) dan garis pemisah aliran air (watershed line).",
                tujuan="Memisahkan objek-objek yang saling berdekatan atau bersentuhan.",
                cara_kerja="Otsu Inv -> Erosi -> Distance Transform -> Ambang Persentase -> Labeling Marker -> cv2.watershed.",
                rumus="Marker = label(DT(erode(B)) > p% * max(DT))",
                langkah=["Binarisasi Otsu terbalik.", "Erosi & hitung Distance Transform.", "Tentukan marker dan jalankan cv2.watershed."],
                contoh_input="erode_iter = 2, dist_percent = 50%.",
                hasil_output="Garis batas merah (markers == -1) di sepanjang perbatasan objek.",
                analisis_perbedaan="Persentase ambang DT yang tepat mencegah over-segmentation.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p10_kmeans",
            name="K-Means Color Segmentation",
            pertemuan=10,
            category="Segmentation",
            description="Mengelompokkan piksel warna ke dalam K klaster dominan pada ruang warna RGB, HSV, atau Lab.",
            func=_kmeans_seg,
            params=[
                ParamSpec("k", "Jumlah Klaster (K)", "int", 3, 2, 8, 1),
                ParamSpec("color_space", "Ruang Warna", "choice", "RGB", choices=["RGB", "HSV", "Lab"]),
            ],
            default_sample="assets/images.jpg",
            source_file="1.py",
            learning=LearningInfo(
                pengertian="K-Means Clustering mengelompokkan vektor warna piksel ke K pusat warna terdekat secara iteratif (algoritma Lloyd).",
                tujuan="Memisahkan segmen objek berdasarkan kemiripan warna dominan tanpa pelatihan AI.",
                cara_kerja="Mengubah citra menjadi daftar piksel Nx3, menjalankan cv2.kmeans dengan jarak Euclidean, lalu memetakan tiap piksel ke warna centroidnya.",
                rumus="d = sqrt((c1 - mu1)^2 + (c2 - mu2)^2 + (c3 - mu3)^2)",
                langkah=["Pilih ruang warna (RGB/HSV/Lab) dan jumlah K.", "Jalankan cv2.kmeans.", "Rekonstruksi citra terkuantisasi."],
                contoh_input="assets/images.jpg dengan K=3 atau K=4.",
                hasil_output="Citra bersegmen warna dengan tepat K warna dominan.",
                analisis_perbedaan="Ruang warna HSV dan Lab lebih tahan terhadap bayangan dibandingkan RGB murni.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p10_grabcut",
            name="GrabCut Segmentation (Graph Cut)",
            pertemuan=10,
            category="Segmentation",
            description="Memisahkan objek utama (foreground) dari latar belakang menggunakan optimasi graf Min-Cut/Max-Flow.",
            func=_grabcut_seg,
            params=[
                ParamSpec("margin_pct", "Margin Bounding Box (%)", "float", 10.0, 2.0, 35.0, 1.0),
                ParamSpec("iterations", "Iterasi Optimasi", "int", 5, 1, 10, 1),
                ParamSpec("bg_mode", "Mode Latar Output", "choice", "Hitam", choices=["Hitam", "Putih", "Mask Biner"]),
            ],
            default_sample="assets/images.jpg",
            source_file="1.py",
            learning=LearningInfo(
                pengertian="GrabCut menggunakan pemodelan graf (Min-Cut/Max-Flow) dan Gaussian Mixture Models klasik dari area bounding box awal.",
                tujuan="Mengekstrak objek foreground utama secara bersih dari latar belakang kompleks.",
                cara_kerja="Piksel di luar bounding box dianggap background pasti; algoritma mengoptimalkan batas objek selama N iterasi.",
                rumus="min E(alpha, k, theta, z) = U(alpha, k, theta, z) + V(alpha, z)",
                langkah=["Tentukan margin bounding box.", "Inisialisasi mask & model GMM.", "Jalankan cv2.grabCut dan ekstrak foreground."],
                contoh_input="assets/images.jpg dengan margin 10%, iterasi 5.",
                hasil_output="Objek foreground terpisah dengan latar belakang hitam/putih.",
                analisis_perbedaan="Jauh lebih rapi daripada thresholding biasa untuk foto berwarna dengan latar bertekstur.",
            ),
        )
    )
