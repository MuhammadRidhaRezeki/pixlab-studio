from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology

from algorithms.utils import ensure_gray, ensure_odd, ensure_rgb, make_grid
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry


def _object_labeling(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    invert = bool(params.get("invert", False))
    min_area = int(params.get("min_area", 20))
    thresh = int(filters.threshold_otsu(gray))
    binary = (gray < thresh) if invert else (gray > thresh)
    labeled = morphology.label(binary)
    props = [p for p in measure.regionprops(labeled) if p.area >= min_area]

    # Visualisasi peta label berwarna + bounding box & centroid
    norm_lbl = np.zeros_like(gray, dtype=np.uint8)
    if labeled.max() > 0:
        norm_lbl = np.clip((labeled.astype(np.float64) / labeled.max()) * 255, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm_lbl, cv2.COLORMAP_AUTUMN)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[labeled == 0] = [245, 245, 245]

    for idx, prop in enumerate(props, start=1):
        min_r, min_c, max_r, max_c = prop.bbox
        cy, cx = int(round(prop.centroid[0])), int(round(prop.centroid[1]))
        cv2.rectangle(colored, (min_c, min_r), (max_c, max_r), (20, 20, 20), 2)
        cv2.circle(colored, (cx, cy), 4, (220, 38, 38), -1)
        cv2.putText(colored, str(idx), (min_c + 2, max(12, min_r - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)

    metrics = {
        "Threshold Otsu": thresh,
        "Jumlah Objek": len(props),
        "Luas Rata-rata": f"{np.mean([p.area for p in props]):.1f} px^2" if props else "0",
    }
    return ProcessResult(
        image=colored,
        metrics=metrics,
        summary=f"Connected Component Labeling mendeteksi {len(props)} objek lengkap dengan bounding box dan centroid.",
    )


def _hough_lines(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    rho = max(1.0, float(params.get("rho", 1.0)))
    theta_deg = max(0.5, float(params.get("theta_deg", 1.0)))
    vote_thresh = max(10, int(params.get("threshold", 80)))

    otsu_t, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lines = cv2.HoughLines(binary, rho, np.deg2rad(theta_deg), vote_thresh)

    result = rgb.copy()
    count = 0
    if lines is not None:
        count = len(lines)
        for line in lines:
            r_val, theta = line[0]
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * r_val, b * r_val
            x1, y1 = int(x0 + 1500 * (-b)), int(y0 + 1500 * a)
            x2, y2 = int(x0 - 1500 * (-b)), int(y0 - 1500 * a)
            cv2.line(result, (x1, y1), (x2, y2), (239, 68, 68), 2)

    return ProcessResult(
        image=result,
        metrics={
            "Threshold Otsu": f"{otsu_t:.1f}",
            "Rho / Theta": f"{rho:.1f} px / {theta_deg:.1f} deg",
            "Vote Threshold": vote_thresh,
            "Garis Terdeteksi": count,
        },
        summary=f"Hough Line Transform mendeteksi {count} garis lurus (vote >= {vote_thresh}).",
    )


def _hough_circles(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    med_size = ensure_odd(int(params.get("median_size", 5)), minimum=3)
    backend = str(params.get("filter_backend", "OpenCV"))
    dp = max(0.5, float(params.get("dp", 1.0)))
    min_dist = max(5, int(params.get("min_dist", 10)))
    param1 = max(10, int(params.get("param1", 100)))
    param2 = max(5, int(params.get("param2", 30)))
    min_r = max(1, int(params.get("min_radius", 5)))
    max_r = max(min_r + 1, int(params.get("max_radius", 35)))

    if backend == "SciPy":
        filtered = ndi.median_filter(gray, size=med_size)
    else:
        filtered = cv2.medianBlur(gray, med_size)

    circles = cv2.HoughCircles(
        filtered,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_r,
        maxRadius=max_r,
    )

    result = rgb.copy()
    count = 0
    radii: list[int] = []
    if circles is not None:
        c_arr = np.uint16(np.around(circles))
        count = len(c_arr[0])
        for x, y, r in c_arr[0, :]:
            radii.append(int(r))
            cv2.circle(result, (int(x), int(y)), int(r), (34, 197, 94), 2)
            cv2.circle(result, (int(x), int(y)), 2, (239, 68, 68), 3)

    return ProcessResult(
        image=result,
        metrics={
            "Median Filter": f"{backend} ({med_size}x{med_size})",
            "Lingkaran Terdeteksi": count,
            "Rentang Radius": f"{min(radii)}..{max(radii)} px" if radii else "-",
        },
        summary=f"Hough Circle Transform ({backend} median) mendeteksi {count} lingkaran.",
    )


def _count_coins_area(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    min_size = max(5, int(params.get("min_size", 50)))
    batas_kecil = int(params.get("batas_kecil", 3000))
    batas_sedang = max(batas_kecil + 100, int(params.get("batas_sedang", 7000)))

    thresh = filters.threshold_otsu(gray)
    binary = gray < thresh
    if np.mean(binary) > 0.5:
        binary = ~binary
    binary = morphology.remove_small_objects(binary, max_size=max(0, min_size - 1))
    labeled = measure.label(binary)
    regions = measure.regionprops(labeled)

    kecil = sedang = besar = 0
    out = ensure_rgb(image)
    for r in regions:
        cy, cx = int(r.centroid[0]), int(r.centroid[1])
        rad = int(round(r.equivalent_diameter_area / 2))
        if r.area <= batas_kecil:
            kecil += 1
            col, tag = (59, 130, 246), "K"
        elif r.area <= batas_sedang:
            sedang += 1
            col, tag = (34, 197, 94), "S"
        else:
            besar += 1
            col, tag = (239, 68, 68), "B"
        cv2.circle(out, (cx, cy), rad, col, 2, cv2.LINE_AA)
        cv2.putText(out, tag, (cx - 6, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    return ProcessResult(
        image=out,
        metrics={
            "Total Koin": len(regions),
            f"Kecil (<= {batas_kecil} px^2)": kecil,
            f"Sedang (<= {batas_sedang} px^2)": sedang,
            f"Besar (> {batas_sedang} px^2)": besar,
        },
        summary=f"Terdeteksi {len(regions)} koin -> Kecil: {kecil}, Sedang: {sedang}, Besar: {besar}.",
    )


def _char_binary(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    min_size = max(1, int(params.get("min_size", 10)))
    thresh = filters.threshold_otsu(gray)
    binary = gray > thresh
    if np.mean(binary) > 0.5:
        binary = ~binary
    binary = morphology.remove_small_objects(binary, max_size=max(0, min_size - 1))
    labeled = measure.label(binary)
    regions = sorted(measure.regionprops(labeled), key=lambda r: (r.bbox[0], r.bbox[1]))

    crops = [
        (f"Char {i+1}", (binary[r.bbox[0] : r.bbox[2], r.bbox[1] : r.bbox[3]].astype(np.uint8) * 255))
        for i, r in enumerate(regions)
    ]
    grid = make_grid(crops[:24], cols=6, cell_w=95, cell_h=95) if crops else ensure_rgb(binary.astype(np.uint8) * 255)
    return ProcessResult(
        image=grid,
        metrics={"Threshold Otsu": int(thresh), "Karakter Terdeteksi": len(regions), "Min Size": min_size},
        summary=f"Segmentasi karakter biner mendeteksi {len(regions)} karakter.",
    )


def _char_separation_p14(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    conn = int(params.get("connectivity", 2))
    save_files = bool(params.get("save_files", False))

    thresh = int(filters.threshold_otsu(gray))
    binary = gray > thresh
    if np.mean(binary) > 0.5:
        binary = gray < thresh

    labeled = measure.label(binary, connectivity=conn)
    regions = measure.regionprops(labeled)

    img_box = rgb.copy()
    h, w = gray.shape
    saved: list[str] = []
    out_dir = Path(__file__).resolve().parent.parent / "reports" / "hasil_karakter"
    if save_files:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, region in enumerate(regions, start=1):
        r0, c0, r1, c1 = region.bbox
        x1, y1 = max(0, c0 - 1), max(0, r0 - 1)
        x2, y2 = min(w - 1, c1), min(h - 1, r1)
        cv2.rectangle(img_box, (x1, y1), (x2, y2), (255, 60, 60), 1)
        if save_files:
            crop_bgr = cv2.cvtColor(rgb[r0:r1, c0:c1], cv2.COLOR_RGB2BGR)
            fpath = out_dir / f"char_{idx:02d}.png"
            cv2.imwrite(str(fpath), crop_bgr)
            saved.append(str(fpath))

    return ProcessResult(
        image=img_box,
        metrics={
            "Threshold Otsu": thresh,
            "Konektivitas": f"{conn} ({'8-tetangga' if conn == 2 else '4-tetangga'})",
            "Karakter Terdeteksi": len(regions),
            "File Tersimpan": len(saved) if save_files else "Nonaktif (aktifkan opsi simpan)",
        },
        summary=f"regionprops mendeteksi {len(regions)} karakter pada Figure 4.9(a).",
        saved_files=saved,
    )


def _coin_diameter_p14(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    min_area = max(10, int(params.get("min_area", 50)))
    tol_px = max(1.0, float(params.get("toleransi_px", 5.0)))

    thresh = filters.threshold_otsu(gray)
    binary = gray > thresh
    if np.mean(binary) > 0.5:
        binary = ~binary
    filled = ndi.binary_fill_holes(binary)
    labeled = measure.label(filled, connectivity=2)
    valid = [r for r in measure.regionprops(labeled) if r.area >= min_area]
    valid.sort(key=lambda r: r.equivalent_diameter_area)

    groups: list[list[Any]] = []
    for r in valid:
        d = r.equivalent_diameter_area
        if not groups:
            groups.append([r])
        else:
            avg_d = float(np.mean([x.equivalent_diameter_area for x in groups[-1]]))
            if abs(d - avg_d) <= tol_px:
                groups[-1].append(r)
            else:
                groups.append([r])

    palette = [(239, 68, 68), (34, 197, 94), (59, 130, 246), (234, 179, 8), (168, 85, 247), (20, 184, 166)]
    out = rgb.copy()
    metrics: dict[str, Any] = {"Total Koin": len(valid), "Jumlah Kategori Ukuran": len(groups)}

    for idx, grp in enumerate(groups, start=1):
        col = palette[(idx - 1) % len(palette)]
        avg_d = float(np.mean([r.equivalent_diameter_area for r in grp]))
        metrics[f"Ukuran S{idx} (~{avg_d:.1f} px)"] = f"{len(grp)} koin"
        for r in grp:
            cy, cx = int(r.centroid[0]), int(r.centroid[1])
            rad = int(round(r.equivalent_diameter_area / 2))
            cv2.circle(out, (cx, cy), rad, col, 2, cv2.LINE_AA)
            cv2.putText(out, f"S{idx}", (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    return ProcessResult(
        image=out,
        metrics=metrics,
        summary=f"Klasifikasi diameter ekuivalen mendeteksi {len(valid)} koin dalam {len(groups)} kategori ukuran.",
    )


def _template_matching(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    h, w = gray.shape

    x_pct = float(params.get("roi_x_pct", 40)) / 100.0
    y_pct = float(params.get("roi_y_pct", 40)) / 100.0
    size_pct = float(params.get("roi_size_pct", 18)) / 100.0
    match_thresh = float(params.get("match_threshold", 0.70))

    tw = max(8, min(w - 2, int(round(w * size_pct))))
    th = max(8, min(h - 2, int(round(h * size_pct))))
    tx = max(0, min(w - tw, int(round(w * x_pct))))
    ty = max(0, min(h - th, int(round(h * y_pct))))

    template = gray[ty : ty + th, tx : tx + tw]
    corr = feature.match_template(gray, template, pad_input=True)

    min_dist = max(4, min(tw, th) // 2)
    peaks = feature.peak_local_max(corr, min_distance=min_dist, threshold_abs=match_thresh)

    annotated = rgb.copy()
    for py, px in peaks:
        x0 = max(0, int(px) - tw // 2)
        y0 = max(0, int(py) - th // 2)
        cv2.rectangle(annotated, (x0, y0), (x0 + tw, y0 + th), (34, 197, 94), 2)
        cv2.circle(annotated, (int(px), int(py)), 3, (34, 197, 94), -1)

    # Tandai patch template acuan dengan kotak biru
    cv2.rectangle(annotated, (tx, ty), (tx + tw, ty + th), (59, 130, 246), 2)

    # Visualisasi heatmap korelasi NCC
    corr_norm = np.clip((corr - corr.min()) / (corr.max() - corr.min() + 1e-8) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.cvtColor(cv2.applyColorMap(corr_norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    grid = make_grid(
        [
            (f"Deteksi ({len(peaks)} cocok, Biru=Template)", annotated),
            (f"Peta Korelasi NCC (Max={float(corr.max()):.2f})", heatmap),
        ],
        cols=2,
    )
    return ProcessResult(
        image=grid,
        metrics={
            "ROI Template": f"x={tx}, y={ty}, {tw}x{th} px",
            "Ambang Korelasi": f"{match_thresh:.2f}",
            "Korelasi Maks": f"{float(corr.max()):.4f}",
            "Jumlah Kecocokan": len(peaks),
        },
        summary=f"Template Matching (NCC >= {match_thresh:.2f}) menemukan {len(peaks)} kecocokan pola.",
    )


def register_object_analysis() -> None:
    registry.register(
        AlgorithmSpec(
            id="p12_labeling",
            name="Object Labeling (BBox & Centroid)",
            pertemuan=12,
            category="Object Detection & Region Analysis",
            description="Memberi label tiap objek biner dan menandai Bounding Box serta titik Centroid menggunakan regionprops.",
            func=_object_labeling,
            params=[
                ParamSpec("invert", "Invert Biner", "bool", False),
                ParamSpec("min_area", "Luas Minimum (px)", "int", 20, 1, 500, 5),
            ],
            default_sample="pertemuan12/assets/labeling.png",
            source_file="pertemuan12/labeling.py",
            learning=LearningInfo(
                pengertian="Connected Component Labeling memberi ID unik ke setiap objek terpisah, lalu regionprops mengukur luas, pusat massa (centroid), dan bounding box.",
                tujuan="Mengidentifikasi jumlah, posisi, dan ukuran geometris masing-masing objek pada citra.",
                cara_kerja="Otsu -> morphology.label -> measure.regionprops -> gambar kotak bbox dan titik centroid merah.",
                rumus="Centroid = (mean(x), mean(y)),   Area = jumlah piksel komponen",
                langkah=["Segmentasi Otsu.", "Labeli komponen terhubung.", "Ekstrak area, centroid, dan bbox dengan regionprops."],
                contoh_input="pertemuan12/assets/labeling.png.",
                hasil_output="Peta label berwarna lengkap dengan bounding box dan titik pusat tiap objek.",
                analisis_perbedaan="Objek yang terpisah mendapat nomor dan warna berbeda secara otomatis.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p12_count_coins_area",
            name="Hitung Koin Berdasarkan Luas Area",
            pertemuan=12,
            category="Object Detection & Region Analysis",
            description="Mengelompokkan koin ke kategori Kecil, Sedang, dan Besar berdasarkan ambang batas region.area.",
            func=_count_coins_area,
            params=[
                ParamSpec("min_size", "Filter Noise Min Size", "int", 50, 10, 500, 10),
                ParamSpec("batas_kecil", "Batas Koin Kecil (px^2)", "int", 3000, 500, 10000, 250),
                ParamSpec("batas_sedang", "Batas Koin Sedang (px^2)", "int", 7000, 1500, 20000, 250),
            ],
            default_sample="pertemuan12/assets/koin.png",
            source_file="pertemuan12/hitungkoin.py",
            learning=LearningInfo(
                pengertian="Klasifikasi ukuran koin menggunakan ambang batas luas piksel (area) dari hasil regionprops.",
                tujuan="Menghitung jumlah koin kecil, sedang, dan besar secara otomatis.",
                cara_kerja="Otsu -> remove_small_objects -> label -> regionprops -> klasifikasi berdasarkan batas_kecil dan batas_sedang.",
                rumus="Kecil: Area <= B1; Sedang: B1 < Area <= B2; Besar: Area > B2",
                langkah=["Binarisasi Otsu.", "Hapus noise kecil.", "Hitung area tiap koin dan kelompokkan."],
                contoh_input="pertemuan12/assets/koin.png.",
                hasil_output="Citra koin bertanda K (biru), S (hijau), B (merah) + rekap jumlah.",
                analisis_perbedaan="Membutuhkan penyesuaian batas luas jika jarak kamera atau resolusi foto koin berubah.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p12_char_binary",
            name="Segmentasi Karakter Biner (Grid)",
            pertemuan=12,
            category="Object Detection & Region Analysis",
            description="Memisahkan karakter biner dari citra teks dan menyusun potongan setiap karakter dalam grid.",
            func=_char_binary,
            params=[ParamSpec("min_size", "Filter Noise Min Size", "int", 10, 1, 200, 5)],
            default_sample="pertemuan12/assets/text.png",
            source_file="pertemuan12/misahintchartext.py",
            learning=LearningInfo(
                pengertian="Pemisahan karakter berbasis mask biner hasil Otsu dan pengurutan bounding box.",
                tujuan="Mengisolasi tiap huruf sebagai citra biner mandiri untuk pra-pemrosesan OCR.",
                cara_kerja="Otsu -> remove_small_objects -> label -> regionprops diurutkan (minr, minc) -> potong mask biner.",
                rumus="Crop_i = Binary[minr:maxr, minc:maxc] * 255",
                langkah=["Binarisasi Otsu.", "Hilangkan noise kecil.", "Potong dan susun karakter dalam grid."],
                contoh_input="pertemuan12/assets/text.png.",
                hasil_output="Grid seluruh potongan karakter biner.",
                analisis_perbedaan="Menghasilkan karakter biner murni (hitam-putih) dibandingkan crop RGB pada Pertemuan 14.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p13_hough_line",
            name="Hough Line Transform (Deteksi Garis)",
            pertemuan=13,
            category="Object Detection & Region Analysis",
            description="Mendeteksi garis lurus pada citra menggunakan ruang parameter kutub (rho, theta) dengan cv2.HoughLines.",
            func=_hough_lines,
            params=[
                ParamSpec("rho", "Resolusi Rho (px)", "float", 1.0, 1.0, 10.0, 0.5),
                ParamSpec("theta_deg", "Resolusi Theta (derajat)", "float", 1.0, 0.5, 10.0, 0.5),
                ParamSpec("threshold", "Ambang Vote Akumulator", "int", 80, 20, 300, 5),
            ],
            default_sample="pertemuan12/assets/houghline.png",
            source_file="pertemuan13.py & pertemuan12/houghline.py",
            learning=LearningInfo(
                pengertian="Hough Line Transform memetakan piksel tepi ke ruang akumulator (rho, theta) untuk mendeteksi garis lurus.",
                tujuan="Menemukan garis lurus geometris meskipun sebagian garis terputus atau terkena noise.",
                cara_kerja="Otsu Binary Inv -> voting di ruang Hough -> garis dengan jumlah vote >= threshold digambar pada citra asli.",
                rumus="rho = x * cos(theta) + y * sin(theta)",
                langkah=["Ubah ke grayscale dan binarisasi Otsu terbalik.", "Jalankan cv2.HoughLines.", "Konversi (rho, theta) ke koordinat garis merah."],
                contoh_input="pertemuan12/assets/houghline.png.",
                hasil_output="Citra dengan garis merah menandai seluruh garis lurus terdeteksi.",
                analisis_perbedaan="Threshold vote lebih tinggi menyaring garis lemah; terlalu rendah mendeteksi banyak garis palsu.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p13_hough_circle",
            name="Hough Circle Transform (Deteksi Lingkaran)",
            pertemuan=13,
            category="Object Detection & Region Analysis",
            description="Mendeteksi bentuk lingkaran, koordinat pusat (x,y), dan radius (r) dengan Median Filter + cv2.HoughCircles.",
            func=_hough_circles,
            params=[
                ParamSpec("filter_backend", "Backend Median Filter", "choice", "OpenCV", choices=["OpenCV", "SciPy"]),
                ParamSpec("median_size", "Ukuran Median Filter", "int", 5, 3, 15, 2, odd_only=True),
                ParamSpec("dp", "Akumulator dp", "float", 1.0, 1.0, 2.5, 0.1),
                ParamSpec("min_dist", "Jarak Min Pusat", "int", 10, 5, 100, 2),
                ParamSpec("param1", "Canny Upper (param1)", "int", 100, 30, 250, 10),
                ParamSpec("param2", "Vote Threshold (param2)", "int", 30, 10, 100, 2),
                ParamSpec("min_radius", "Radius Min", "int", 5, 1, 100, 1),
                ParamSpec("max_radius", "Radius Max", "int", 35, 10, 200, 5),
            ],
            default_sample="pertemuan12/assets/houghcircle.png",
            source_file="pertemuan13.py & pertemuan12/houghcircle.py",
            learning=LearningInfo(
                pengertian="Hough Circle Transform mendeteksi kurva lingkaran dengan persamaan (x-a)^2 + (y-b)^2 = r^2 melalui metode HOUGH_GRADIENT.",
                tujuan="Menemukan posisi pusat dan jari-jari objek bundar seperti koin, roda, atau sel.",
                cara_kerja="Reduksi noise dengan Median Filter (OpenCV/SciPy), lalu cv2.HoughCircles melakukan voting pusat dan radius.",
                rumus="(x - a)^2 + (y - b)^2 = r^2",
                langkah=["Haluskan gambar dengan Median Filter.", "Jalankan cv2.HoughCircles.", "Gambar keliling hijau dan titik pusat merah."],
                contoh_input="pertemuan12/assets/houghcircle.png.",
                hasil_output="Citra dengan anotasi lingkaran hijau, pusat merah, serta jumlah lingkaran.",
                analisis_perbedaan="param2 yang kecil menambah sensitivitas deteksi namun berisiko menimbulkan lingkaran palsu.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p14_char_separation",
            name="Pemisahan Karakter Figure 4.9(a) (regionprops)",
            pertemuan=14,
            category="Object Detection & Region Analysis",
            description="Mendeteksi seluruh karakter pada Figure 4.9(a) menggunakan measure.label + regionprops dan mengekspor tiap huruf.",
            func=_char_separation_p14,
            params=[
                ParamSpec("connectivity", "Konektivitas (1=4-arah, 2=8-arah)", "choice", "2", choices=["1", "2"]),
                ParamSpec("save_files", "Simpan File char_XX.png ke reports/", "bool", False),
            ],
            default_sample="assets/Figure4.9a.png",
            source_file="pertemuan14.py",
            learning=LearningInfo(
                pengertian="Implementasi Connected Component Analysis menggunakan fungsi label() dan regionprops() untuk memisahkan 18 karakter (ZEUS, TWINPEAK, ACOSTA).",
                tujuan="Tahap character segmentation sebelum OCR untuk memotong setiap huruf menjadi gambar terpisah.",
                cara_kerja="Otsu -> measure.label(connectivity=2) -> measure.regionprops -> ambil region.bbox -> crop & simpan.",
                rumus="bbox = (min_row, min_col, max_row, max_col)",
                langkah=["Konversi ke grayscale dan binarisasi Otsu.", "Labeli tiap komponen huruf.", "Potong huruf sesuai bbox regionprops."],
                contoh_input="assets/Figure4.9a.png (18 karakter).",
                hasil_output="Kotak deteksi di tiap huruf + opsi ekspor 18 file PNG terpisah.",
                analisis_perbedaan="Memotong dari citra asli sehingga anti-aliasing tepi huruf tetap terjaga rapi.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="p14_coin_diameter",
            name="Klasifikasi Ukuran Koin (Diameter Ekuivalen)",
            pertemuan=14,
            category="Object Detection & Region Analysis",
            description="Mengelompokkan koin secara otomatis berdasarkan equivalent_diameter_area dengan toleransi piksel.",
            func=_coin_diameter_p14,
            params=[
                ParamSpec("min_area", "Luas Minimum (px)", "int", 50, 10, 500, 10),
                ParamSpec("toleransi_px", "Toleransi Diameter (px)", "float", 5.0, 1.0, 25.0, 0.5),
            ],
            default_sample="pertemuan12/assets/koin.png",
            source_file="pertemuan14.py",
            learning=LearningInfo(
                pengertian="Pengelompokan ukuran objek bulat otomatis memakai properti equivalent_diameter_area dari regionprops.",
                tujuan="Menghitung jumlah koin tiap ukuran tanpa harus menentukan jumlah kategori atau batas luas tetap di awal.",
                cara_kerja="Otsu -> binary_fill_holes -> label -> regionprops -> urutkan diameter -> kelompokkan jika selisih <= toleransi_px.",
                rumus="d_eq = sqrt(4 * Area / pi)",
                langkah=["Segmentasi Otsu & isi lubang koin.", "Hitung d_eq dengan regionprops.", "Kelompokkan berdasarkan toleransi diameter."],
                contoh_input="pertemuan12/assets/koin.png.",
                hasil_output="Anotasi lingkaran warna + kode ukuran S1, S2, ... beserta jumlah tiap ukuran.",
                analisis_perbedaan="Lebih adaptif daripada ambang luas tetap karena otomatis menyesuaikan jumlah variasi ukuran koin.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch9_template_matching",
            name="Template Matching (NCC)",
            pertemuan=14,
            category="Object Detection & Region Analysis",
            description="Mencari kemunculan pola template di seluruh citra menggunakan Normalized Cross-Correlation (skimage.feature.match_template).",
            func=_template_matching,
            params=[
                ParamSpec("roi_x_pct", "Posisi X Template (%)", "int", 40, 0, 85, 1),
                ParamSpec("roi_y_pct", "Posisi Y Template (%)", "int", 40, 0, 85, 1),
                ParamSpec("roi_size_pct", "Ukuran Template (%)", "int", 18, 6, 40, 1),
                ParamSpec("match_threshold", "Ambang Korelasi (NCC)", "float", 0.70, 0.30, 0.99, 0.02),
            ],
            default_sample="pertemuan12/assets/koin.png",
            source_file="ModulUtama.pdf (Ch. 9.6 Template Matching)",
            learning=LearningInfo(
                pengertian="Template Matching memindai citra untuk mencari wilayah yang paling mirip dengan potongan citra acuan (template) berdasarkan Normalized Cross-Correlation.",
                tujuan="Mendeteksi dan menghitung objek berulang (seperti koin, ikon, atau komponen papan sirkuit) berdasarkan kemiripan pola.",
                cara_kerja="Memotong patch template pada posisi ROI, menghitung peta korelasi NCC dengan skimage.feature.match_template, lalu menemukan puncak lokal >= ambang korelasi.",
                rumus="NCC(x,y) = sum((T - T_bar)(I - I_bar)) / sqrt(sum(T - T_bar)^2 * sum(I - I_bar)^2)",
                langkah=[
                    "Tentukan posisi & ukuran patch template (kotak biru).",
                    "Hitung peta Normalized Cross-Correlation (NCC) di seluruh citra.",
                    "Temukan puncak lokal di atas ambang korelasi dan tandai kecocokan dengan kotak hijau.",
                ],
                contoh_input="pertemuan12/assets/koin.png dengan ambang korelasi 0.70.",
                hasil_output="Grid 2 panel: hasil deteksi kotak kecocokan + peta heatmap korelasi NCC.",
                analisis_perbedaan="Nilai ambang korelasi tinggi menghasilkan deteksi sangat ketat; ambang lebih rendah mendeteksi lebih banyak kandidat namun berisiko false positive.",
            ),
        )
    )
