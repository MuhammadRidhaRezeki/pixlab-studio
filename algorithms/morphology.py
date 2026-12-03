from __future__ import annotations

from typing import Any
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology as skmorph

from algorithms.utils import ensure_gray, ensure_odd, ensure_rgb, make_grid
from core.models import AlgorithmSpec, LearningInfo, ParamSpec, ProcessResult
from core.registry import registry

SHAPE_MAP = {
    "MORPH_RECT": cv2.MORPH_RECT,
    "MORPH_ELLIPSE": cv2.MORPH_ELLIPSE,
    "MORPH_CROSS": cv2.MORPH_CROSS,
}


def _make_kernel(w: int, h: int, shape_name: str) -> np.ndarray:
    kw = max(1, int(w))
    kh = max(1, int(h))
    return cv2.getStructuringElement(SHAPE_MAP.get(shape_name, cv2.MORPH_RECT), (kw, kh))


def _gray_morph(op_name: str):
    def _run(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
        gray = ensure_gray(image)
        kw = int(params.get("kernel_w", 5))
        kh = int(params.get("kernel_h", 5))
        iters = max(1, int(params.get("iterations", 1)))
        shape = str(params.get("kernel_shape", "MORPH_RECT"))
        kernel = _make_kernel(kw, kh, shape)

        if op_name == "erode":
            out = cv2.erode(gray, kernel, iterations=iters)
        elif op_name == "dilate":
            out = cv2.dilate(gray, kernel, iterations=iters)
        elif op_name == "open":
            out = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=iters)
        elif op_name == "close":
            out = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=iters)
        elif op_name == "gradient":
            out = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel, iterations=iters)
        elif op_name == "tophat":
            out = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel, iterations=iters)
        else:
            out = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel, iterations=iters)

        return ProcessResult(
            image=ensure_rgb(out),
            metrics={
                "Operasi": op_name.upper(),
                "Kernel": f"{kw} x {kh} ({shape})",
                "Iterasi": iters,
                "Mean Sebelum -> Sesudah": f"{gray.mean():.1f} -> {out.mean():.1f}",
            },
            summary=f"Morfologi grayscale {op_name.upper()} (kernel {kw}x{kh}, iter={iters}) berhasil.",
        )

    return _run


def _bin_morph(op_name: str):
    def _run(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
        gray = ensure_gray(image)
        thresh = int(params.get("threshold", 127))
        ksize = ensure_odd(int(params.get("kernel_size", 3)), minimum=3)
        iters = max(1, int(params.get("iterations", 1)))
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        kernel = np.ones((ksize, ksize), np.uint8)

        if op_name == "dilate":
            out = cv2.dilate(binary, kernel, iterations=iters)
        elif op_name == "erode":
            out = cv2.erode(binary, kernel, iterations=iters)
        elif op_name == "open":
            out = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iters)
        elif op_name == "close":
            out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iters)
        else:
            d = cv2.dilate(binary, kernel, iterations=iters)
            e = cv2.erode(binary, kernel, iterations=iters)
            o = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iters)
            c = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iters)
            grid = make_grid(
                [
                    ("Grayscale Asli", gray),
                    (f"Citra Biner (T={thresh})", binary),
                    (f"Dilasi ({ksize}x{ksize})", d),
                    (f"Erosi ({ksize}x{ksize})", e),
                    (f"Opening ({ksize}x{ksize})", o),
                    (f"Closing ({ksize}x{ksize})", c),
                ],
                cols=3,
            )
            w_bin = int(np.count_nonzero(binary))
            return ProcessResult(
                image=grid,
                metrics={
                    "Piksel Putih Biner": f"{w_bin:,}",
                    "Dilasi": f"{int(np.count_nonzero(d)):,}",
                    "Erosi": f"{int(np.count_nonzero(e)):,}",
                    "Opening": f"{int(np.count_nonzero(o)):,}",
                    "Closing": f"{int(np.count_nonzero(c)):,}",
                },
                summary=f"Perbandingan 4 operasi morfologi biner (T={thresh}, SE={ksize}x{ksize}, iter={iters}).",
            )

        w_before = int(np.count_nonzero(binary))
        w_after = int(np.count_nonzero(out))
        return ProcessResult(
            image=ensure_rgb(out),
            metrics={
                "Threshold Biner": thresh,
                "Structuring Element": f"{ksize} x {ksize}",
                "Iterasi": iters,
                "Piksel Putih Awal": f"{w_before:,}",
                "Piksel Putih Akhir": f"{w_after:,}",
                "Selisih Piksel Putih": f"{w_after - w_before:+,}",
            },
            summary=f"Binary {op_name.upper()} selesai. Piksel putih: {w_before:,} -> {w_after:,}.",
        )

    return _run


_HIT_MISS_PATTERNS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "Persimpangan (Cross)": (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool),
        np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=bool),
    ),
    "Sudut Kiri-Atas (Corner)": (
        np.array([[0, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=bool),
        np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=bool),
    ),
    "Titik Terisolasi": (
        np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=bool),
        np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool),
    ),
    "Garis Horizontal 1x3": (
        np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=bool),
        np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1]], dtype=bool),
    ),
    "Garis Vertikal 3x1": (
        np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=bool),
        np.array([[1, 0, 1], [1, 0, 1], [1, 0, 1]], dtype=bool),
    ),
}


def _hit_or_miss(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    thresh = int(params.get("threshold", 127))
    pattern_name = str(params.get("pattern", "Persimpangan (Cross)"))
    invert = bool(params.get("invert", False))

    binary = (gray < thresh) if invert else (gray > thresh)
    s1, s2 = _HIT_MISS_PATTERNS.get(pattern_name, _HIT_MISS_PATTERNS["Persimpangan (Cross)"])
    hits = ndi.binary_hit_or_miss(binary, structure1=s1, structure2=s2)
    hit_count = int(np.count_nonzero(hits))

    # Visualisasi: citra biner abu-abu + titik kecocokan merah cerah (diperbesar sedikit agar terlihat jelas)
    vis = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    vis[binary] = [210, 220, 235]
    if hit_count > 0:
        dilated_hits = cv2.dilate(hits.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1) > 0
        vis[dilated_hits] = [239, 68, 68]

    return ProcessResult(
        image=vis,
        metrics={
            "Pola SE": pattern_name,
            "Threshold Biner": thresh,
            "Titik Kecocokan (Hits)": f"{hit_count:,}",
            "Piksel Objek Biner": f"{int(np.count_nonzero(binary)):,}",
        },
        summary=f"Hit-or-Miss ({pattern_name}) menemukan {hit_count:,} titik kecocokan pola.",
    )


def _thinning_thickening(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    mode = str(params.get("mode", "Thinning"))
    thresh = int(params.get("threshold", 127))
    max_iter = int(params.get("max_iter", 0))
    invert = bool(params.get("invert", False))

    binary = (gray < thresh) if invert else (gray > thresh)
    iter_arg = None if max_iter <= 0 else max_iter

    if mode == "Thickening":
        # Thickening(A) = complement(Thinning(complement(A)))
        comp_thin = skmorph.thin(~binary, max_num_iter=iter_arg if iter_arg is not None else 5)
        result_bin = ~comp_thin
    else:
        result_bin = skmorph.thin(binary, max_num_iter=iter_arg)

    w_before = int(np.count_nonzero(binary))
    w_after = int(np.count_nonzero(result_bin))
    return ProcessResult(
        image=ensure_rgb(result_bin),
        metrics={
            "Mode": mode,
            "Maks Iterasi": "Penuh" if (max_iter <= 0 and mode == "Thinning") else (iter_arg or 5),
            "Piksel Objek Awal": f"{w_before:,}",
            "Piksel Objek Akhir": f"{w_after:,}",
            "Selisih Piksel": f"{w_after - w_before:+,}",
        },
        summary=f"Morphological {mode} selesai. Piksel objek: {w_before:,} -> {w_after:,}.",
    )


def _skeletonize(image: np.ndarray, params: dict[str, Any]) -> ProcessResult:
    gray = ensure_gray(image)
    thresh = int(params.get("threshold", 127))
    invert = bool(params.get("invert", False))
    overlay = bool(params.get("overlay", True))

    binary = (gray < thresh) if invert else (gray > thresh)
    skel = skmorph.skeletonize(binary)

    w_before = int(np.count_nonzero(binary))
    w_skel = int(np.count_nonzero(skel))
    ratio = (w_skel / w_before * 100.0) if w_before > 0 else 0.0

    if overlay:
        vis = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
        vis[binary] = [75, 85, 105]
        vis[skel] = [56, 189, 248]
    else:
        vis = ensure_rgb(skel)

    return ProcessResult(
        image=vis,
        metrics={
            "Threshold Biner": thresh,
            "Piksel Objek Awal": f"{w_before:,}",
            "Piksel Skeleton": f"{w_skel:,}",
            "Rasio Skeleton": f"{ratio:.2f}%",
        },
        summary=f"Skeletonization mereduksi {w_before:,} piksel objek menjadi {w_skel:,} piksel kerangka ({ratio:.1f}%).",
    )


def register_morphology() -> None:
    gray_specs = [
        ("p5_erosion", "Grayscale Erosion", "erode", "Mengikis piksel terang dengan mengambil nilai minimum lokal dalam kernel.", "A (-) B = min_{(s,t) in B} A(x+s, y+t)"),
        ("p5_dilation", "Grayscale Dilation", "dilate", "Memperluas piksel terang dengan mengambil nilai maksimum lokal dalam kernel.", "A (+) B = max_{(s,t) in B} A(x-s, y-t)"),
        ("p5_opening", "Grayscale Opening", "open", "Erosi diikuti Dilasi untuk menghilangkan bintik terang kecil tanpa mengubah bentuk objek besar.", "A o B = (A (-) B) (+) B"),
        ("p5_closing", "Grayscale Closing", "close", "Dilasi diikuti Erosi untuk menutup celah atau lubang gelap kecil pada objek.", "A . B = (A (+) B) (-) B"),
        ("p5_gradient", "Morphological Gradient", "gradient", "Selisih antara Dilasi dan Erosi untuk mengekstrak tepi/kontur objek.", "Grad(A) = (A (+) B) - (A (-) B)"),
        ("p5_tophat", "Top Hat Transform", "tophat", "Selisih antara citra asli dan hasil Opening untuk menonjolkan detail terang berukuran kecil.", "TopHat(A) = A - (A o B)"),
        ("p5_blackhat", "Black Hat Transform", "blackhat", "Selisih antara hasil Closing dan citra asli untuk menonjolkan detail gelap pada latar terang.", "BlackHat(A) = (A . B) - A"),
    ]

    for aid, title, op_key, desc, formula in gray_specs:
        registry.register(
            AlgorithmSpec(
                id=aid,
                name=title,
                pertemuan=5,
                category="Morphology",
                description=desc,
                func=_gray_morph(op_key),
                params=[
                    ParamSpec("kernel_w", "Lebar Kernel", "int", 5, 1, 31, 2),
                    ParamSpec("kernel_h", "Tinggi Kernel", "int", 5, 1, 31, 2),
                    ParamSpec("iterations", "Iterasi", "int", 1, 1, 10, 1),
                    ParamSpec("kernel_shape", "Bentuk Kernel", "choice", "MORPH_RECT", choices=["MORPH_RECT", "MORPH_ELLIPSE", "MORPH_CROSS"]),
                ],
                default_sample="assets/images.jpg",
                source_file="pertemuan5.py",
                learning=LearningInfo(
                    pengertian=f"{title} adalah operasi morfologi matematis pada citra grayscale berbasis Structuring Element.",
                    tujuan=desc,
                    cara_kerja="Menggeser structuring element (kernel) ke seluruh piksel citra grayscale untuk menghitung operasi morfologi.",
                    rumus=formula,
                    langkah=["Konversi citra ke grayscale.", "Bangun Structuring Element dengan cv2.getStructuringElement.", "Terapkan operasi morfologi sebanyak iterasi yang ditentukan."],
                    contoh_input="assets/images.jpg dengan kernel 5x5.",
                    hasil_output=f"Citra grayscale hasil {title}.",
                    analisis_perbedaan="Ukuran kernel dan jumlah iterasi yang lebih besar memberikan efek pengikisan/penebalan atau isolasi struktur yang lebih kuat.",
                ),
            )
        )

    bin_specs = [
        ("p11_binary_dilation", "Binary Dilation (Dilasi Biner)", "dilate", "Mempertebal objek putih pada citra biner.", "A (+) B", "pertemuan11/dilasibinary.py", "pertemuan12/assets/labeling.png"),
        ("p11_binary_erosion", "Binary Erosion (Erosi Biner)", "erode", "Mengikis batas luar objek putih pada citra biner.", "A (-) B", "pertemuan11/erosibinary.py", "pertemuan11/kartun.png"),
        ("p11_binary_opening", "Binary Opening", "open", "Menghapus noise titik putih kecil pada citra biner (Erosi lalu Dilasi).", "A o B = (A (-) B) (+) B", "pertemuan11/openingnclosing.py", "pertemuan11/kartun.png"),
        ("p11_binary_closing", "Binary Closing", "close", "Menutup lubang hitam kecil dan menyambung celah sempit (Dilasi lalu Erosi).", "A . B = (A (+) B) (-) B", "pertemuan11/openingnclosing.py", "pertemuan11/kartun.png"),
        ("p11_binary_all", "Perbandingan 4 Morfologi Biner", "all", "Membandingkan Biner, Dilasi, Erosi, Opening, dan Closing sekaligus beserta jumlah piksel putih.", "Dilasi, Erosi, Opening, Closing pada citra biner", "pertemuan11/openingnclosing.py & Teori/dilation_binary.py", "pertemuan11/kartun.png"),
    ]

    for aid, title, op_key, desc, formula, src_file, sample in bin_specs:
        registry.register(
            AlgorithmSpec(
                id=aid,
                name=title,
                pertemuan=11,
                category="Morphology",
                description=desc,
                func=_bin_morph(op_key),
                params=[
                    ParamSpec("threshold", "Threshold Biner (0-255)", "int", 127, 0, 255, 1),
                    ParamSpec("kernel_size", "Ukuran Kernel (ganjil)", "int", 3, 3, 21, 2, odd_only=True),
                    ParamSpec("iterations", "Iterasi", "int", 1, 1, 10, 1),
                ],
                default_sample=sample,
                source_file=src_file,
                learning=LearningInfo(
                    pengertian=f"{title} menerapkan operasi morfologi pada citra biner bernilai 0 (hitam) dan 255 (putih).",
                    tujuan=desc,
                    cara_kerja="Citra diubah ke grayscale, dibinarisasi dengan ambang T, lalu diproses dengan kernel persegi ganjil.",
                    rumus=formula,
                    langkah=["Konversi ke grayscale.", "Binarisasi dengan cv2.threshold(T).", "Jalankan operasi morfologi dan bandingkan jumlah piksel putih."],
                    contoh_input=f"{sample} dengan T=127, kernel 3x3.",
                    hasil_output="Citra biner hasil morfologi beserta metrik perubahan piksel putih.",
                    analisis_perbedaan="Dilasi menambah jumlah piksel putih, Erosi menguranginya, Opening membuang noise putih, dan Closing menutup lubang hitam.",
                ),
            )
        )

    registry.register(
        AlgorithmSpec(
            id="ch8_hit_or_miss",
            name="Hit-or-Miss Transformation",
            pertemuan=11,
            category="Morphology",
            description="Mendeteksi pola konfigurasi piksel spesifik (foreground & background sekaligus) pada citra biner menggunakan scipy.ndimage.binary_hit_or_miss.",
            func=_hit_or_miss,
            params=[
                ParamSpec("threshold", "Threshold Biner (0-255)", "int", 127, 0, 255, 1),
                ParamSpec(
                    "pattern",
                    "Pola Structuring Element",
                    "choice",
                    "Persimpangan (Cross)",
                    choices=[
                        "Persimpangan (Cross)",
                        "Sudut Kiri-Atas (Corner)",
                        "Titik Terisolasi",
                        "Garis Horizontal 1x3",
                        "Garis Vertikal 3x1",
                    ],
                ),
                ParamSpec("invert", "Balik Citra Biner (Objek Gelap)", "bool", False),
            ],
            default_sample="pertemuan11/kartun.png",
            source_file="ModulUtama.pdf (Ch. 8.7 Hit-or-Miss Transformation)",
            learning=LearningInfo(
                pengertian="Hit-or-Miss adalah transformasi morfologi biner untuk menemukan lokasi kecocokan bentuk eksak dengan memeriksa piksel objek (hit) dan latar (miss).",
                tujuan="Mendeteksi titik sudut, titik terisolasi, persimpangan garis, atau pola piksel lokal tertentu.",
                cara_kerja="Menerapkan erosi citra A terhadap B1 (hit) dan erosi komplemen A^c terhadap B2 (miss), lalu mengambil irisannya.",
                rumus="A (*) B = (A (-) B1) intersect (A^c (-) B2)",
                langkah=[
                    "Binarisasi citra grayscale dengan ambang T.",
                    "Pilih pasangan kernel B1 (hit) dan B2 (miss).",
                    "Jalankan scipy.ndimage.binary_hit_or_miss dan sorot titik kecocokan.",
                ],
                contoh_input="Citra biner dengan pola Persimpangan atau Sudut.",
                hasil_output="Overlay titik kecocokan berwarna merah di atas citra biner beserta jumlah lokasi cocok.",
                analisis_perbedaan="Berbeda dari erosi biasa, Hit-or-Miss mensyaratkan bentuk foreground dan background cocok secara bersamaan.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch8_thinning_thickening",
            name="Morphological Thinning & Thickening",
            pertemuan=11,
            category="Morphology",
            description="Menipiskan struktur objek biner (Thinning) atau menebalkannya secara terkontrol (Thickening) sambil menjaga konektivitas topologi.",
            func=_thinning_thickening,
            params=[
                ParamSpec("mode", "Mode Operasi", "choice", "Thinning", choices=["Thinning", "Thickening"]),
                ParamSpec("threshold", "Threshold Biner (0-255)", "int", 127, 0, 255, 1),
                ParamSpec("max_iter", "Maks Iterasi (0 = Penuh)", "int", 0, 0, 30, 1),
                ParamSpec("invert", "Balik Citra Biner (Objek Gelap)", "bool", False),
            ],
            default_sample="pertemuan11/kartun.png",
            source_file="ModulUtama.pdf (Ch. 8.8 Thinning & Thickening)",
            learning=LearningInfo(
                pengertian="Thinning mengikis batas objek biner secara bertahap tanpa memutus konektivitas; Thickening adalah operasi dual-nya pada latar belakang.",
                tujuan="Menyederhanakan bentuk biner (seperti huruf atau pembuluh) menjadi goresan tipis atau menebalkan struktur tipis.",
                cara_kerja="Thinning menjalankan skimage.morphology.thin; Thickening menerapkan thinning pada komplemen citra lalu membaliknya kembali.",
                rumus="Thin(A, B) = A \\ (A (*) B),   Thick(A, B) = (Thin(A^c, B))^c",
                langkah=[
                    "Binarisasi citra grayscale.",
                    "Pilih mode Thinning atau Thickening serta batas iterasi.",
                    "Bandingkan perubahan jumlah piksel foreground sebelum dan sesudah.",
                ],
                contoh_input="Citra biner huruf atau objek dengan max_iter = 0 (konvergen penuh).",
                hasil_output="Citra biner yang lebih tipis (Thinning) atau lebih tebal (Thickening).",
                analisis_perbedaan="Berbeda dari erosi/dilasi, Thinning mempertahankan sambungan topologi agar objek tidak terputus.",
            ),
        )
    )

    registry.register(
        AlgorithmSpec(
            id="ch8_skeletonize",
            name="Morphological Skeletonization",
            pertemuan=11,
            category="Morphology",
            description="Mereduksi setiap objek biner menjadi kerangka (medial axis) selebar 1 piksel sambil mempertahankan struktur topologinya.",
            func=_skeletonize,
            params=[
                ParamSpec("threshold", "Threshold Biner (0-255)", "int", 127, 0, 255, 1),
                ParamSpec("invert", "Balik Citra Biner (Objek Gelap)", "bool", False),
                ParamSpec("overlay", "Tampilkan Overlay di Atas Biner", "bool", True),
            ],
            default_sample="assets/Figure4.9a.png",
            source_file="ModulUtama.pdf (Ch. 8.8 Skeletonization)",
            learning=LearningInfo(
                pengertian="Skeletonization mengekstrak sumbu tengah (skeleton) selebar 1 piksel yang merepresentasikan geometri dan topologi objek biner.",
                tujuan="Ekstraksi fitur bentuk untuk pengenalan karakter (OCR), sidik jari, dan analisis percabangan.",
                cara_kerja="Menjalankan algoritma penipisan Zhang-Suen / Lee melalui skimage.morphology.skeletonize hingga mencapai ketebalan 1 piksel.",
                rumus="S(A) = union_{k=0..K} [ (A (-) kB) - ((A (-) kB) o B) ]",
                langkah=[
                    "Binarisasi citra grayscale dengan ambang T.",
                    "Terapkan skimage.morphology.skeletonize(binary).",
                    "Opsional: tampilkan kerangka berwarna cyan di atas citra biner.",
                ],
                contoh_input="assets/Figure4.9a.png (invert=True) atau pertemuan11/kartun.png.",
                hasil_output="Kerangka objek selebar 1 piksel beserta rasio kompresi piksel.",
                analisis_perbedaan="Jumlah piksel berkurang drastis namun titik ujung (endpoints) dan percabangan bentuk tetap terwakili.",
            ),
        )
    )
