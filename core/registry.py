from __future__ import annotations

from typing import Optional
from core.models import AlgorithmSpec, PertemuanInfo


PERTEMUAN_META: dict[int, PertemuanInfo] = {
    1: PertemuanInfo(
        number=1,
        title="Akuisisi Citra, Histogram & DICOM",
        subtitle="Membaca citra grayscale, histogram 256-level, dan citra medis DICOM (.dcm)",
        source_files=["pertemuan2/histogramgrayscale.py", "pertemuan2/dcm.py", "Teori/Dicom.py"],
        default_sample="pertemuan2/greyscale.png",
        notes="Sesuai struktur perkuliahan: materi citra dari folder pertemuan2 (Histogram & DICOM) dipetakan sebagai Pertemuan 1.",
    ),
    2: PertemuanInfo(
        number=2,
        title="Pengantar Pemrograman Python",
        subtitle="Sesi fondasi bahasa Python (non-pengolahan citra)",
        source_files=["pertemuan2.py"],
        default_sample=None,
        notes="Materi Pertemuan 2 berfokus pada dasar fungsi Python (Basic Python Math tidak dimasukkan ke dalam toolkit citra sesuai instruksi).",
    ),
    3: PertemuanInfo(
        number=3,
        title="Transformasi Geometri Dasar",
        subtitle="Zooming, Scaling/Shrinking, Perbandingan Skala, dan Rotasi Citra",
        source_files=["pertemuan3.py"],
        default_sample="assets/images.jpg",
    ),
    4: PertemuanInfo(
        number=4,
        title="Transformasi Afin, Normalisasi & Canny",
        subtitle="Translasi, Shearing, Normalisasi Kanal RGB Min-Max, dan Deteksi Tepi Canny",
        source_files=["pertemuan4.py"],
        default_sample="assets/images.jpg",
    ),
    5: PertemuanInfo(
        number=5,
        title="Morfologi Citra Grayscale",
        subtitle="Erosion, Dilation, Opening, Closing, Gradient, Top Hat, dan Black Hat",
        source_files=["pertemuan5.py"],
        default_sample="assets/images.jpg",
    ),
    6: PertemuanInfo(
        number=6,
        title="Deteksi Tepi Gradien (Sobel & Prewitt)",
        subtitle="Operator turunan orde pertama Sobel, Prewitt, dan perbandingannya",
        source_files=["pertemuan6.py"],
        default_sample="assets/images.jpg",
    ),
    7: PertemuanInfo(
        number=7,
        title="Transformasi Intensitas (Point Processing)",
        subtitle="Image Inverse, Brightness T(x)=x+c, dan Power-Law / Gamma Correction",
        source_files=["pertemuan7/imageinverse.py", "pertemuan7/50pixel.py", "pertemuan7/gamma.py", "pertemuan7/gabungan_transformasi.py"],
        default_sample="pertemuan7/image.png",
    ),
    8: PertemuanInfo(
        number=8,
        title="Transformasi Fourier 2D & Filter Frekuensi",
        subtitle="FFT 2D Spectrum, Inverse FFT, Ideal/Butterworth/Gaussian LPF & HPF",
        source_files=["pertemuan8.py"],
        default_sample="assets/images.jpg",
    ),
    9: PertemuanInfo(
        number=9,
        title="Segmentasi Thresholding Global & Entropi",
        subtitle="Otsu's Thresholding, Renyi Entropy Thresholding, dan Perbandingan Keduanya",
        source_files=["pertemuan9.py"],
        default_sample="assets/images2.jpg",
    ),
    10: PertemuanInfo(
        number=10,
        title="Segmentasi Citra Lanjutan",
        subtitle="Adaptive Thresholding, Region Growing, Watershed, Otsu OpenCV, K-Means, GrabCut",
        source_files=["pertemuan10.py", "1.py"],
        default_sample="assets/images2.jpg",
    ),
    11: PertemuanInfo(
        number=11,
        title="Morfologi Citra Biner",
        subtitle="Binary Dilation, Erosion, Opening, Closing & Statistik Piksel Putih",
        source_files=["pertemuan11/dilasibinary.py", "pertemuan11/erosibinary.py", "pertemuan11/openingnclosing.py"],
        default_sample="pertemuan11/kartun.png",
    ),
    12: PertemuanInfo(
        number=12,
        title="Labeling Objek, Hough Dasar & Analisis Wilayah",
        subtitle="Connected Component Labeling, Hough Line/Circle Dasar, Hitung Koin Luas, Karakter Biner",
        source_files=["pertemuan12/labeling.py", "pertemuan12/houghline.py", "pertemuan12/houghcircle.py", "pertemuan12/hitungkoin.py", "pertemuan12/misahintchartext.py"],
        default_sample="pertemuan12/assets/labeling.png",
    ),
    13: PertemuanInfo(
        number=13,
        title="Deteksi Objek Geometris (Hough Transform)",
        subtitle="Deteksi Garis (HoughLines) dan Deteksi Lingkaran (HoughCircles) Visual",
        source_files=["pertemuan13.py"],
        default_sample="pertemuan12/assets/houghline.png",
    ),
    14: PertemuanInfo(
        number=14,
        title="Studi Kasus Lanjutan regionprops",
        subtitle="Pemisahan Karakter Figure 4.9(a) & Klasifikasi Ukuran Koin Diameter Ekuivalen",
        source_files=["pertemuan14.py"],
        default_sample="assets/Figure4.9a.png",
    ),
}


class AlgorithmRegistry:
    def __init__(self) -> None:
        self._algorithms: dict[str, AlgorithmSpec] = {}
        self._order: list[str] = []

    def register(self, spec: AlgorithmSpec) -> None:
        if spec.id not in self._algorithms:
            self._order.append(spec.id)
        self._algorithms[spec.id] = spec

    def get(self, algo_id: str) -> Optional[AlgorithmSpec]:
        return self._algorithms.get(algo_id)

    def all(self) -> list[AlgorithmSpec]:
        return [self._algorithms[aid] for aid in self._order]

    def by_pertemuan(self, number: int) -> list[AlgorithmSpec]:
        return [spec for spec in self.all() if spec.pertemuan == number]

    def by_category(self, category: str) -> list[AlgorithmSpec]:
        return [spec for spec in self.all() if spec.category == category]

    def categories(self) -> list[str]:
        seen: list[str] = []
        for spec in self.all():
            if spec.category not in seen:
                seen.append(spec.category)
        return seen

    def search(self, query: str) -> list[AlgorithmSpec]:
        q = query.strip().lower()
        if not q:
            return self.all()
        return [
            spec
            for spec in self.all()
            if q in spec.name.lower()
            or q in spec.category.lower()
            or q in spec.description.lower()
            or f"pertemuan {spec.pertemuan}" in q
        ]


registry = AlgorithmRegistry()
