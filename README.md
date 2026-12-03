<div align="center">

# 🖼️ PixLab Studio

### Digital Image Processing Toolkit

Aplikasi desktop pengolahan citra digital berbasis **Python + CustomTkinter** —
**70 operasi** dalam **9 kategori**, lengkap dengan mode pembelajaran, pipeline builder, dan riwayat berbasis SQLite.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-1F6FEB)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-0.21%2B-F7931E)
![Operations](https://img.shields.io/badge/Operations-70-success)
![Categories](https://img.shields.io/badge/Categories-9-blue)

</div>

---

## 📖 Tentang

**PixLab Studio** adalah aplikasi desktop mandiri (*self-contained*) untuk mempelajari dan mempraktikkan **Pengolahan Citra Digital**. Seluruh materi dan praktikum 14 pertemuan terintegrasi dalam satu aplikasi: setiap algoritma dapat dijalankan secara interaktif dengan parameter yang dapat diatur, dilihat proses belajarnya, dirangkai menjadi pipeline, dan seluruh riwayat pemrosesan tersimpan otomatis.

## ✨ Fitur Utama

- **🏠 Dashboard** — Ringkasan 70 operasi, 9 kategori, riwayat pemrosesan terbaru, *Quick Access*, dan status ketersediaan library Python.
- **🧭 Navigasi Berbasis Kategori** — Jelajahi operasi per kategori lewat sidebar, atau buka halaman *All Operations*.
- **🖼️ Image Workspace** — Mode tampilan *Side-by-Side*, *Processed Only*, dan *Before/After Split Slider*; Zoom In/Out/Fit; Undo/Redo; Reset; klik langsung pada citra untuk memilih *seed* Region Growing; *Live Preview* berbasis *worker thread* agar GUI tetap responsif.
- **📊 Image Analysis** — Histogram RGB & Grayscale, statistik piksel (mean, standar deviasi, min, max, median), cuplikan matriks piksel 8×8, dan Export Histogram ke PNG.
- **🎓 Learning Mode** — 10 komponen materi pembelajaran untuk setiap algoritma: pengertian, tujuan, cara kerja, rumus matematika, parameter, langkah pemrosesan, contoh input/output, dan analisis sebelum vs sesudah.
- **🔗 Pipeline Builder** — Rangkai beberapa operasi menjadi satu alur, ubah urutan dan parameternya, lalu simpan/muat sebagai JSON.
- **🗂️ SQLite History & Export** — Riwayat tersimpan otomatis di SQLite. Export hasil ke PNG, JPG, BMP, TIFF, *Comparison Image*, riwayat CSV/JSON, dan *Processing Report* PDF.
- **🧪 Sample Citra Terintegrasi** — Contoh citra siap pakai di folder `samples/`, termasuk citra medis DICOM (`.dcm`).

## 🗂️ Kategori Operasi

| # | Kategori | Contoh Operasi |
|---|----------|----------------|
| 1 | Image Fundamentals | Grayscale & Histogram 256-Level, DICOM Medical Image Reader |
| 2 | Spatial Filtering | Konvolusi dan filter kernel spasial |
| 3 | Geometric Transformation | Zoom, Scaling, Rotation, Translation, Shearing, Normalisasi RGB |
| 4 | Edge Detection | Canny, Sobel, Prewitt |
| 5 | Morphology | Erosion, Dilation, Opening, Closing, Gradient, Top Hat, Black Hat (grayscale & biner) |
| 6 | Point Processing | Negative, Brightness, Power-Law / Gamma Correction |
| 7 | Frequency Domain (FFT) | FFT Spectrum, Inverse FFT, ILPF, BLPF, GLPF, IHPF, BHPF, GHPF |
| 8 | Segmentation | Otsu, Renyi Entropy, Adaptive Thresholding, Region Growing, Watershed, K-Means, GrabCut |
| 9 | Object Detection & Region Analysis | Labeling & Bounding Box, Hough Line/Circle, Coin Counting, Character Segmentation |

Daftar lengkap beserta parameter dan rumus setiap algoritma: **[DAFTAR_ALGORITMA.md](DAFTAR_ALGORITMA.md)**

## 🛠️ Teknologi

| Library | Kegunaan |
|---------|----------|
| [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) | Antarmuka desktop modern (dark/light theme) |
| [OpenCV](https://opencv.org/) | Operasi pengolahan citra utama |
| [NumPy](https://numpy.org/) | Komputasi array dan matriks piksel |
| [scikit-image](https://scikit-image.org/) | Filter, segmentasi, dan analisis region |
| [SciPy](https://scipy.org/) | Komputasi saintifik pendukung |
| [Matplotlib](https://matplotlib.org/) | Histogram dan export laporan PDF |
| [Pillow](https://python-pillow.org/) | Baca/tulis format citra |
| [pydicom](https://pydicom.github.io/) | Membaca citra medis DICOM |
| SQLite (bawaan Python) | Penyimpanan riwayat pemrosesan |

## 📁 Struktur Proyek

```
pixlab-studio/
├── main.py                  # Entry point aplikasi
├── requirements.txt         # Daftar dependensi
├── algorithms/              # Implementasi operasi citra per kategori
│   ├── fundamentals.py
│   ├── geometric.py
│   ├── morphology.py
│   ├── edge_detection.py
│   ├── spatial_filters.py
│   ├── point_processing.py
│   ├── frequency.py
│   ├── segmentation.py
│   ├── object_analysis.py
│   └── utils.py
├── core/                    # Logika inti aplikasi
│   ├── app.py               # Kelas aplikasi utama
│   ├── registry.py          # Registri operasi & metadata algoritma
│   ├── image_processor.py
│   ├── image_loader.py
│   ├── pipeline_manager.py
│   ├── history_manager.py   # Riwayat SQLite
│   ├── export_manager.py
│   └── models.py
├── ui/                      # Antarmuka CustomTkinter
│   ├── pages/               # Dashboard, Workspace, Analysis, Pipeline, History, Settings & About
│   ├── sidebar.py
│   ├── parameter_panel.py
│   ├── image_viewer.py
│   ├── learning_mode.py
│   ├── theme.py
│   └── widgets.py
├── samples/                 # Citra contoh (termasuk DICOM .dcm)
└── tests/                   # Unit test
```

## 🚀 Instalasi

**Prasyarat:** Python 3.10 atau lebih baru.

```bash
git clone https://github.com/MuhammadRidhaRezeki/pixlab-studio.git
cd pixlab-studio
pip install -r requirements.txt
```

## ▶️ Cara Menjalankan

```bash
python main.py
```

## 🧪 Menjalankan Unit Test

```bash
python -m unittest discover -s tests -v
```

## 📚 Dokumentasi

- **[DAFTAR_FITUR.md](DAFTAR_FITUR.md)** — Daftar lengkap fitur aplikasi
- **[DAFTAR_ALGORITMA.md](DAFTAR_ALGORITMA.md)** — Daftar algoritma, parameter, dan rumusnya
- **[ARSITEKTUR_PROGRAM.md](ARSITEKTUR_PROGRAM.md)** — Arsitektur dan desain program

## 👤 Author

**Muhammad Ridha Rezeki**
Informatics Engineering Student — Politeknik Negeri Lhokseumawe
Web Developer · Backend Developer · AI Trainer

---

<div align="center">
<sub>Dibangun sebagai media pembelajaran dan praktikum Pengolahan Citra Digital.</sub>
</div>
