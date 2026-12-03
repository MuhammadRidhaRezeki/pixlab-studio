# ARSITEKTUR PROGRAM — IMAGE PROCESSING LAB

## Pola Arsitektur
Aplikasi menggunakan **Registry-Driven Clean Architecture** yang memisahkan *presentation layer* (`ui/`), *application core* (`core/`), dan *domain algorithms* (`algorithms/`).

```
IMAGE_PROCESSING_LAB/
├── main.py                     # Entry point utama aplikasi
├── requirements.txt            # Daftar dependensi Python
├── README.md                   # Panduan instalasi & penggunaan
├── ANALISIS_PERTEMUAN.md       # Pemetaan Pertemuan 1-14
├── DAFTAR_ALGORITMA.md         # Katalog algoritma & rumus
├── DAFTAR_FITUR.md             # Spesifikasi fitur aplikasi
├── ARSITEKTUR_PROGRAM.md       # Dokumen arsitektur ini
│
├── core/
│   ├── models.py               # Dataclass: ImageDocument, ParamSpec, LearningInfo, AlgorithmSpec, ProcessResult, PipelineStep
│   ├── registry.py             # Registry pusat semua algoritma & pemetaan Pertemuan 1-14
│   ├── image_loader.py         # Loader PNG/JPG/BMP/TIFF/DICOM + metadata + sampel bawaan
│   ├── image_processor.py      # Eksekusi algoritma aman + undo/redo + worker thread
│   ├── pipeline_manager.py     # Eksekusi, tambah/hapus/urut, save/load JSON pipeline
│   ├── history_manager.py      # CRUD riwayat pengolahan berbasis SQLite (database/history.db)
│   ├── export_manager.py       # Export PNG/JPG/BMP/TIFF, comparison, histogram, CSV, PDF report
│   └── app.py                  # Controller jendela utama CustomTkinter
│
├── algorithms/
│   ├── utils.py                # Helper konversi RGB/Gray/uint8 & validasi
│   ├── fundamentals.py         # Pertemuan 1 (Histogram Grayscale, DICOM)
│   ├── geometric.py            # Pertemuan 3 & 4 (Zoom, Scale, Rotate, Translate, Shear, Normalize)
│   ├── edge_detection.py       # Pertemuan 4 & 6 (Canny, Sobel, Prewitt)
│   ├── morphology.py           # Pertemuan 5 & 11 (Grayscale & Binary Morphology)
│   ├── point_processing.py     # Pertemuan 7 (Inverse, Brightness, Power-Law/Gamma)
│   ├── frequency.py            # Pertemuan 8 (FFT, IFFT, ILPF/BLPF/GLPF, IHPF/BHPF/GHPF)
│   ├── segmentation.py         # Pertemuan 9 & 10 (Otsu, Renyi, Adaptive, Region Growing, Watershed, K-Means, GrabCut)
│   └── object_analysis.py      # Pertemuan 12, 13, 14 (Labeling, Hough Line/Circle, Coin Counting, Character Separation)
│
├── ui/
│   ├── theme.py                # Palet warna Dark/Light, font, konstanta styling
│   ├── widgets.py              # Komponen reusable (StatCard, SectionHeader, ScrollableList)
│   ├── sidebar.py              # Navigasi kiri 20 item
│   ├── image_viewer.py         # Viewer citra dengan zoom, side-by-side, split slider, klik seed
│   ├── parameter_panel.py      # Generator form parameter dinamis + debounced live preview
│   ├── learning_mode.py        # Panel Educational / Learning Mode 10 bagian
│   └── pages/
│       ├── dashboard.py        # Halaman Dashboard
│       ├── pertemuan_page.py   # Halaman dinamis Pertemuan 1-14
│       ├── all_operations_page.py # Katalog & pencarian semua operasi
│       ├── workspace_page.py   # Image Workspace lengkap
│       ├── analysis_page.py    # Halaman Analisis Histogram & Statistik Piksel
│       ├── pipeline_page.py    # Image Processing Pipeline Builder
│       ├── history_page.py     # Riwayat SQLite & Export
│       └── settings_about_page.py # Settings (Dark/Light) & About
│
├── database/                   # history.db (SQLite)
├── samples/                    # Referensi & salinan sampel bila diperlukan
├── reports/                    # Output laporan PDF & ekspor
├── logs/                       # Log aplikasi
└── tests/                      # Unit test untuk seluruh algoritma, pipeline, & storage
```

## Aliran Data (Data Flow)
1. `ImageLoader` memuat citra (RGB `uint8` + metadata `ImageDocument`) tanpa pernah memodifikasi citra asli.
2. Pengguna memilih algoritma dari halaman `Pertemuan 1–14`, `All Operations`, atau `Workspace`.
3. `ParameterPanel` membentuk kontrol input dari `AlgorithmSpec.params` dan memicu eksekusi *debounced* di *worker thread*.
4. `ImageProcessor` memanggil `spec.func(original_copy, params)` -> mengembalikan `ProcessResult(image, metrics, extra_figures, summary)`.
5. `ImageViewer` memperbarui pratinjau di *main UI thread* (`after()`), `HistoryManager` mencatat ke SQLite saat pengguna menyimpan/menerapkan, dan `ExportManager` menangani ekspor gambar maupun laporan PDF.
