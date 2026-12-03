# PixLab Studio — Digital Image Processing Toolkit

Aplikasi desktop mandiri (*self-contained*) berbasis **Python + CustomTkinter** yang mengintegrasikan **70 operasi** Pengolahan Citra Digital dalam **9 kategori**.

## Fitur Utama
- **Dashboard** dengan ringkasan 70 operasi, 9 kategori, riwayat terbaru, Quick Access, dan status library Python.
- **Navigasi Berbasis Kategori Operasi** (*Image Fundamentals, Spatial Filtering, Geometric Transformation, Edge Detection, Morphology, Point Processing, Frequency Domain (FFT), Segmentation, Object Detection & Region Analysis*).
- **Image Workspace** dengan Side-by-Side, Processed Only, Before/After Split Slider, Zoom In/Out/Fit, Undo/Redo, Reset, klik langsung *Seed* untuk Region Growing, dan Live Preview berbasis *worker thread*.
- **Image Analysis** (Histogram RGB & Grayscale, statistik piksel, cuplikan matriks 8x8, Export Histogram PNG).
- **Learning Mode** (10 komponen materi pembelajaran per algoritma).
- **Image Processing Pipeline** (rangkai multi-operasi, ubah urutan, simpan/muat JSON).
- **SQLite History & Export** (PNG, JPG, BMP, TIFF, Comparison Image, CSV/JSON History, dan Processing Report PDF).
- **Sample Citra Terintegrasi** di folder `samples/` (termasuk DICOM `.dcm`).

## Instalasi Dependensi
```powershell
pip install -r requirements.txt
```

## Cara Menjalankan
```powershell
python main.py
```

## Menjalankan Unit Test
```powershell
python -m unittest discover -s tests -v
```
