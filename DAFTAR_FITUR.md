# DAFTAR FITUR — IMAGE PROCESSING LAB

1. **Dashboard Ringkas & Informatif**
   - Statistik total 14 pertemuan, jumlah algoritma terdaftar, jumlah kategori, dan total riwayat proses.
   - Kartu gambar terakhir yang diproses, daftar riwayat terbaru, *Quick Access*, dan status ketersediaan library Python (`cv2`, `numpy`, `PIL`, `matplotlib`, `scipy`, `skimage`, `pydicom`, `sqlite3`, `customtkinter`).
2. **Navigasi Sidebar 20 Item**
   - Dashboard, Pertemuan 1 s.d. Pertemuan 14, All Operations, Image Workspace, Image Analysis, Pipeline Builder, History, Settings, About.
3. **Image Workspace Profesional**
   - Open Image (PNG, JPG, BMP, TIFF, WebP, DICOM `.dcm`) + Drag & Drop (jika `tkinterdnd2` tersedia) + Load Sample per Pertemuan.
   - Mode tampilan: Side-by-Side (Original vs Processed), Single Processed, Before/After Split Slider.
   - Zoom In, Zoom Out, Fit to Screen, Reset Image, Undo & Redo stack.
   - Panel informasi citra lengkap: Filename, Width, Height, Channels, Color Mode, File Size, Format.
   - Klik langsung pada gambar untuk memilih titik *Seed* pada Region Growing.
4. **Interactive Parameter Panel & Live Preview**
   - Slider, input angka, dropdown, dan checkbox dinamis per algoritma.
   - Pemrosesan di *background thread* dengan *debounce* agar GUI responsif dan tidak *freeze*.
5. **Image Analysis**
   - Histogram RGB & Grayscale real-time (Matplotlib embedded).
   - Statistik piksel: Dimensi, Mean, Standard Deviation, Min, Max, Median, dan cuplikan matriks piksel.
   - Rincian perhitungan/hasil metrik dari algoritma yang baru dijalankan (nilai threshold Otsu/Renyi, jumlah objek/koin/karakter, jumlah piksel putih, daftar lingkaran/garis Hough).
6. **Educational / Learning Mode**
   - Menampilkan 10 komponen pembelajaran untuk setiap algoritma: Nama, Pengertian, Tujuan, Cara Kerja, Rumus Matematika, Parameter, Langkah Pemrosesan, Contoh Input, Hasil Output, dan Analisis Sebelum vs Sesudah.
7. **Image Processing Pipeline**
   - Menyusun rantai beberapa operasi secara berurutan (Tambah, Hapus, Geser Atas/Bawah, Ubah Parameter, Jalankan Pipeline, Simpan & Muat JSON Pipeline).
8. **SQLite History & Export**
   - Pencatatan otomatis ke `database/history.db` (nama gambar, operasi, parameter JSON, tanggal, path hasil, status).
   - Export citra: PNG, JPG, BMP, TIFF.
   - Export tambahan: Comparison Image (Side-by-Side), Histogram PNG, Operation History CSV/JSON, Processing Report PDF (via `matplotlib.backends.backend_pdf.PdfPages`).
9. **Theme & Pengaturan**
   - Dark Theme (default) dan Light Theme dengan aksen biru/teal.
