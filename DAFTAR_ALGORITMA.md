# DAFTAR ALGORITMA — PixLab Studio

Daftar **38 operasi** pengolahan citra digital dalam **9 kategori (Chapter 1–9)** setelah revisi sesuai laporan praktikum sebelumnya dan Pertemuan 14.

## Chapter 1. Image Fundamentals (1 Operasi)
1. **Grayscale & Histogram 256-Level** (`p1_grayscale_histogram`)
   - Parameter: `bins` (64, 128, 256)
   - Rumus: $H(k) = \sum_{x,y} \mathbb{I}[I(x,y) = k], \; k \in [0, 255]$

## Chapter 2. Spatial Filtering (4 Operasi)
2. **Mean Filter (Averaging)** (`ch4_mean_filter`) — Parameter: `kernel_size` (ganjil)
3. **Median Filter** (`ch4_median_filter`) — Parameter: `kernel_size` (ganjil)
4. **Max Filter** (`ch4_max_filter`) — Parameter: `kernel_size` (ganjil)
5. **Min Filter** (`ch4_min_filter`) — Parameter: `kernel_size` (ganjil)

## Chapter 3. Geometric Transformation (6 Operasi)
6. **Image Zooming (Perbesaran)** (`p3_zoom`) — Parameter: `scale` (1.0–4.0), `interpolation`
7. **Image Scaling (Pengecilan)** (`p3_scale`) — Parameter: `scale` (0.1–1.0), `interpolation`
8. **Image Rotation (Rotasi)** (`p3_rotate`) — Parameter: `angle` (-360..360), `scale` (0.2–2.0)
9. **Image Translation (Translasi)** (`p4_translate`) — Parameter: `tx` (-300..300), `ty` (-300..300)
10. **Image Shearing (Geseran Miring)** (`p4_shear`) — Parameter: `shear_x` (-1.0..1.0), `shear_y` (-1.0..1.0)
11. **Min-Max RGB Channel Normalization** (`p4_normalize_rgb`) — Rumus: $\hat{I}_c = \frac{I_c - \min(I_c)}{\max(I_c) - \min(I_c)} \times 255$

## Chapter 4. Edge Detection (1 Operasi)
12. **Perbandingan Sobel vs Prewitt** (`p6_sobel_prewitt`) — Komparasi gradien orde pertama Sobel vs Prewitt berdampingan

## Chapter 5. Morphology (12 Operasi)
13. **Grayscale Erosion** (`p5_erosion`) — $A \ominus B$
14. **Grayscale Dilation** (`p5_dilation`) — $A \oplus B$
15. **Grayscale Opening** (`p5_opening`) — $(A \ominus B) \oplus B$
16. **Grayscale Closing** (`p5_closing`) — $(A \oplus B) \ominus B$
17. **Morphological Gradient** (`p5_gradient`) — $(A \oplus B) - (A \ominus B)$
18. **Top Hat Transform** (`p5_tophat`) — $A - (A \circ B)$
19. **Black Hat Transform** (`p5_blackhat`) — $(A \bullet B) - A$
20. **Binary Dilation (Dilasi Biner)** (`p11_binary_dilation`)
21. **Binary Erosion (Erosi Biner)** (`p11_binary_erosion`)
22. **Binary Opening** (`p11_binary_opening`)
23. **Binary Closing** (`p11_binary_closing`)
24. **Perbandingan 4 Morfologi Biner** (`p11_binary_all`)

## Chapter 6. Point Processing (4 Operasi)
25. **Image Inverse (Negative)** (`p7_inverse`) — $t(i,j) = 255 - I(i,j)$
26. **Brightness Transformation (`T(x) = x + c`)** (`p7_brightness`) — Parameter: `delta` (-255..255)
27. **Power-Law / Gamma Correction** (`p7_gamma`) — Parameter: `gamma`, `c`, `norm_mode`
28. **Perbandingan Transformasi Point Processing** (`p7_compare_all`) — Inverse, Brightness, Dual Gamma

## Chapter 7. Frequency Domain (FFT) (2 Operasi)
29. **Perbandingan Semua Low-Pass Filter** (`p8_lpf_compare`) — ILPF vs BLPF vs GLPF (Parameter: `d0`, `order`)
30. **Perbandingan Semua High-Pass Filter** (`p8_hpf_compare`) — IHPF vs BHPF vs GHPF (Parameter: `d0`, `order`)

## Chapter 8. Segmentation (6 Operasi)
31. **Perbandingan Otsu vs Renyi Entropy** (`p9_otsu_vs_renyi`) — Parameter: `alpha`, `invert`
32. **Adaptive Thresholding (Lokal)** (`p10_adaptive`) — Parameter: `block_size`, `offset`, `method`
33. **Region Growing (Seed-Based)** (`p10_region_growing`) — Parameter: `seed_x`, `seed_y`, `toleransi`
34. **Watershed Segmentation** (`p10_watershed`) — Parameter: `erode_iter`, `dist_percent`
35. **K-Means Color Segmentation** (`p10_kmeans`) — Parameter: `k`, `color_space`
36. **GrabCut Segmentation (Graph Cut)** (`p10_grabcut`) — Parameter: `margin_pct`, `iterations`, `bg_mode`

## Chapter 9. Object Detection & Region Analysis — Pertemuan 14 (2 Operasi)
37. **Pemisahan Karakter Figure 4.9(a) (`regionprops`)** (`p14_char_separation`) — Parameter: `connectivity`, `save_files`
38. **Klasifikasi Ukuran Koin (Diameter Ekuivalen)** (`p14_coin_diameter`) — Parameter: `min_area`, `toleransi_px`
