# DAFTAR ALGORITMA — IMAGE PROCESSING LAB

Seluruh algoritma berikut berasal langsung dari materi dan praktikum Pertemuan 1–14 (tanpa operasi Basic Python Math).

## 1. Image Fundamentals & DICOM (Pertemuan 1)
1. **Grayscale & Histogram 256-Level** (`p1_grayscale_histogram`)
   - Parameter: `bins` (default 256)
   - Rumus: $H(k) = \sum_{x,y} \mathbb{I}[I(x,y) = k], \; k \in [0, 255]$
2. **DICOM Medical Image Reader** (`p1_dicom_reader`)
   - Parameter: `window_normalize` (bool)
   - Fungsi: `pydicom.dcmread()`, normalisasi `pixel_array` ke 8-bit dan ekstraksi metadata pasien.

## 2. Geometric Transformation (Pertemuan 3 & 4)
3. **Image Zooming / Perbesaran** (`p3_zoom`) — Parameter: `scale` (1.1–4.0), `interpolation` (`INTER_LINEAR`, `INTER_CUBIC`, `INTER_NEAREST`)
4. **Image Scaling / Pengecilan** (`p3_scale`) — Parameter: `scale` (0.1–1.0), `interpolation` (`INTER_AREA`, `INTER_LINEAR`)
5. **Dual Scale Comparison** (`p3_dual_scale`) — Parameter: `scale_1` (1.5), `scale_2` (0.5)
6. **Image Rotation** (`p3_rotate`) — Parameter: `angle` (-360 s.d. 360), `scale` (0.2–2.0)
7. **Image Translation** (`p4_translate`) — Parameter: `tx` (-300..300), `ty` (-300..300)
   - Matriks: $M = \begin{bmatrix} 1 & 0 & t_x \\ 0 & 1 & t_y \end{bmatrix}$
8. **Image Shearing** (`p4_shear`) — Parameter: `shear_x` (-1.0..1.0), `shear_y` (-1.0..1.0)
   - Matriks: $M = \begin{bmatrix} 1 & sh_x & 0 \\ sh_y & 1 & 0 \end{bmatrix}$
9. **Min-Max RGB Channel Normalization** (`p4_normalize_rgb`) — Rumus: $\hat{I}_c = \frac{I_c - \min(I_c)}{\max(I_c) - \min(I_c)} \times 255$

## 3. Morphological Image Processing (Pertemuan 5 & 11)
10. **Grayscale Erosion** (`p5_erosion`) — $A \ominus B$, Parameter: `kernel_w`, `kernel_h`, `iterations`, `kernel_shape`
11. **Grayscale Dilation** (`p5_dilation`) — $A \oplus B$, Parameter: `kernel_w`, `kernel_h`, `iterations`, `kernel_shape`
12. **Grayscale Opening** (`p5_opening`) — $(A \ominus B) \oplus B$
13. **Grayscale Closing** (`p5_closing`) — $(A \oplus B) \ominus B$
14. **Morphological Gradient** (`p5_gradient`) — $(A \oplus B) - (A \ominus B)$
15. **Top Hat Transform** (`p5_tophat`) — $A - (A \circ B)$
16. **Black Hat Transform** (`p5_blackhat`) — $(A \bullet B) - A$
17. **Binary Dilation** (`p11_binary_dilation`) — Threshold $T$ (default 127), `kernel_size` ganjil, `iterations`
18. **Binary Erosion** (`p11_binary_erosion`) — Threshold $T$, `kernel_size`, `iterations`
19. **Binary Opening** (`p11_binary_opening`) — Threshold $T$, `kernel_size`, `iterations`
20. **Binary Closing** (`p11_binary_closing`) — Threshold $T$, `kernel_size`, `iterations`
21. **Binary Morphology Comparison (All 4)** (`p11_binary_all`) — Perbandingan Dilasi, Erosi, Opening, Closing + statistik piksel putih

## 4. Edge Detection (Pertemuan 4 & 6)
22. **Canny Edge Detection** (`p4_canny`) — Parameter: `threshold1` (0..500), `threshold2` (0..800)
23. **Sobel Edge Filter** (`p6_sobel`) — $G = \sqrt{G_x^2 + G_y^2}$ (`skimage.filters.sobel`)
24. **Prewitt Edge Filter** (`p6_prewitt`) — `skimage.filters.prewitt`
25. **Sobel vs Prewitt Comparison** (`p6_sobel_prewitt`) — Perbandingan berdampingan

## 5. Point Processing (Pertemuan 7)
26. **Image Inverse / Negative** (`p7_inverse`) — $t(i,j) = 255 - I(i,j)$
27. **Brightness Transformation** (`p7_brightness`) — $T(x) = \text{clip}(x + b, 0, 255)$, Parameter: `delta` (-255..255)
28. **Power-Law / Gamma Correction** (`p7_gamma`) — $s = \text{clip}(c \cdot (r/r_{\text{norm}})^\gamma \cdot 255, 0, 255)$, Parameter: `gamma`, `c`, `norm_mode` (`255` / `max`)
29. **Point Processing Comparison (Inverse, Brightness, Dual Gamma)** (`p7_compare_all`)

## 6. Frequency Domain / FFT (Pertemuan 8)
30. **2D FFT Magnitude Spectrum** (`p8_fft_spectrum`) — $M(u,v) = 20 \log(|F_{\text{shift}}(u,v)| + 1)$
31. **Inverse FFT Reconstruction** (`p8_ifft`) — $|\mathcal{F}^{-1}\{\text{ifftshift}(F_{\text{shift}})\}|$
32. **Ideal Low-Pass Filter (ILPF)** (`p8_ilpf`) — Parameter: `d0`
33. **Butterworth Low-Pass Filter (BLPF)** (`p8_blpf`) — Parameter: `d0`, `order`
34. **Gaussian Low-Pass Filter (GLPF)** (`p8_glpf`) — Parameter: `d0`
35. **Ideal High-Pass Filter (IHPF)** (`p8_ihpf`) — $1 - H_{\text{ILPF}}$
36. **Butterworth High-Pass Filter (BHPF)** (`p8_bhpf`) — $1 - H_{\text{BLPF}}$
37. **Gaussian High-Pass Filter (GHPF)** (`p8_ghpf`) — $1 - H_{\text{GLPF}}$

## 7. Image Segmentation (Pertemuan 9 & 10)
38. **Otsu's Thresholding (Scikit-Image & OpenCV)** (`p9_otsu`) — Parameter: `invert` (bool)
39. **Renyi Entropy Thresholding** (`p9_renyi`) — Parameter: `alpha` (0.1..10.0, $\neq 1$), `invert`
40. **Otsu vs Renyi Comparison** (`p9_otsu_vs_renyi`)
41. **Adaptive Thresholding** (`p10_adaptive`) — Parameter: `block_size` (ganjil $\ge 3$), `offset`, `method` (`gaussian`, `mean`, `median`)
42. **Region Growing** (`p10_region_growing`) — Parameter: `seed_x`, `seed_y` (klik langsung pada gambar), `toleransi` (0..255)
43. **Watershed Segmentation** (`p10_watershed`) — Parameter: `erode_iter`, `dist_percent` (0..100%)
44. **K-Means Color Segmentation** (`p10_kmeans`) — Parameter: `k` (2..8), `color_space` (`RGB`, `HSV`, `Lab`)
45. **GrabCut Segmentation** (`p10_grabcut`) — Parameter: `margin_pct` / bbox manual, `iterations`, `bg_mode` (`Hitam`, `Putih`)

## 8. Object Detection & Region Analysis (Pertemuan 12, 13, 14)
46. **Object Labeling + Bounding Box & Centroid** (`p12_labeling`) — `morphology.label` & `regionprops`
47. **Hough Line Transform** (`p13_hough_line`) — Parameter: `rho`, `theta_deg`, `threshold`
48. **Hough Circle Transform** (`p13_hough_circle`) — Parameter: `median_size`, `filter_backend` (`OpenCV`/`SciPy`), `dp`, `min_dist`, `param1`, `param2`, `min_radius`, `max_radius`
49. **Coin Counting by Area Threshold** (`p12_count_coins_area`) — Parameter: `min_size`, `batas_kecil`, `batas_sedang`
50. **Binary Character Segmentation** (`p12_char_binary`) — Parameter: `min_size`, ekspor karakter biner
51. **Character Separation & Export (Figure 4.9a)** (`p14_char_separation`) — Parameter: `connectivity`, ekspor tiap karakter RGB
52. **Coin Size Classification by Equivalent Diameter** (`p14_coin_diameter`) — Parameter: `min_area`, `toleransi_px`
