from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader


class SettingsPage(ctk.CTkFrame):
    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(self, "Settings", "Pengaturan tampilan tema dan konfigurasi aplikasi PixLab Studio.").pack(
            fill="x", padx=20, pady=(16, 12)
        )

        card = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        card.pack(fill="x", padx=20, pady=6)

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=16)
        ctk.CTkLabel(row, text="Appearance Theme", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(side="left")

        self.theme_seg = ctk.CTkSegmentedButton(row, values=["Dark", "Light"], command=self._change_theme)
        self.theme_seg.set("Dark")
        self.theme_seg.pack(side="right")

        info = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        info.pack(fill="x", padx=20, pady=8)
        ctk.CTkLabel(
            info,
            text=(
                f"Database SQLite : {self.app.history.db_path}\n"
                f"Total Algoritma : {len(registry.all())} operasi aktif\n"
                f"Live Preview    : Aktif dengan debounce 140 ms di background worker thread"
            ),
            font=FONTS["mono"],
            text_color=COLORS["text_secondary"],
            justify="left",
        ).pack(anchor="w", padx=18, pady=16)

    def _change_theme(self, mode: str) -> None:
        ctk.set_appearance_mode(mode)


class AboutPage(ctk.CTkFrame):
    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        SectionHeader(
            self,
            "About — PixLab Studio",
            "All-in-One Digital Image Processing Toolkit berbasis Python & CustomTkinter.",
        ).pack(fill="x", padx=20, pady=(16, 12))

        card = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        card.pack(fill="x", padx=20, pady=6)
        ctk.CTkLabel(
            card,
            text=(
                "PixLab Studio mengintegrasikan seluruh operasi Pengolahan Citra Digital\n"
                "ke dalam satu aplikasi desktop terpadu.\n\n"
                "Kategori Operasi:\n"
                "• Image Fundamentals        : Grayscale Histogram, DICOM Reader (.dcm), Window & Level\n"
                "• Spatial Filtering         : Mean, Median, Max, Min, Laplacian, & Laplacian of Gaussian (LoG)\n"
                "• Geometric Transformation  : Zoom, Scale, Dual Scale, Rotate, Translate, Shear, Normalisasi RGB\n"
                "• Point Processing          : Inverse, Brightness, Gamma, Log/Inverse Log, Histogram Equalization, Contrast Stretching\n"
                "• Morphology                : Grayscale & Binary Morphology, Hit-or-Miss, Thinning/Thickening, Skeletonization\n"
                "• Edge Detection            : Canny, Sobel, Prewitt, Sobel vs Prewitt, & Sobel/Prewitt Directional (H/V)\n"
                "• Frequency Domain (FFT)    : FFT 2D Spectrum, IFFT, Ideal/Butterworth/Gaussian LPF, HPF, & Bandpass Filter\n"
                "• Segmentation              : Otsu, Renyi Entropy, Adaptive, Region Growing, Watershed, K-Means, GrabCut\n"
                "• Object & Region Analysis  : Labeling, Hough Line/Circle, Hitung Koin, Pemisahan Karakter, Template Matching (NCC)\n\n"
                "Teknologi: Python 3, CustomTkinter, OpenCV, NumPy, Pillow, Matplotlib, SciPy, scikit-image, PyDICOM, SQLite."
            ),
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=880,
        ).pack(anchor="w", padx=20, pady=18)
