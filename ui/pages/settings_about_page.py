from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS, category_color
from ui.widgets import PillBadge, SectionHeader


class SettingsPage(ctk.CTkFrame):
    """Application settings including Dark/Light theme switcher, runtime diagnostics, and keyboard shortcuts."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(self, "Settings", "Pengaturan tema tampilan, shortcut keyboard, dan informasi engine PixLab Studio.").pack(
            fill="x", padx=22, pady=(18, 12)
        )

        card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        card.pack(fill="x", padx=22, pady=6)

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=16)
        txt_col = ctk.CTkFrame(row, fg_color="transparent")
        txt_col.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(txt_col, text="Appearance Theme", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w"
        )
        ctk.CTkLabel(
            txt_col,
            text="Dark Mode dioptimalkan untuk persepsi warna citra; Light Mode cocok untuk ruangan terang.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w")

        self.theme_seg = ctk.CTkSegmentedButton(
            row,
            values=["Dark", "Light"],
            selected_color=COLORS["accent"],
            font=FONTS["small_bold"],
            command=self._change_theme,
        )
        self.theme_seg.set("Dark")
        self.theme_seg.pack(side="right")

        # Runtime diagnostics card
        info = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        info.pack(fill="x", padx=22, pady=8)
        ctk.CTkLabel(info, text="Konfigurasi Sistem", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=18, pady=(14, 6)
        )
        ctk.CTkLabel(
            info,
            text=(
                f"Database SQLite : {self.app.history.db_path}\n"
                f"Total Operasi   : {len(registry.all())} operasi dalam {len(registry.categories())} kategori\n"
                f"Live Preview    : Aktif dengan debounce 140 ms di background worker thread\n"
                f"Undo/Redo Stack : Maksimum 25 langkah non-destruktif"
            ),
            font=FONTS["mono_small"],
            text_color=COLORS["text_secondary"],
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 16))

        # Keyboard shortcuts reference
        kb = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        kb.pack(fill="x", padx=22, pady=8)
        ctk.CTkLabel(kb, text="Pintasan Keyboard (Shortcuts)", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=18, pady=(14, 8)
        )
        shortcuts = [
            ("Ctrl + O", "Buka dialog file gambar / DICOM"),
            ("Ctrl + Z", "Undo langkah pemrosesan terakhir"),
            ("Ctrl + Y", "Redo langkah pemrosesan"),
            ("Ctrl + S", "Simpan citra hasil dari Workspace"),
            ("Scroll Mouse", "Zoom In / Zoom Out pada viewport gambar"),
        ]
        for key_txt, desc in shortcuts:
            s_row = ctk.CTkFrame(kb, fg_color=COLORS["bg_surface"], corner_radius=6)
            s_row.pack(fill="x", padx=18, pady=3)
            ctk.CTkLabel(
                s_row, text=f" {key_txt} ", font=FONTS["mono_bold"], text_color=COLORS["accent"], width=120, anchor="w"
            ).pack(side="left", padx=10, pady=6)
            ctk.CTkLabel(s_row, text=desc, font=FONTS["small"], text_color=COLORS["text_primary"]).pack(
                side="left", padx=6, pady=6
            )
        ctk.CTkFrame(kb, height=10, fg_color="transparent").pack()

    def _change_theme(self, mode: str) -> None:
        self.app.apply_theme(mode)


class AboutPage(ctk.CTkScrollableFrame):
    """Structured overview of PixLab Studio, category breakdown, and underlying Python libraries."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=22, pady=(18, 12))
        SectionHeader(
            hdr,
            "About — PixLab Studio",
            "All-in-One Digital Image Processing Toolkit berbasis Python & CustomTkinter.",
            badge="v2.0 Studio UI",
        ).pack(side="left", fill="x", expand=True)

        summary_card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        summary_card.pack(fill="x", padx=22, pady=(0, 12))
        ctk.CTkLabel(
            summary_card,
            text=(
                "PixLab Studio mengintegrasikan 38 operasi Pengolahan Citra Digital di 9 kategori ke dalam satu aplikasi "
                "desktop mandiri dengan Live Preview real-time, Learning Mode interaktif, Pipeline Builder, Analisis Histogram, "
                "serta pencatatan riwayat otomatis berbasis SQLite."
            ),
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=880,
        ).pack(anchor="w", padx=18, pady=16)

        cat_card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        cat_card.pack(fill="x", padx=22, pady=(0, 12))
        ctk.CTkLabel(
            cat_card, text="Ringkasan Kategori Operasi", font=FONTS["heading"], text_color=COLORS["text_primary"]
        ).pack(anchor="w", padx=18, pady=(14, 8))

        for cat in registry.categories():
            algos = registry.by_category(cat)
            row = ctk.CTkFrame(cat_card, fg_color=COLORS["bg_surface"], corner_radius=8)
            row.pack(fill="x", padx=18, pady=3)
            ctk.CTkLabel(row, text="●", font=FONTS["small"], text_color=category_color(cat)).pack(side="left", padx=(10, 6), pady=6)
            ctk.CTkLabel(row, text=cat, font=FONTS["small_bold"], text_color=COLORS["text_primary"], width=230, anchor="w").pack(
                side="left", pady=6
            )
            names = ", ".join(s.name for s in algos[:4])
            if len(algos) > 4:
                names += f", … (+{len(algos) - 4} lainnya)"
            ctk.CTkLabel(
                row, text=names, font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w", wraplength=540, justify="left"
            ).pack(side="left", fill="x", expand=True, padx=(4, 8), pady=6)
            PillBadge(row, f"{len(algos)} ops", tone="accent").pack(side="right", padx=10)
        ctk.CTkFrame(cat_card, height=10, fg_color="transparent").pack()

        tech_card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        tech_card.pack(fill="x", padx=22, pady=(0, 20))
        ctk.CTkLabel(
            tech_card,
            text="Teknologi: Python 3  •  CustomTkinter  •  OpenCV  •  NumPy  •  Pillow  •  Matplotlib  •  SciPy  •  scikit-image  •  PyDICOM  •  SQLite",
            font=FONTS["small_bold"],
            text_color=COLORS["teal"],
            wraplength=880,
            justify="left",
        ).pack(anchor="w", padx=18, pady=14)
