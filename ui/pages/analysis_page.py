from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any
import cv2
import numpy as np
import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.export_manager import ExportManager
from ui.theme import COLORS, FONTS, is_dark_mode, theme_color
from ui.widgets import SectionHeader, StatCard


class AnalysisPage(ctk.CTkScrollableFrame):
    """Theme-aware RGB & Grayscale Histogram, Pixel KPIs, and Sample Pixel Matrix viewer."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        head_row = ctk.CTkFrame(self, fg_color="transparent")
        head_row.pack(fill="x", padx=22, pady=(18, 10))
        SectionHeader(
            head_row,
            "Image Analysis",
            "Analisis Histogram RGB & Grayscale, statistik intensitas piksel, dan cuplikan matriks piksel 8×8.",
        ).pack(side="left", fill="x", expand=True)

        ctk.CTkButton(
            head_row,
            text="Export Histogram PNG",
            fg_color=COLORS["teal"],
            hover_color=COLORS["teal_hover"],
            height=34,
            corner_radius=8,
            font=FONTS["small_bold"],
            command=self._export_hist,
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            head_row,
            text="Refresh Analisis",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            height=34,
            corner_radius=8,
            font=FONTS["small_bold"],
            command=self.refresh,
        ).pack(side="right")

        # Source selector (Processed vs Original)
        self.src_seg = ctk.CTkSegmentedButton(
            self,
            values=["Processed Image", "Original Image"],
            selected_color=COLORS["accent"],
            font=FONTS["small_bold"],
            command=lambda _v: self.refresh(),
        )
        self.src_seg.set("Processed Image")
        self.src_seg.pack(anchor="w", padx=22, pady=(0, 12))

        # Mini KPI strip
        kpi_row = ctk.CTkFrame(self, fg_color="transparent")
        kpi_row.pack(fill="x", padx=22, pady=(0, 12))
        for i in range(4):
            kpi_row.grid_columnconfigure(i, weight=1, uniform="akpi")

        self.kpi_dim = StatCard(kpi_row, "Dimensi", "-", "Piksel (W × H)", accent="accent")
        self.kpi_dim.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.kpi_mean = StatCard(kpi_row, "Mean Intensitas", "-", "Rata-rata 0–255", accent="teal")
        self.kpi_mean.grid(row=0, column=1, sticky="nsew", padx=4)
        self.kpi_std = StatCard(kpi_row, "Std Deviasi", "-", "Sebaran kontras", accent="violet")
        self.kpi_std.grid(row=0, column=2, sticky="nsew", padx=4)
        self.kpi_minmax = StatCard(kpi_row, "Min / Max", "-", "Rentang intensitas", accent="accent")
        self.kpi_minmax.grid(row=0, column=3, sticky="nsew", padx=(6, 0))

        # Matplotlib Histogram Canvas
        self.plot_card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        self.plot_card.pack(fill="x", padx=22, pady=(0, 12))

        self.fig = Figure(figsize=(10, 3.8), dpi=100, facecolor=theme_color("bg_card", "#151D2E"))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

        # Bottom two cards: Detailed Stats + 8x8 Matrix
        lower = ctk.CTkFrame(self, fg_color="transparent")
        lower.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        lower.grid_columnconfigure(0, weight=1)
        lower.grid_columnconfigure(1, weight=1)

        stat_card = ctk.CTkFrame(
            lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        stat_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(
            stat_card, text="Detail Statistik Kanal & Citra", font=FONTS["heading"], text_color=COLORS["text_primary"]
        ).pack(anchor="w", padx=14, pady=(12, 6))
        self.stat_box = ctk.CTkTextbox(
            stat_card, height=185, font=FONTS["mono_small"], fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"]
        )
        self.stat_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        mat_card = ctk.CTkFrame(
            lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        mat_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(
            mat_card,
            text="Cuplikan Matriks Piksel Grayscale (8×8 Kiri-Atas)",
            font=FONTS["heading"],
            text_color=COLORS["text_primary"],
        ).pack(anchor="w", padx=14, pady=(12, 6))
        self.matrix_box = ctk.CTkTextbox(
            mat_card, height=185, font=FONTS["mono_small"], fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"]
        )
        self.matrix_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def _get_target_image(self):
        if not self.app.processor.has_image():
            return None
        if self.src_seg.get() == "Original Image":
            return self.app.processor.get_original()
        return self.app.processor.get_current()

    def refresh(self) -> None:
        img = self._get_target_image()
        dark = is_dark_mode()
        card_bg = theme_color("bg_card", "#151D2E")
        ax_bg = theme_color("bg_sidebar", "#0F1523")
        fg_txt = theme_color("text_primary", "#F8FAFC")
        tick_txt = theme_color("text_secondary", "#94A3B8")
        grid_col = "#334155" if dark else "#CBD5E1"

        self.fig.set_facecolor(card_bg)
        self.fig.clear()

        if img is None:
            ax = self.fig.add_subplot(1, 1, 1)
            ax.set_facecolor(ax_bg)
            ax.text(0.5, 0.5, "Muat gambar terlebih dahulu di Workspace untuk melihat analisis.", color=tick_txt, ha="center", va="center")
            ax.axis("off")
            self.canvas.draw()
            self.kpi_dim.set_value("-")
            self.kpi_mean.set_value("-")
            self.kpi_std.set_value("-")
            self.kpi_minmax.set_value("-")
            self._set_box(self.stat_box, "Belum ada gambar aktif.")
            self._set_box(self.matrix_box, "-")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        self.kpi_dim.set_value(f"{img.shape[1]}×{img.shape[0]}")
        self.kpi_mean.set_value(f"{gray.mean():.1f}")
        self.kpi_std.set_value(f"{gray.std():.1f}")
        self.kpi_minmax.set_value(f"{int(gray.min())} / {int(gray.max())}")

        ax1 = self.fig.add_subplot(1, 2, 1)
        ax1.set_facecolor(ax_bg)
        h_g = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        line_c = "#38BDF8" if dark else "#0284C7"
        ax1.plot(h_g, color=line_c, linewidth=1.5)
        ax1.fill_between(range(256), h_g, color=line_c, alpha=0.22)
        ax1.set_title("Grayscale Histogram", color=fg_txt, fontsize=10, fontweight="bold")
        ax1.set_xlim(0, 255)
        ax1.tick_params(colors=tick_txt, labelsize=8)
        for sp in ax1.spines.values():
            sp.set_color(grid_col)
        ax1.grid(True, linestyle=":", color=grid_col, alpha=0.55)

        ax2 = self.fig.add_subplot(1, 2, 2)
        ax2.set_facecolor(ax_bg)
        for idx, (col, lbl) in enumerate([("#EF4444", "Red"), ("#22C55E", "Green"), ("#3B82F6", "Blue")]):
            hc = cv2.calcHist([img], [idx], None, [256], [0, 256]).ravel()
            ax2.plot(hc, color=col, linewidth=1.3, label=lbl)
        ax2.set_title("RGB Channel Histogram", color=fg_txt, fontsize=10, fontweight="bold")
        ax2.set_xlim(0, 255)
        ax2.tick_params(colors=tick_txt, labelsize=8)
        for sp in ax2.spines.values():
            sp.set_color(grid_col)
        leg = ax2.legend(fontsize=8, facecolor=card_bg, edgecolor=grid_col)
        for txt in leg.get_texts():
            txt.set_color(fg_txt)
        ax2.grid(True, linestyle=":", color=grid_col, alpha=0.55)

        self.fig.tight_layout()
        self.canvas.draw()

        doc = self.app.processor.document
        stats_text = (
            f"Filename        : {doc.filename if doc else '-'}\n"
            f"Dimensi         : {img.shape[1]} × {img.shape[0]} piksel\n"
            f"Channels        : {img.shape[2]} (RGB)\n"
            f"Total Piksel    : {gray.size:,}\n"
            f"{'─' * 38}\n"
            f"Mean Intensity  : {gray.mean():.2f}\n"
            f"Std Deviation   : {gray.std():.2f}\n"
            f"Median          : {np.median(gray):.1f}\n"
            f"Minimum Pixel   : {int(gray.min())}\n"
            f"Maximum Pixel   : {int(gray.max())}\n"
            f"Mean R / G / B  : {img[:,:,0].mean():.1f} / {img[:,:,1].mean():.1f} / {img[:,:,2].mean():.1f}"
        )
        self._set_box(self.stat_box, stats_text)

        sub = gray[:8, :8]
        mat_lines = [" ".join(f"{int(v):3d}" for v in row) for row in sub]
        self._set_box(self.matrix_box, "\n".join(mat_lines))

    @staticmethod
    def _set_box(box: ctk.CTkTextbox, text: str) -> None:
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    def _export_hist(self) -> None:
        img = self._get_target_image()
        if img is None:
            messagebox.showinfo("Info", "Belum ada gambar untuk mengekspor histogram.")
            return
        path = filedialog.asksaveasfilename(title="Export Histogram PNG", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not path:
            return
        out = ExportManager.export_histogram(img, path)
        messagebox.showinfo("Berhasil", f"Histogram disimpan ke:\n{out}")
