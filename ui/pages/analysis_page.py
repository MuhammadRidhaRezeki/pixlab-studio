from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any
import cv2
import numpy as np
import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.export_manager import ExportManager
from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader


class AnalysisPage(ctk.CTkScrollableFrame):
    """Displays RGB & Grayscale Histograms, Pixel Statistics, and Sample Pixel Matrix."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        head_row = ctk.CTkFrame(self, fg_color="transparent")
        head_row.pack(fill="x", padx=20, pady=(16, 10))
        SectionHeader(
            head_row,
            "Image Analysis",
            "Analisis Histogram RGB & Grayscale, statistik intensitas piksel, dan cuplikan matriks piksel.",
        ).pack(side="left", fill="x", expand=True)

        ctk.CTkButton(head_row, text="Export Histogram PNG", fg_color=COLORS["teal"], height=34, command=self._export_hist).pack(
            side="right", padx=(8, 0)
        )
        ctk.CTkButton(head_row, text="Refresh Analisis", fg_color=COLORS["accent"], height=34, command=self.refresh).pack(side="right")

        # Source selector (Original vs Processed)
        self.src_seg = ctk.CTkSegmentedButton(self, values=["Processed Image", "Original Image"], command=lambda _v: self.refresh())
        self.src_seg.set("Processed Image")
        self.src_seg.pack(anchor="w", padx=20, pady=(0, 10))

        # Matplotlib Histogram Canvas
        self.plot_card = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        self.plot_card.pack(fill="x", padx=20, pady=(0, 12))

        self.fig = Figure(figsize=(10, 3.8), dpi=100, facecolor="#162033")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

        # Bottom two cards: Stats + Matrix
        lower = ctk.CTkFrame(self, fg_color="transparent")
        lower.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        lower.grid_columnconfigure(0, weight=1)
        lower.grid_columnconfigure(1, weight=1)

        stat_card = ctk.CTkFrame(lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        stat_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(stat_card, text="Statistik Intensitas & Dimensi", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=14, pady=(12, 6)
        )
        self.stat_box = ctk.CTkTextbox(stat_card, height=200, font=FONTS["mono"], fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"])
        self.stat_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        mat_card = ctk.CTkFrame(lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        mat_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(mat_card, text="Cuplikan Matriks Piksel Grayscale (8x8 Kiri-Atas)", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=14, pady=(12, 6)
        )
        self.matrix_box = ctk.CTkTextbox(mat_card, height=200, font=FONTS["mono"], fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"])
        self.matrix_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def _get_target_image(self):
        if not self.app.processor.has_image():
            return None
        if self.src_seg.get() == "Original Image":
            return self.app.processor.get_original()
        return self.app.processor.get_current()

    def refresh(self) -> None:
        img = self._get_target_image()
        self.fig.clear()

        if img is None:
            ax = self.fig.add_subplot(1, 1, 1)
            ax.set_facecolor("#0F172A")
            ax.text(0.5, 0.5, "Muat gambar terlebih dahulu di Workspace untuk melihat analisis.", color="#94A3B8", ha="center", va="center")
            ax.axis("off")
            self.canvas.draw()
            self._set_box(self.stat_box, "Belum ada gambar aktif.")
            self._set_box(self.matrix_box, "-")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        ax1 = self.fig.add_subplot(1, 2, 1)
        ax1.set_facecolor("#0F172A")
        h_g = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        ax1.plot(h_g, color="#38BDF8", linewidth=1.4)
        ax1.fill_between(range(256), h_g, color="#38BDF8", alpha=0.25)
        ax1.set_title("Grayscale Histogram", color="#F8FAFC", fontsize=10)
        ax1.set_xlim(0, 255)
        ax1.tick_params(colors="#94A3B8", labelsize=8)
        ax1.grid(True, linestyle=":", alpha=0.35)

        ax2 = self.fig.add_subplot(1, 2, 2)
        ax2.set_facecolor("#0F172A")
        for idx, (col, lbl) in enumerate([("#EF4444", "Red"), ("#22C55E", "Green"), ("#3B82F6", "Blue")]):
            hc = cv2.calcHist([img], [idx], None, [256], [0, 256]).ravel()
            ax2.plot(hc, color=col, linewidth=1.2, label=lbl)
        ax2.set_title("RGB Histogram", color="#F8FAFC", fontsize=10)
        ax2.set_xlim(0, 255)
        ax2.tick_params(colors="#94A3B8", labelsize=8)
        ax2.legend(fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.35)

        self.fig.tight_layout()
        self.canvas.draw()

        doc = self.app.processor.document
        stats_text = (
            f"Filename        : {doc.filename if doc else '-'}\n"
            f"Dimensi         : {img.shape[1]} x {img.shape[0]} piksel\n"
            f"Channels        : {img.shape[2]} (RGB)\n"
            f"Total Piksel    : {gray.size:,}\n"
            f"--------------------------------------\n"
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
