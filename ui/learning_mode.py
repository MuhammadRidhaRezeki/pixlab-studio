from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.models import AlgorithmSpec
from ui.theme import COLORS, FONTS
from ui.widgets import PillBadge


class LearningModePanel(ctk.CTkFrame):
    """Educational Mode displaying structured cards for learning points and mathematical formulas."""

    def __init__(self, master: Any, **kwargs: Any) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
            **kwargs,
        )
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(header, text="Learning Mode", font=FONTS["card_title"], text_color=COLORS["teal"]).pack(side="left")
        self.cat_badge = PillBadge(header, "Materi", tone="teal")
        self.cat_badge.pack(side="right")

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll.pack(fill="both", expand=True, padx=8, pady=(0, 10))

    def _add_section(self, title: str, body: str, mono: bool = False, accent_formula: bool = False) -> None:
        card = ctk.CTkFrame(
            self.scroll,
            fg_color=COLORS["accent_soft"] if accent_formula else COLORS["bg_surface"],
            border_width=1,
            border_color=COLORS["accent"] if accent_formula else COLORS["border_subtle"],
            corner_radius=8,
        )
        card.pack(fill="x", padx=4, pady=4)
        ctk.CTkLabel(
            card,
            text=title.upper(),
            font=FONTS["caption_bold"],
            text_color=COLORS["accent"] if accent_formula else COLORS["teal"],
        ).pack(anchor="w", padx=10, pady=(7, 2))
        ctk.CTkLabel(
            card,
            text=body,
            font=FONTS["mono_small"] if mono else FONTS["small"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=280,
        ).pack(anchor="w", padx=10, pady=(0, 8))

    def show_algorithm(self, spec: AlgorithmSpec) -> None:
        for child in self.scroll.winfo_children():
            child.destroy()

        self.cat_badge.configure(text=f" {spec.category} ")
        info = spec.learning
        param_desc = (
            "\n".join(f"• {p.label} (default={p.default})" for p in spec.params)
            if spec.params
            else "• Tidak ada parameter tambahan"
        )
        if info is None:
            self._add_section("Nama Algoritma", f"{spec.name}\n{spec.description}")
            return

        steps_txt = "\n".join(f"{i}. {s}" for i, s in enumerate(info.langkah, start=1))
        self._add_section("1. Pengertian & Tujuan", f"{spec.name}\n{info.pengertian}\n\nTujuan: {info.tujuan}")
        self._add_section("2. Rumus Matematika", info.rumus, mono=True, accent_formula=True)
        self._add_section("3. Cara Kerja & Langkah", f"{info.cara_kerja}\n\n{steps_txt}")
        self._add_section("4. Parameter", param_desc, mono=True)
        self._add_section("5. Input / Output & Analisis", f"Input: {info.contoh_input}\nOutput: {info.hasil_output}\n\nAnalisis: {info.analisis_perbedaan}")
