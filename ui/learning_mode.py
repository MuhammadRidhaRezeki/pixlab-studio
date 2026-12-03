from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.models import AlgorithmSpec
from ui.theme import COLORS, FONTS


class LearningModePanel(ctk.CTkFrame):
    """Educational Mode displaying 10 structured learning points for any selected algorithm."""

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
        ctk.CTkLabel(header, text="Learning Mode", font=FONTS["card_title"], text_color=COLORS["teal"]).pack(
            side="left"
        )

        self.box = ctk.CTkTextbox(
            self,
            font=FONTS["small"],
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            corner_radius=8,
            wrap="word",
        )
        self.box.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.box.configure(state="disabled")

    def show_algorithm(self, spec: AlgorithmSpec) -> None:
        info = spec.learning
        param_desc = (
            ", ".join(f"{p.label} (default={p.default})" for p in spec.params)
            if spec.params
            else "Tidak ada parameter tambahan"
        )
        if info is None:
            content = f"Nama Algoritma: {spec.name}\nDeskripsi: {spec.description}"
        else:
            steps_txt = "\n".join(f"   {i}. {s}" for i, s in enumerate(info.langkah, start=1))
            content = (
                f"1. NAMA ALGORITMA\n   {spec.name} ({spec.category})\n\n"
                f"2. PENGERTIAN\n   {info.pengertian}\n\n"
                f"3. TUJUAN\n   {info.tujuan}\n\n"
                f"4. CARA KERJA\n   {info.cara_kerja}\n\n"
                f"5. RUMUS MATEMATIKA\n   {info.rumus}\n\n"
                f"6. PARAMETER YANG DIGUNAKAN\n   {param_desc}\n\n"
                f"7. LANGKAH PEMROSESAN\n{steps_txt}\n\n"
                f"8. CONTOH INPUT\n   {info.contoh_input}\n\n"
                f"9. HASIL OUTPUT\n   {info.hasil_output}\n\n"
                f"10. ANALISIS PERBEDAAN SEBELUM & SESUDAH\n   {info.analisis_perbedaan}"
            )
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        self.box.insert("1.0", content)
        self.box.configure(state="disabled")
