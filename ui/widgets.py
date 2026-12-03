from __future__ import annotations

from typing import Any
import customtkinter as ctk

from ui.theme import COLORS, FONTS


class StatCard(ctk.CTkFrame):
    def __init__(self, master: Any, title: str, value: str, subtitle: str = "", accent: str = "accent", **kwargs: Any) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
            **kwargs,
        )
        ctk.CTkLabel(self, text=title, font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(
            anchor="w", padx=16, pady=(14, 2)
        )
        self.value_label = ctk.CTkLabel(
            self,
            text=value,
            font=FONTS["stat_value"],
            text_color=COLORS.get(accent, COLORS["accent"]),
        )
        self.value_label.pack(anchor="w", padx=16, pady=(0, 2))
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(
                anchor="w", padx=16, pady=(0, 12)
            )
        else:
            ctk.CTkFrame(self, height=8, fg_color="transparent").pack()

    def set_value(self, value: str) -> None:
        self.value_label.configure(text=value)


class SectionHeader(ctk.CTkFrame):
    def __init__(self, master: Any, title: str, subtitle: str = "", **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.title_label = ctk.CTkLabel(self, text=title, font=FONTS["title"], text_color=COLORS["text_primary"])
        self.title_label.pack(anchor="w")
        self.subtitle_label = ctk.CTkLabel(
            self, text=subtitle, font=FONTS["subtitle"], text_color=COLORS["text_secondary"], wraplength=900, justify="left"
        )
        if subtitle:
            self.subtitle_label.pack(anchor="w", pady=(2, 0))

    def set_text(self, title: str, subtitle: str = "") -> None:
        self.title_label.configure(text=title)
        self.subtitle_label.configure(text=subtitle)


class MetricsBox(ctk.CTkFrame):
    def __init__(self, master: Any, title: str = "Hasil & Metrik", **kwargs: Any) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=10,
            **kwargs,
        )
        ctk.CTkLabel(self, text=title, font=FONTS["card_title"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        self.textbox = ctk.CTkTextbox(
            self,
            height=110,
            font=FONTS["mono"],
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            corner_radius=8,
            activate_scrollbars=True,
        )
        self.textbox.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.textbox.configure(state="disabled")

    def set_metrics(self, summary: str, metrics: dict[str, Any]) -> None:
        lines: list[str] = []
        if summary:
            lines.append(summary)
            lines.append("-" * 44)
        for k, v in metrics.items():
            lines.append(f"{k}: {v}")
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.insert("1.0", "\n".join(lines) if lines else "Belum ada hasil pemrosesan.")
        self.textbox.configure(state="disabled")
