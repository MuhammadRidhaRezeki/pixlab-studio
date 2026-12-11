from __future__ import annotations

from typing import Any
import customtkinter as ctk

from ui.theme import COLORS, FONTS


class StatCard(ctk.CTkFrame):
    """Elevated KPI stat card with subtle top accent indicator and clean hierarchy."""

    def __init__(self, master: Any, title: str, value: str, subtitle: str = "", accent: str = "accent", **kwargs: Any) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
            **kwargs,
        )
        bar_color = COLORS.get(accent, COLORS["accent"])
        ctk.CTkFrame(self, height=3, fg_color=bar_color, corner_radius=2).pack(fill="x", padx=16, pady=(12, 8))

        ctk.CTkLabel(self, text=title.upper(), font=FONTS["caption_bold"], text_color=COLORS["text_muted"]).pack(
            anchor="w", padx=16, pady=(0, 2)
        )
        self.value_label = ctk.CTkLabel(
            self,
            text=value,
            font=FONTS["stat_value"],
            text_color=bar_color,
        )
        self.value_label.pack(anchor="w", padx=16, pady=(0, 2))
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(
                anchor="w", padx=16, pady=(0, 12)
            )
        else:
            ctk.CTkFrame(self, height=10, fg_color="transparent").pack()

    def set_value(self, value: str) -> None:
        self.value_label.configure(text=value)


class SectionHeader(ctk.CTkFrame):
    """Consistent page header with title, optional badge, and reflow-safe subtitle."""

    def __init__(self, master: Any, title: str, subtitle: str = "", badge: str = "", **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x")
        self.title_label = ctk.CTkLabel(top, text=title, font=FONTS["title"], text_color=COLORS["text_primary"])
        self.title_label.pack(side="left")

        self.badge_label = None
        if badge:
            self.badge_label = ctk.CTkLabel(
                top,
                text=f"  {badge}  ",
                font=FONTS["caption_bold"],
                fg_color=COLORS["accent_soft"],
                text_color=COLORS["accent"],
                corner_radius=6,
                height=22,
            )
            self.badge_label.pack(side="left", padx=(10, 0))

        self.subtitle_label = ctk.CTkLabel(
            self,
            text=subtitle,
            font=FONTS["subtitle"],
            text_color=COLORS["text_secondary"],
            wraplength=880,
            justify="left",
        )
        if subtitle:
            self.subtitle_label.pack(anchor="w", pady=(3, 0))

    def set_text(self, title: str, subtitle: str = "") -> None:
        self.title_label.configure(text=title)
        self.subtitle_label.configure(text=subtitle)


class PillBadge(ctk.CTkLabel):
    """Compact pill tag that avoids clipped or ambiguous color-only status."""

    def __init__(self, master: Any, text: str, tone: str = "accent", **kwargs: Any) -> None:
        tone_map = {
            "accent": (COLORS["accent_soft"], COLORS["accent"]),
            "teal": (COLORS["teal_soft"], COLORS["teal"]),
            "violet": (COLORS["violet_soft"], COLORS["violet"]),
            "neutral": (COLORS["bg_surface"], COLORS["text_secondary"]),
        }
        bg, fg = tone_map.get(tone, tone_map["accent"])
        super().__init__(
            master,
            text=f" {text} ",
            font=FONTS["caption_bold"],
            fg_color=bg,
            text_color=fg,
            corner_radius=6,
            height=22,
            padx=6,
            **kwargs,
        )


class MetricsBox(ctk.CTkFrame):
    """Structured readout panel for operation summary and key-value output metrics."""

    def __init__(self, master: Any, title: str = "Hasil & Metrik", **kwargs: Any) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
            **kwargs,
        )
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(hdr, text=title, font=FONTS["card_title"], text_color=COLORS["text_primary"]).pack(side="left")
        self.status_badge = PillBadge(hdr, "Siap", tone="neutral")
        self.status_badge.pack(side="right")

        self.textbox = ctk.CTkTextbox(
            self,
            height=115,
            font=FONTS["mono_small"],
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            corner_radius=8,
            activate_scrollbars=True,
        )
        self.textbox.pack(fill="both", expand=True, padx=12, pady=(2, 10))
        self.textbox.configure(state="disabled")

    def set_metrics(self, summary: str, metrics: dict[str, Any]) -> None:
        lines: list[str] = []
        if summary:
            lines.append(summary)
            lines.append("─" * 40)
        for k, v in metrics.items():
            lines.append(f"{k:<24}: {v}")
        self.status_badge.configure(
            text=f" {len(metrics)} metrik " if metrics else " Selesai ",
            fg_color=COLORS["teal_soft"],
            text_color=COLORS["teal"],
        )
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.insert("1.0", "\n".join(lines) if lines else "Belum ada hasil pemrosesan.")
        self.textbox.configure(state="disabled")
