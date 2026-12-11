from __future__ import annotations

import tkinter as tk
from typing import Any, Callable, Optional
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS, theme_color


class Sidebar(ctk.CTkFrame):
    """Left navigation rail with vector PixLab emblem, category counts, and quick theme switch."""

    def __init__(
        self,
        master: Any,
        on_navigate: Callable[[str], None],
        on_theme_toggle: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            master,
            width=256,
            fg_color=COLORS["bg_sidebar"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=0,
            **kwargs,
        )
        self.grid_propagate(False)
        self._on_navigate = on_navigate
        self._on_theme_toggle = on_theme_toggle
        self._buttons: dict[str, ctk.CTkButton] = {}
        self._active_key = "dashboard"

        # Brand header with clean vector studio mark
        brand = ctk.CTkFrame(self, fg_color="transparent")
        brand.pack(fill="x", padx=14, pady=(16, 10))

        self.logo_canvas = tk.Canvas(brand, width=34, height=34, highlightthickness=0, bd=0)
        self.logo_canvas.pack(side="left", padx=(0, 10))
        self._draw_logo()

        title_col = ctk.CTkFrame(brand, fg_color="transparent")
        title_col.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(title_col, text="PIXLAB STUDIO", font=("Segoe UI", 15, "bold"), text_color=COLORS["text_primary"]).pack(
            anchor="w"
        )
        ctk.CTkLabel(
            title_col, text="Digital Image Processing", font=FONTS["caption"], text_color=COLORS["accent"]
        ).pack(anchor="w")

        ctk.CTkFrame(self, height=1, fg_color=COLORS["border"]).pack(fill="x", padx=14, pady=(2, 6))

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", corner_radius=0)
        self.scroll.pack(fill="both", expand=True, padx=8, pady=2)

        self._add_section_label("STUDIO WORKSPACE")
        self._add_nav_button("dashboard", "Dashboard")
        self._add_nav_button("workspace", "Image Workspace")
        self._add_nav_button("all_operations", f"All Operations ({len(registry.all())})")

        self._add_section_label("KATEGORI OPERASI")
        for idx, cat in enumerate(registry.categories()):
            count = len(registry.by_category(cat))
            short = cat if len(cat) <= 21 else cat[:20] + "…"
            self._add_nav_button(f"category_{idx}", f"{short} ({count})")

        self._add_section_label("ANALISIS & SISTEM")
        self._add_nav_button("analysis", "Image Analysis")
        self._add_nav_button("pipeline", "Processing Pipeline")
        self._add_nav_button("history", "History & Export")
        self._add_nav_button("settings", "Settings")
        self._add_nav_button("about", "About")

        # Bottom compact footer with instant theme switch
        ctk.CTkFrame(self, height=1, fg_color=COLORS["border"]).pack(fill="x", padx=14, pady=(4, 8))
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=14, pady=(0, 12))

        ctk.CTkLabel(footer, text="Tema", font=FONTS["caption_bold"], text_color=COLORS["text_muted"]).pack(side="left")
        self.theme_seg = ctk.CTkSegmentedButton(
            footer,
            values=["Dark", "Light"],
            width=110,
            height=26,
            font=FONTS["caption_bold"],
            selected_color=COLORS["accent"],
            command=self._handle_theme_click,
        )
        self.theme_seg.set("Dark")
        self.theme_seg.pack(side="right")

        self.set_active("dashboard")

    def _draw_logo(self) -> None:
        bg = theme_color("bg_sidebar", "#0F1523")
        accent = theme_color("accent", "#0EA5E9")
        teal = theme_color("teal", "#10B981")
        self.logo_canvas.configure(bg=bg)
        self.logo_canvas.delete("all")
        # Outer studio aperture square + inner pixel lens blocks
        self.logo_canvas.create_rectangle(2, 2, 32, 32, outline=accent, width=2, fill=theme_color("bg_surface", "#1C263B"))
        self.logo_canvas.create_rectangle(7, 7, 16, 16, fill=accent, outline="")
        self.logo_canvas.create_rectangle(18, 7, 27, 16, fill=teal, outline="")
        self.logo_canvas.create_rectangle(7, 18, 16, 27, fill=teal, outline="")
        self.logo_canvas.create_oval(18, 18, 27, 27, fill="#F8FAFC", outline="")

    def refresh_theme(self, mode: str) -> None:
        self._draw_logo()
        self.theme_seg.set(mode)

    def _handle_theme_click(self, mode: str) -> None:
        if self._on_theme_toggle is not None:
            self._on_theme_toggle(mode)

    def _add_section_label(self, text: str) -> None:
        ctk.CTkLabel(
            self.scroll,
            text=text,
            font=FONTS["caption_bold"],
            text_color=COLORS["text_muted"],
        ).pack(anchor="w", padx=10, pady=(10, 4))

    def _add_nav_button(self, key: str, label: str) -> None:
        btn = ctk.CTkButton(
            self.scroll,
            text=f"  {label}",
            anchor="w",
            height=33,
            corner_radius=8,
            font=FONTS["small"],
            fg_color="transparent",
            hover_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            command=lambda k=key: self._handle_click(k),
        )
        btn.pack(fill="x", padx=2, pady=2)
        self._buttons[key] = btn

    def _handle_click(self, key: str) -> None:
        self.set_active(key)
        self._on_navigate(key)

    def set_active(self, key: str) -> None:
        self._active_key = key
        for k, btn in self._buttons.items():
            if k == key:
                btn.configure(
                    fg_color=COLORS["accent"],
                    hover_color=COLORS["accent_hover"],
                    text_color="#FFFFFF",
                    font=FONTS["small_bold"],
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    hover_color=COLORS["bg_surface"],
                    text_color=COLORS["text_primary"],
                    font=FONTS["small"],
                )
