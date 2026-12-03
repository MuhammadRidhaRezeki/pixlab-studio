from __future__ import annotations

from typing import Any, Callable
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS


class Sidebar(ctk.CTkFrame):
    """Left navigation sidebar focused on workspace tools and image processing operation categories."""

    def __init__(self, master: Any, on_navigate: Callable[[str], None], **kwargs: Any) -> None:
        super().__init__(
            master,
            width=245,
            fg_color=COLORS["bg_sidebar"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=0,
            **kwargs,
        )
        self.grid_propagate(False)
        self._on_navigate = on_navigate
        self._buttons: dict[str, ctk.CTkButton] = {}
        self._active_key = "dashboard"

        # Brand header
        brand = ctk.CTkFrame(self, fg_color="transparent")
        brand.pack(fill="x", padx=16, pady=(18, 10))
        ctk.CTkLabel(brand, text="PIXLAB STUDIO", font=("Segoe UI", 16, "bold"), text_color=COLORS["accent"]).pack(anchor="w")
        ctk.CTkLabel(brand, text="Digital Image Processing Toolkit", font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(anchor="w")

        ctk.CTkFrame(self, height=1, fg_color=COLORS["border"]).pack(fill="x", padx=12, pady=(4, 6))

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", corner_radius=0)
        self.scroll.pack(fill="both", expand=True, padx=6, pady=4)

        self._add_nav_button("dashboard", "  Dashboard")
        self._add_nav_button("workspace", "  Image Workspace")
        self._add_nav_button("all_operations", "  All Operations")

        self._add_section_label("KATEGORI OPERASI")
        for idx, cat in enumerate(registry.categories()):
            short = cat if len(cat) <= 24 else cat[:23] + "…"
            self._add_nav_button(f"category_{idx}", f"  {short}")

        self._add_section_label("ALAT & RIWAYAT")
        self._add_nav_button("analysis", "  Image Analysis")
        self._add_nav_button("pipeline", "  Processing Pipeline")
        self._add_nav_button("history", "  History & Export")
        self._add_nav_button("settings", "  Settings")
        self._add_nav_button("about", "  About")

        self.set_active("dashboard")

    def _add_section_label(self, text: str) -> None:
        ctk.CTkLabel(
            self.scroll,
            text=text,
            font=("Segoe UI", 10, "bold"),
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=10, pady=(12, 4))

    def _add_nav_button(self, key: str, label: str) -> None:
        btn = ctk.CTkButton(
            self.scroll,
            text=label,
            anchor="w",
            height=34,
            corner_radius=8,
            font=FONTS["body"],
            fg_color="transparent",
            hover_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            command=lambda k=key: self._handle_click(k),
        )
        btn.pack(fill="x", padx=4, pady=2)
        self._buttons[key] = btn

    def _handle_click(self, key: str) -> None:
        self.set_active(key)
        self._on_navigate(key)

    def set_active(self, key: str) -> None:
        self._active_key = key
        for k, btn in self._buttons.items():
            if k == key:
                btn.configure(fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"], text_color="#FFFFFF")
            else:
                btn.configure(fg_color="transparent", hover_color=COLORS["bg_surface"], text_color=COLORS["text_primary"])
