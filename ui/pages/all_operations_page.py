from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader


class AllOperationsPage(ctk.CTkFrame):
    """Searchable and filterable catalog of all integrated algorithms."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(
            self,
            "All Operations Catalog",
            "Cari, filter berdasarkan kategori, dan jalankan seluruh operasi pengolahan citra.",
        ).pack(fill="x", padx=20, pady=(16, 10))

        # Search + Category Filter Bar
        bar = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        bar.pack(fill="x", padx=20, pady=(0, 12))

        self.search_var = ctk.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self.refresh_list())
        ctk.CTkEntry(
            bar,
            placeholder_text="Cari algoritma (misal: Otsu, Sobel, FFT, Watershed, Hough, Gamma)...",
            textvariable=self.search_var,
            height=36,
            font=FONTS["body"],
        ).pack(side="left", fill="x", expand=True, padx=(12, 8), pady=10)

        cats = ["Semua Kategori"] + registry.categories()
        self.cat_var = ctk.StringVar(value="Semua Kategori")
        ctk.CTkOptionMenu(
            bar,
            values=cats,
            variable=self.cat_var,
            height=36,
            width=230,
            command=lambda _v: self.refresh_list(),
        ).pack(side="right", padx=(0, 12), pady=10)

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.refresh_list()

    def refresh_list(self) -> None:
        for child in self.scroll.winfo_children():
            child.destroy()

        query = self.search_var.get()
        cat = self.cat_var.get()
        items = registry.search(query)
        if cat != "Semua Kategori":
            items = [s for s in items if s.category == cat]

        if not items:
            ctk.CTkLabel(self.scroll, text="Tidak ada algoritma yang cocok.", font=FONTS["body"], text_color=COLORS["text_secondary"]).pack(
                pady=24
            )
            return

        for idx, spec in enumerate(items):
            r, c = divmod(idx, 2)
            self.scroll.grid_columnconfigure(0, weight=1, uniform="op")
            self.scroll.grid_columnconfigure(1, weight=1, uniform="op")

            card = ctk.CTkFrame(self.scroll, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
            card.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)

            head = ctk.CTkFrame(card, fg_color="transparent")
            head.pack(fill="x", padx=14, pady=(12, 4))
            ctk.CTkLabel(head, text=spec.name, font=FONTS["card_title"], text_color=COLORS["text_primary"]).pack(side="left")

            ctk.CTkLabel(card, text=spec.category, font=FONTS["small"], text_color=COLORS["teal"]).pack(anchor="w", padx=14)
            ctk.CTkLabel(
                card, text=spec.description, font=FONTS["small"], text_color=COLORS["text_secondary"], wraplength=390, justify="left"
            ).pack(anchor="w", padx=14, pady=(4, 10))

            btns = ctk.CTkFrame(card, fg_color="transparent")
            btns.pack(fill="x", padx=14, pady=(0, 12))
            ctk.CTkButton(
                btns,
                text="Buka di Workspace",
                height=30,
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                font=FONTS["small"],
                command=lambda aid=spec.id: self.app.open_algorithm_in_workspace(aid, load_sample_if_empty=True),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                btns,
                text="+ Pipeline",
                height=30,
                width=90,
                fg_color=COLORS["bg_surface"],
                text_color=COLORS["text_primary"],
                font=FONTS["small"],
                command=lambda aid=spec.id: self.app.add_algorithm_to_pipeline(aid),
            ).pack(side="left")
