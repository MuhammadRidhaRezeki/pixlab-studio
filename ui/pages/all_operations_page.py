from __future__ import annotations

from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS, category_color
from ui.widgets import PillBadge, SectionHeader


class AllOperationsPage(ctk.CTkFrame):
    """Searchable and category-filterable catalog of all integrated image processing operations."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=22, pady=(18, 10))
        SectionHeader(
            hdr,
            "All Operations Catalog",
            "Cari operasi berdasarkan nama, metode, atau deskripsi, lalu buka langsung di Workspace atau rangkai ke Pipeline.",
            badge=f"{len(registry.all())} Operasi",
        ).pack(side="left", fill="x", expand=True)

        self.count_badge = PillBadge(hdr, f"{len(registry.all())} tampil", tone="teal")
        self.count_badge.pack(side="right", anchor="n", pady=6)

        # Search + Category Filter Bar
        bar = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        bar.pack(fill="x", padx=22, pady=(0, 12))

        self.search_var = ctk.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self.refresh_list())
        ctk.CTkEntry(
            bar,
            placeholder_text="Cari operasi (contoh: Median, Sobel, Gamma, FFT, Watershed, Hough, Koin)...",
            textvariable=self.search_var,
            height=36,
            font=FONTS["body"],
            border_color=COLORS["border"],
            fg_color=COLORS["bg_surface"],
        ).pack(side="left", fill="x", expand=True, padx=(12, 8), pady=10)

        ctk.CTkButton(
            bar,
            text="Clear",
            width=58,
            height=36,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_secondary"],
            font=FONTS["small"],
            command=self._clear_filters,
        ).pack(side="left", padx=(0, 8), pady=10)

        cats = ["Semua Kategori"] + registry.categories()
        self.cat_var = ctk.StringVar(value="Semua Kategori")
        ctk.CTkOptionMenu(
            bar,
            values=cats,
            variable=self.cat_var,
            height=36,
            width=240,
            fg_color=COLORS["bg_surface"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=lambda _v: self.refresh_list(),
        ).pack(side="right", padx=(0, 12), pady=10)

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll.pack(fill="both", expand=True, padx=18, pady=(0, 16))
        self.refresh_list()

    def _clear_filters(self) -> None:
        self.search_var.set("")
        self.cat_var.set("Semua Kategori")
        self.refresh_list()

    def refresh_list(self) -> None:
        for child in self.scroll.winfo_children():
            child.destroy()

        query = self.search_var.get()
        cat = self.cat_var.get()
        items = registry.search(query)
        if cat != "Semua Kategori":
            items = [s for s in items if s.category == cat]

        self.count_badge.configure(text=f" {len(items)} dari {len(registry.all())} operasi ")

        if not items:
            empty = ctk.CTkFrame(
                self.scroll, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
            )
            empty.pack(fill="x", padx=6, pady=12)
            ctk.CTkLabel(
                empty,
                text="Tidak ada operasi yang cocok dengan pencarian atau filter kategori Anda.",
                font=FONTS["body"],
                text_color=COLORS["text_secondary"],
            ).pack(pady=28)
            return

        self.scroll.grid_columnconfigure(0, weight=1, uniform="op")
        self.scroll.grid_columnconfigure(1, weight=1, uniform="op")

        for idx, spec in enumerate(items):
            r, c = divmod(idx, 2)
            cat_col = category_color(spec.category)

            card = ctk.CTkFrame(
                self.scroll,
                fg_color=COLORS["bg_card"],
                border_width=1,
                border_color=COLORS["border"],
                corner_radius=12,
            )
            card.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)

            # Top meta strip
            meta = ctk.CTkFrame(card, fg_color="transparent")
            meta.pack(fill="x", padx=14, pady=(12, 4))
            ctk.CTkLabel(meta, text=f"●  {spec.category}", font=FONTS["caption_bold"], text_color=cat_col).pack(
                side="left"
            )
            p_count = f"{len(spec.params)} param" if spec.params else "Instan"
            ctk.CTkLabel(
                meta,
                text=f" {p_count} ",
                font=FONTS["mono_small"],
                fg_color=COLORS["bg_surface"],
                text_color=COLORS["text_secondary"],
                corner_radius=6,
                height=20,
                padx=4,
            ).pack(side="right")

            ctk.CTkLabel(
                card,
                text=spec.name,
                font=FONTS["card_title"],
                text_color=COLORS["text_primary"],
                anchor="w",
                wraplength=390,
                justify="left",
            ).pack(fill="x", padx=14, pady=(2, 2))

            ctk.CTkLabel(
                card,
                text=spec.description,
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                wraplength=390,
                justify="left",
                anchor="w",
            ).pack(fill="x", padx=14, pady=(2, 12))

            btns = ctk.CTkFrame(card, fg_color="transparent")
            btns.pack(fill="x", padx=14, pady=(0, 12))
            ctk.CTkButton(
                btns,
                text="Buka di Workspace",
                height=30,
                corner_radius=8,
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                font=FONTS["small_bold"],
                command=lambda aid=spec.id: self.app.open_algorithm_in_workspace(aid, load_sample_if_empty=True),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                btns,
                text="+ Pipeline",
                height=30,
                width=92,
                corner_radius=8,
                fg_color=COLORS["bg_surface"],
                hover_color=COLORS["bg_surface_alt"],
                text_color=COLORS["text_primary"],
                font=FONTS["small_bold"],
                command=lambda aid=spec.id: self.app.add_algorithm_to_pipeline(aid),
            ).pack(side="left")
