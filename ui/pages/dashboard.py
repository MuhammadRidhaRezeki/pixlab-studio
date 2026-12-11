from __future__ import annotations

import importlib
from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS, category_color
from ui.widgets import PillBadge, SectionHeader, StatCard


class DashboardPage(ctk.CTkScrollableFrame):
    """Studio Bento Dashboard summarizing categories, operations, recent SQLite activity, and engine status."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        # Header + Hero action banner
        header_row = ctk.CTkFrame(self, fg_color="transparent")
        header_row.pack(fill="x", padx=22, pady=(18, 12))

        SectionHeader(
            header_row,
            "Dashboard — PixLab Studio",
            "Pusat pengolahan citra digital interaktif dengan Live Preview, Learning Mode, Pipeline Builder, dan Analisis Histogram.",
            badge=f"{len(registry.all())} Operasi",
        ).pack(side="left", fill="x", expand=True)

        # Hero quick action card
        hero = ctk.CTkFrame(
            self,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
        )
        hero.pack(fill="x", padx=22, pady=(0, 14))
        hero_inner = ctk.CTkFrame(hero, fg_color="transparent")
        hero_inner.pack(fill="x", padx=18, pady=14)

        left_hero = ctk.CTkFrame(hero_inner, fg_color="transparent")
        left_hero.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            left_hero,
            text="Mulai Mengolah Citra",
            font=FONTS["heading"],
            text_color=COLORS["text_primary"],
        ).pack(anchor="w")
        self.hero_sub = ctk.CTkLabel(
            left_hero,
            text="Buka file gambar lokal atau jelajahi katalog 38 operasi lintas 9 kategori.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
        )
        self.hero_sub.pack(anchor="w", pady=(2, 0))

        qa_btns = ctk.CTkFrame(hero_inner, fg_color="transparent")
        qa_btns.pack(side="right")
        quick_items = [
            ("Buka Gambar (Ctrl+O)", self.app.open_image_dialog, COLORS["accent"], COLORS["accent_hover"], "#FFFFFF"),
            ("Workspace", lambda: self.app.navigate("workspace"), COLORS["teal"], COLORS["teal_hover"], "#FFFFFF"),
            ("All Operations", lambda: self.app.navigate("all_operations"), COLORS["bg_surface"], COLORS["bg_surface_alt"], COLORS["text_primary"]),
            ("Pipeline", lambda: self.app.navigate("pipeline"), COLORS["bg_surface"], COLORS["bg_surface_alt"], COLORS["text_primary"]),
        ]
        for text, cmd, bg, hov, fg_txt in quick_items:
            ctk.CTkButton(
                qa_btns,
                text=text,
                fg_color=bg,
                hover_color=hov,
                text_color=fg_txt,
                height=34,
                corner_radius=8,
                font=FONTS["small_bold"],
                command=cmd,
            ).pack(side="left", padx=(6, 0))

        # Top 4 KPI Stat Cards
        cards_row = ctk.CTkFrame(self, fg_color="transparent")
        cards_row.pack(fill="x", padx=22, pady=(0, 14))
        for i in range(4):
            cards_row.grid_columnconfigure(i, weight=1, uniform="stat")

        self.card_categories = StatCard(
            cards_row, "Kategori Operasi", str(len(registry.categories())), "Kelompok Pengolahan Citra", accent="accent"
        )
        self.card_categories.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.card_algos = StatCard(
            cards_row, "Operasi Aktif", str(len(registry.all())), "Siap dijalankan Live", accent="teal"
        )
        self.card_algos.grid(row=0, column=1, sticky="nsew", padx=4)

        self.card_history = StatCard(
            cards_row, "Riwayat Pemrosesan", "0", "Tersimpan di SQLite", accent="violet"
        )
        self.card_history.grid(row=0, column=2, sticky="nsew", padx=4)

        self.card_active_img = StatCard(
            cards_row, "Citra Aktif", "Belum ada", "Siap di Workspace", accent="accent"
        )
        self.card_active_img.grid(row=0, column=3, sticky="nsew", padx=(8, 0))

        # Category Bento Grid (3 columns)
        cat_card = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        cat_card.pack(fill="x", padx=22, pady=(0, 14))
        cat_hdr = ctk.CTkFrame(cat_card, fg_color="transparent")
        cat_hdr.pack(fill="x", padx=18, pady=(14, 8))
        ctk.CTkLabel(cat_hdr, text="Eksplorasi Kategori Operasi", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            side="left"
        )
        PillBadge(cat_hdr, f"{len(registry.categories())} Kategori", tone="accent").pack(side="right")

        grid_f = ctk.CTkFrame(cat_card, fg_color="transparent")
        grid_f.pack(fill="x", padx=14, pady=(0, 14))
        cats = registry.categories()
        for c_i in range(3):
            grid_f.grid_columnconfigure(c_i, weight=1, uniform="cat")

        for idx, cat in enumerate(cats):
            r, c = divmod(idx, 3)
            algos = registry.by_category(cat)
            accent_col = category_color(cat)
            tile = ctk.CTkFrame(
                grid_f,
                fg_color=COLORS["bg_surface"],
                border_width=1,
                border_color=COLORS["border_subtle"],
                corner_radius=10,
            )
            tile.grid(row=r, column=c, sticky="nsew", padx=5, pady=5)

            top_t = ctk.CTkFrame(tile, fg_color="transparent")
            top_t.pack(fill="x", padx=12, pady=(10, 4))
            ctk.CTkLabel(top_t, text="●", font=FONTS["small"], text_color=accent_col).pack(side="left", padx=(0, 6))
            ctk.CTkLabel(top_t, text=cat, font=FONTS["small_bold"], text_color=COLORS["text_primary"], anchor="w").pack(
                side="left", fill="x", expand=True
            )
            ctk.CTkLabel(
                top_t,
                text=f" {len(algos)} ",
                font=FONTS["mono_small"],
                fg_color=COLORS["bg_card"],
                text_color=accent_col,
                corner_radius=6,
                height=20,
                padx=4,
            ).pack(side="right")

            preview_names = ", ".join(s.name for s in algos[:2])
            if len(algos) > 2:
                preview_names += ", …"
            ctk.CTkLabel(
                tile,
                text=preview_names,
                font=FONTS["caption"],
                text_color=COLORS["text_secondary"],
                anchor="w",
                wraplength=260,
                justify="left",
            ).pack(fill="x", padx=12, pady=(0, 8))

            ctk.CTkButton(
                tile,
                text="Buka Kategori →",
                height=26,
                corner_radius=6,
                fg_color=COLORS["bg_card"],
                hover_color=COLORS["accent"],
                text_color=COLORS["text_primary"],
                font=FONTS["caption_bold"],
                command=lambda i=idx: self.app.navigate(f"category_{i}"),
            ).pack(fill="x", padx=12, pady=(0, 10))

        # Lower two columns: Recent Activity + Python Engine Status
        lower = ctk.CTkFrame(self, fg_color="transparent")
        lower.pack(fill="both", expand=True, padx=22, pady=(0, 20))
        lower.grid_columnconfigure(0, weight=3)
        lower.grid_columnconfigure(1, weight=2)

        hist_card = ctk.CTkFrame(
            lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        hist_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        h_hdr = ctk.CTkFrame(hist_card, fg_color="transparent")
        h_hdr.pack(fill="x", padx=16, pady=(14, 6))
        ctk.CTkLabel(h_hdr, text="Riwayat Aktivitas Terbaru", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            side="left"
        )
        ctk.CTkButton(
            h_hdr,
            text="Lihat Semua",
            width=84,
            height=24,
            corner_radius=6,
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            font=FONTS["caption_bold"],
            command=lambda: self.app.navigate("history"),
        ).pack(side="right")

        self.recent_box = ctk.CTkFrame(hist_card, fg_color="transparent")
        self.recent_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        lib_card = ctk.CTkFrame(
            lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        lib_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        l_hdr = ctk.CTkFrame(lib_card, fg_color="transparent")
        l_hdr.pack(fill="x", padx=16, pady=(14, 6))
        ctk.CTkLabel(l_hdr, text="Status Engine Python", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            side="left"
        )
        PillBadge(l_hdr, "Ready", tone="teal").pack(side="right")
        self._build_library_status(lib_card)

    def _build_library_status(self, parent: ctk.CTkFrame) -> None:
        libs = [
            ("customtkinter", "CustomTkinter (GUI)"),
            ("cv2", "OpenCV"),
            ("numpy", "NumPy"),
            ("PIL", "Pillow"),
            ("matplotlib", "Matplotlib"),
            ("scipy", "SciPy"),
            ("skimage", "scikit-image"),
            ("pydicom", "PyDICOM"),
            ("sqlite3", "SQLite3"),
        ]
        holder = ctk.CTkFrame(parent, fg_color="transparent")
        holder.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        for mod, label in libs:
            row = ctk.CTkFrame(holder, fg_color=COLORS["bg_surface"], corner_radius=6)
            row.pack(fill="x", pady=2)
            try:
                m = importlib.import_module(mod)
                ver = getattr(m, "__version__", "Built-in")
                status, color = f"● {ver}", COLORS["success"]
            except Exception:
                status, color = "● Tidak tersedia", COLORS["danger"]
            ctk.CTkLabel(row, text=label, font=FONTS["small"], text_color=COLORS["text_primary"]).pack(
                side="left", padx=10, pady=4
            )
            ctk.CTkLabel(row, text=status, font=FONTS["mono_small"], text_color=color).pack(side="right", padx=10, pady=4)

    def refresh(self) -> None:
        self.card_categories.set_value(str(len(registry.categories())))
        self.card_algos.set_value(str(len(registry.all())))
        self.card_history.set_value(str(self.app.history.count()))
        if self.app.processor.document is not None:
            doc = self.app.processor.document
            name = doc.filename
            self.card_active_img.set_value(name if len(name) <= 13 else name[:12] + "…")
            self.hero_sub.configure(
                text=f"Citra aktif: {doc.filename} ({doc.width}×{doc.height} px, {doc.image_format})"
            )
        else:
            self.card_active_img.set_value("Belum ada")
            self.hero_sub.configure(
                text="Buka file gambar lokal atau jelajahi katalog 38 operasi lintas 9 kategori."
            )

        for child in self.recent_box.winfo_children():
            child.destroy()

        recent = self.app.history.get_recent(6)
        if not recent:
            empty = ctk.CTkFrame(self.recent_box, fg_color=COLORS["bg_surface"], corner_radius=8)
            empty.pack(fill="both", expand=True, pady=4)
            ctk.CTkLabel(
                empty,
                text="Belum ada riwayat pemrosesan.\nBuka gambar di Workspace dan klik 'Terapkan & Simpan History'.",
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                justify="center",
            ).pack(expand=True, pady=24, padx=16)
            return

        for r in recent:
            row = ctk.CTkFrame(self.recent_box, fg_color=COLORS["bg_surface"], corner_radius=8)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(
                row,
                text=r["operation"],
                font=FONTS["small_bold"],
                text_color=COLORS["text_primary"],
            ).pack(side="left", padx=(10, 6), pady=6)
            ctk.CTkLabel(
                row,
                text=f"({r['image_name']})",
                font=FONTS["caption"],
                text_color=COLORS["text_secondary"],
            ).pack(side="left", pady=6)
            ctk.CTkLabel(
                row,
                text=r["processed_at"],
                font=FONTS["mono_small"],
                text_color=COLORS["teal"],
            ).pack(side="right", padx=10, pady=6)
