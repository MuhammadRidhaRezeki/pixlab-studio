from __future__ import annotations

import importlib
from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader, StatCard


class DashboardPage(ctk.CTkScrollableFrame):
    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(
            self,
            "Dashboard — PixLab Studio",
            "Pusat Pengolahan Citra Digital terintegrasi dengan berbagai operasi, pipeline, dan analisis citra.",
        ).pack(fill="x", padx=20, pady=(16, 12))

        # Top stat cards
        cards_row = ctk.CTkFrame(self, fg_color="transparent")
        cards_row.pack(fill="x", padx=20, pady=(0, 14))
        for i in range(4):
            cards_row.grid_columnconfigure(i, weight=1, uniform="stat")

        self.card_categories = StatCard(cards_row, "Kategori Operasi", str(len(registry.categories())), "Kelompok Pengolahan Citra", accent="accent")
        self.card_categories.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.card_algos = StatCard(cards_row, "Operasi Tersedia", str(len(registry.all())), "Siap dijalankan di Workspace", accent="teal")
        self.card_algos.grid(row=0, column=1, sticky="nsew", padx=4)

        self.card_history = StatCard(cards_row, "Riwayat Pemrosesan", "0", "Tersimpan di SQLite", accent="accent")
        self.card_history.grid(row=0, column=2, sticky="nsew", padx=4)

        self.card_active_img = StatCard(cards_row, "Citra Aktif", "Belum ada", "Siap dibuka di Workspace", accent="teal")
        self.card_active_img.grid(row=0, column=3, sticky="nsew", padx=(8, 0))

        # Quick Access
        qa_card = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        qa_card.pack(fill="x", padx=20, pady=(0, 14))
        ctk.CTkLabel(qa_card, text="Quick Access", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=16, pady=(12, 8)
        )
        qa_btns = ctk.CTkFrame(qa_card, fg_color="transparent")
        qa_btns.pack(fill="x", padx=16, pady=(0, 14))

        quick_items = [
            ("Buka Gambar", self.app.open_image_dialog, COLORS["accent"]),
            ("Image Workspace", lambda: self.app.navigate("workspace"), COLORS["teal"]),
            ("All Operations", lambda: self.app.navigate("all_operations"), COLORS["bg_surface"]),
            ("Image Analysis", lambda: self.app.navigate("analysis"), COLORS["bg_surface"]),
            ("Processing Pipeline", lambda: self.app.navigate("pipeline"), COLORS["bg_surface"]),
            ("History & Export", lambda: self.app.navigate("history"), COLORS["bg_surface"]),
        ]
        for text, cmd, bg in quick_items:
            fg_txt = "#FFFFFF" if bg in (COLORS["accent"], COLORS["teal"]) else COLORS["text_primary"]
            ctk.CTkButton(qa_btns, text=text, fg_color=bg, text_color=fg_txt, height=36, corner_radius=8, command=cmd).pack(
                side="left", padx=(0, 8), pady=2
            )

        # Lower two columns: Recent Activity + Library Status
        lower = ctk.CTkFrame(self, fg_color="transparent")
        lower.pack(fill="both", expand=True, padx=20, pady=(0, 14))
        lower.grid_columnconfigure(0, weight=3)
        lower.grid_columnconfigure(1, weight=2)

        hist_card = ctk.CTkFrame(lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        hist_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(hist_card, text="Riwayat Aktivitas Terbaru", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=16, pady=(12, 6)
        )
        self.recent_box = ctk.CTkTextbox(
            hist_card, height=220, font=FONTS["mono"], fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"], corner_radius=8
        )
        self.recent_box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.recent_box.configure(state="disabled")

        lib_card = ctk.CTkFrame(lower, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        lib_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(lib_card, text="Status Library Python", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=16, pady=(12, 6)
        )
        self._build_library_status(lib_card)

        # Category shortcut strip
        cat_card = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        cat_card.pack(fill="x", padx=20, pady=(0, 20))
        ctk.CTkLabel(cat_card, text="Pintasan Kategori Operasi", font=FONTS["heading"], text_color=COLORS["text_primary"]).pack(
            anchor="w", padx=16, pady=(12, 8)
        )
        grid_f = ctk.CTkFrame(cat_card, fg_color="transparent")
        grid_f.pack(fill="x", padx=14, pady=(0, 14))
        cats = registry.categories()
        for idx, cat in enumerate(cats):
            r, c = divmod(idx, 4)
            grid_f.grid_columnconfigure(c, weight=1, uniform="cat")
            count = len(registry.by_category(cat))
            ctk.CTkButton(
                grid_f,
                text=f"{cat}\n({count} operasi)",
                height=52,
                corner_radius=8,
                fg_color=COLORS["bg_surface"],
                hover_color=COLORS["accent"],
                text_color=COLORS["text_primary"],
                font=FONTS["small"],
                command=lambda i=idx: self.app.navigate(f"category_{i}"),
            ).grid(row=r, column=c, sticky="ew", padx=4, pady=4)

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
        holder.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        for mod, label in libs:
            row = ctk.CTkFrame(holder, fg_color="transparent")
            row.pack(fill="x", pady=2)
            try:
                m = importlib.import_module(mod)
                ver = getattr(m, "__version__", "OK")
                status, color = f"● Aktif ({ver})", COLORS["success"]
            except Exception:
                status, color = "● Tidak tersedia", COLORS["danger"]
            ctk.CTkLabel(row, text=label, font=FONTS["small"], text_color=COLORS["text_primary"]).pack(side="left")
            ctk.CTkLabel(row, text=status, font=FONTS["small"], text_color=color).pack(side="right")

    def refresh(self) -> None:
        self.card_categories.set_value(str(len(registry.categories())))
        self.card_algos.set_value(str(len(registry.all())))
        self.card_history.set_value(str(self.app.history.count()))
        if self.app.processor.document is not None:
            name = self.app.processor.document.filename
            self.card_active_img.set_value(name if len(name) <= 14 else name[:13] + "…")
        else:
            self.card_active_img.set_value("Belum ada")

        recent = self.app.history.get_recent(10)
        self.recent_box.configure(state="normal")
        self.recent_box.delete("1.0", "end")
        if not recent:
            self.recent_box.insert("1.0", "Belum ada riwayat pemrosesan. Buka gambar dan jalankan operasi di Workspace.")
        else:
            lines = [
                f"[{r['processed_at']}]  {r['image_name']}  ->  {r['operation']}  ({r['status']})"
                for r in recent
            ]
            self.recent_box.insert("1.0", "\n".join(lines))
        self.recent_box.configure(state="disabled")
