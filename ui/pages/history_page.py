from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any
import customtkinter as ctk

from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader


class HistoryPage(ctk.CTkFrame):
    """Displays SQLite operation history with search, delete, and CSV/JSON export."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(
            self,
            "History & Export",
            "Riwayat seluruh operasi pengolahan citra yang tersimpan di database SQLite (database/history.db).",
        ).pack(fill="x", padx=20, pady=(16, 10))

        bar = ctk.CTkFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        bar.pack(fill="x", padx=20, pady=(0, 12))

        self.search_var = ctk.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self.refresh())
        ctk.CTkEntry(bar, placeholder_text="Cari nama gambar atau operasi...", textvariable=self.search_var, height=34).pack(
            side="left", fill="x", expand=True, padx=(12, 8), pady=10
        )
        ctk.CTkButton(bar, text="Export CSV", width=95, height=34, fg_color=COLORS["teal"], command=self._export_csv).pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Export JSON", width=95, height=34, fg_color=COLORS["accent"], command=self._export_json).pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Clear All", width=85, height=34, fg_color=COLORS["danger"], command=self._clear_all).pack(side="left", padx=(4, 12))

        self.scroll = ctk.CTkScrollableFrame(self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        self.scroll.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        self.refresh()

    def refresh(self) -> None:
        for child in self.scroll.winfo_children():
            child.destroy()

        q = self.search_var.get().strip()
        rows = self.app.history.search(q) if q else self.app.history.get_all()

        if not rows:
            ctk.CTkLabel(self.scroll, text="Belum ada riwayat tersimpan.", font=FONTS["body"], text_color=COLORS["text_secondary"]).pack(pady=24)
            return

        for rec in rows:
            item = ctk.CTkFrame(self.scroll, fg_color=COLORS["bg_surface"], corner_radius=8)
            item.pack(fill="x", padx=8, pady=4)

            top = ctk.CTkFrame(item, fg_color="transparent")
            top.pack(fill="x", padx=12, pady=(8, 2))
            ctk.CTkLabel(top, text=f"#{rec['id']}  {rec['operation']}", font=FONTS["card_title"], text_color=COLORS["text_primary"]).pack(side="left")
            ctk.CTkButton(
                top,
                text="Hapus",
                width=58,
                height=24,
                font=FONTS["small"],
                fg_color=COLORS["danger"],
                command=lambda rid=rec["id"]: self._delete_one(rid),
            ).pack(side="right")
            ctk.CTkLabel(top, text=f"{rec['processed_at']}  •  {rec['status']}", font=FONTS["small"], text_color=COLORS["teal"]).pack(
                side="right", padx=10
            )

            detail = f"Gambar: {rec['image_name']}   |   Param: {rec['parameters']}"
            if rec["output_path"]:
                detail += f"\nOutput: {rec['output_path']}"
            ctk.CTkLabel(item, text=detail, font=FONTS["mono"], text_color=COLORS["text_secondary"], justify="left", wraplength=880).pack(
                anchor="w", padx=12, pady=(0, 8)
            )

    def _delete_one(self, rid: int) -> None:
        self.app.history.delete_record(rid)
        self.app.refresh_dashboard_and_history()

    def _clear_all(self) -> None:
        if messagebox.askyesno("Konfirmasi", "Hapus seluruh riwayat pengolahan citra?"):
            self.app.history.clear_all()
            self.app.refresh_dashboard_and_history()

    def _export_csv(self) -> None:
        path = filedialog.asksaveasfilename(title="Export History CSV", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            out = self.app.history.export_csv(path)
            messagebox.showinfo("Berhasil", f"Riwayat diekspor ke:\n{out}")

    def _export_json(self) -> None:
        path = filedialog.asksaveasfilename(title="Export History JSON", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            out = self.app.history.export_json(path)
            messagebox.showinfo("Berhasil", f"Riwayat diekspor ke:\n{out}")
