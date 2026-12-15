from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any
from PIL import Image
import customtkinter as ctk

from core.export_manager import ExportManager
from ui.theme import COLORS, FONTS
from ui.widgets import PillBadge, SectionHeader


class HistoryPage(ctk.CTkFrame):
    """Displays SQLite operation history with image thumbnails, preview popup, and PDF/CSV/JSON export."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app
        self._thumb_refs: list[ctk.CTkImage] = []
        self._preview_img_ref: ctk.CTkImage | None = None

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=22, pady=(18, 10))
        SectionHeader(
            hdr,
            "History & Export",
            "Riwayat operasi pengolahan citra lengkap dengan preview gambar hasil serta ekspor PDF (dengan gambar), CSV, dan JSON.",
        ).pack(side="left", fill="x", expand=True)
        self.count_badge = PillBadge(hdr, "0 entri", tone="accent")
        self.count_badge.pack(side="right", anchor="n", pady=6)

        bar = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        bar.pack(fill="x", padx=22, pady=(0, 12))

        self.search_var = ctk.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self.refresh())
        ctk.CTkEntry(
            bar,
            placeholder_text="Cari nama gambar, operasi, atau parameter...",
            textvariable=self.search_var,
            height=34,
            fg_color=COLORS["bg_surface"],
            border_color=COLORS["border"],
            font=FONTS["body"],
        ).pack(side="left", fill="x", expand=True, padx=(12, 8), pady=10)

        ctk.CTkButton(
            bar,
            text="Export PDF (Gambar)",
            width=142,
            height=34,
            corner_radius=8,
            fg_color=COLORS["teal"],
            hover_color=COLORS["teal_hover"],
            font=FONTS["small_bold"],
            command=self._export_pdf,
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            bar,
            text="Export CSV",
            width=92,
            height=34,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self._export_csv,
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            bar,
            text="Export JSON",
            width=95,
            height=34,
            corner_radius=8,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["small_bold"],
            command=self._export_json,
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            bar,
            text="Clear All",
            width=82,
            height=34,
            corner_radius=8,
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            font=FONTS["small_bold"],
            command=self._clear_all,
        ).pack(side="left", padx=(4, 12))

        self.scroll = ctk.CTkScrollableFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        self.scroll.pack(fill="both", expand=True, padx=22, pady=(0, 16))
        self.refresh()

    def refresh(self) -> None:
        self._thumb_refs.clear()
        for child in self.scroll.winfo_children():
            child.destroy()

        q = self.search_var.get().strip()
        rows = self.app.history.search(q) if q else self.app.history.get_all()
        self.count_badge.configure(text=f" {len(rows)} entri ")

        if not rows:
            ctk.CTkLabel(
                self.scroll,
                text="Belum ada riwayat tersimpan. Jalankan operasi dan klik 'Terapkan & Simpan History' atau 'Save Image' di Workspace.",
                font=FONTS["body"],
                text_color=COLORS["text_secondary"],
            ).pack(pady=32)
            return

        for rec in rows:
            item = ctk.CTkFrame(
                self.scroll,
                fg_color=COLORS["bg_surface"],
                border_width=1,
                border_color=COLORS["border_subtle"],
                corner_radius=10,
            )
            item.pack(fill="x", padx=10, pady=5)

            body_row = ctk.CTkFrame(item, fg_color="transparent")
            body_row.pack(fill="x", padx=12, pady=10)

            # Left thumbnail box
            img_path = ExportManager.resolve_record_image(rec)
            thumb_frame = ctk.CTkFrame(
                body_row,
                width=128,
                height=86,
                fg_color=COLORS["bg_canvas"],
                border_width=1,
                border_color=COLORS["border"],
                corner_radius=8,
            )
            thumb_frame.pack(side="left", padx=(0, 12))
            thumb_frame.pack_propagate(False)

            if img_path is not None:
                try:
                    with Image.open(img_path) as pil_img:
                        rgb = pil_img.convert("RGB")
                        rw, rh = rgb.size
                        scale = min(120 / max(1, rw), 78 / max(1, rh))
                        tw, th = max(1, int(rw * scale)), max(1, int(rh * scale))
                        ctk_thumb = ctk.CTkImage(light_image=rgb, dark_image=rgb, size=(tw, th))
                        self._thumb_refs.append(ctk_thumb)
                    lbl_thumb = ctk.CTkLabel(thumb_frame, text="", image=ctk_thumb, cursor="hand2")
                    lbl_thumb.pack(expand=True)
                    lbl_thumb.bind("<Button-1>", lambda _e, r=rec, p=img_path: self._open_preview_modal(r, p))
                except Exception:
                    ctk.CTkLabel(thumb_frame, text="Error\nGambar", font=FONTS["caption"], text_color=COLORS["danger"]).pack(
                        expand=True
                    )
            else:
                ctk.CTkLabel(
                    thumb_frame,
                    text="Tidak ada\nfile gambar",
                    font=FONTS["caption"],
                    text_color=COLORS["text_muted"],
                    justify="center",
                ).pack(expand=True)

            # Right info column
            info_col = ctk.CTkFrame(body_row, fg_color="transparent")
            info_col.pack(side="left", fill="both", expand=True)

            top = ctk.CTkFrame(info_col, fg_color="transparent")
            top.pack(fill="x", pady=(0, 4))
            ctk.CTkLabel(
                top, text=f"#{rec['id']}  {rec['operation']}", font=FONTS["card_title"], text_color=COLORS["text_primary"]
            ).pack(side="left")

            ctk.CTkButton(
                top,
                text="Hapus",
                width=56,
                height=24,
                corner_radius=6,
                font=FONTS["caption_bold"],
                fg_color=COLORS["danger"],
                hover_color=COLORS["danger_hover"],
                command=lambda rid=rec["id"]: self._delete_one(rid),
            ).pack(side="right")

            if img_path is not None:
                ctk.CTkButton(
                    top,
                    text="Lihat Gambar",
                    width=92,
                    height=24,
                    corner_radius=6,
                    font=FONTS["caption_bold"],
                    fg_color=COLORS["accent"],
                    hover_color=COLORS["accent_hover"],
                    command=lambda r=rec, p=img_path: self._open_preview_modal(r, p),
                ).pack(side="right", padx=(0, 6))

            status_tone = "teal" if str(rec["status"]).lower() == "success" else "accent"
            PillBadge(top, str(rec["status"]), tone=status_tone).pack(side="right", padx=6)
            ctk.CTkLabel(top, text=rec["processed_at"], font=FONTS["mono_small"], text_color=COLORS["text_secondary"]).pack(
                side="right", padx=4
            )

            detail = f"Gambar: {rec['image_name']}   |   Param: {rec['parameters']}"
            if rec["output_path"]:
                detail += f"\nFile: {rec['output_path']}"
            ctk.CTkLabel(
                info_col,
                text=detail,
                font=FONTS["mono_small"],
                text_color=COLORS["text_secondary"],
                justify="left",
                wraplength=680,
                anchor="w",
            ).pack(fill="x")

    def _open_preview_modal(self, rec: dict[str, Any], img_path: Path) -> None:
        win = ctk.CTkToplevel(self)
        win.title(f"Preview Hasil — {rec['operation']}")
        win.geometry("760x580")
        win.configure(fg_color=COLORS["bg_app"])
        win.grab_set()

        hdr = ctk.CTkFrame(win, fg_color=COLORS["bg_card"], corner_radius=10)
        hdr.pack(fill="x", padx=16, pady=(14, 10))
        ctk.CTkLabel(
            hdr,
            text=f"#{rec['id']}  {rec['operation']}  •  {rec['image_name']}",
            font=FONTS["heading"],
            text_color=COLORS["text_primary"],
        ).pack(anchor="w", padx=14, pady=(10, 2))
        ctk.CTkLabel(
            hdr,
            text=f"{rec['processed_at']}   |   File: {img_path}",
            font=FONTS["mono_small"],
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=14, pady=(0, 10))

        with Image.open(img_path) as pil_img:
            rgb = pil_img.convert("RGB")
            rw, rh = rgb.size
            scale = min(700 / max(1, rw), 430 / max(1, rh))
            dw, dh = max(1, int(rw * scale)), max(1, int(rh * scale))
            self._preview_img_ref = ctk.CTkImage(light_image=rgb, dark_image=rgb, size=(dw, dh))

        box = ctk.CTkFrame(win, fg_color=COLORS["bg_canvas"], border_width=1, border_color=COLORS["border"], corner_radius=10)
        box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        ctk.CTkLabel(box, text="", image=self._preview_img_ref).pack(expand=True, padx=10, pady=10)

    def _delete_one(self, rid: int) -> None:
        self.app.history.delete_record(rid)
        self.app.refresh_dashboard_and_history()

    def _clear_all(self) -> None:
        if messagebox.askyesno("Konfirmasi", "Hapus seluruh riwayat pengolahan citra?"):
            self.app.history.clear_all()
            self.app.refresh_dashboard_and_history()

    def _export_pdf(self) -> None:
        q = self.search_var.get().strip()
        rows = self.app.history.search(q) if q else self.app.history.get_all()
        if not rows:
            messagebox.showinfo("Info", "Belum ada riwayat untuk diekspor ke PDF.")
            return
        path = filedialog.asksaveasfilename(
            title="Export History PDF (Dengan Gambar)",
            defaultextension=".pdf",
            filetypes=[("PDF Document", "*.pdf")],
        )
        if path:
            out = ExportManager.export_history_pdf(path, rows)
            messagebox.showinfo("Berhasil", f"Laporan History PDF lengkap dengan gambar diekspor ke:\n{out}")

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
