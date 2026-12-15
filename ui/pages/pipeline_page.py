from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any
import customtkinter as ctk

from core.export_manager import ExportManager
from core.registry import registry
from ui.image_viewer import ImageViewer
from ui.theme import COLORS, FONTS, category_color
from ui.widgets import PillBadge, SectionHeader


class PipelinePage(ctk.CTkFrame):
    """Multi-step Image Processing Pipeline Builder with numbered step flow and JSON Save/Load."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=22, pady=(18, 10))
        SectionHeader(
            hdr,
            "Image Processing Pipeline",
            "Rangkai beberapa operasi berurutan, atur urutannya, lalu simpan atau muat konfigurasi JSON.",
        ).pack(side="left", fill="x", expand=True)
        self.step_count_badge = PillBadge(hdr, "0 Langkah", tone="teal")
        self.step_count_badge.pack(side="right", anchor="n", pady=6)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=22, pady=(0, 16))
        body.grid_columnconfigure(0, weight=4, minsize=365)
        body.grid_columnconfigure(1, weight=6)
        body.grid_rowconfigure(0, weight=1)

        # Left panel: Step Builder
        left = ctk.CTkFrame(
            body, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        add_hdr = ctk.CTkLabel(
            left, text="TAMBAH TAHAPAN OPERASI", font=FONTS["caption_bold"], text_color=COLORS["text_muted"]
        )
        add_hdr.pack(anchor="w", padx=14, pady=(12, 4))

        add_bar = ctk.CTkFrame(left, fg_color="transparent")
        add_bar.pack(fill="x", padx=12, pady=(0, 8))

        all_algos = registry.all()
        self._label_to_id = {f"{s.name}  [{s.category}]": s.id for s in all_algos}
        labels = list(self._label_to_id.keys())
        self.algo_var = ctk.StringVar(value=labels[0] if labels else "")
        ctk.CTkOptionMenu(
            add_bar,
            values=labels,
            variable=self.algo_var,
            font=FONTS["small"],
            fg_color=COLORS["bg_surface"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text_primary"],
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            add_bar,
            text="+ Add",
            width=68,
            height=30,
            corner_radius=8,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["small_bold"],
            command=self._add_selected,
        ).pack(side="right")

        ctk.CTkFrame(left, height=1, fg_color=COLORS["border"]).pack(fill="x", padx=12, pady=2)

        self.steps_scroll = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.steps_scroll.pack(fill="both", expand=True, padx=8, pady=4)

        action_bar = ctk.CTkFrame(left, fg_color="transparent")
        action_bar.pack(fill="x", padx=12, pady=(6, 12))
        ctk.CTkButton(
            action_bar,
            text="Jalankan Pipeline",
            height=36,
            corner_radius=8,
            fg_color=COLORS["teal"],
            hover_color=COLORS["teal_hover"],
            font=FONTS["small_bold"],
            command=self._run_pipeline,
        ).pack(fill="x", pady=(0, 8))

        io_row = ctk.CTkFrame(action_bar, fg_color="transparent")
        io_row.pack(fill="x")
        ctk.CTkButton(
            io_row,
            text="Save JSON",
            height=30,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self._save_json,
        ).pack(side="left", padx=(0, 4), expand=True, fill="x")
        ctk.CTkButton(
            io_row,
            text="Load JSON",
            height=30,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self._load_json,
        ).pack(side="left", padx=4, expand=True, fill="x")
        ctk.CTkButton(
            io_row,
            text="Clear",
            width=66,
            height=30,
            corner_radius=8,
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            font=FONTS["small_bold"],
            command=self._clear_all,
        ).pack(side="left", padx=(4, 0))

        # Right panel: Viewer
        self.viewer = ImageViewer(body)
        self.viewer.grid(row=0, column=1, sticky="nsew")
        self.refresh_steps()

    def _add_selected(self) -> None:
        aid = self._label_to_id.get(self.algo_var.get())
        if aid:
            self.app.pipeline.add_step(aid)
            self.refresh_steps()

    def refresh_steps(self) -> None:
        for child in self.steps_scroll.winfo_children():
            child.destroy()

        steps = self.app.pipeline.steps
        self.step_count_badge.configure(text=f" {len(steps)} Langkah ")
        if not steps:
            empty = ctk.CTkFrame(self.steps_scroll, fg_color=COLORS["bg_surface"], corner_radius=8)
            empty.pack(fill="x", padx=6, pady=8)
            ctk.CTkLabel(
                empty,
                text="Pipeline masih kosong.\nPilih operasi di atas untuk menyusun alur pemrosesan berurutan (misal: Brightness -> Median Filter -> Binary Dilation).",
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                justify="left",
                wraplength=300,
            ).pack(anchor="w", padx=12, pady=14)
            return

        for idx, step in enumerate(steps):
            spec = registry.get(step.algo_id)
            if spec is None:
                continue
            cat_col = category_color(spec.category)
            card = ctk.CTkFrame(
                self.steps_scroll,
                fg_color=COLORS["bg_surface"],
                border_width=1,
                border_color=COLORS["border_subtle"],
                corner_radius=8,
            )
            card.pack(fill="x", padx=4, pady=3)

            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=(8, 4))

            ctk.CTkLabel(
                row,
                text=f" {idx + 1:02d} ",
                font=FONTS["mono_bold"],
                fg_color=COLORS["accent_soft"],
                text_color=COLORS["accent"],
                corner_radius=5,
                height=20,
            ).pack(side="left", padx=(0, 8))

            ctk.CTkLabel(
                row, text=spec.name, font=FONTS["small_bold"], text_color=COLORS["text_primary"], anchor="w"
            ).pack(side="left", fill="x", expand=True)

            ctk.CTkButton(
                row, text="✕", width=24, height=24, corner_radius=6, fg_color=COLORS["danger"], command=lambda i=idx: self._remove(i)
            ).pack(side="right", padx=2)
            ctk.CTkButton(
                row,
                text="↓",
                width=24,
                height=24,
                corner_radius=6,
                fg_color=COLORS["bg_card"],
                text_color=COLORS["text_primary"],
                command=lambda i=idx: self._move_down(i),
            ).pack(side="right", padx=2)
            ctk.CTkButton(
                row,
                text="↑",
                width=24,
                height=24,
                corner_radius=6,
                fg_color=COLORS["bg_card"],
                text_color=COLORS["text_primary"],
                command=lambda i=idx: self._move_up(i),
            ).pack(side="right", padx=2)

            meta_line = ctk.CTkFrame(card, fg_color="transparent")
            meta_line.pack(fill="x", padx=10, pady=(0, 8))
            ctk.CTkLabel(meta_line, text=spec.category, font=FONTS["caption_bold"], text_color=cat_col).pack(side="left")
            if step.params:
                p_txt = ", ".join(f"{k}={v}" for k, v in step.params.items())
                ctk.CTkLabel(
                    meta_line,
                    text=f"  •  {p_txt}",
                    font=FONTS["mono_small"],
                    text_color=COLORS["text_secondary"],
                    wraplength=220,
                    justify="left",
                ).pack(side="left", padx=4)

            if idx < len(steps) - 1:
                ctk.CTkLabel(self.steps_scroll, text="↓", font=FONTS["small_bold"], text_color=COLORS["text_muted"]).pack(
                    pady=0
                )

    def _remove(self, idx: int) -> None:
        self.app.pipeline.remove_step(idx)
        self.refresh_steps()

    def _move_up(self, idx: int) -> None:
        self.app.pipeline.move_up(idx)
        self.refresh_steps()

    def _move_down(self, idx: int) -> None:
        self.app.pipeline.move_down(idx)
        self.refresh_steps()

    def _clear_all(self) -> None:
        self.app.pipeline.clear()
        self.refresh_steps()

    def _run_pipeline(self) -> None:
        if not self.app.processor.has_image():
            messagebox.showinfo("Info", "Muat gambar terlebih dahulu di Workspace atau lewat Dashboard.")
            return
        if not self.app.pipeline.steps:
            messagebox.showinfo("Info", "Tambahkan minimal 1 langkah operasi ke pipeline.")
            return
        try:
            orig = self.app.processor.get_original()
            final_img, trace = self.app.pipeline.run(orig)
            self.viewer.set_images(orig, final_img, hint=f"Pipeline selesai ({len(trace)} langkah dijalankan).")
            if trace:
                last_res = trace[-1][1]
                self.app.processor.commit_result(last_res, "pipeline", {"steps": [t[0] for t in trace]})
                doc = self.app.processor.document
                if doc is not None:
                    snap = ExportManager.save_history_snapshot(final_img, f"pipeline_{len(trace)}_steps")
                    self.app.history.add_record(
                        doc.filename,
                        f"Pipeline ({len(trace)} steps)",
                        {"steps": [t[0] for t in trace]},
                        output_path=str(snap),
                        status="Success",
                    )
                self.app.refresh_dashboard_and_history()
        except Exception as exc:
            messagebox.showerror("Error Pipeline", str(exc))

    def _save_json(self) -> None:
        path = filedialog.asksaveasfilename(title="Simpan Pipeline JSON", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        out = self.app.pipeline.save_json(path)
        messagebox.showinfo("Berhasil", f"Pipeline disimpan:\n{out}")

    def _load_json(self) -> None:
        path = filedialog.askopenfilename(title="Muat Pipeline JSON", filetypes=[("JSON", "*.json")])
        if not path:
            return
        self.app.pipeline.load_json(path)
        self.refresh_steps()
        messagebox.showinfo("Berhasil", f"Pipeline dimuat ({len(self.app.pipeline.steps)} langkah).")
