from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any
import customtkinter as ctk

from core.registry import registry
from ui.image_viewer import ImageViewer
from ui.theme import COLORS, FONTS
from ui.widgets import SectionHeader


class PipelinePage(ctk.CTkFrame):
    """Multi-step Image Processing Pipeline Builder with JSON Save/Load."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app

        SectionHeader(
            self,
            "Image Processing Pipeline",
            "Gabungkan beberapa operasi secara berurutan, atur urutan eksekusi, simpan atau muat pipeline JSON.",
        ).pack(fill="x", padx=20, pady=(16, 10))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        body.grid_columnconfigure(0, weight=4, minsize=350)
        body.grid_columnconfigure(1, weight=6)
        body.grid_rowconfigure(0, weight=1)

        # Left panel: Step Builder
        left = ctk.CTkFrame(body, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        add_bar = ctk.CTkFrame(left, fg_color="transparent")
        add_bar.pack(fill="x", padx=12, pady=(12, 6))

        all_algos = registry.all()
        self._label_to_id = {f"{s.name}  [{s.category}]": s.id for s in all_algos}
        labels = list(self._label_to_id.keys())
        self.algo_var = ctk.StringVar(value=labels[0] if labels else "")
        ctk.CTkOptionMenu(add_bar, values=labels, variable=self.algo_var, font=FONTS["small"]).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        ctk.CTkButton(add_bar, text="+ Add", width=70, fg_color=COLORS["accent"], command=self._add_selected).pack(side="right")

        self.steps_scroll = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.steps_scroll.pack(fill="both", expand=True, padx=8, pady=4)

        action_bar = ctk.CTkFrame(left, fg_color="transparent")
        action_bar.pack(fill="x", padx=12, pady=(6, 12))
        ctk.CTkButton(action_bar, text="Jalankan Pipeline", fg_color=COLORS["teal"], hover_color=COLORS["teal_hover"], command=self._run_pipeline).pack(
            fill="x", pady=(0, 6)
        )

        io_row = ctk.CTkFrame(action_bar, fg_color="transparent")
        io_row.pack(fill="x")
        ctk.CTkButton(io_row, text="Save JSON", width=90, fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"], command=self._save_json).pack(
            side="left", padx=(0, 4), expand=True, fill="x"
        )
        ctk.CTkButton(io_row, text="Load JSON", width=90, fg_color=COLORS["bg_surface"], text_color=COLORS["text_primary"], command=self._load_json).pack(
            side="left", padx=4, expand=True, fill="x"
        )
        ctk.CTkButton(io_row, text="Clear", width=70, fg_color=COLORS["danger"], hover_color=COLORS["danger_hover"], command=self._clear_all).pack(
            side="left", padx=(4, 0)
        )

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
        if not steps:
            ctk.CTkLabel(
                self.steps_scroll,
                text="Pipeline masih kosong.\nTambahkan operasi di atas (misal: Brightness -> Canny -> Binary Dilation).",
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                justify="left",
                wraplength=300,
            ).pack(anchor="w", padx=8, pady=14)
            return

        for idx, step in enumerate(steps):
            spec = registry.get(step.algo_id)
            if spec is None:
                continue
            card = ctk.CTkFrame(self.steps_scroll, fg_color=COLORS["bg_surface"], corner_radius=8)
            card.pack(fill="x", padx=4, pady=4)

            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=8)
            ctk.CTkLabel(row, text=f"{idx + 1}. {spec.name}", font=FONTS["small"], text_color=COLORS["text_primary"]).pack(side="left")

            ctk.CTkButton(row, text="✕", width=26, height=24, fg_color=COLORS["danger"], command=lambda i=idx: self._remove(i)).pack(side="right", padx=2)
            ctk.CTkButton(row, text="↓", width=26, height=24, fg_color=COLORS["bg_card"], text_color=COLORS["text_primary"], command=lambda i=idx: self._move_down(i)).pack(
                side="right", padx=2
            )
            ctk.CTkButton(row, text="↑", width=26, height=24, fg_color=COLORS["bg_card"], text_color=COLORS["text_primary"], command=lambda i=idx: self._move_up(i)).pack(
                side="right", padx=2
            )

            if step.params:
                p_txt = ", ".join(f"{k}={v}" for k, v in step.params.items())
                ctk.CTkLabel(card, text=p_txt, font=FONTS["mono"], text_color=COLORS["text_secondary"], wraplength=300, justify="left").pack(
                    anchor="w", padx=10, pady=(0, 8)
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
                    self.app.history.add_record(
                        doc.filename,
                        f"Pipeline ({len(trace)} steps)",
                        {"steps": [t[0] for t in trace]},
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
