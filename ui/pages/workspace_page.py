from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Any, Optional
import customtkinter as ctk

from core.export_manager import ExportManager
from core.image_loader import list_available_samples
from core.models import ProcessResult
from core.registry import registry
from ui.image_viewer import ImageViewer
from ui.learning_mode import LearningModePanel
from ui.parameter_panel import ParameterPanel
from ui.theme import COLORS, FONTS
from ui.widgets import MetricsBox


class WorkspacePage(ctk.CTkFrame):
    """Main studio image processing workspace with grouped ribbon, Live Preview, Category Filter, and Learning Mode."""

    def __init__(self, master: Any, app: Any, **kwargs: Any) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app
        self._selected_algo_id: Optional[str] = None
        self._preview_result: Optional[ProcessResult] = None
        self._samples = list_available_samples()

        # Top studio action ribbon
        toolbar = ctk.CTkFrame(
            self, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        toolbar.pack(fill="x", padx=16, pady=(12, 8))

        # Group 1: Source
        ctk.CTkButton(
            toolbar,
            text="Open Image",
            width=102,
            height=32,
            corner_radius=8,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["small_bold"],
            command=self.app.open_image_dialog,
        ).pack(side="left", padx=(10, 4), pady=8)

        sample_labels = [s[0] for s in self._samples] or ["Tidak ada sample"]
        self.sample_var = ctk.StringVar(value=sample_labels[0])
        ctk.CTkOptionMenu(
            toolbar,
            values=sample_labels,
            variable=self.sample_var,
            width=205,
            height=32,
            fg_color=COLORS["bg_surface"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text_primary"],
            font=FONTS["small"],
            command=self._on_pick_sample,
        ).pack(side="left", padx=4, pady=8)

        ctk.CTkFrame(toolbar, width=1, height=22, fg_color=COLORS["border"]).pack(side="left", padx=8, pady=8)

        # Group 2: Edit History
        for label, cmd in [("Undo", self._do_undo), ("Redo", self._do_redo), ("Reset", self._do_reset)]:
            ctk.CTkButton(
                toolbar,
                text=label,
                width=58,
                height=32,
                corner_radius=8,
                fg_color=COLORS["bg_surface"],
                hover_color=COLORS["bg_surface_alt"],
                text_color=COLORS["text_primary"],
                font=FONTS["small_bold"],
                command=cmd,
            ).pack(side="left", padx=2, pady=8)

        # Group 3: Export Actions (right-aligned)
        ctk.CTkButton(
            toolbar,
            text="Export PDF",
            width=92,
            height=32,
            corner_radius=8,
            fg_color=COLORS["teal"],
            hover_color=COLORS["teal_hover"],
            font=FONTS["small_bold"],
            command=self._export_pdf,
        ).pack(side="right", padx=(4, 10), pady=8)

        ctk.CTkButton(
            toolbar,
            text="Save Compare",
            width=102,
            height=32,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self._save_comparison,
        ).pack(side="right", padx=3, pady=8)

        ctk.CTkButton(
            toolbar,
            text="Save Image",
            width=95,
            height=32,
            corner_radius=8,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["small_bold"],
            command=self._save_image,
        ).pack(side="right", padx=3, pady=8)

        # Main split layout: Left Viewport (wide) + Right Inspector Panel
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        body.grid_columnconfigure(0, weight=7)
        body.grid_columnconfigure(1, weight=3, minsize=356)
        body.grid_rowconfigure(0, weight=1)

        # Left column: Viewport + Image Info strip
        left_col = ctk.CTkFrame(body, fg_color="transparent")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        self.viewer = ImageViewer(left_col, on_seed_click=self._on_canvas_seed_click)
        self.viewer.grid(row=0, column=0, sticky="nsew")

        self.info_bar = ctk.CTkLabel(
            left_col,
            text="Info Citra: Belum ada gambar dimuat. Tekan Ctrl+O atau pilih sample di atas.",
            font=FONTS["mono_small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["bg_card"],
            corner_radius=8,
            padx=12,
            pady=6,
            anchor="w",
        )
        self.info_bar.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        # Right column: 2-tier Operation Picker + Inspector Tabs
        right_col = ctk.CTkFrame(body, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew")

        algo_bar = ctk.CTkFrame(
            right_col, fg_color=COLORS["bg_card"], border_width=1, border_color=COLORS["border"], corner_radius=12
        )
        algo_bar.pack(fill="x", pady=(0, 8))

        pick_hdr = ctk.CTkFrame(algo_bar, fg_color="transparent")
        pick_hdr.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkLabel(pick_hdr, text="OPERASI AKTIF", font=FONTS["caption_bold"], text_color=COLORS["text_muted"]).pack(
            side="left"
        )
        ctk.CTkButton(
            pick_hdr,
            text="›",
            width=24,
            height=22,
            corner_radius=6,
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=lambda: self._step_algorithm(1),
        ).pack(side="right", padx=(2, 0))
        ctk.CTkButton(
            pick_hdr,
            text="‹",
            width=24,
            height=22,
            corner_radius=6,
            fg_color=COLORS["bg_surface"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=lambda: self._step_algorithm(-1),
        ).pack(side="right", padx=2)

        # Category filter inside workspace for fast scanning
        cats = ["Semua Kategori"] + registry.categories()
        self.cat_filter_var = ctk.StringVar(value="Semua Kategori")
        ctk.CTkOptionMenu(
            algo_bar,
            values=cats,
            variable=self.cat_filter_var,
            height=28,
            fg_color=COLORS["bg_surface"],
            button_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_secondary"],
            font=FONTS["caption_bold"],
            command=self._on_filter_category,
        ).pack(fill="x", padx=12, pady=(0, 6))

        all_algos = registry.all()
        self._label_to_id = {f"{s.name}  [{s.category}]": s.id for s in all_algos}
        self._id_to_label = {s.id: f"{s.name}  [{s.category}]" for s in all_algos}
        algo_labels = list(self._label_to_id.keys())

        self.algo_var = ctk.StringVar(value=algo_labels[0] if algo_labels else "")
        self.algo_menu = ctk.CTkOptionMenu(
            algo_bar,
            values=algo_labels,
            variable=self.algo_var,
            height=32,
            fg_color=COLORS["bg_surface"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self._on_select_algo_label,
        )
        self.algo_menu.pack(fill="x", padx=12, pady=(0, 10))

        self.tabs = ctk.CTkTabview(
            right_col,
            fg_color="transparent",
            segmented_button_fg_color=COLORS["bg_card"],
            segmented_button_selected_color=COLORS["accent"],
            segmented_button_selected_hover_color=COLORS["accent_hover"],
            segmented_button_unselected_color=COLORS["bg_card"],
        )
        self.tabs.pack(fill="both", expand=True)
        tab_param = self.tabs.add("Parameters")
        tab_learn = self.tabs.add("Learning Mode")

        self.param_panel = ParameterPanel(tab_param, on_change=self._run_live_preview, on_apply=self._apply_and_commit)
        self.param_panel.pack(fill="both", expand=True, pady=(0, 8))

        self.metrics_box = MetricsBox(tab_param, title="Output & Metrik Algoritma")
        self.metrics_box.pack(fill="x")

        self.learning_panel = LearningModePanel(tab_learn)
        self.learning_panel.pack(fill="both", expand=True)

        if all_algos:
            self.select_algorithm(all_algos[0].id, run_preview=False)

    def _on_filter_category(self, cat: str) -> None:
        algos = registry.all() if cat == "Semua Kategori" else registry.by_category(cat)
        if not algos:
            return
        labels = [self._id_to_label[s.id] for s in algos if s.id in self._id_to_label]
        self.algo_menu.configure(values=labels)
        if self._selected_algo_id not in [s.id for s in algos]:
            self.select_algorithm(algos[0].id, run_preview=self.app.processor.has_image())

    def _step_algorithm(self, delta: int) -> None:
        cat = self.cat_filter_var.get()
        algos = registry.all() if cat == "Semua Kategori" else registry.by_category(cat)
        if not algos:
            return
        ids = [s.id for s in algos]
        idx = ids.index(self._selected_algo_id) if self._selected_algo_id in ids else 0
        next_id = ids[(idx + delta) % len(ids)]
        self.select_algorithm(next_id, run_preview=self.app.processor.has_image())

    def _on_pick_sample(self, label: str) -> None:
        for lbl, path in self._samples:
            if lbl == label:
                self.app.load_image_file(str(path))
                break

    def _on_select_algo_label(self, label: str) -> None:
        aid = self._label_to_id.get(label)
        if aid:
            self.select_algorithm(aid, run_preview=True)

    def select_algorithm(self, algo_id: str, run_preview: bool = True) -> None:
        spec = registry.get(algo_id)
        if spec is None:
            return
        self._selected_algo_id = algo_id
        if algo_id in self._id_to_label:
            self.algo_var.set(self._id_to_label[algo_id])
        self.param_panel.load_algorithm(spec)
        self.learning_panel.show_algorithm(spec)

        if spec.supports_seed_click:
            self.viewer.set_hint("Tips Region Growing: Klik langsung pada area gambar untuk memilih titik Seed (x, y).")
        else:
            self.viewer.set_hint(f"Aktif: {spec.name}  [{spec.category}]")

        if run_preview and self.app.processor.has_image():
            self._run_live_preview(self.param_panel.get_params())

    def refresh_from_processor(self) -> None:
        doc = self.app.processor.document
        if doc is None:
            self.viewer.set_images(None, None)
            self.info_bar.configure(text="Info Citra: Belum ada gambar dimuat. Tekan Ctrl+O atau pilih sample di atas.")
            return

        self.viewer.set_images(doc.original, self.app.processor.current_image)
        self.info_bar.configure(
            text=(
                f"{doc.filename}  •  {doc.width}×{doc.height} px  •  "
                f"Ch: {doc.channels} ({doc.color_mode})  •  {doc.image_format}  •  {doc.file_size_str}"
            )
        )
        if self._selected_algo_id and self.app.processor.last_result is not None:
            res = self.app.processor.last_result
            self.metrics_box.set_metrics(res.summary, res.metrics)

    def _on_canvas_seed_click(self, x: int, y: int) -> None:
        if not self._selected_algo_id:
            return
        spec = registry.get(self._selected_algo_id)
        if spec is None or not spec.supports_seed_click:
            return
        self.param_panel.set_param_value("seed_x", x)
        self.param_panel.set_param_value("seed_y", y)

    def _run_live_preview(self, params: dict[str, Any]) -> None:
        if not self._selected_algo_id or not self.app.processor.has_image():
            return
        self.viewer.set_hint("Memproses citra...", busy=True)

        def _dispatch(fn) -> None:
            try:
                if self.winfo_exists():
                    self.after(0, fn)
            except Exception:
                pass

        def on_ok(res: ProcessResult) -> None:
            _dispatch(lambda: self._display_preview(res))

        def on_err(exc: Exception) -> None:
            _dispatch(lambda: self.viewer.set_hint(f"Error: {exc}", busy=False))

        self.app.processor.run_async(self._selected_algo_id, params, on_ok, on_err)

    def _display_preview(self, res: ProcessResult) -> None:
        self._preview_result = res
        doc = self.app.processor.document
        if doc is not None:
            self.viewer.set_images(doc.original, res.image, hint=res.summary)
        self.metrics_box.set_metrics(res.summary, res.metrics)

    def _apply_and_commit(self, params: dict[str, Any]) -> None:
        if not self._selected_algo_id or not self.app.processor.has_image():
            messagebox.showinfo("Info", "Muat gambar terlebih dahulu sebelum menerapkan operasi.")
            return
        try:
            res = self.app.processor.run_sync(self._selected_algo_id, params)
            self.app.processor.commit_result(res, self._selected_algo_id, params)
            self._preview_result = res
            spec = registry.get(self._selected_algo_id)
            op_name = spec.name if spec else self._selected_algo_id
            doc = self.app.processor.document
            if doc is not None:
                snap = ExportManager.save_history_snapshot(res.image, op_name)
                self.app.history.add_record(doc.filename, op_name, params, output_path=str(snap), status="Success")
            self.refresh_from_processor()
            self.viewer.set_hint(f"Diterapkan & disimpan ke History: {op_name}")
            self.app.refresh_dashboard_and_history()
        except Exception as exc:
            messagebox.showerror("Error Pemrosesan", str(exc))

    def _do_undo(self) -> None:
        if self.app.processor.undo() is not None:
            self.refresh_from_processor()

    def _do_redo(self) -> None:
        if self.app.processor.redo() is not None:
            self.refresh_from_processor()

    def _do_reset(self) -> None:
        if self.app.processor.reset_to_original() is not None:
            self._preview_result = None
            self.refresh_from_processor()

    def _active_processed_image(self):
        if self._preview_result is not None:
            return self._preview_result.image
        return self.app.processor.current_image

    def _save_image(self) -> None:
        img = self._active_processed_image()
        if img is None:
            messagebox.showinfo("Info", "Belum ada citra untuk disimpan.")
            return
        path = filedialog.asksaveasfilename(
            title="Simpan Citra Hasil",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg;*.jpeg"), ("BMP", "*.bmp"), ("TIFF", "*.tif;*.tiff")],
        )
        if not path:
            return
        out = ExportManager.save_image(img, path)
        if self.app.processor.document is not None:
            spec = registry.get(self._selected_algo_id or "")
            op_name = spec.name if spec else "Export Image"
            self.app.history.add_record(
                self.app.processor.document.filename, f"Save: {op_name}", self.param_panel.get_params(), str(out), "Exported"
            )
            self.app.refresh_dashboard_and_history()
        messagebox.showinfo("Berhasil", f"Gambar berhasil disimpan:\n{out}")

    def _save_comparison(self) -> None:
        doc = self.app.processor.document
        proc = self._active_processed_image()
        if doc is None or proc is None:
            messagebox.showinfo("Info", "Belum ada gambar untuk dibandingkan.")
            return
        path = filedialog.asksaveasfilename(
            title="Simpan Gambar Perbandingan", defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if not path:
            return
        spec = registry.get(self._selected_algo_id or "")
        op_name = spec.name if spec else "Processed"
        out = ExportManager.save_comparison(doc.original, proc, path, "Original", op_name)
        self.app.history.add_record(
            doc.filename, f"Compare: {op_name}", self.param_panel.get_params(), str(out), "Exported"
        )
        self.app.refresh_dashboard_and_history()
        messagebox.showinfo("Berhasil", f"Perbandingan berhasil disimpan:\n{out}")

    def _export_pdf(self) -> None:
        doc = self.app.processor.document
        proc = self._active_processed_image()
        if doc is None or proc is None:
            messagebox.showinfo("Info", "Belum ada hasil pemrosesan untuk laporan PDF.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Processing Report PDF", defaultextension=".pdf", filetypes=[("PDF Document", "*.pdf")]
        )
        if not path:
            return
        spec = registry.get(self._selected_algo_id or "")
        op_name = spec.name if spec else "Image Processing"
        formula = spec.learning.rumus if (spec and spec.learning) else ""
        metrics = self._preview_result.metrics if self._preview_result else {}
        summary = self._preview_result.summary if self._preview_result else ""
        out = ExportManager.export_pdf_report(
            path,
            image_name=doc.filename,
            operation_name=op_name,
            original_rgb=doc.original,
            processed_rgb=proc,
            params=self.param_panel.get_params(),
            metrics=metrics,
            formula=formula,
            summary=summary,
        )
        rid = self.app.history.add_record(
            doc.filename, f"PDF: {op_name}", self.param_panel.get_params(), str(out), "Exported"
        )
        ExportManager.save_history_snapshot(proc, op_name, filename=f"rec_{rid}.png")
        self.app.refresh_dashboard_and_history()
        messagebox.showinfo("Berhasil", f"Laporan PDF berhasil dibuat:\n{out}")
