from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any
import customtkinter as ctk

from algorithms import register_all_algorithms
from core.history_manager import HistoryManager
from core.image_loader import load_image
from core.image_processor import ImageProcessor
from core.pipeline_manager import PipelineManager
from core.registry import registry
from ui.pages.all_operations_page import AllOperationsPage
from ui.pages.analysis_page import AnalysisPage
from ui.pages.dashboard import DashboardPage
from ui.pages.history_page import HistoryPage
from ui.pages.pipeline_page import PipelinePage
from ui.pages.settings_about_page import AboutPage, SettingsPage
from ui.pages.workspace_page import WorkspacePage
from ui.sidebar import Sidebar
from ui.theme import COLORS, FONTS


class ImageProcessingLabApp(ctk.CTk):
    """Main desktop application window for PixLab Studio."""

    def __init__(self) -> None:
        super().__init__()
        register_all_algorithms()

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.title("PixLab Studio — Digital Image Processing Toolkit")
        self.geometry("1380x840")
        self.minsize(1120, 700)
        self.configure(fg_color=COLORS["bg_app"])

        app_dir = Path(__file__).resolve().parent.parent
        self.processor = ImageProcessor()
        self.pipeline = PipelineManager()
        self.history = HistoryManager(app_dir / "database" / "history.db")

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = Sidebar(self, on_navigate=self.navigate, on_theme_toggle=self.apply_theme)
        self.sidebar.grid(row=0, column=0, rowspan=2, sticky="nsew")

        self.content = ctk.CTkFrame(self, fg_color=COLORS["bg_app"], corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.pages: dict[str, Any] = {
            "dashboard": DashboardPage(self.content, self),
            "all_operations": AllOperationsPage(self.content, self),
            "workspace": WorkspacePage(self.content, self),
            "analysis": AnalysisPage(self.content, self),
            "pipeline": PipelinePage(self.content, self),
            "history": HistoryPage(self.content, self),
            "settings": SettingsPage(self.content, self),
            "about": AboutPage(self.content, self),
        }

        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

        # Global bottom status strip
        self.status_bar = ctk.CTkFrame(
            self,
            height=26,
            fg_color=COLORS["bg_sidebar"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=0,
        )
        self.status_bar.grid(row=1, column=1, sticky="ew")
        self.status_bar.grid_propagate(False)

        self.status_left = ctk.CTkLabel(
            self.status_bar,
            text=f"PixLab Studio  •  {len(registry.all())} operasi siap",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"],
        )
        self.status_left.pack(side="left", padx=14)

        self.status_right = ctk.CTkLabel(
            self.status_bar,
            text="Ctrl+O Buka  •  Ctrl+Z Undo  •  Ctrl+Y Redo  •  Ctrl+S Simpan",
            font=FONTS["mono_small"],
            text_color=COLORS["text_muted"],
        )
        self.status_right.pack(side="right", padx=14)

        # Global keyboard shortcuts
        self.bind_all("<Control-o>", lambda _e: self.open_image_dialog())
        self.bind_all("<Control-z>", lambda _e: self.pages["workspace"]._do_undo())
        self.bind_all("<Control-y>", lambda _e: self.pages["workspace"]._do_redo())
        self.bind_all("<Control-s>", lambda _e: self.pages["workspace"]._save_image())

        self.navigate("dashboard")

    def apply_theme(self, mode: str) -> None:
        ctk.set_appearance_mode(mode)
        self.sidebar.refresh_theme(mode)
        if hasattr(self.pages["settings"], "theme_seg"):
            self.pages["settings"].theme_seg.set(mode)
        self.pages["workspace"].viewer.refresh()
        self.pages["pipeline"].viewer.refresh()
        self.pages["analysis"].refresh()

    def navigate(self, key: str) -> None:
        self.sidebar.set_active(key)
        if key.startswith("category_"):
            idx = int(key.split("_")[1])
            cats = registry.categories()
            if 0 <= idx < len(cats):
                ops_page = self.pages["all_operations"]
                ops_page.cat_var.set(cats[idx])
                ops_page.refresh_list()
                ops_page.tkraise()
            return

        if key == "all_operations":
            ops_page = self.pages["all_operations"]
            ops_page.cat_var.set("Semua Kategori")
            ops_page.refresh_list()
            ops_page.tkraise()
            return

        page = self.pages.get(key)
        if page is None:
            return
        if key == "dashboard":
            page.refresh()
        elif key == "workspace":
            page.refresh_from_processor()
        elif key == "analysis":
            page.refresh()
        elif key == "history":
            page.refresh()
        elif key == "pipeline":
            page.refresh_steps()
        page.tkraise()

    def open_image_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Pilih Gambar / File DICOM",
            filetypes=[
                ("All Supported Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp;*.dcm"),
                ("DICOM Medical", "*.dcm"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self.load_image_file(path)
            self.navigate("workspace")

    def load_image_file(self, path_str: str) -> bool:
        try:
            doc = load_image(path_str)
            self.processor.set_document(doc)
            self.pages["workspace"].refresh_from_processor()
            self.pages["dashboard"].refresh()
            self.status_left.configure(
                text=f"Aktif: {doc.filename} ({doc.width}×{doc.height} px, {doc.image_format})"
            )
            return True
        except Exception as exc:
            messagebox.showerror("Gagal Memuat Gambar", str(exc))
            return False

    def open_algorithm_in_workspace(self, algo_id: str, load_sample_if_empty: bool = True) -> None:
        spec = registry.get(algo_id)
        if spec is None:
            return
        if load_sample_if_empty and not self.processor.has_image() and spec.default_sample:
            self.load_image_file(spec.default_sample)
        self.pages["workspace"].select_algorithm(algo_id, run_preview=True)
        self.navigate("workspace")

    def add_algorithm_to_pipeline(self, algo_id: str) -> None:
        self.pipeline.add_step(algo_id)
        self.pages["pipeline"].refresh_steps()
        self.navigate("pipeline")

    def refresh_dashboard_and_history(self) -> None:
        self.pages["dashboard"].refresh()
        self.pages["history"].refresh()
