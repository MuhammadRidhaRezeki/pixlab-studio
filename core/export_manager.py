from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages


class ExportManager:
    """Handles saving processed images, comparisons, histograms, history snapshots, and PDF reports."""

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

    @staticmethod
    def save_history_snapshot(
        image_rgb: np.ndarray,
        operation_name: str,
        app_dir: Optional[str | Path] = None,
        filename: Optional[str] = None,
    ) -> Path:
        root = Path(app_dir) if app_dir is not None else Path(__file__).resolve().parent.parent
        out_dir = root / "reports" / "history_images"
        out_dir.mkdir(parents=True, exist_ok=True)
        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", operation_name).strip("_").lower()[:40] or "image"
            filename = f"{stamp}_{slug}.png"
        return ExportManager.save_image(image_rgb, out_dir / filename)

    @staticmethod
    def resolve_record_image(rec: dict[str, Any], app_dir: Optional[str | Path] = None) -> Optional[Path]:
        root = Path(app_dir) if app_dir is not None else Path(__file__).resolve().parent.parent
        out_path = str(rec.get("output_path") or "").strip()
        if out_path:
            p = Path(out_path)
            if p.is_file() and p.suffix.lower() in ExportManager.IMAGE_EXTS:
                return p
        rec_id = rec.get("id")
        if rec_id is not None:
            sidecar = root / "reports" / "history_images" / f"rec_{rec_id}.png"
            if sidecar.is_file():
                return sidecar
        return None

    @staticmethod
    def save_image(image_rgb: np.ndarray, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.clip(image_rgb, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
        if out.suffix.lower() in (".jpg", ".jpeg") and pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        pil_img.save(str(out))
        return out

    @staticmethod
    def save_comparison(
        original_rgb: np.ndarray,
        processed_rgb: np.ndarray,
        path: str | Path,
        title_left: str = "Original",
        title_right: str = "Processed",
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fig = Figure(figsize=(10, 4.8), dpi=150)
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.imshow(original_rgb)
        ax1.set_title(title_left, fontsize=11, fontweight="bold")
        ax1.axis("off")

        ax2 = fig.add_subplot(1, 2, 2)
        ax2.imshow(processed_rgb)
        ax2.set_title(title_right, fontsize=11, fontweight="bold")
        ax2.axis("off")

        fig.tight_layout()
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        return out

    @staticmethod
    def export_histogram(image_rgb: np.ndarray, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        fig = Figure(figsize=(10, 4.2), dpi=150)

        ax1 = fig.add_subplot(1, 2, 1)
        hist_g = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        ax1.plot(hist_g, color="#38BDF8", linewidth=1.5)
        ax1.fill_between(range(256), hist_g, color="#38BDF8", alpha=0.25)
        ax1.set_title("Grayscale Histogram")
        ax1.set_xlabel("Intensity (0-255)")
        ax1.set_ylabel("Pixels")
        ax1.set_xlim(0, 255)
        ax1.grid(True, linestyle=":", alpha=0.5)

        ax2 = fig.add_subplot(1, 2, 2)
        for idx, (col, label) in enumerate([("red", "R"), ("green", "G"), ("blue", "B")]):
            h_c = cv2.calcHist([image_rgb], [idx], None, [256], [0, 256]).ravel()
            ax2.plot(h_c, color=col, linewidth=1.2, label=label)
        ax2.set_title("RGB Histogram")
        ax2.set_xlabel("Intensity (0-255)")
        ax2.set_ylabel("Pixels")
        ax2.set_xlim(0, 255)
        ax2.legend()
        ax2.grid(True, linestyle=":", alpha=0.5)

        fig.tight_layout()
        fig.savefig(str(out), dpi=150, bbox_inches="tight")
        return out

    @staticmethod
    def export_pdf_report(
        path: str | Path,
        image_name: str,
        operation_name: str,
        original_rgb: np.ndarray,
        processed_rgb: np.ndarray,
        params: dict[str, Any],
        metrics: Optional[dict[str, Any]] = None,
        formula: str = "",
        summary: str = "",
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with PdfPages(str(out)) as pdf:
            fig = Figure(figsize=(8.27, 11.69), dpi=150)  # A4 Portrait
            fig.suptitle("PIXLAB STUDIO — PROCESSING REPORT", fontsize=14, fontweight="bold", y=0.97)

            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            clean_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            info_lines = [
                f"Tanggal       : {now}",
                f"Gambar Input  : {image_name} ({original_rgb.shape[1]}x{original_rgb.shape[0]} px)",
                f"Operasi       : {operation_name}",
                f"Parameter     : {clean_params}",
            ]
            if formula:
                info_lines.append(f"Rumus         : {formula}")
            if summary:
                info_lines.append(f"Ringkasan     : {summary}")

            fig.text(0.06, 0.92, "\n".join(info_lines), va="top", fontsize=9, family="monospace")

            ax1 = fig.add_axes([0.06, 0.48, 0.41, 0.30])
            ax1.imshow(original_rgb)
            ax1.set_title("Original Image", fontsize=10, fontweight="bold")
            ax1.axis("off")

            ax2 = fig.add_axes([0.53, 0.48, 0.41, 0.30])
            ax2.imshow(processed_rgb)
            ax2.set_title(f"Processed: {operation_name}", fontsize=10, fontweight="bold")
            ax2.axis("off")

            gray_orig = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
            gray_proc = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2GRAY)

            ax3 = fig.add_axes([0.08, 0.22, 0.84, 0.20])
            h_orig = cv2.calcHist([gray_orig], [0], None, [256], [0, 256]).ravel()
            h_proc = cv2.calcHist([gray_proc], [0], None, [256], [0, 256]).ravel()
            ax3.plot(h_orig, color="#64748B", label="Original (Gray)", linewidth=1.2)
            ax3.plot(h_proc, color="#0284C7", label="Processed (Gray)", linewidth=1.4)
            ax3.set_title("Perbandingan Histogram Grayscale", fontsize=10)
            ax3.set_xlim(0, 255)
            ax3.grid(True, linestyle=":", alpha=0.5)
            ax3.legend(fontsize=8)

            metric_lines = ["Metrik Analisis:"]
            metric_lines.append(
                f"  Original  -> Mean: {gray_orig.mean():.2f}, Std: {gray_orig.std():.2f}, "
                f"Min: {gray_orig.min()}, Max: {gray_orig.max()}"
            )
            metric_lines.append(
                f"  Processed -> Mean: {gray_proc.mean():.2f}, Std: {gray_proc.std():.2f}, "
                f"Min: {gray_proc.min()}, Max: {gray_proc.max()}"
            )
            if metrics:
                for k, v in list(metrics.items())[:10]:
                    metric_lines.append(f"  {k}: {v}")

            fig.text(0.06, 0.16, "\n".join(metric_lines), va="top", fontsize=8.5, family="monospace")
            pdf.savefig(fig)

        return out

    @staticmethod
    def export_history_pdf(
        path: str | Path,
        records: list[dict[str, Any]],
        app_dir: Optional[str | Path] = None,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        root = Path(app_dir) if app_dir is not None else Path(__file__).resolve().parent.parent

        with PdfPages(str(out)) as pdf:
            if not records:
                fig = Figure(figsize=(8.27, 11.69), dpi=150)
                fig.suptitle("PIXLAB STUDIO — OPERATION HISTORY REPORT", fontsize=14, fontweight="bold", y=0.95)
                fig.text(0.5, 0.5, "Belum ada riwayat pemrosesan citra.", ha="center", va="center", fontsize=11)
                pdf.savefig(fig)
                return out

            per_page = 3
            total_pages = int(np.ceil(len(records) / per_page))
            for page_idx in range(total_pages):
                chunk = records[page_idx * per_page : (page_idx + 1) * per_page]
                fig = Figure(figsize=(8.27, 11.69), dpi=150)
                fig.suptitle(
                    f"PIXLAB STUDIO — HISTORY REPORT (Hal {page_idx + 1}/{total_pages})",
                    fontsize=13,
                    fontweight="bold",
                    y=0.97,
                )

                for slot, rec in enumerate(chunk):
                    top_y = 0.90 - slot * 0.30
                    meta_lines = [
                        f"#{rec.get('id', '-')}  {rec.get('operation', '-')}",
                        f"Tanggal : {rec.get('processed_at', '-')}   |   Status: {rec.get('status', '-')}",
                        f"Gambar  : {rec.get('image_name', '-')}",
                        f"Param   : {str(rec.get('parameters', ''))[:78]}",
                    ]
                    if rec.get("output_path"):
                        meta_lines.append(f"Output  : {str(rec.get('output_path'))[:78]}")

                    fig.text(
                        0.06,
                        top_y,
                        "\n".join(meta_lines),
                        va="top",
                        fontsize=8.5,
                        family="monospace",
                    )

                    ax = fig.add_axes([0.64, top_y - 0.22, 0.30, 0.22])
                    img_path = ExportManager.resolve_record_image(rec, app_dir=root)
                    if img_path is not None:
                        try:
                            with Image.open(img_path) as pil_img:
                                arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
                            ax.imshow(arr)
                        except Exception:
                            ax.text(0.5, 0.5, "Gagal muat\ngambar", ha="center", va="center", fontsize=8)
                    else:
                        ax.text(0.5, 0.5, "Tidak ada\npreview", ha="center", va="center", fontsize=8, color="#64748B")
                    ax.axis("off")

                pdf.savefig(fig)

        return out
