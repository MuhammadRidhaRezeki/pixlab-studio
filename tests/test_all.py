from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import register_all_algorithms
from core.export_manager import ExportManager
from core.history_manager import HistoryManager
from core.image_loader import load_image
from core.image_processor import ImageProcessor
from core.pipeline_manager import PipelineManager
from core.registry import registry


class TestImageProcessingLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_all_algorithms()
        cls.sample_doc = load_image("assets/images.jpg")

    def test_category_operation_counts(self) -> None:
        expected = {
            "Image Fundamentals": 1,
            "Spatial Filtering": 4,
            "Geometric Transformation": 6,
            "Edge Detection": 1,
            "Morphology": 12,
            "Point Processing": 4,
            "Frequency Domain (FFT)": 2,
            "Segmentation": 6,
            "Object Detection & Region Analysis": 2,
        }
        self.assertEqual(len(registry.categories()), 9)
        for cat, count in expected.items():
            self.assertEqual(len(registry.by_category(cat)), count, f"Jumlah operasi kategori {cat} tidak sesuai")

    def test_dicom_loader(self) -> None:
        doc = load_image("ct-lung-screening-nlst-instance.dcm")
        self.assertEqual(doc.original.dtype, np.uint8)
        self.assertEqual(doc.original.ndim, 3)
        self.assertIn("Modality", doc.dicom_metadata)

    def test_all_registered_algorithms_execute_cleanly(self) -> None:
        self.assertEqual(len(registry.all()), 38)
        self.assertEqual(len(registry.categories()), 9)
        proc = ImageProcessor()
        proc.set_document(self.sample_doc)
        orig_snapshot = self.sample_doc.original.copy()

        for spec in registry.all():
            with self.subTest(algo=spec.id):
                res = proc.run_sync(spec.id, spec.default_params())
                self.assertIsNotNone(res.image)
                self.assertEqual(res.image.dtype, np.uint8)
                self.assertEqual(res.image.ndim, 3)
                self.assertEqual(res.image.shape[2], 3)
                # Pastikan original tidak pernah termodifikasi
                self.assertTrue(np.array_equal(self.sample_doc.original, orig_snapshot))

    def test_figure_4_9a_detects_18_characters(self) -> None:
        doc = load_image("assets/Figure4.9a.png")
        proc = ImageProcessor()
        proc.set_document(doc)
        res = proc.run_sync("p14_char_separation", {"connectivity": "2", "save_files": False})
        self.assertEqual(res.metrics["Karakter Terdeteksi"], 18)

    def test_pipeline_execution_and_json_roundtrip(self) -> None:
        pm = PipelineManager()
        pm.add_step("p7_brightness", {"delta": 20})
        pm.add_step("ch4_median_filter", {"kernel_size": 5})
        pm.add_step("p11_binary_dilation", {"threshold": 100, "kernel_size": 3, "iterations": 1})

        final_img, trace = pm.run(self.sample_doc.original)
        self.assertEqual(len(trace), 3)
        self.assertEqual(final_img.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "pipe.json"
            pm.save_json(jpath)
            pm2 = PipelineManager()
            pm2.load_json(jpath)
            self.assertEqual(len(pm2.steps), 3)
            self.assertEqual(pm2.steps[0].algo_id, "p7_brightness")

    def test_history_sqlite_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hm = HistoryManager(tmp_dir / "test_history.db")
            rid = hm.add_record("images.jpg", "Otsu's Thresholding", {"invert": False}, status="Success")
            self.assertGreater(rid, 0)
            self.assertEqual(hm.count(), 1)
            self.assertEqual(len(hm.search("Otsu")), 1)

            csv_p = hm.export_csv(tmp_dir / "hist.csv")
            json_p = hm.export_json(tmp_dir / "hist.json")
            self.assertTrue(csv_p.is_file())
            self.assertTrue(json_p.is_file())

            # Test ExportManager formats & PDF report
            img = self.sample_doc.original
            for ext in ("png", "jpg", "bmp", "tiff"):
                p = ExportManager.save_image(img, tmp_dir / f"out.{ext}")
                self.assertTrue(p.is_file())

            cmp_p = ExportManager.save_comparison(img, img, tmp_dir / "cmp.png")
            hist_p = ExportManager.export_histogram(img, tmp_dir / "hist.png")
            pdf_p = ExportManager.export_pdf_report(
                tmp_dir / "report.pdf", "images.jpg", "Otsu", img, img, {"invert": False}, {"T": 128}, "sigma_B^2"
            )
            snap_p = ExportManager.save_history_snapshot(img, "Otsu's Thresholding", app_dir=tmp_dir)
            self.assertTrue(snap_p.is_file())
            hm.add_record("images.jpg", "Otsu's Thresholding", {"invert": False}, output_path=str(snap_p), status="Success")
            resolved_p = ExportManager.resolve_record_image(hm.get_all()[0], app_dir=tmp_dir)
            self.assertEqual(resolved_p, snap_p)
            hist_pdf_p = ExportManager.export_history_pdf(tmp_dir / "history_report.pdf", hm.get_all(), app_dir=tmp_dir)
            self.assertTrue(cmp_p.is_file())
            self.assertTrue(hist_p.is_file())
            self.assertTrue(pdf_p.is_file())
            self.assertTrue(hist_pdf_p.is_file())


if __name__ == "__main__":
    unittest.main()
