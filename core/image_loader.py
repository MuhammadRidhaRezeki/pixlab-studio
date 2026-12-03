from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image

from core.models import ImageDocument

APP_DIR = Path(__file__).resolve().parent.parent
PRAKTIKUM_DIR = APP_DIR.parent
COURSE_DIR = PRAKTIKUM_DIR.parent


def resolve_sample_path(relative_or_abs: str) -> Optional[Path]:
    """Resolve sample image path, prioritizing IMAGE_PROCESSING_LAB/samples first."""
    clean = relative_or_abs.strip().strip('"').strip("'")
    if not clean:
        return None
    p = Path(clean)
    candidates = [
        p,
        APP_DIR / "samples" / p.name,
        APP_DIR / p,
        PRAKTIKUM_DIR / p,
        PRAKTIKUM_DIR / "assets" / p.name,
        PRAKTIKUM_DIR / "pertemuan12" / "assets" / p.name,
        PRAKTIKUM_DIR / "pertemuan7" / p.name,
        PRAKTIKUM_DIR / "pertemuan11" / p.name,
        PRAKTIKUM_DIR / "pertemuan2" / p.name,
        COURSE_DIR / "Teori" / p.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def list_available_samples() -> list[tuple[str, Path]]:
    """Return labeled sample images stored inside IMAGE_PROCESSING_LAB/samples."""
    sample_specs = [
        ("Figure 4.9(a) - Karakter", "Figure4.9a.png"),
        ("Images - Rakun", "images.jpg"),
        ("Images2 - Kipas", "images2.jpg"),
        ("DICOM CT Scan (.dcm)", "ct-lung-screening-nlst-instance.dcm"),
        ("Point Processing Sample", "image.png"),
        ("Otak MRI", "otak.png"),
        ("Kartun Binary Morphology", "kartun.png"),
        ("Abstract Binary Morphology", "abstract.png"),
        ("Labeling Objects", "labeling.png"),
        ("Hough Line", "houghline.png"),
        ("Hough Circle", "houghcircle.png"),
        ("Koin Multi-Ukuran", "koin.png"),
        ("Text Binary Characters", "text.png"),
    ]
    found: list[tuple[str, Path]] = []
    for label, rel in sample_specs:
        resolved = resolve_sample_path(rel)
        if resolved is not None:
            found.append((label, resolved))
    return found


def load_image(path_str: str) -> ImageDocument:
    """Load standard image or DICOM (.dcm) into an immutable RGB uint8 ImageDocument."""
    resolved = resolve_sample_path(path_str)
    if resolved is None:
        raise FileNotFoundError(f"File citra tidak ditemukan: {path_str}")

    file_size = resolved.stat().st_size
    ext = resolved.suffix.lower()

    if ext == ".dcm":
        import pydicom

        ds = pydicom.dcmread(str(resolved))
        arr = ds.pixel_array.astype(np.float64)
        min_v, max_v = float(arr.min()), float(arr.max())
        if max_v > min_v:
            norm = ((arr - min_v) / (max_v - min_v) * 255.0).astype(np.uint8)
        else:
            norm = np.zeros(arr.shape, dtype=np.uint8)

        if norm.ndim == 2:
            rgb = np.stack([norm, norm, norm], axis=-1)
            channels = 1
            color_mode = "DICOM Grayscale"
        else:
            rgb = norm[:, :, :3]
            channels = rgb.shape[2]
            color_mode = "DICOM RGB"

        meta = {
            "PatientName": str(getattr(ds, "PatientName", "Tidak ada")),
            "PatientID": str(getattr(ds, "PatientID", "Tidak ada")),
            "Modality": str(getattr(ds, "Modality", "Tidak ada")),
            "Manufacturer": str(getattr(ds, "Manufacturer", "Tidak ada")),
            "Rows": str(getattr(ds, "Rows", norm.shape[0])),
            "Columns": str(getattr(ds, "Columns", norm.shape[1])),
            "BitsStored": str(getattr(ds, "BitsStored", "?")),
        }
        return ImageDocument(
            path=str(resolved),
            filename=resolved.name,
            original=rgb,
            width=rgb.shape[1],
            height=rgb.shape[0],
            channels=channels,
            color_mode=color_mode,
            file_size=file_size,
            image_format="DICOM (.dcm)",
            dicom_metadata=meta,
        )

    with Image.open(resolved) as pil_img:
        orig_mode = pil_img.mode
        img_format = pil_img.format or ext.lstrip(".").upper() or "IMAGE"
        rgb_pil = pil_img.convert("RGB")
        rgb = np.array(rgb_pil, dtype=np.uint8)

    if orig_mode in ("L", "1", "I", "F"):
        channels = 1
    elif orig_mode in ("RGBA", "CMYK"):
        channels = 4
    else:
        channels = 3

    return ImageDocument(
        path=str(resolved),
        filename=resolved.name,
        original=rgb,
        width=rgb.shape[1],
        height=rgb.shape[0],
        channels=channels,
        color_mode=orig_mode,
        file_size=file_size,
        image_format=img_format,
        dicom_metadata={},
    )
