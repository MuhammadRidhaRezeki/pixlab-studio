from __future__ import annotations

import cv2
import numpy as np


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Convert 2D grayscale or RGBA image to uint8 RGB (H, W, 3)."""
    if image.ndim == 2:
        u8 = to_uint8(image)
        return np.stack([u8, u8, u8], axis=-1)
    if image.ndim == 3 and image.shape[2] == 4:
        return to_uint8(image[:, :, :3])
    return to_uint8(image)


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Convert RGB or grayscale image to 2D uint8 grayscale."""
    if image.ndim == 2:
        return to_uint8(image)
    if image.ndim == 3:
        return cv2.cvtColor(to_uint8(image[:, :, :3]), cv2.COLOR_RGB2GRAY)
    return to_uint8(image)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Safely convert float/bool/int arrays into uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == bool:
        return (image.astype(np.uint8)) * 255
    arr = image.astype(np.float64)
    if arr.size > 0 and arr.min() >= 0.0 and arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Linearly stretch any float matrix to [0, 255] uint8."""
    arr = image.astype(np.float64)
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        arr = (arr - mn) / (mx - mn) * 255.0
    else:
        arr = np.zeros_like(arr)
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def ensure_odd(value: int, minimum: int = 3) -> int:
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def make_grid(images: list[tuple[str, np.ndarray]], cols: int = 2, cell_w: int = 340, cell_h: int = 260) -> np.ndarray:
    """Compose multiple labeled images into a single clean RGB comparison grid."""
    if not images:
        return np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    n = len(images)
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    header_h = 28
    pad = 8
    canvas_h = rows * (cell_h + header_h + pad) + pad
    canvas_w = cols * (cell_w + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    for idx, (title, raw_img) in enumerate(images):
        r = idx // cols
        c = idx % cols
        rgb = ensure_rgb(raw_img)
        h, w = rgb.shape[:2]
        scale = min(cell_w / max(1, w), cell_h / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

        y0 = pad + r * (cell_h + header_h + pad)
        x0 = pad + c * (cell_w + pad)
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + header_h), (38, 46, 61), -1)
        cv2.putText(
            canvas,
            title[:38],
            (x0 + 8, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 242, 250),
            1,
            cv2.LINE_AA,
        )
        oy = y0 + header_h + (cell_h - nh) // 2
        ox = x0 + (cell_w - nw) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

    return canvas
