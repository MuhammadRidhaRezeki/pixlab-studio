from __future__ import annotations

from typing import Any, Callable, Optional
import cv2
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk

from ui.theme import COLORS, FONTS


class ImageViewer(ctk.CTkFrame):
    """Interactive image previewer supporting Side-by-Side, Processed Only, Split Compare, Zoom, and Seed Click."""

    def __init__(
        self,
        master: Any,
        on_seed_click: Optional[Callable[[int, int], None]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            border_width=1,
            border_color=COLORS["border"],
            corner_radius=12,
            **kwargs,
        )
        self._original: Optional[np.ndarray] = None
        self._processed: Optional[np.ndarray] = None
        self._zoom: float = 1.0
        self._fit_mode: bool = True
        self._view_mode: str = "Side-by-Side"
        self._split_ratio: float = 0.5
        self._on_seed_click = on_seed_click
        self._tk_photo: Optional[ImageTk.PhotoImage] = None
        self._render_meta: dict[str, Any] = {}

        # Top toolbar
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=12, pady=(10, 6))

        self.mode_seg = ctk.CTkSegmentedButton(
            bar,
            values=["Side-by-Side", "Processed", "Before/After Split"],
            command=self._on_mode_change,
            font=FONTS["small"],
            selected_color=COLORS["accent"],
        )
        self.mode_seg.set("Side-by-Side")
        self.mode_seg.pack(side="left")

        self.zoom_label = ctk.CTkLabel(bar, text="Fit", font=FONTS["small"], text_color=COLORS["text_secondary"], width=48)
        self.zoom_label.pack(side="right", padx=(4, 0))

        ctk.CTkButton(bar, text="Fit", width=44, height=28, font=FONTS["small"], command=self.fit_to_screen).pack(side="right", padx=2)
        ctk.CTkButton(bar, text="+", width=32, height=28, font=FONTS["body"], command=self.zoom_in).pack(side="right", padx=2)
        ctk.CTkButton(bar, text="-", width=32, height=28, font=FONTS["body"], command=self.zoom_out).pack(side="right", padx=2)

        # Split slider (only visible in Before/After Split mode)
        self.split_frame = ctk.CTkFrame(self, fg_color="transparent")
        ctk.CTkLabel(self.split_frame, text="Split Original / Processed:", font=FONTS["small"], text_color=COLORS["text_secondary"]).pack(
            side="left", padx=(12, 8)
        )
        self.split_slider = ctk.CTkSlider(
            self.split_frame, from_=0.05, to=0.95, number_of_steps=90, command=self._on_split_change
        )
        self.split_slider.set(0.5)
        self.split_slider.pack(side="left", fill="x", expand=True, padx=(0, 12))

        # Canvas
        self.canvas = ctk.CTkCanvas(self, bg="#090E1A", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        self.canvas.bind("<Configure>", lambda _e: self.refresh())
        self.canvas.bind("<Button-1>", self._handle_canvas_click)

        self.hint_label = ctk.CTkLabel(
            self,
            text="Buka gambar atau pilih sample untuk mulai mengolah citra.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
        )
        self.hint_label.pack(anchor="w", padx=14, pady=(0, 8))

    def set_images(self, original: Optional[np.ndarray], processed: Optional[np.ndarray], hint: str = "") -> None:
        self._original = original
        self._processed = processed if processed is not None else original
        if hint:
            self.hint_label.configure(text=hint)
        self.refresh()

    def set_hint(self, text: str) -> None:
        self.hint_label.configure(text=text)

    def _on_mode_change(self, mode: str) -> None:
        self._view_mode = mode
        if mode == "Before/After Split":
            self.split_frame.pack(fill="x", pady=(0, 4), before=self.canvas)
        else:
            self.split_frame.pack_forget()
        self.refresh()

    def _on_split_change(self, val: float) -> None:
        self._split_ratio = float(val)
        self.refresh()

    def zoom_in(self) -> None:
        self._fit_mode = False
        self._zoom = min(4.0, self._zoom * 1.25)
        self.zoom_label.configure(text=f"{int(self._zoom * 100)}%")
        self.refresh()

    def zoom_out(self) -> None:
        self._fit_mode = False
        self._zoom = max(0.2, self._zoom / 1.25)
        self.zoom_label.configure(text=f"{int(self._zoom * 100)}%")
        self.refresh()

    def fit_to_screen(self) -> None:
        self._fit_mode = True
        self._zoom = 1.0
        self.zoom_label.configure(text="Fit")
        self.refresh()

    def _compose_display(self) -> Optional[np.ndarray]:
        if self._original is None:
            return None
        orig = self._original
        proc = self._processed if self._processed is not None else orig

        if self._view_mode == "Processed":
            return proc

        if self._view_mode == "Before/After Split":
            h, w = orig.shape[:2]
            proc_resized = cv2.resize(proc, (w, h), interpolation=cv2.INTER_AREA) if proc.shape[:2] != (h, w) else proc
            split_x = int(w * self._split_ratio)
            merged = proc_resized.copy()
            merged[:, :split_x] = orig[:, :split_x]
            cv2.line(merged, (split_x, 0), (split_x, h - 1), (14, 165, 233), 2)
            return merged

        # Side-by-Side
        h1, w1 = orig.shape[:2]
        h2, w2 = proc.shape[:2]
        target_h = max(h1, h2)
        s1 = target_h / max(1, h1)
        s2 = target_h / max(1, h2)
        r1 = cv2.resize(orig, (max(1, int(w1 * s1)), target_h), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize(proc, (max(1, int(w2 * s2)), target_h), interpolation=cv2.INTER_AREA)
        gap = np.full((target_h, 12, 3), 18, dtype=np.uint8)
        return np.hstack([r1, gap, r2])

    def refresh(self) -> None:
        self.canvas.delete("all")
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())

        composed = self._compose_display()
        if composed is None:
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="Belum ada gambar dimuat\nKlik 'Open Image' atau pilih 'Load Sample'",
                fill="#94A3B8",
                font=("Segoe UI", 13),
                justify="center",
            )
            return

        ih, iw = composed.shape[:2]
        if self._fit_mode:
            scale = min((cw - 16) / max(1, iw), (ch - 16) / max(1, ih))
        else:
            scale = self._zoom

        dw = max(1, int(iw * scale))
        dh = max(1, int(ih * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        disp = cv2.resize(composed, (dw, dh), interpolation=interp)

        pil_img = Image.fromarray(disp)
        self._tk_photo = ImageTk.PhotoImage(pil_img)
        ox = cw // 2
        oy = ch // 2
        self.canvas.create_image(ox, oy, image=self._tk_photo, anchor="center")

        self._render_meta = {
            "left": ox - dw // 2,
            "top": oy - dh // 2,
            "dw": dw,
            "dh": dh,
            "iw": iw,
            "ih": ih,
        }

    def _handle_canvas_click(self, event: Any) -> None:
        if self._on_seed_click is None or self._original is None or not self._render_meta:
            return
        m = self._render_meta
        rx = event.x - m["left"]
        ry = event.y - m["top"]
        if rx < 0 or ry < 0 or rx > m["dw"] or ry > m["dh"]:
            return

        orig_h, orig_w = self._original.shape[:2]
        if self._view_mode == "Side-by-Side":
            # Map click on either left half (original) or right half
            half_w = m["dw"] / 2.0
            local_x = rx if rx <= half_w else (rx - half_w)
            px = int(np.clip((local_x / max(1.0, half_w)) * orig_w, 0, orig_w - 1))
            py = int(np.clip((ry / max(1.0, m["dh"])) * orig_h, 0, orig_h - 1))
        else:
            px = int(np.clip((rx / max(1.0, m["dw"])) * orig_w, 0, orig_w - 1))
            py = int(np.clip((ry / max(1.0, m["dh"])) * orig_h, 0, orig_h - 1))
        self._on_seed_click(px, py)
