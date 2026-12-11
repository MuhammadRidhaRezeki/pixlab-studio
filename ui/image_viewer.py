from __future__ import annotations

import tkinter as tk
from typing import Any, Callable, Optional
import cv2
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk

from ui.theme import COLORS, FONTS, theme_color


class ImageViewer(ctk.CTkFrame):
    """Interactive studio viewport supporting Side-by-Side, Processed Only, Split Slider/Drag, Wheel Zoom, and Seed Click."""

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
        self._dragging_split: bool = False
        self._on_seed_click = on_seed_click
        self._tk_photo: Optional[ImageTk.PhotoImage] = None
        self._render_meta: dict[str, Any] = {}

        # Top viewport toolbar
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=12, pady=(10, 6))

        self.mode_seg = ctk.CTkSegmentedButton(
            bar,
            values=["Side-by-Side", "Processed", "Before/After Split"],
            command=self._on_mode_change,
            font=FONTS["small_bold"],
            selected_color=COLORS["accent"],
            height=30,
        )
        self.mode_seg.set("Side-by-Side")
        self.mode_seg.pack(side="left")

        # Zoom controls cluster on right
        zoom_grp = ctk.CTkFrame(bar, fg_color=COLORS["bg_surface"], corner_radius=8)
        zoom_grp.pack(side="right")

        ctk.CTkButton(
            zoom_grp,
            text="−",
            width=28,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["body_bold"],
            command=self.zoom_out,
        ).pack(side="left", padx=(3, 1), pady=2)

        self.zoom_label = ctk.CTkLabel(
            zoom_grp, text="Fit", font=FONTS["mono_small"], text_color=COLORS["accent"], width=44
        )
        self.zoom_label.pack(side="left", padx=2)

        ctk.CTkButton(
            zoom_grp,
            text="+",
            width=28,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["body_bold"],
            command=self.zoom_in,
        ).pack(side="left", padx=1, pady=2)

        ctk.CTkButton(
            zoom_grp,
            text="100%",
            width=44,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_secondary"],
            font=FONTS["caption_bold"],
            command=self.zoom_100,
        ).pack(side="left", padx=1, pady=2)

        ctk.CTkButton(
            zoom_grp,
            text="Fit",
            width=36,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["caption_bold"],
            command=self.fit_to_screen,
        ).pack(side="left", padx=(1, 3), pady=2)

        # Split slider (only visible in Before/After Split mode)
        self.split_frame = ctk.CTkFrame(self, fg_color=COLORS["bg_surface"], corner_radius=8)
        ctk.CTkLabel(
            self.split_frame,
            text="Split Garis Pembanding (atau seret langsung di gambar):",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"],
        ).pack(side="left", padx=(10, 8), pady=5)
        self.split_slider = ctk.CTkSlider(
            self.split_frame,
            from_=0.05,
            to=0.95,
            number_of_steps=90,
            progress_color=COLORS["accent"],
            command=self._on_split_change,
        )
        self.split_slider.set(0.5)
        self.split_slider.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=5)

        # Native Tk canvas inside rounded studio border
        self.canvas_frame = ctk.CTkFrame(
            self, fg_color=COLORS["bg_canvas"], border_width=1, border_color=COLORS["border_subtle"], corner_radius=10
        )
        self.canvas_frame.pack(fill="both", expand=True, padx=10, pady=(2, 8))

        self.canvas = tk.Canvas(self.canvas_frame, bg=theme_color("bg_canvas", "#070A12"), highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self.canvas.bind("<Configure>", lambda _e: self.refresh())
        self.canvas.bind("<Button-1>", self._handle_canvas_press)
        self.canvas.bind("<B1-Motion>", self._handle_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._handle_canvas_release)
        self.canvas.bind("<MouseWheel>", self._handle_mouse_wheel)

        # Footer hint strip
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=12, pady=(0, 8))
        self.status_dot = ctk.CTkLabel(footer, text="●", font=FONTS["small"], text_color=COLORS["teal"])
        self.status_dot.pack(side="left", padx=(0, 6))
        self.hint_label = ctk.CTkLabel(
            footer,
            text="Buka gambar atau pilih sample untuk mulai mengolah citra.",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            anchor="w",
        )
        self.hint_label.pack(side="left", fill="x", expand=True)

    def set_images(self, original: Optional[np.ndarray], processed: Optional[np.ndarray], hint: str = "") -> None:
        self._original = original
        self._processed = processed if processed is not None else original
        if hint:
            self.set_hint(hint)
        self.refresh()

    def set_hint(self, text: str, busy: bool = False) -> None:
        self.hint_label.configure(text=text)
        self.status_dot.configure(text_color=COLORS["warning"] if busy else COLORS["teal"])

    def _on_mode_change(self, mode: str) -> None:
        self._view_mode = mode
        if mode == "Before/After Split":
            self.split_frame.pack(fill="x", padx=10, pady=(0, 6), before=self.canvas_frame)
            self.canvas.configure(cursor="sb_h_double_arrow")
        else:
            self.split_frame.pack_forget()
            self.canvas.configure(cursor="")
        self.refresh()

    def _on_split_change(self, val: float) -> None:
        self._split_ratio = float(val)
        self.refresh()

    def zoom_in(self) -> None:
        self._fit_mode = False
        self._zoom = min(5.0, self._zoom * 1.25)
        self.zoom_label.configure(text=f"{int(self._zoom * 100)}%")
        self.refresh()

    def zoom_out(self) -> None:
        self._fit_mode = False
        self._zoom = max(0.2, self._zoom / 1.25)
        self.zoom_label.configure(text=f"{int(self._zoom * 100)}%")
        self.refresh()

    def zoom_100(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self.zoom_label.configure(text="100%")
        self.refresh()

    def fit_to_screen(self) -> None:
        self._fit_mode = True
        self._zoom = 1.0
        self.zoom_label.configure(text="Fit")
        self.refresh()

    def _handle_mouse_wheel(self, event: Any) -> None:
        if self._original is None:
            return
        if event.delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()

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
            split_x = int(np.clip(w * self._split_ratio, 1, max(1, w - 2)))
            merged = proc_resized.copy()
            merged[:, :split_x] = orig[:, :split_x]
            cv2.line(merged, (split_x, 0), (split_x, h - 1), (14, 165, 233), 2)
            # Subtle center handle diamond on split line
            cy = h // 2
            cv2.circle(merged, (split_x, cy), max(5, min(10, h // 40)), (14, 165, 233), -1)
            cv2.circle(merged, (split_x, cy), max(5, min(10, h // 40)), (248, 250, 252), 1)
            return merged

        # Side-by-Side with clean canvas-matched gap
        h1, w1 = orig.shape[:2]
        h2, w2 = proc.shape[:2]
        target_h = max(h1, h2)
        s1 = target_h / max(1, h1)
        s2 = target_h / max(1, h2)
        r1 = cv2.resize(orig, (max(1, int(w1 * s1)), target_h), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize(proc, (max(1, int(w2 * s2)), target_h), interpolation=cv2.INTER_AREA)
        gap_px = max(8, target_h // 60)
        bg_hex = theme_color("bg_canvas", "#070A12").lstrip("#")
        bg_rgb = tuple(int(bg_hex[i : i + 2], 16) for i in (0, 2, 4))
        gap = np.full((target_h, gap_px, 3), bg_rgb, dtype=np.uint8)
        return np.hstack([r1, gap, r2])

    def _draw_corner_badge(self, x: int, y: int, text: str, anchor: str = "nw", accent: bool = False) -> None:
        fill_bg = theme_color("accent", "#0EA5E9") if accent else theme_color("bg_card", "#151D2E")
        outline_c = theme_color("accent", "#0EA5E9") if accent else theme_color("border", "#26334D")
        fg = "#FFFFFF" if accent else theme_color("text_primary", "#F8FAFC")
        pad_x, pad_y = 8, 3
        tid = self.canvas.create_text(x, y, text=text, fill=fg, font=("Segoe UI", 9, "bold"), anchor=anchor)
        bbox = self.canvas.bbox(tid)
        if bbox:
            rect = self.canvas.create_rectangle(
                bbox[0] - pad_x,
                bbox[1] - pad_y,
                bbox[2] + pad_x,
                bbox[3] + pad_y,
                fill=fill_bg,
                outline=outline_c,
                width=1,
            )
            self.canvas.tag_lower(rect, tid)

    def refresh(self) -> None:
        canvas_bg = theme_color("bg_canvas", "#070A12")
        self.canvas.configure(bg=canvas_bg)
        self.canvas.delete("all")
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())

        composed = self._compose_display()
        if composed is None:
            # Clean empty-state studio frame
            cx, cy = cw // 2, ch // 2
            bw, bh = min(360, cw - 40), min(150, ch - 40)
            self.canvas.create_rectangle(
                cx - bw // 2,
                cy - bh // 2,
                cx + bw // 2,
                cy + bh // 2,
                outline=theme_color("border", "#26334D"),
                dash=(6, 4),
                width=1,
                fill=theme_color("bg_sidebar", "#0F1523"),
            )
            self.canvas.create_text(
                cx,
                cy - 12,
                text="Viewport Kosong",
                fill=theme_color("text_primary", "#F8FAFC"),
                font=("Segoe UI", 13, "bold"),
            )
            self.canvas.create_text(
                cx,
                cy + 14,
                text="Klik 'Open Image' (Ctrl+O) atau pilih sample di toolbar atas.",
                fill=theme_color("text_secondary", "#94A3B8"),
                font=("Segoe UI", 10),
                justify="center",
            )
            return

        ih, iw = composed.shape[:2]
        if self._fit_mode:
            scale = min((cw - 24) / max(1, iw), (ch - 36) / max(1, ih))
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
        left = ox - dw // 2
        top = oy - dh // 2

        # Subtle viewport border around rendered frame
        self.canvas.create_rectangle(
            left - 1,
            top - 1,
            left + dw + 1,
            top + dh + 1,
            outline=theme_color("border", "#26334D"),
            width=1,
        )
        self.canvas.create_image(ox, oy, image=self._tk_photo, anchor="center")

        # Corner badges so before/after roles are unmistakable
        if self._view_mode == "Side-by-Side":
            self._draw_corner_badge(left + 12, top + 12, "ORIGINAL", anchor="nw", accent=False)
            self._draw_corner_badge(left + dw - 12, top + 12, "PROCESSED", anchor="ne", accent=True)
        elif self._view_mode == "Before/After Split":
            self._draw_corner_badge(left + 12, top + 12, "ORIGINAL", anchor="nw", accent=False)
            self._draw_corner_badge(left + dw - 12, top + 12, "PROCESSED", anchor="ne", accent=True)
        else:
            self._draw_corner_badge(left + 12, top + 12, "PROCESSED", anchor="nw", accent=True)

        self._render_meta = {
            "left": left,
            "top": top,
            "dw": dw,
            "dh": dh,
            "iw": iw,
            "ih": ih,
        }

    def _update_split_from_x(self, event_x: int) -> None:
        if not self._render_meta:
            return
        m = self._render_meta
        ratio = float(np.clip((event_x - m["left"]) / max(1.0, m["dw"]), 0.05, 0.95))
        self._split_ratio = ratio
        self.split_slider.set(ratio)
        self.refresh()

    def _handle_canvas_press(self, event: Any) -> None:
        if self._original is None or not self._render_meta:
            return
        if self._view_mode == "Before/After Split" and self._on_seed_click is None:
            self._dragging_split = True
            self._update_split_from_x(event.x)
            return

        if self._view_mode == "Before/After Split":
            m = self._render_meta
            split_screen_x = m["left"] + m["dw"] * self._split_ratio
            if abs(event.x - split_screen_x) <= 22:
                self._dragging_split = True
                self._update_split_from_x(event.x)
                return

        self._dispatch_seed_click(event)

    def _handle_canvas_drag(self, event: Any) -> None:
        if self._dragging_split and self._view_mode == "Before/After Split":
            self._update_split_from_x(event.x)

    def _handle_canvas_release(self, _event: Any) -> None:
        self._dragging_split = False

    def _dispatch_seed_click(self, event: Any) -> None:
        if self._on_seed_click is None or self._original is None or not self._render_meta:
            return
        m = self._render_meta
        rx = event.x - m["left"]
        ry = event.y - m["top"]
        if rx < 0 or ry < 0 or rx > m["dw"] or ry > m["dh"]:
            return

        orig_h, orig_w = self._original.shape[:2]
        if self._view_mode == "Side-by-Side":
            half_w = m["dw"] / 2.0
            local_x = rx if rx <= half_w else (rx - half_w)
            px = int(np.clip((local_x / max(1.0, half_w)) * orig_w, 0, orig_w - 1))
            py = int(np.clip((ry / max(1.0, m["dh"])) * orig_h, 0, orig_h - 1))
        else:
            px = int(np.clip((rx / max(1.0, m["dw"])) * orig_w, 0, orig_w - 1))
            py = int(np.clip((ry / max(1.0, m["dh"])) * orig_h, 0, orig_h - 1))
        self._on_seed_click(px, py)
