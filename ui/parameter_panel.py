from __future__ import annotations

from typing import Any, Callable, Optional
import customtkinter as ctk

from core.models import AlgorithmSpec
from ui.theme import COLORS, FONTS


class ParameterPanel(ctk.CTkFrame):
    """Generates dynamic parameter controls from AlgorithmSpec with debounced live preview."""

    def __init__(
        self,
        master: Any,
        on_change: Callable[[dict[str, Any]], None],
        on_apply: Callable[[dict[str, Any]], None],
        debounce_ms: int = 140,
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
        self._on_change = on_change
        self._on_apply = on_apply
        self._debounce_ms = debounce_ms
        self._after_id: Optional[str] = None
        self._spec: Optional[AlgorithmSpec] = None
        self._vars: dict[str, Any] = {}
        self._val_labels: dict[str, ctk.CTkLabel] = {}
        self.live_var = ctk.BooleanVar(value=True)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=12, pady=(10, 4))
        self.title_lbl = ctk.CTkLabel(
            header, text="Parameter Algoritma", font=FONTS["card_title"], text_color=COLORS["text_primary"]
        )
        self.title_lbl.pack(side="left", fill="x", expand=True)

        ctk.CTkSwitch(
            header,
            text="Live",
            variable=self.live_var,
            width=58,
            font=FONTS["caption_bold"],
            progress_color=COLORS["teal"],
        ).pack(side="right")

        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", height=195)
        self.scroll.pack(fill="both", expand=True, padx=8, pady=4)

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(6, 12))
        ctk.CTkButton(
            btn_row,
            text="Terapkan & Simpan History",
            height=34,
            corner_radius=8,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["small_bold"],
            command=self._handle_apply,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(
            btn_row,
            text="Reset",
            width=64,
            height=34,
            corner_radius=8,
            fg_color=COLORS["bg_surface"],
            hover_color=COLORS["bg_surface_alt"],
            text_color=COLORS["text_primary"],
            font=FONTS["small_bold"],
            command=self.reset_defaults,
        ).pack(side="right")

    def load_algorithm(self, spec: AlgorithmSpec) -> None:
        self._spec = spec
        self._vars.clear()
        self._val_labels.clear()
        for child in self.scroll.winfo_children():
            child.destroy()

        self.title_lbl.configure(text=spec.name)

        if not spec.params:
            empty_card = ctk.CTkFrame(self.scroll, fg_color=COLORS["bg_surface"], corner_radius=8)
            empty_card.pack(fill="x", padx=4, pady=6)
            ctk.CTkLabel(
                empty_card,
                text="Operasi otomatis tanpa parameter tambahan.\nGunakan tombol 'Terapkan' untuk mencatat hasil ke History.",
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                justify="left",
                wraplength=260,
            ).pack(anchor="w", padx=12, pady=12)
            return

        for p in spec.params:
            box = ctk.CTkFrame(
                self.scroll, fg_color=COLORS["bg_surface"], border_width=1, border_color=COLORS["border_subtle"], corner_radius=8
            )
            box.pack(fill="x", padx=4, pady=4)

            if p.param_type in ("int", "float"):
                top = ctk.CTkFrame(box, fg_color="transparent")
                top.pack(fill="x", padx=10, pady=(8, 3))
                ctk.CTkLabel(top, text=p.label, font=FONTS["small_bold"], text_color=COLORS["text_primary"]).pack(
                    side="left"
                )
                fmt = f"{int(p.default)}" if p.param_type == "int" else f"{float(p.default):.2f}"
                v_lbl = ctk.CTkLabel(
                    top,
                    text=f" {fmt} ",
                    font=FONTS["mono_bold"],
                    fg_color=COLORS["accent_soft"],
                    text_color=COLORS["accent"],
                    corner_radius=6,
                    height=20,
                    padx=6,
                )
                v_lbl.pack(side="right")
                self._val_labels[p.name] = v_lbl

                var = ctk.DoubleVar(value=float(p.default))
                self._vars[p.name] = (p, var)
                mn = float(p.min_val if p.min_val is not None else 0)
                mx = float(p.max_val if p.max_val is not None else 100)
                steps = max(1, int(round((mx - mn) / max(1e-6, p.step))))
                slider = ctk.CTkSlider(
                    box,
                    from_=mn,
                    to=mx,
                    number_of_steps=steps,
                    variable=var,
                    progress_color=COLORS["accent"],
                    button_color=COLORS["accent"],
                    button_hover_color=COLORS["accent_hover"],
                    command=lambda _val, param=p: self._on_slider_move(param),
                )
                slider.pack(fill="x", padx=10, pady=(0, 8))

            elif p.param_type == "bool":
                var = ctk.BooleanVar(value=bool(p.default))
                self._vars[p.name] = (p, var)
                ctk.CTkCheckBox(
                    box,
                    text=p.label,
                    variable=var,
                    font=FONTS["small_bold"],
                    fg_color=COLORS["accent"],
                    command=self._schedule_live,
                ).pack(anchor="w", padx=10, pady=8)

            elif p.param_type == "choice":
                ctk.CTkLabel(box, text=p.label, font=FONTS["small_bold"], text_color=COLORS["text_primary"]).pack(
                    anchor="w", padx=10, pady=(8, 4)
                )
                var = ctk.StringVar(value=str(p.default))
                self._vars[p.name] = (p, var)
                ctk.CTkOptionMenu(
                    box,
                    values=[str(c) for c in p.choices],
                    variable=var,
                    font=FONTS["small"],
                    fg_color=COLORS["bg_card"],
                    button_color=COLORS["accent"],
                    button_hover_color=COLORS["accent_hover"],
                    text_color=COLORS["text_primary"],
                    command=lambda _v: self._schedule_live(),
                ).pack(fill="x", padx=10, pady=(0, 8))

    def _on_slider_move(self, p: Any) -> None:
        _, var = self._vars[p.name]
        val = float(var.get())
        if p.param_type == "int":
            iv = int(round(val))
            if p.odd_only and iv % 2 == 0:
                iv += 1
            self._val_labels[p.name].configure(text=f" {iv} ")
        else:
            self._val_labels[p.name].configure(text=f" {val:.2f} ")
        self._schedule_live()

    def set_param_value(self, name: str, value: Any) -> None:
        if name not in self._vars:
            return
        p, var = self._vars[name]
        if p.param_type in ("int", "float"):
            var.set(float(value))
            if name in self._val_labels:
                txt = f" {int(value)} " if p.param_type == "int" else f" {float(value):.2f} "
                self._val_labels[name].configure(text=txt)
        elif p.param_type == "bool":
            var.set(bool(value))
        else:
            var.set(str(value))
        self._schedule_live()

    def get_params(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, (p, var) in self._vars.items():
            if p.param_type == "int":
                iv = int(round(float(var.get())))
                if p.odd_only and iv % 2 == 0:
                    iv += 1
                result[name] = iv
            elif p.param_type == "float":
                result[name] = round(float(var.get()), 4)
            elif p.param_type == "bool":
                result[name] = bool(var.get())
            else:
                result[name] = str(var.get())
        return result

    def reset_defaults(self) -> None:
        if self._spec is None:
            return
        for p in self._spec.params:
            self.set_param_value(p.name, p.default)

    def _schedule_live(self) -> None:
        if not self.live_var.get():
            return
        if self._after_id is not None:
            self.after_cancel(self._after_id)
        self._after_id = self.after(self._debounce_ms, self._fire_change)

    def _fire_change(self) -> None:
        self._after_id = None
        self._on_change(self.get_params())

    def _handle_apply(self) -> None:
        self._on_apply(self.get_params())
