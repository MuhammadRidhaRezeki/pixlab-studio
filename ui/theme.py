from __future__ import annotations

import customtkinter as ctk

# Dual-mode (Light, Dark) tokens calibrated from ui-ux-pro-max studio guidelines:
# - Deep OLED/slate layers in Dark Mode for accurate image color perception
# - Crisp high-contrast daylight slate in Light Mode (>= 4.5:1 text contrast)
COLORS: dict[str, tuple[str, str]] = {
    "bg_app": ("#F4F6FA", "#0B0F19"),
    "bg_sidebar": ("#FFFFFF", "#0F1523"),
    "bg_card": ("#FFFFFF", "#151D2E"),
    "bg_card_hover": ("#F8FAFC", "#1B253B"),
    "bg_surface": ("#E9EFF6", "#1C263B"),
    "bg_surface_alt": ("#DFE7F1", "#232F48"),
    "bg_canvas": ("#E2E8F0", "#070A12"),
    "border": ("#D4DEEB", "#26334D"),
    "border_subtle": ("#E6ECF5", "#1C273D"),
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#475569", "#94A3B8"),
    "text_muted": ("#64748B", "#64748B"),
    "accent": ("#0284C7", "#0EA5E9"),
    "accent_hover": ("#0369A1", "#38BDF8"),
    "accent_soft": ("#E0F2FE", "#102A43"),
    "teal": ("#0D9488", "#10B981"),
    "teal_hover": ("#0F766E", "#059669"),
    "teal_soft": ("#CCFBF1", "#0F2F2A"),
    "violet": ("#6D28D9", "#8B5CF6"),
    "violet_soft": ("#EDE9FE", "#221C3F"),
    "danger": ("#DC2626", "#EF4444"),
    "danger_hover": ("#B91C1C", "#DC2626"),
    "success": ("#16A34A", "#22C55E"),
    "warning": ("#D97706", "#F59E0B"),
}

# Category badge colors (Light, Dark) for quick visual scanning across 9 categories
CATEGORY_ACCENTS: dict[str, tuple[str, str]] = {
    "Image Fundamentals": ("#0284C7", "#38BDF8"),
    "Spatial Filtering": ("#0D9488", "#2DD4BF"),
    "Geometric Transformation": ("#4F46E5", "#818CF8"),
    "Edge Detection": ("#D97706", "#FBBF24"),
    "Morphology": ("#7C3AED", "#A78BFA"),
    "Point Processing": ("#DB2777", "#F472B6"),
    "Frequency Domain (FFT)": ("#0891B2", "#22D3EE"),
    "Segmentation": ("#16A34A", "#4ADE80"),
    "Object Detection & Region Analysis": ("#EA580C", "#FB923C"),
}

FONTS = {
    "display": ("Segoe UI", 24, "bold"),
    "title": ("Segoe UI", 20, "bold"),
    "subtitle": ("Segoe UI", 12),
    "heading": ("Segoe UI", 14, "bold"),
    "card_title": ("Segoe UI", 13, "bold"),
    "stat_value": ("Segoe UI", 26, "bold"),
    "body": ("Segoe UI", 12),
    "body_bold": ("Segoe UI", 12, "bold"),
    "small": ("Segoe UI", 11),
    "small_bold": ("Segoe UI", 11, "bold"),
    "caption": ("Segoe UI", 10),
    "caption_bold": ("Segoe UI", 10, "bold"),
    "mono": ("Consolas", 11),
    "mono_small": ("Consolas", 10),
    "mono_bold": ("Consolas", 11, "bold"),
}


def is_dark_mode() -> bool:
    try:
        return ctk.get_appearance_mode().lower() == "dark"
    except Exception:
        return True


def theme_color(key: str, fallback: str = "#0EA5E9") -> str:
    """Resolve a semantic token from COLORS to a single hex string for the active theme."""
    pair = COLORS.get(key)
    if pair is None:
        return fallback
    return pair[1] if is_dark_mode() else pair[0]


def category_color(category: str) -> tuple[str, str]:
    return CATEGORY_ACCENTS.get(category, COLORS["accent"])
