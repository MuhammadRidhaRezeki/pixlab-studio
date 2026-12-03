from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import numpy as np


@dataclass
class ParamSpec:
    name: str
    label: str
    param_type: str  # "int", "float", "bool", "choice"
    default: Any
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: float = 1.0
    choices: list[str] = field(default_factory=list)
    odd_only: bool = False
    help_text: str = ""


@dataclass
class LearningInfo:
    pengertian: str
    tujuan: str
    cara_kerja: str
    rumus: str
    langkah: list[str]
    contoh_input: str
    hasil_output: str
    analisis_perbedaan: str


@dataclass
class ProcessResult:
    image: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    extra_images: list[tuple[str, np.ndarray]] = field(default_factory=list)
    plot_data: Optional[dict[str, Any]] = None
    saved_files: list[str] = field(default_factory=list)


@dataclass
class AlgorithmSpec:
    id: str
    name: str
    pertemuan: int
    category: str
    description: str
    func: Callable[[np.ndarray, dict[str, Any]], ProcessResult]
    params: list[ParamSpec] = field(default_factory=list)
    learning: Optional[LearningInfo] = None
    default_sample: Optional[str] = None
    supports_seed_click: bool = False
    source_file: str = ""

    def default_params(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}


@dataclass
class ImageDocument:
    path: str
    filename: str
    original: np.ndarray  # Always RGB uint8 (H, W, 3)
    width: int
    height: int
    channels: int
    color_mode: str
    file_size: int
    image_format: str
    dicom_metadata: dict[str, str] = field(default_factory=dict)

    @property
    def file_size_str(self) -> str:
        size = float(self.file_size)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024.0 or unit == "GB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
            size /= 1024.0
        return f"{self.file_size} B"


@dataclass
class PipelineStep:
    algo_id: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class PertemuanInfo:
    number: int
    title: str
    subtitle: str
    source_files: list[str] = field(default_factory=list)
    default_sample: Optional[str] = None
    notes: str = ""
