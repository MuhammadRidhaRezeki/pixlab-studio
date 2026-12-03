from __future__ import annotations

import threading
from typing import Any, Callable, Optional
import numpy as np

from core.models import ImageDocument, ProcessResult
from core.registry import registry


class ImageProcessor:
    """Manages active image document, safe non-destructive execution, undo/redo, and async preview."""

    def __init__(self, max_undo: int = 25) -> None:
        self.document: Optional[ImageDocument] = None
        self.current_image: Optional[np.ndarray] = None
        self.last_result: Optional[ProcessResult] = None
        self.last_algo_id: Optional[str] = None
        self.last_params: dict[str, Any] = {}

        self._undo_stack: list[np.ndarray] = []
        self._redo_stack: list[np.ndarray] = []
        self._max_undo = max_undo
        self._job_counter = 0
        self._lock = threading.Lock()

    def set_document(self, doc: ImageDocument) -> None:
        self.document = doc
        self.current_image = doc.original.copy()
        self.last_result = None
        self.last_algo_id = None
        self.last_params = {}
        self._undo_stack.clear()
        self._redo_stack.clear()

    def has_image(self) -> bool:
        return self.document is not None and self.current_image is not None

    def get_original(self) -> Optional[np.ndarray]:
        return self.document.original.copy() if self.document is not None else None

    def get_current(self) -> Optional[np.ndarray]:
        return self.current_image.copy() if self.current_image is not None else None

    def reset_to_original(self) -> Optional[np.ndarray]:
        if self.document is None:
            return None
        if self.current_image is not None:
            self._push_undo(self.current_image)
        self.current_image = self.document.original.copy()
        self.last_result = None
        self._redo_stack.clear()
        return self.current_image.copy()

    def _push_undo(self, img: np.ndarray) -> None:
        self._undo_stack.append(img.copy())
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def commit_result(self, result: ProcessResult, algo_id: str, params: dict[str, Any]) -> None:
        if self.current_image is not None:
            self._push_undo(self.current_image)
        self.current_image = result.image.copy()
        self.last_result = result
        self.last_algo_id = algo_id
        self.last_params = dict(params)
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> Optional[np.ndarray]:
        if not self._undo_stack or self.current_image is None:
            return None
        self._redo_stack.append(self.current_image.copy())
        self.current_image = self._undo_stack.pop()
        return self.current_image.copy()

    def redo(self) -> Optional[np.ndarray]:
        if not self._redo_stack or self.current_image is None:
            return None
        self._undo_stack.append(self.current_image.copy())
        self.current_image = self._redo_stack.pop()
        return self.current_image.copy()

    def run_sync(
        self,
        algo_id: str,
        params: dict[str, Any],
        source_image: Optional[np.ndarray] = None,
    ) -> ProcessResult:
        spec = registry.get(algo_id)
        if spec is None:
            raise ValueError(f"Algoritma tidak ditemukan: {algo_id}")

        img = source_image if source_image is not None else self.get_original()
        if img is None:
            raise ValueError("Belum ada gambar yang dimuat.")

        merged_params = spec.default_params()
        merged_params.update(params)
        if self.document is not None and self.document.dicom_metadata:
            merged_params["_dicom_metadata"] = self.document.dicom_metadata

        # Always pass a fresh copy so the original is never mutated
        return spec.func(img.copy(), merged_params)

    def run_async(
        self,
        algo_id: str,
        params: dict[str, Any],
        on_success: Callable[[ProcessResult], None],
        on_error: Callable[[Exception], None],
        source_image: Optional[np.ndarray] = None,
    ) -> None:
        with self._lock:
            self._job_counter += 1
            job_id = self._job_counter

        src = source_image.copy() if source_image is not None else self.get_original()

        def worker() -> None:
            try:
                result = self.run_sync(algo_id, params, source_image=src)
                with self._lock:
                    if job_id != self._job_counter:
                        return  # Discard stale preview result
                on_success(result)
            except Exception as exc:
                with self._lock:
                    if job_id != self._job_counter:
                        return
                on_error(exc)

        threading.Thread(target=worker, daemon=True).start()
