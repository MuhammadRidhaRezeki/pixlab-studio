from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from core.models import PipelineStep, ProcessResult
from core.registry import registry


class PipelineManager:
    """Manages ordered multi-step image processing pipelines with JSON persistence."""

    def __init__(self) -> None:
        self.steps: list[PipelineStep] = []

    def add_step(self, algo_id: str, params: dict[str, Any] | None = None) -> PipelineStep:
        spec = registry.get(algo_id)
        if spec is None:
            raise ValueError(f"Algoritma tidak dikenal: {algo_id}")
        merged = spec.default_params()
        if params:
            merged.update(params)
        step = PipelineStep(algo_id=algo_id, params=merged, enabled=True)
        self.steps.append(step)
        return step

    def remove_step(self, index: int) -> None:
        if 0 <= index < len(self.steps):
            self.steps.pop(index)

    def move_up(self, index: int) -> int:
        if 0 < index < len(self.steps):
            self.steps[index - 1], self.steps[index] = self.steps[index], self.steps[index - 1]
            return index - 1
        return index

    def move_down(self, index: int) -> int:
        if 0 <= index < len(self.steps) - 1:
            self.steps[index + 1], self.steps[index] = self.steps[index], self.steps[index + 1]
            return index + 1
        return index

    def clear(self) -> None:
        self.steps.clear()

    def run(self, image: np.ndarray) -> tuple[np.ndarray, list[tuple[str, ProcessResult]]]:
        current = image.copy()
        trace: list[tuple[str, ProcessResult]] = []

        for step in self.steps:
            if not step.enabled:
                continue
            spec = registry.get(step.algo_id)
            if spec is None:
                continue
            merged = spec.default_params()
            merged.update(step.params)
            res = spec.func(current.copy(), merged)
            current = res.image.copy()
            trace.append((spec.name, res))

        return current, trace

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"algo_id": s.algo_id, "params": s.params, "enabled": s.enabled}
            for s in self.steps
        ]
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def load_json(self, path: str | Path) -> list[PipelineStep]:
        src = Path(path)
        data = json.loads(src.read_text(encoding="utf-8"))
        self.steps.clear()
        for item in data:
            algo_id = item.get("algo_id", "")
            if registry.get(algo_id) is not None:
                step = self.add_step(algo_id, item.get("params", {}))
                step.enabled = bool(item.get("enabled", True))
        return self.steps
