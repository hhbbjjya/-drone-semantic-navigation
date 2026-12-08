"""Test-only detector: deterministic boxes from a script, marked mock."""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from dsn_protocol import Detection


class FakeDetector:
    mock = True

    def __init__(self, script: Optional[Callable[[int], list[Detection]]] = None):
        self.calls = 0
        self.script = script or (lambda i: [Detection(category="door", conf=0.9, xyxy=(10.0, 10.0, 60.0, 120.0))]
                                 if i % 20 < 10 else [])

    def describe(self) -> dict[str, Any]:
        return {"backend": "fake", "model_file": None, "imgsz": None, "prompts": None, "mock": True}

    def detect(self, bgr: np.ndarray) -> Optional[list[Detection]]:
        out = self.script(self.calls)
        self.calls += 1
        return out
