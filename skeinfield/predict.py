"""Two frozen networks with in-crop geometry between them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .charts import reconstruct
from .paper import Paper
from .reader import Reader
from .tiling import SIDE
from .weights import M7, V4


def choose_device(request: str) -> str:
    if request != "auto":
        return request
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Predictor:
    """The weights are shared across calls. No crop state survives a call."""

    def __init__(self, weights: Path, device: str = "auto"):
        self.device = choose_device(device)
        self.paper = Paper(weights / M7.filename, self.device)
        self.reader = Reader(weights / V4.filename, self.device)

    @torch.inference_mode()
    def __call__(self, raw: np.ndarray) -> np.ndarray:
        if raw.dtype != np.uint8 or raw.shape != (SIDE,) * 3:
            raise ValueError(f"expected a {SIDE}³ uint8 ZYX cube")
        if raw.min() == raw.max():
            return np.zeros_like(raw)
        paper = np.rint(self.paper(raw) * 255).astype("u1")
        if self.device == "mps":
            torch.mps.empty_cache()
        ink, _ = reconstruct(raw, paper.astype("f") / 255.0, self.reader)
        if not np.isfinite(ink).all():
            raise ArithmeticError("nonfinite ink scores")
        if self.device == "mps":
            torch.mps.empty_cache()
        return np.rint(ink.clip(0, 1) * 255).astype("u1")
