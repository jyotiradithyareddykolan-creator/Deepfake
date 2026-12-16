"""Frame-to-video aggregation of raw head logits. The rule is chosen on validation (ml/train_vision.py)."""

from __future__ import annotations

import numpy as np

AGGREGATIONS = ("mean", "median", "top25_mean", "max")


def aggregate(logits: np.ndarray, method: str) -> float:
    x = np.asarray(logits, dtype=np.float64)
    if x.size == 0:
        raise ValueError("no frame logits to aggregate")
    if method == "mean":
        return float(x.mean())
    if method == "median":
        return float(np.median(x))
    if method == "top25_mean":
        k = max(1, int(np.ceil(0.25 * x.size)))
        return float(np.sort(x)[-k:].mean())
    if method == "max":
        return float(x.max())
    raise ValueError(f"unknown aggregation '{method}'")
