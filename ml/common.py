"""Shared helpers for head training / evaluation scripts."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEED = 1234
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


@dataclass
class FittedHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    C: float

    def logits(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float32) - self.mean) / self.scale) @ self.coef + self.intercept


def fit_head(x: np.ndarray, y: np.ndarray, C: float) -> FittedHead:
    """Standardise + L2 logistic regression.

    class_weight='balanced' so the class ratio of the sampled training set does not shift the boundary.
    """
    x = x.astype(np.float32)
    scaler = StandardScaler().fit(x)
    scale = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_)
    lr = LogisticRegression(alpha=1.0 / C, class_weight="balanced", max_iter=3000, random_state=SEED)
    lr.fit((x - scaler.mean_) / scale, y)
    return FittedHead(scaler.mean_.astype(np.float32), scale.astype(np.float32), lr.coef_[0].astype(np.float32),
                      float(lr.intercept_[0]), C)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
        return out.stdout.strip() or "uncommitted"
    except OSError:
        return "unknown"


def environment() -> dict[str, str]:
    import sklearn
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
            "platform": platform.platform(), "git": git_commit()}


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def fmt(x: float) -> str:
    return f"{x:.3f}" if x == x else "n/a"
