"""Late fusion of calibrated per-modality probabilities.

All rules operate on *calibrated* P(fake) from each branch (Platt-scaled on that branch's validation set),
so the inputs are on a comparable probability scale. The rule actually used is read from
artifacts/models/fusion/fusion.json, which ml/evaluate_fusion.py writes after comparing the rules on
validation data. Missing modalities are never imputed: with one branch available its calibrated output is
returned unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deepfake_detector.config import get_settings
from deepfake_detector.schemas import FusionInfo

EPS = 1e-6

DESCRIPTIONS = {
    "noisy_or": "P(fake) = 1 - (1 - p_visual)(1 - p_audio): the media is manipulated if either modality is. "
                "Assumes the branches err independently; a strong single-modality signal is not diluted.",
    "max": "P(fake) = max(p_visual, p_audio): the more suspicious modality decides.",
    "mean": "P(fake) = mean(p_visual, p_audio). Dilutes single-modality manipulations.",
    "logistic": "Logistic regression over the branch log-odds, fitted on validation pairs.",
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_rule(method: str, pv: np.ndarray, pa: np.ndarray, weights: list[float] | None = None) -> np.ndarray:
    pv, pa = np.asarray(pv, np.float64), np.asarray(pa, np.float64)
    if method == "noisy_or":
        return 1 - (1 - pv) * (1 - pa)
    if method == "max":
        return np.maximum(pv, pa)
    if method == "mean":
        return (pv + pa) / 2
    if method == "logistic":
        if weights is None or len(weights) != 3:
            raise ValueError("logistic fusion needs 3 weights")
        z = weights[0] * _logit(pv) + weights[1] * _logit(pa) + weights[2]
        return 1 / (1 + np.exp(-z))
    raise ValueError(f"unknown fusion rule '{method}'")


@dataclass
class Fuser:
    method: str = "noisy_or"
    weights: list[float] | None = None

    @classmethod
    def load(cls, models_dir: Path | None = None) -> Fuser:
        path = (models_dir or get_settings().models_dir) / "fusion" / "fusion.json"
        if not path.exists():
            return cls()
        cfg = json.loads(path.read_text(encoding="utf-8"))
        return cls(method=cfg["method"], weights=cfg.get("weights"))

    def fuse(self, p_visual: float | None, p_audio: float | None) -> tuple[float | None, FusionInfo | None]:
        if p_visual is None and p_audio is None:
            return None, None
        if p_visual is None or p_audio is None:
            only, p = ("audio", p_audio) if p_visual is None else ("visual", p_visual)
            assert p is not None
            return p, FusionInfo(method="single_modality",
                                 description=f"Only the {only} branch produced a result; its calibrated "
                                             "probability is reported unchanged.",
                                 inputs={only: float(p)})
        p = float(apply_rule(self.method, np.array([p_visual]), np.array([p_audio]), self.weights)[0])
        return p, FusionInfo(method=self.method, description=DESCRIPTIONS[self.method],
                             inputs={"visual": float(p_visual), "audio": float(p_audio)})
