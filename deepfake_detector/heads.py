"""Trained classification heads on top of frozen backbone embeddings, plus Platt calibration.

A head artifact is a directory containing:
  head.npz        mean, scale (standardisation), coef, intercept (logistic regression) and
                  platt_a, platt_b (calibration fitted on the validation split only)
  card.json       model card: backbone, training data, split sizes, metrics, limitations
The head is exposed as a differentiable torch module so Grad-CAM can backpropagate through it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class LinearHead(nn.Module):
    """standardise -> linear -> raw logit (log-odds of 'fake' before calibration)."""

    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.linear = nn.Linear(coef.shape[-1], 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.as_tensor(coef.reshape(1, -1), dtype=torch.float32))
            self.linear.bias.fill_(float(intercept))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.scale).squeeze(-1)


@dataclass
class Calibrator:
    """Platt scaling: p = sigmoid(a * logit + b). Fitted on validation logits only."""

    a: float = 1.0
    b: float = 0.0

    def logit(self, raw_logit: np.ndarray | float) -> np.ndarray:
        return self.a * np.asarray(raw_logit, dtype=np.float64) + self.b

    def prob(self, raw_logit: np.ndarray | float) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(raw_logit)))

    @classmethod
    def fit(cls, raw_logits: np.ndarray, labels: np.ndarray) -> Calibrator:
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(alpha=1e-6, max_iter=1000)  # ~unregularised Platt scaling
        lr.fit(np.asarray(raw_logits).reshape(-1, 1), np.asarray(labels))
        return cls(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]))


@dataclass
class HeadArtifact:
    head: LinearHead
    calibrator: Calibrator
    card: dict[str, Any]

    @classmethod
    def load(cls, directory: Path) -> HeadArtifact:
        data = np.load(directory / "head.npz")
        head = LinearHead(data["mean"], data["scale"], data["coef"], float(data["intercept"]))
        head.eval()
        cal = Calibrator(float(data["platt_a"]), float(data["platt_b"]))
        card = json.loads((directory / "card.json").read_text(encoding="utf-8"))
        return cls(head=head, calibrator=cal, card=card)

    @staticmethod
    def save(directory: Path, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float,
             calibrator: Calibrator, card: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "head.npz", mean=mean.astype(np.float32), scale=scale.astype(np.float32),
                 coef=coef.astype(np.float32), intercept=np.float32(intercept),
                 platt_a=np.float64(calibrator.a), platt_b=np.float64(calibrator.b))
        (directory / "card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

    def raw_logits(self, embeddings: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.head(torch.as_tensor(embeddings, dtype=torch.float32)).numpy()

    def probs(self, embeddings: np.ndarray) -> np.ndarray:
        return self.calibrator.prob(self.raw_logits(embeddings))
