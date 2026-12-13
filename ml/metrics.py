"""Binary detection metrics (label 1 = fake). Shared by every evaluation script and tested in tests/."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass
class BinaryReport:
    n: int
    n_fake: int
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    eer: float
    fpr: float  # real media flagged as fake
    fnr: float  # fake media missed
    ece: float  # expected calibration error (10 bins)
    confusion: list[list[int]]  # [[TN, FP], [FN, TP]]

    def as_dict(self) -> dict:
        return asdict(self)


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal error rate: the operating point where false-positive and false-negative rates are equal."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def ece(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if m.any():
            total += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(total)


def binary_report(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> BinaryReport:
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(set(labels.tolist())) == 2
    return BinaryReport(
        n=int(len(labels)),
        n_fake=int(labels.sum()),
        threshold=float(threshold),
        accuracy=(tp + tn) / len(labels) if len(labels) else 0.0,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=float(roc_auc_score(labels, probs)) if both else float("nan"),
        eer=eer(labels, probs) if both else float("nan"),
        fpr=fp / (fp + tn) if fp + tn else 0.0,
        fnr=fn / (fn + tp) if fn + tp else 0.0,
        ece=ece(labels, probs),
        confusion=[[tn, fp], [fn, tp]],
    )


def plot_roc(ax, curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:  # type: ignore[no-untyped-def]
    for name, (labels, scores) in curves.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, lw=1.4, label=f"{name} (AUC {roc_auc_score(labels, scores):.3f})")
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8, loc="lower right")


def plot_reliability(ax, labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> None:  # type: ignore[no-untyped-def]
    edges = np.linspace(0, 1, bins + 1)
    centers, freqs = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if m.sum() >= 5:
            centers.append(probs[m].mean())
            freqs.append(labels[m].mean())
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
    ax.plot(centers, freqs, marker="o", lw=1.4)
    ax.set_xlabel("Predicted P(fake)")
    ax.set_ylabel("Observed fraction fake")
