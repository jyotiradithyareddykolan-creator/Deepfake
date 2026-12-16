"""Train, select, calibrate and evaluate the audio head on cached features (see ml/prepare_audio.py).

Model selection uses ONLY the ASVspoof dev ("val") partition. The ASVspoof eval partition (unseen attacks
A07-A19) and In-the-Wild are scored once, after selection, and are never used to tune anything.

    python -m ml.train_audio
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deepfake_detector.heads import Calibrator, HeadArtifact
from ml.common import C_GRID, SEED, environment, fit_head, fmt, write_json
from ml.metrics import binary_report, eer, plot_reliability, plot_roc
from ml.prepare_audio import WINDOW_S


def load(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def features(d: dict[str, np.ndarray], cand: str) -> np.ndarray:
    if cand == "spectral":
        return d["spec"].astype(np.float32)
    return d["w2v"][:, int(cand.split("_")[-1]), :].astype(np.float32)


def tie_break(r: dict) -> tuple[float, float]:
    """Lowest val EER; on a tie prefer the smaller C (stronger L2 penalty, the simpler model)."""
    return (round(r["val_eer"], 6), r["C"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/audio"))
    ap.add_argument("--models", type=Path, default=Path("artifacts/models"))
    ap.add_argument("--reports", type=Path, default=Path("reports/audio"))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    tr, va, te = (load(args.features / f"{s}.npz") for s in ("train", "val", "test"))
    itw = load(args.features / "itw.npz") if (args.features / "itw.npz").exists() else None
    ytr, yva = tr["label"].astype(int), va["label"].astype(int)
    n_layers = tr["w2v"].shape[1]
    candidates = ["spectral"] + [f"w2v_layer_{i}" for i in range(n_layers)]

    # ---------------------------------------------------------------- model selection on val
    sweep: list[dict] = []
    for cand in candidates:
        xtr, xva = features(tr, cand), features(va, cand)
        for C in C_GRID:
            h = fit_head(xtr, ytr, C)
            sweep.append({"candidate": cand, "C": C, "val_eer": eer(yva, h.logits(xva)),
                          "train_eer": eer(ytr, h.logits(xtr))})
        best_c = min((r for r in sweep if r["candidate"] == cand), key=tie_break)
        print(f"{cand:14s} best C={best_c['C']:<6} val EER={best_c['val_eer']:.4f}", flush=True)
    best = min(sweep, key=tie_break)
    baseline = min((r for r in sweep if r["candidate"] == "spectral"), key=tie_break)
    print(f"selected: {best}")

    cand, C = best["candidate"], best["C"]
    head = fit_head(features(tr, cand), ytr, C)
    cal = Calibrator.fit(head.logits(features(va, cand)), yva)
    base_head = fit_head(features(tr, "spectral"), ytr, baseline["C"])
    base_cal = Calibrator.fit(base_head.logits(features(va, "spectral")), yva)

    # ---------------------------------------------------------------- learning curve (train size)
    lc = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        idx = rng.permutation(len(ytr))[: max(50, int(frac * len(ytr)))]
        h = fit_head(features(tr, cand)[idx], ytr[idx], C)
        lc.append({"fraction": frac, "n": int(len(idx)), "train_eer": eer(ytr[idx], h.logits(features(tr, cand)[idx])),
                   "val_eer": eer(yva, h.logits(features(va, cand)))})

    # ---------------------------------------------------------------- final evaluation (once)
    def evaluate(d: dict[str, np.ndarray], h, c: Calibrator, name: str) -> tuple[dict, np.ndarray]:  # type: ignore[no-untyped-def]
        p = c.prob(h.logits(features(d, name)))
        return binary_report(d["label"].astype(int), p).as_dict(), p

    results: dict[str, dict] = {}
    scores: dict[str, np.ndarray] = {}
    sets = {"asvspoof_val": va, "asvspoof_eval": te} | ({"in_the_wild": itw} if itw is not None else {})
    for sname, d in sets.items():
        results[f"{sname}/selected"], scores[sname] = evaluate(d, head, cal, cand)
        results[f"{sname}/baseline_spectral"], _ = evaluate(d, base_head, base_cal, "spectral")

    per_attack = {}
    te_y = te["label"].astype(int)
    for att in sorted(set(te["attack"].tolist())):
        m = te["attack"] == att
        p = scores["asvspoof_eval"][m]
        if att in ("-", "bonafide") or te_y[m].max() == 0:
            per_attack[att] = {"n": int(m.sum()), "false_positive_rate": float((p >= 0.5).mean())}
        else:
            bona = scores["asvspoof_eval"][te_y == 0]
            yy = np.r_[np.zeros(len(bona)), np.ones(m.sum())]
            per_attack[att] = {"n": int(m.sum()), "detection_rate": float((p >= 0.5).mean()),
                               "eer_vs_bonafide": eer(yy, np.r_[bona, p])}

    # ---------------------------------------------------------------- artifacts
    splits = {"train": tr, "val": va, "test": te} | ({"itw": itw} if itw is not None else {})
    card = {
        "name": "Voice-spoofing head v1",
        "feature": "w2v_layer" if cand.startswith("w2v") else "spectral",
        "layer": int(cand.split("_")[-1]) if cand.startswith("w2v") else None,
        "backbone": "facebook/wav2vec2-base" if cand.startswith("w2v") else "spectral statistics (librosa)",
        "head": f"standardise + L2 logistic regression (C={C}, class_weight=balanced) + Platt calibration",
        "trained_on": "ASVspoof 2019 LA train partition (bonafide + attacks A01-A06), silence-trimmed, "
                      f"centre {WINDOW_S:g} s crop; calibrated on the ASVspoof 2019 LA dev partition",
        "data": {k: {"n": int(len(v["label"])), "n_fake": int(v["label"].sum())}
                 for k, v in splits.items()},
        "selection": {"criterion": "lowest dev EER over feature candidates x C grid", "best": best,
                      "baseline_spectral": baseline},
        "calibration": {"method": "platt", "a": cal.a, "b": cal.b},
        "headline_metrics": {
            "asvspoof_eval_eer": results["asvspoof_eval/selected"]["eer"],
            "asvspoof_eval_auc": results["asvspoof_eval/selected"]["roc_auc"],
            **({"in_the_wild_eer": results["in_the_wild/selected"]["eer"],
                "in_the_wild_auc": results["in_the_wild/selected"]["roc_auc"]} if itw is not None else {}),
        },
        "limitations": [
            "Trained on English read speech from ASVspoof 2019 (2019-era TTS/VC systems).",
            "Performance on In-the-Wild shows the domain gap to real recordings.",
            "Codec/telephone channels and music/background noise are not represented in training.",
        ],
        "environment": environment(),
    }
    HeadArtifact.save(args.models / "audio_head", head.mean, head.scale, head.coef, head.intercept, cal, card)
    args.reports.mkdir(parents=True, exist_ok=True)
    write_json(args.reports / "metrics.json", {"results": results, "per_attack": per_attack, "sweep": sweep,
                                               "learning_curve": lc, "card": card})
    np.savez(args.features / "scores.npz", **{f"{k}_p": v for k, v in scores.items()},
             **{f"{k}_y": d["label"] for k, d in sets.items()})

    # ---------------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    layer_best = [min(r["val_eer"] for r in sweep if r["candidate"] == f"w2v_layer_{i}") for i in range(n_layers)]
    axes[0].plot(range(n_layers), layer_best, marker="o", label="wav2vec2 layer")
    axes[0].axhline(baseline["val_eer"], color="#b5542c", ls="--", label="spectral baseline")
    axes[0].set_xlabel("wav2vec2-base layer")
    axes[0].set_ylabel("dev EER (lower is better)")
    axes[0].set_title("Validation curve: representation")
    axes[0].legend(fontsize=8)
    cs = [r for r in sweep if r["candidate"] == cand]
    axes[1].semilogx([r["C"] for r in cs], [r["val_eer"] for r in cs], marker="o", label="dev")
    axes[1].semilogx([r["C"] for r in cs], [r["train_eer"] for r in cs], marker="o", label="train")
    axes[1].set_xlabel("C (inverse L2 strength)")
    axes[1].set_ylabel("EER")
    axes[1].set_title(f"Validation curve: regularisation ({cand})")
    axes[1].legend(fontsize=8)
    axes[2].plot([r["n"] for r in lc], [r["val_eer"] for r in lc], marker="o", label="dev")
    axes[2].plot([r["n"] for r in lc], [r["train_eer"] for r in lc], marker="o", label="train")
    axes[2].set_xlabel("training clips")
    axes[2].set_ylabel("EER")
    axes[2].set_title("Learning curve")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.reports / "curves.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    plot_roc(axes[0], {name: (d["label"].astype(int), scores[name]) for name, d in sets.items()})
    axes[0].set_title("ROC (selected audio model)")
    plot_reliability(axes[1], te_y, scores["asvspoof_eval"])
    axes[1].set_title("Reliability, ASVspoof eval")
    fig.tight_layout()
    fig.savefig(args.reports / "roc_reliability.png", dpi=120)
    plt.close(fig)

    lines = ["| set | model | AUC | EER | acc | precision | recall | F1 | FPR | FNR | ECE |", "|" + "---|" * 11]
    for k, r in results.items():
        s, m = k.split("/")
        lines.append(f"| {s} | {m} | {fmt(r['roc_auc'])} | {fmt(r['eer'])} | {fmt(r['accuracy'])} | "
                     f"{fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['fpr'])} | "
                     f"{fmt(r['fnr'])} | {fmt(r['ece'])} |")
    (args.reports / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
