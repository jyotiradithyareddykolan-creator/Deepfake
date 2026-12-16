"""Compare late-fusion rules and pick the one the app uses.

There is no openly licensed dataset with independent per-modality manipulation labels (FakeAVCeleb is
request-only), so fusion is evaluated on *constructed* audio-visual pairs: calibrated video-level scores from
the FF++ visual head are paired with calibrated clip scores from the ASVspoof audio head, covering all four
cases (real+real, fake face only, fake voice only, both fake). A pair is "manipulated" if either part is.
This tests the fusion rule under independent modalities; it does not measure correlated real-world
audio-visual deepfakes. Rules are compared on validation pairs, then confirmed once on test pairs.

    python -m ml.evaluate_fusion
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from deepfake_detector.fusion import DESCRIPTIONS, _logit, apply_rule
from ml.common import SEED, fmt, write_json
from ml.metrics import binary_report

SCENARIOS = {"real face + real voice": (0, 0), "fake face only": (1, 0), "fake voice only": (0, 1),
             "both fake": (1, 1)}


def make_pairs(pv: np.ndarray, yv: np.ndarray, pa: np.ndarray, ya: np.ndarray, n_per: int,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vis, aud, lab, scen = [], [], [], []
    for k, (fv, fa) in enumerate(SCENARIOS.values()):
        # real+real gets 3x the samples so the pair set is class-balanced (3 fake scenarios vs 1 real)
        n = n_per * 3 if (fv, fa) == (0, 0) else n_per
        iv = rng.choice(np.flatnonzero(yv == fv), n)
        ia = rng.choice(np.flatnonzero(ya == fa), n)
        vis.append(pv[iv])
        aud.append(pa[ia])
        lab.append(np.full(n, int(fv or fa)))
        scen.append(np.full(n, k))
    return np.concatenate(vis), np.concatenate(aud), np.concatenate(lab), np.concatenate(scen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", type=Path, default=Path("data/features/vision/scores.npz"))
    ap.add_argument("--audio", type=Path, default=Path("data/features/audio/scores.npz"))
    ap.add_argument("--models", type=Path, default=Path("artifacts/models"))
    ap.add_argument("--reports", type=Path, default=Path("reports/fusion"))
    ap.add_argument("--pairs", type=int, default=1500, help="pairs per fake scenario")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    v, a = np.load(args.vision), np.load(args.audio)

    sets = {
        "val": make_pairs(v["val_p"], v["val_y"], a["asvspoof_val_p"], a["asvspoof_val_y"], args.pairs, rng),
        "test": make_pairs(v["test_p"], v["test_y"], a["asvspoof_eval_p"], a["asvspoof_eval_y"], args.pairs, rng),
    }
    pv, pa, y, _ = sets["val"]
    lr = LogisticRegression(alpha=1.0, max_iter=1000).fit(np.c_[_logit(pv), _logit(pa)], y)
    weights = [float(lr.coef_[0, 0]), float(lr.coef_[0, 1]), float(lr.intercept_[0])]

    results: dict[str, dict] = {}
    for split, (pv, pa, y, sc) in sets.items():
        for rule in ("mean", "max", "noisy_or", "logistic"):
            p = apply_rule(rule, pv, pa, weights if rule == "logistic" else None)
            rep = binary_report(y, p).as_dict()
            rep["recall_by_scenario"] = {name: float((p[sc == k] >= 0.5).mean())
                                         for k, name in enumerate(SCENARIOS)}
            results[f"{split}/{rule}"] = rep

    # Selection on validation: highest AUC, ties broken towards the simpler, parameter-free rule.
    simplicity = {"noisy_or": 0, "max": 1, "mean": 2, "logistic": 3}
    chosen = max(("mean", "max", "noisy_or", "logistic"),
                 key=lambda r: (round(results[f"val/{r}"]["roc_auc"], 3), -simplicity[r]))
    val = results[f"val/{chosen}"]
    rationale = (
        f"Chosen on constructed validation pairs: '{chosen}' (val AUC {val['roc_auc']:.3f}). "
        f"{DESCRIPTIONS[chosen]} Averaging is not used because it halves the evidence when only one modality is "
        f"manipulated: its recall on face-only fakes was "
        f"{results['val/mean']['recall_by_scenario']['fake face only']:.2f} versus "
        f"{results[f'val/{chosen}']['recall_by_scenario']['fake face only']:.2f} for '{chosen}'."
    )
    cfg = {"method": chosen, "weights": weights if chosen == "logistic" else None, "rationale": rationale,
           "evaluation": "constructed independent pairs (FF++ x ASVspoof); see reports/fusion",
           "test": {k.split("/")[1]: {m: results[k][m] for m in ("roc_auc", "eer", "accuracy", "fpr", "fnr")}
                    for k in results if k.startswith("test/")}}
    write_json(args.models / "fusion" / "fusion.json", cfg)
    write_json(args.reports / "metrics.json", {"results": results, "logistic_weights": weights, "chosen": chosen})

    fig, ax = plt.subplots(figsize=(10, 4.2))
    rules = ["mean", "max", "noisy_or", "logistic"]
    width = 0.2
    for i, rule in enumerate(rules):
        rec = results[f"test/{rule}"]["recall_by_scenario"]
        vals = [1 - rec["real face + real voice"]] + [rec[s] for s in list(SCENARIOS)[1:]]
        ax.bar(np.arange(4) + i * width, vals, width, label=rule)
    ax.set_xticks(np.arange(4) + 1.5 * width, ["specificity\n(real+real)", "recall\nface only", "recall\nvoice only",
                                                 "recall\nboth fake"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Fusion rules on constructed test pairs (threshold 0.5)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    args.reports.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.reports / "scenarios.png", dpi=120)
    plt.close(fig)

    lines = ["| split | rule | AUC | EER | acc | FPR | FNR | recall face-only | recall voice-only |", "|" + "---|" * 9]
    for k, r in results.items():
        s, rule = k.split("/")
        rs = r["recall_by_scenario"]
        lines.append(f"| {s} | {rule} | {fmt(r['roc_auc'])} | {fmt(r['eer'])} | {fmt(r['accuracy'])} | "
                     f"{fmt(r['fpr'])} | {fmt(r['fnr'])} | {fmt(rs['fake face only'])} | "
                     f"{fmt(rs['fake voice only'])} |")
    (args.reports / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(rationale)


if __name__ == "__main__":
    main()
