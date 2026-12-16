"""Train, select, calibrate and evaluate the face-manipulation head on cached crop embeddings.

Selection (backbone, C, frame->video aggregation) uses ONLY the FF++ val split; test is scored once.
Video-level metrics are the primary result: one decision per video, not per frame.

    python -m ml.train_vision
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detector.heads import Calibrator, HeadArtifact
from deepfake_detector.vision.aggregate import AGGREGATIONS, aggregate
from deepfake_detector.vision.backbones import BACKBONES
from ml.common import C_GRID, SEED, environment, fit_head, fmt, write_json
from ml.metrics import binary_report, plot_reliability, plot_roc

BACKBONE_NAMES = {"effnet_b0": "timm/efficientnet_b0.ra_in1k (ImageNet), frozen",
                  "clip_vit_b16": "openai/clip-vit-base-patch16 vision tower, frozen"}


def load(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def video_level(d: dict[str, np.ndarray], frame_logits: np.ndarray, method: str
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vids = np.unique(d["video_id"])
    agg, y, meth = [], [], []
    for v in vids:
        m = d["video_id"] == v
        agg.append(aggregate(frame_logits[m], method))
        y.append(int(d["label"][m][0]))
        meth.append(d["method"][m][0])
    return vids, np.array(agg), np.array(y), np.array(meth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/vision"))
    ap.add_argument("--models", type=Path, default=Path("artifacts/models"))
    ap.add_argument("--reports", type=Path, default=Path("reports/vision"))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    tr, va, te = (load(args.features / f"{s}.npz") for s in ("train", "val", "test"))
    keys = [k for k in BACKBONES if k in tr]
    ytr, yva = tr["label"].astype(int), va["label"].astype(int)

    # ------------------------------------------------------------ selection on val (video-level AUC)
    sweep = []
    for key in keys:
        xtr, xva = tr[key].astype(np.float32), va[key].astype(np.float32)
        for C in C_GRID:
            h = fit_head(xtr, ytr, C)
            lv = h.logits(xva)
            row = {"backbone": key, "C": C, "val_frame_auc": float(roc_auc_score(yva, lv)),
                   "train_frame_auc": float(roc_auc_score(ytr, h.logits(xtr)))}
            for agg in AGGREGATIONS:
                _, s, y, _ = video_level(va, lv, agg)
                row[f"val_video_auc_{agg}"] = float(roc_auc_score(y, s))
            sweep.append(row)
            print(f"{key:13s} C={C:<6} frame AUC={row['val_frame_auc']:.4f} video AUC(mean)="
                  f"{row['val_video_auc_mean']:.4f}", flush=True)
    best = max(sweep, key=lambda r: (r["val_video_auc_mean"], -r["C"]))
    key, C = best["backbone"], best["C"]
    agg_method = max(AGGREGATIONS, key=lambda a: best[f"val_video_auc_{a}"])
    print(f"selected backbone={key} C={C} aggregation={agg_method}")

    heads = {k: fit_head(tr[k].astype(np.float32), ytr,
                         max((r for r in sweep if r["backbone"] == k), key=lambda r: r["val_video_auc_mean"])["C"])
             for k in keys}
    head = heads[key]
    frame_cal = Calibrator.fit(head.logits(va[key]), yva)
    _, va_agg, va_vy, _ = video_level(va, head.logits(va[key]), agg_method)
    video_cal = Calibrator.fit(va_agg, va_vy)

    # ------------------------------------------------------------ learning curve over #training videos
    tr_vids = np.unique(tr["video_id"])
    lc = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        chosen = set(rng.permutation(tr_vids)[: max(10, int(frac * len(tr_vids)))].tolist())
        m = np.array([v in chosen for v in tr["video_id"]])
        h = fit_head(tr[key][m].astype(np.float32), ytr[m], C)
        _, s, y, _ = video_level(va, h.logits(va[key]), agg_method)
        _, s_tr, y_tr, _ = video_level({k: v[m] for k, v in tr.items()}, h.logits(tr[key][m]), agg_method)
        lc.append({"fraction": frac, "videos": len(chosen), "val_video_auc": float(roc_auc_score(y, s)),
                   "train_video_auc": float(roc_auc_score(y_tr, s_tr))})

    # ------------------------------------------------------------ final evaluation (once)
    results: dict[str, dict] = {}
    video_scores: dict[str, tuple] = {}
    for k in keys:
        h = heads[k]
        fc = Calibrator.fit(h.logits(va[k]), yva)
        _, a, yy, _ = video_level(va, h.logits(va[k]), agg_method)
        vc = Calibrator.fit(a, yy)
        for sname, d in (("val", va), ("test", te)):
            lf = h.logits(d[k])
            results[f"{sname}/frame/{k}"] = binary_report(d["label"].astype(int), fc.prob(lf)).as_dict()
            vids, s, y, meth = video_level(d, lf, agg_method)
            pv = vc.prob(s)
            results[f"{sname}/video/{k}"] = binary_report(y, pv).as_dict()
            video_scores[f"{sname}/{k}"] = (vids, pv, y, meth)

    vids, pv, y, meth = video_scores[f"test/{key}"]
    per_method = {}
    for mth in sorted(set(meth.tolist())):
        m = meth == mth
        per_method[mth] = ({"videos": int(m.sum()), "false_positive_rate": float((pv[m] >= 0.5).mean())}
                           if mth == "real" else
                           {"videos": int(m.sum()), "detection_rate": float((pv[m] >= 0.5).mean()),
                            "auc_vs_real": float(roc_auc_score(
                                np.r_[np.zeros((meth == "real").sum()), np.ones(m.sum())],
                                np.r_[pv[meth == "real"], pv[m]]))})
    order = np.argsort(pv)
    false_neg = [(str(vids[i]), str(meth[i]), float(pv[i])) for i in order if y[i] == 1][:10]
    false_pos = [(str(vids[i]), str(meth[i]), float(pv[i])) for i in order[::-1] if y[i] == 0][:10]

    # ------------------------------------------------------------ artifacts
    hv = results[f"test/video/{key}"]
    card = {
        "name": "Face-manipulation head v1",
        "backbone_key": key,
        "backbone": BACKBONE_NAMES[key],
        "head": f"standardise + L2 logistic regression (C={C}, class_weight=balanced) + Platt calibration",
        "aggregation": agg_method,
        "video_calibration": {"a": video_cal.a, "b": video_cal.b},
        "trained_on": "FaceForensics++ c23 subset (official split): real YouTube videos and Deepfakes, Face2Face, "
                      "FaceSwap, NeuralTextures, FaceShifter fakes; aligned face crops, 8 frames per training video",
        "data": {s: {"crops": int(len(d["label"])), "videos": int(len(np.unique(d["video_id"]))),
                     "fake_videos": int(len({v for v, lab in zip(d["video_id"], d["label"], strict=True) if lab}))}
                 for s, d in (("train", tr), ("val", va), ("test", te))},
        "selection": {"criterion": "highest val video-level ROC-AUC over backbone x C; aggregation by val AUC",
                      "best": best},
        "calibration": {"frame": {"a": frame_cal.a, "b": frame_cal.b}, "video": {"a": video_cal.a, "b": video_cal.b}},
        "headline_metrics": {"ffpp_test_video_auc": hv["roc_auc"], "ffpp_test_video_accuracy": hv["accuracy"],
                             "ffpp_test_video_eer": hv["eer"]},
        "limitations": [
            "Only face-swap / reenactment methods from FaceForensics++ are represented; diffusion-generated faces "
            "and newer generators were not in training.",
            "c23 (light) compression only; heavy social-media re-encoding is out of distribution.",
            "Training videos are mostly frontal, single-subject YouTube news/talk footage.",
        ],
        "environment": environment(),
    }
    HeadArtifact.save(args.models / "vision_head", head.mean, head.scale, head.coef, head.intercept, frame_cal, card)
    args.reports.mkdir(parents=True, exist_ok=True)
    write_json(args.reports / "metrics.json", {"results": results, "per_method": per_method, "sweep": sweep,
                                               "learning_curve": lc, "false_negatives": false_neg,
                                               "false_positives": false_pos, "card": card})
    np.savez(args.features / "scores.npz",
             **{f"{s}_p": video_scores[f"{s}/{key}"][1] for s in ("val", "test")},
             **{f"{s}_y": video_scores[f"{s}/{key}"][2] for s in ("val", "test")})

    # ------------------------------------------------------------ figures
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for k in keys:
        rows = [r for r in sweep if r["backbone"] == k]
        axes[0].semilogx([r["C"] for r in rows], [r["val_video_auc_mean"] for r in rows], marker="o", label=f"{k} val")
        axes[0].semilogx([r["C"] for r in rows], [r["train_frame_auc"] for r in rows], ls="--",
                         label=f"{k} train (frame)")
    axes[0].set_xlabel("C (inverse L2 strength)")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Validation curve")
    axes[0].legend(fontsize=7)
    vals = [best[f"val_video_auc_{a}"] for a in AGGREGATIONS]
    axes[1].bar(AGGREGATIONS, vals, color="#4a6b8a")
    axes[1].set_ylim(0.5, 1.0)  # chance level as the baseline, so bar heights are not exaggerated
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    axes[1].set_title("Frame->video aggregation (val AUC)")
    axes[2].plot([r["videos"] for r in lc], [r["val_video_auc"] for r in lc], marker="o", label="val")
    axes[2].plot([r["videos"] for r in lc], [r["train_video_auc"] for r in lc], marker="o", label="train")
    axes[2].set_xlabel("training videos")
    axes[2].set_ylabel("video ROC-AUC")
    axes[2].set_title("Learning curve")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.reports / "curves.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    plot_roc(axes[0], {f"{k} video": (video_scores[f"test/{k}"][2], video_scores[f"test/{k}"][1]) for k in keys})
    axes[0].set_title("ROC, FF++ test (video level)")
    plot_reliability(axes[1], y, pv)
    axes[1].set_title("Reliability, test videos")
    cm = np.array(hv["confusion"])
    axes[2].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[2].text(j, i, str(v), ha="center", va="center")
    axes[2].set_xticks([0, 1], ["pred real", "pred fake"])
    axes[2].set_yticks([0, 1], ["real", "fake"])
    axes[2].set_title("Confusion, test videos @0.5")
    fig.tight_layout()
    fig.savefig(args.reports / "roc_reliability_confusion.png", dpi=120)
    plt.close(fig)

    header = "| split | level | backbone | AUC | EER | acc | precision | recall | F1 | FPR | FNR | ECE |"
    lines = [header, "|" + "---|" * 12]
    for k, r in results.items():
        s, lvl, b = k.split("/")
        lines.append(f"| {s} | {lvl} | {b} | {fmt(r['roc_auc'])} | {fmt(r['eer'])} | {fmt(r['accuracy'])} | "
                     f"{fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['fpr'])} | "
                     f"{fmt(r['fnr'])} | {fmt(r['ece'])} |")
    (args.reports / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(per_method)


if __name__ == "__main__":
    main()
