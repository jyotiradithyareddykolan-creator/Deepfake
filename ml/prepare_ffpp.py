"""Download a balanced, leakage-safe subset of FaceForensics++ (c23) and write a manifest.

Source: Hugging Face mirror ``bitmind/FaceForensicsC23`` (FaceForensics++ c23 videos). FaceForensics++ is
released for non-commercial research use under the FaceForensics Terms of Use; see docs/DATASETS.md.

Leakage control: the *official* FF++ split files (pairs of source ids) are used. A fake ``A_B`` is built
from target video A and source identity B; both A and B belong to the same official split pair, so no
identity or source video appears in more than one of train / val / test.

Usage:
    python -m ml.prepare_ffpp --pairs-train 120 --pairs-val 35 --pairs-test 70
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml.remote_zip import RangeFile

ZIP_URL = "https://huggingface.co/datasets/bitmind/FaceForensicsC23/resolve/main/FaceForensics%2B%2B_C23.zip"
SPLIT_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
PREFIX = "FaceForensics++_C23"
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]


def load_split(name: str) -> list[tuple[str, str]]:
    with urllib.request.urlopen(SPLIT_URL.format(name), timeout=60) as r:
        return [tuple(p) for p in json.load(r)]  # type: ignore[misc]


def plan(n_pairs: dict[str, int], seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for split, n in n_pairs.items():
        pairs = load_split(split)
        rng.shuffle(pairs)
        pairs = pairs[:n]
        reals = [vid for pair in pairs for vid in pair]
        for vid in reals:
            rows.append({"split": split, "label": "0", "method": "real", "video_id": vid, "source_ids": vid,
                         "member": f"{PREFIX}/real/{vid}.mp4"})
        # One fake per real, methods assigned round-robin so every method is equally represented.
        fakes = [f"{a}_{b}" for a, b in pairs] + [f"{b}_{a}" for a, b in pairs]
        rng.shuffle(fakes)
        for i, fid in enumerate(fakes):
            m = METHODS[i % len(METHODS)]
            rows.append({"split": split, "label": "1", "method": m, "video_id": fid, "source_ids": fid,
                         "member": f"{PREFIX}/fake/{m}/{fid}.mp4"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/ffpp"))
    ap.add_argument("--pairs-train", type=int, default=120)
    ap.add_argument("--pairs-val", type=int, default=35)
    ap.add_argument("--pairs-test", type=int, default=70)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    rows = plan({"train": args.pairs_train, "val": args.pairs_val, "test": args.pairs_test}, args.seed)
    available = set(zipfile.ZipFile(RangeFile(ZIP_URL)).namelist())
    missing = [r for r in rows if r["member"] not in available]
    if missing:
        print(f"warning: {len(missing)} planned videos are absent from the archive and are skipped")
    rows = [r for r in rows if r["member"] in available]

    def fetch(chunk: list[dict[str, str]]) -> None:
        zf = zipfile.ZipFile(RangeFile(ZIP_URL))
        for r in chunk:
            dest = args.out / r["member"].removeprefix(PREFIX + "/")
            r["path"] = dest.as_posix()
            if dest.exists() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            with zf.open(r["member"]) as src, open(tmp, "wb") as dst:
                dst.write(src.read())
            tmp.replace(dest)

    chunks = [rows[i:: args.threads] for i in range(args.threads)]
    with ThreadPoolExecutor(args.threads) as ex:
        list(ex.map(fetch, chunks))

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "split", "label", "method", "video_id", "source_ids", "member"])
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault((r["split"], r["method"]), 0)
        by[(r["split"], r["method"])] += 1
    print(f"wrote {manifest} ({len(rows)} videos)")
    for k in sorted(by):
        print("  ", k, by[k])


if __name__ == "__main__":
    main()
