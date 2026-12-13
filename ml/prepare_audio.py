"""Sample audio clips, apply the inference-time preprocessing and cache features for head training.

Datasets (see docs/DATASETS.md):
  * ASVspoof 2019 LA (HF mirror ``Bisher/ASVspoof_2019_LA``). Official train / dev / eval partitions have
    disjoint speakers; eval contains attacks A07-A19 that never appear in train/dev (A16/A19 reuse A04/A06).
  * In-the-Wild (``SpeechAntiSpoofingBenchmarks/InTheWild``): real-world clips, used only as an
    out-of-domain test set.

Output: data/features/audio/<split>.npz with
  w2v   (N, 13, 768) float16  time-pooled wav2vec2-base hidden states for every layer
  spec  (N, D) float32        spectral statistics baseline features
  label (N,)  1 = spoof/fake, plus attack / speaker / utt ids for error analysis
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from omnimedia.audio.features import SR, Wav2Vec2Embedder, center_crop, spectral_stats, trim_silence

WINDOW_S = 4.0


def decode(audio_cell: dict) -> np.ndarray:
    y, sr = sf.read(io.BytesIO(audio_cell["bytes"]), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def asv_meta(path: Path) -> list[dict]:
    t = pq.read_table(path, columns=["speaker_id", "audio_file_name", "system_id", "key"]).to_pylist()
    return [{"row": i, "speaker": r["speaker_id"], "utt": r["audio_file_name"], "attack": r["system_id"],
             "label": int(r["key"])} for i, r in enumerate(t)]


def itw_meta(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        t = pq.read_table(p, columns=["path", "label", "notes"]).to_pylist()
        for i, r in enumerate(t):
            notes = json.loads(r["notes"]) if r.get("notes") else {}
            rows.append({"file": p, "row": i, "speaker": notes.get("speaker", ""), "utt": r["path"],
                         "attack": "itw", "label": int(r["label"])})
    return rows


def stratified(rows: list[dict], n_real: int, n_fake: int, rng: np.random.Generator) -> list[dict]:
    real = [r for r in rows if r["label"] == 0]
    fake = [r for r in rows if r["label"] == 1]
    real = [real[i] for i in rng.permutation(len(real))[:n_real]]
    # spread the fake budget evenly over attack systems
    by_attack: dict[str, list[dict]] = {}
    for r in fake:
        by_attack.setdefault(r["attack"], []).append(r)
    per = int(np.ceil(n_fake / len(by_attack)))
    chosen: list[dict] = []
    for _, group in sorted(by_attack.items()):
        chosen += [group[i] for i in rng.permutation(len(group))[:per]]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))[:n_fake]]
    return sorted(real + chosen, key=lambda r: (str(r.get("file", "")), r["row"]))


def iter_audio(rows: list[dict], default_file: Path | None):
    """Yield (row, waveform) reading only the needed parquet row groups."""
    by_file: dict[Path, list[dict]] = {}
    for r in rows:
        by_file.setdefault(Path(r.get("file") or default_file), []).append(r)
    for f, frs in by_file.items():
        pf = pq.ParquetFile(f)
        wanted = {r["row"]: r for r in frs}
        offset = 0
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            hits = [i for i in range(offset, offset + n) if i in wanted]
            if hits:
                col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
                for i in hits:
                    yield wanted[i], decode(col[i - offset])
            offset += n


def extract(rows: list[dict], default_file: Path | None, out: Path, embedder: Wav2Vec2Embedder) -> None:
    w2v, spec, meta = [], [], []
    t0 = time.time()
    for k, (r, y) in enumerate(iter_audio(rows, default_file)):
        y = center_crop(trim_silence(y), WINDOW_S)
        w2v.append(embedder.all_layers([y])[0].astype(np.float16))
        spec.append(spectral_stats(y))
        meta.append(r)
        if (k + 1) % 250 == 0:
            rate = (k + 1) / (time.time() - t0)
            print(f"  {out.stem}: {k + 1}/{len(rows)}  {rate:.1f} clips/s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w2v=np.stack(w2v), spec=np.stack(spec),
             label=np.array([m["label"] for m in meta], np.int8),
             attack=np.array([m["attack"] for m in meta]), speaker=np.array([m["speaker"] for m in meta]),
             utt=np.array([str(m["utt"]) for m in meta]))
    print(f"wrote {out} ({len(meta)} clips, {time.time() - t0:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/features/audio"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "itw"])
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all sample budgets (quick runs)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    emb = Wav2Vec2Embedder()
    s = args.scale
    asv = args.raw / "asvspoof2019_la"
    budgets = {
        "train": (asv / "train.parquet", int(2580 * s), int(5160 * s)),
        "val": (asv / "validation.parquet", int(1200 * s), int(1200 * s)),
        "test": (asv / "test.parquet", int(2000 * s), int(2600 * s)),
    }
    for split in args.splits:
        if split == "itw":
            files = sorted((args.raw / "in_the_wild").glob("test-*.parquet"))
            rows = stratified(itw_meta(files), int(1500 * s), int(1500 * s), rng)
            extract(rows, None, args.out / "itw.npz", emb)
        else:
            path, n_real, n_fake = budgets[split]
            rows = stratified(asv_meta(path), n_real, n_fake, rng)
            extract(rows, path, args.out / f"{split}.npz", emb)


if __name__ == "__main__":
    main()
