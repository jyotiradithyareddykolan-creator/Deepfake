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

from deepfake_detector.audio.features import SR, Wav2Vec2Embedder, center_crop, spectral_stats, trim_silence

WINDOW_S = 2.0  # must match Settings.audio_window_s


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


CHUNK = 500
BATCH = 16


def embed_batch(embedder: Wav2Vec2Embedder, clips: list[np.ndarray]) -> np.ndarray:
    """Full-length (WINDOW_S) clips are batched; shorter clips run alone so no padding enters the encoder."""
    out: list[np.ndarray | None] = [None] * len(clips)
    full = [i for i, y in enumerate(clips) if len(y) == int(WINDOW_S * SR)]
    for b in range(0, len(full), BATCH):
        idx = full[b:b + BATCH]
        feats = embedder.all_layers([clips[i] for i in idx])
        for j, i in enumerate(idx):
            out[i] = feats[j]
    for i, y in enumerate(clips):
        if out[i] is None:
            out[i] = embedder.all_layers([y])[0]
    return np.stack(out).astype(np.float16)  # type: ignore[arg-type]


def extract(rows: list[dict], default_file: Path | None, out: Path, embedder: Wav2Vec2Embedder) -> None:
    """Process in chunks of CHUNK clips, each saved to its own part file, so an interrupted run resumes."""
    if out.exists():
        print(f"{out} exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_chunks = (len(rows) + CHUNK - 1) // CHUNK
    parts = []
    for c in range(n_chunks):
        part = out.with_name(f"{out.stem}.part{c:03d}.npz")
        parts.append(part)
        if part.exists():
            continue
        clips, meta = [], []
        for r, y in iter_audio(rows[c * CHUNK:(c + 1) * CHUNK], default_file):
            clips.append(center_crop(trim_silence(y), WINDOW_S))
            meta.append(r)
        np.savez(part, w2v=embed_batch(embedder, clips), spec=np.stack([spectral_stats(y) for y in clips]),
                 label=np.array([m["label"] for m in meta], np.int8),
                 attack=np.array([m["attack"] for m in meta]), speaker=np.array([m["speaker"] for m in meta]),
                 utt=np.array([str(m["utt"]) for m in meta]))
        print(f"  {out.stem}: chunk {c + 1}/{n_chunks} done, {time.time() - t0:.0f}s", flush=True)
    loaded = []
    for p in parts:
        with np.load(p) as d:  # close each file before deleting it (Windows keeps open files locked)
            loaded.append({k: d[k] for k in d.files})
    np.savez(out, **{k: np.concatenate([d[k] for d in loaded]) for k in loaded[0]})
    for p in parts:
        p.unlink()
    print(f"wrote {out} ({sum(len(d['label']) for d in loaded)} clips, {time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/features/audio"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "itw"])
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all sample budgets (quick runs)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    emb = Wav2Vec2Embedder()
    s = args.scale
    asv = args.raw / "asvspoof2019_la"
    # Balanced budgets sized for a laptop CPU (~0.6 s per clip). Test: 80 clips per eval attack (13 attacks).
    budgets = {
        "train": (asv / "train.parquet", int(1500 * s), int(1500 * s)),
        "val": (asv / "validation.parquet", int(600 * s), int(600 * s)),
        "test": (asv / "test.parquet", int(1040 * s), int(1040 * s)),
    }
    split_ids = {"train": 0, "val": 1, "test": 2, "itw": 3}
    for split in args.splits:
        # per-split random stream: resuming or skipping one split never changes another split's sample
        rng = np.random.default_rng([args.seed, split_ids[split]])
        if split == "itw":
            files = sorted((args.raw / "in_the_wild").glob("test-*.parquet"))
            rows = stratified(itw_meta(files), int(600 * s), int(600 * s), rng)
            extract(rows, None, args.out / "itw.npz", emb)
        else:
            path, n_real, n_fake = budgets[split]
            rows = stratified(asv_meta(path), n_real, n_fake, rng)
            extract(rows, path, args.out / f"{split}.npz", emb)


if __name__ == "__main__":
    main()
