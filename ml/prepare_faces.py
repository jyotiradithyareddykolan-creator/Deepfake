"""Extract aligned face crops from the FF++ subset and cache backbone embeddings.

Uses exactly the inference code path (deepfake_detector.media.sample_frames, FaceDetector, align_crop) so that
training and serving preprocessing cannot drift apart.

Output: data/features/vision/<split>.npz
  effnet_b0 (N, 1280), clip_vit_b16 (N, 768)  float16 embeddings of each face crop (8 frames per video)
  label, method, video_id, frame_index
Test-split crops are also written as PNG for error analysis.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from deepfake_detector.media import sample_frames
from deepfake_detector.vision.backbones import build_backbone
from deepfake_detector.vision.faces import FaceDetector, align_crop

FRAMES_PER_VIDEO = 8


def detect_split(vids: list[dict], frames: int, detector: FaceDetector, split: str) -> tuple[np.ndarray, list[dict]]:
    crops: list[np.ndarray] = []
    meta: list[dict] = []
    no_face = 0
    t0 = time.time()
    for k, r in enumerate(vids):
        for fr in sample_frames(Path(r["path"]), frames):
            faces = detector.detect(fr.rgb)
            if not faces:
                no_face += 1
                continue
            face = align_crop(fr.rgb, faces[0])  # largest face: the manipulated subject in FF++
            crops.append(face.crop)  # type: ignore[arg-type]
            meta.append({"label": int(r["label"]), "method": r["method"], "video_id": r["video_id"],
                         "frame_index": fr.index})
        if (k + 1) % 50 == 0:
            print(f"  {split}: {k + 1}/{len(vids)} videos, {len(crops)} crops, {time.time() - t0:.0f}s", flush=True)
    print(f"{split}: {len(crops)} crops from {len(vids)} videos; {no_face} sampled frames had no face", flush=True)
    return np.stack(crops), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/raw/ffpp/manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/features/vision"))
    ap.add_argument("--backbones", nargs="+", default=["effnet_b0", "clip_vit_b16"])
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    detector = FaceDetector()
    backbones: dict = {}

    # Every stage is checkpointed (crops, then each backbone) so an interrupted run resumes where it stopped.
    for split in args.splits:
        final = args.out / f"{split}.npz"
        if final.exists():
            print(f"{final} exists, skipping")
            continue
        crops_file = args.out / f"{split}_crops.npz"
        if crops_file.exists():
            with np.load(crops_file) as d:
                crops = d["crops"]
                meta = [{"label": int(a), "method": str(b), "video_id": str(c), "frame_index": int(e)}
                        for a, b, c, e in zip(d["label"], d["method"], d["video_id"], d["frame_index"], strict=True)]
        else:
            crops, meta = detect_split([r for r in rows if r["split"] == split], FRAMES_PER_VIDEO, detector, split)
            np.savez(crops_file, crops=crops, label=np.array([m["label"] for m in meta], np.int8),
                     method=np.array([m["method"] for m in meta]), video_id=np.array([m["video_id"] for m in meta]),
                     frame_index=np.array([m["frame_index"] for m in meta], np.int32))
            if split == "test":
                png_dir = args.out / "test_crops"
                png_dir.mkdir(parents=True, exist_ok=True)
                for c, m in zip(crops, meta, strict=True):
                    cv2.imwrite(str(png_dir / f"{m['method']}__{m['video_id']}__{m['frame_index']}.png"),
                                cv2.cvtColor(c, cv2.COLOR_RGB2BGR))

        feats = {}
        for key in args.backbones:
            emb_file = args.out / f"{split}_{key}.npy"
            if not emb_file.exists():
                if key not in backbones:
                    backbones[key] = build_backbone(key)
                t1 = time.time()
                np.save(emb_file, backbones[key].embed(list(crops)).astype(np.float16))
                print(f"  {split}/{key}: {len(crops)} crops in {time.time() - t1:.0f}s", flush=True)
            feats[key] = np.load(emb_file)
        np.savez(final, **feats,
                 label=np.array([m["label"] for m in meta], np.int8),
                 method=np.array([m["method"] for m in meta]),
                 video_id=np.array([m["video_id"] for m in meta]),
                 frame_index=np.array([m["frame_index"] for m in meta], np.int32))
        for key in args.backbones:
            (args.out / f"{split}_{key}.npy").unlink()
        crops_file.unlink()
        print(f"wrote {final}", flush=True)


if __name__ == "__main__":
    main()
