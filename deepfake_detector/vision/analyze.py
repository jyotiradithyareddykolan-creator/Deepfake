"""Visual branch: image and video face-manipulation analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from deepfake_detector.config import get_settings
from deepfake_detector.heads import Calibrator, HeadArtifact
from deepfake_detector.media import SampledFrame, load_image_rgb, sample_frames
from deepfake_detector.schemas import FaceEvidence, FrameScore, ModelInfo, TrackSummary, VisualResult
from deepfake_detector.vision import explain
from deepfake_detector.vision.aggregate import aggregate
from deepfake_detector.vision.backbones import build_backbone
from deepfake_detector.vision.faces import Face, FaceDetector, Track, align_crop, track_faces

log = logging.getLogger(__name__)

HEAD_DIR = "vision_head"
MIN_TRACK_COVERAGE = 0.25  # a track must appear in >= 25% of face-bearing frames to decide the video


class VisualAnalyzer:
    def __init__(self, models_dir: Path | None = None) -> None:
        s = get_settings()
        self.settings = s
        self.dir = (models_dir or s.models_dir) / HEAD_DIR
        self.artifact = HeadArtifact.load(self.dir)
        card = self.artifact.card
        self.backbone = build_backbone(card["backbone_key"]).eval()
        vc = card["video_calibration"]
        self.video_calibrator = Calibrator(vc["a"], vc["b"])
        self.aggregation = card["aggregation"]
        self.detector = FaceDetector(models_dir / "face_detection_yunet_2023mar.onnx" if models_dir else None)
        self.model_info = ModelInfo(
            name=card["name"], backbone=card["backbone"], trained_on=card["trained_on"],
            test_metrics=card.get("headline_metrics", {}), card=f"artifacts/models/{HEAD_DIR}/card.json",
        )
        log.info("visual model loaded: %s", card["name"])

    # ------------------------------------------------------------------ helpers
    def _raw_logits(self, crops: list[np.ndarray]) -> np.ndarray:
        return self.artifact.raw_logits(self.backbone.embed(crops))

    def _saliency(self, crop: np.ndarray) -> tuple[np.ndarray, str]:
        if hasattr(self.backbone, "cam_layer"):
            return explain.grad_cam(self.backbone, self.artifact.head, crop), "grad-cam"
        return explain.occlusion(self.backbone, self.artifact.head, crop), "occlusion"

    def _save_evidence(self, out_dir: Path, url_prefix: str, name: str, crop: np.ndarray,
                       explain_it: bool) -> tuple[str, str | None, str | None]:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{name}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        heat_url, method = None, None
        if explain_it:
            sal, method = self._saliency(crop)
            cv2.imwrite(str(out_dir / f"{name}_heat.png"),
                        cv2.cvtColor(explain.overlay(crop, sal), cv2.COLOR_RGB2BGR))
            heat_url = f"{url_prefix}/{name}_heat.png"
        return f"{url_prefix}/{name}.png", heat_url, method

    # ------------------------------------------------------------------ image
    def analyze_image(self, path: Path, out_dir: Path, url_prefix: str) -> VisualResult:
        rgb = load_image_rgb(path)
        faces = self.detector.detect(rgb)
        if not faces:
            return VisualResult(status="skipped", model=self.model_info, frames_sampled=1,
                                reason="No face detected. The visual model only assesses face manipulation, "
                                       "so this image is out of its scope.")
        faces = [align_crop(rgb, f) for f in faces[:4]]
        raw = self._raw_logits([f.crop for f in faces])  # type: ignore[misc]
        probs = self.artifact.calibrator.prob(raw)
        evidence = []
        for i, (f, p) in enumerate(zip(faces, probs, strict=True)):
            crop_url, heat_url, method = self._save_evidence(out_dir, url_prefix, f"face_{i}", f.crop,  # type: ignore[arg-type]
                                                             explain_it=True)
            evidence.append(FaceEvidence(frame_index=0, timestamp_s=0.0, track_id=i, p_fake=float(p),
                                         crop_url=crop_url, heatmap_url=heat_url, heatmap_method=method))
        return VisualResult(
            status="analyzed", p_fake=float(probs.max()), model=self.model_info, frames_sampled=1,
            frames_with_face=1,
            tracks=[TrackSummary(track_id=i, frames=1, p_fake=float(p), logit_std=0.0) for i, p in enumerate(probs)],
            frames=[FrameScore(frame_index=0, timestamp_s=0.0, p_fake=float(probs.max()), track_id=int(probs.argmax()),
                               face_box=faces[int(probs.argmax())].box)],
            evidence=evidence,
        )

    # ------------------------------------------------------------------ video
    def analyze_video(self, path: Path, out_dir: Path, url_prefix: str) -> VisualResult:
        frames = sample_frames(path, self.settings.video_frames)
        per_frame: list[list[Face]] = [self.detector.detect(fr.rgb)[:4] for fr in frames]
        with_face = sum(1 for f in per_frame if f)
        if with_face == 0:
            return VisualResult(status="skipped", model=self.model_info, frames_sampled=len(frames),
                                reason="No face detected in any sampled frame; the visual model only assesses "
                                       "face manipulation.")
        tracks = track_faces(per_frame)
        for tr in tracks:
            for pos, face in tr.items:
                align_crop(frames[pos].rgb, face)
        all_items = [(tr, pos, face) for tr in tracks for pos, face in tr.items]
        raw = self._raw_logits([face.crop for _, _, face in all_items])  # type: ignore[misc]
        frame_p = self.artifact.calibrator.prob(raw)

        by_track: dict[int, list[int]] = {}
        for k, (tr, _, _) in enumerate(all_items):
            by_track.setdefault(tr.track_id, []).append(k)
        summaries: list[TrackSummary] = []
        for tid, ks in by_track.items():
            track_logit = aggregate(raw[ks], self.aggregation)  # rule selected on validation (see card)
            p_track = float(self.video_calibrator.prob(track_logit))
            summaries.append(TrackSummary(track_id=tid, frames=len(ks), p_fake=p_track,
                                          logit_std=float(np.std(raw[ks]))))
        eligible = [t for t in summaries if t.frames >= MIN_TRACK_COVERAGE * with_face] or \
            [max(summaries, key=lambda t: t.frames)]
        for t in summaries:
            t.used = t in eligible
        video_p = max(t.p_fake for t in eligible)
        decisive = max(eligible, key=lambda t: t.p_fake).track_id

        frame_scores = self._frame_scores(frames, all_items, frame_p, decisive)
        evidence = self._top_evidence(frames, all_items, frame_p, decisive, out_dir, url_prefix)
        return VisualResult(
            status="analyzed", p_fake=video_p, model=self.model_info, frames_sampled=len(frames),
            frames_with_face=with_face, tracks=sorted(summaries, key=lambda t: -t.frames),
            frames=frame_scores, evidence=evidence,
        )

    @staticmethod
    def _frame_scores(frames: list[SampledFrame], items: list[tuple[Track, int, Face]], probs: np.ndarray,
                      decisive: int) -> list[FrameScore]:
        best: dict[int, tuple[float, int, Face]] = {}
        for (tr, pos, face), p in zip(items, probs, strict=True):
            if tr.track_id == decisive:
                best[pos] = (float(p), tr.track_id, face)
        out = []
        for pos, fr in enumerate(frames):
            if pos in best:
                p, tid, face = best[pos]
                out.append(FrameScore(frame_index=fr.index, timestamp_s=round(fr.timestamp_s, 3), p_fake=p,
                                      track_id=tid, face_box=face.box))
            else:
                out.append(FrameScore(frame_index=fr.index, timestamp_s=round(fr.timestamp_s, 3), p_fake=None))
        return out

    def _top_evidence(self, frames: list[SampledFrame], items: list[tuple[Track, int, Face]], probs: np.ndarray,
                      decisive: int, out_dir: Path, url_prefix: str) -> list[FaceEvidence]:
        ranked = sorted((k for k, (tr, _, _) in enumerate(items) if tr.track_id == decisive),
                        key=lambda k: -probs[k])[: self.settings.explain_top_frames]
        evidence = []
        for k in ranked:
            tr, pos, face = items[k]
            fr = frames[pos]
            crop_url, heat_url, method = self._save_evidence(out_dir, url_prefix, f"frame_{fr.index}",
                                                             face.crop, explain_it=True)  # type: ignore[arg-type]
            evidence.append(FaceEvidence(frame_index=fr.index, timestamp_s=round(fr.timestamp_s, 3),
                                         track_id=tr.track_id, p_fake=float(probs[k]), crop_url=crop_url,
                                         heatmap_url=heat_url, heatmap_method=method))
        return evidence

