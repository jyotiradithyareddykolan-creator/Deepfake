"""End-to-end analysis: probe -> modality branches -> calibrated late fusion -> report.

This module has no web framework dependency; the API, CLI and tests all call ``Pipeline.analyze``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from omnimedia.config import get_settings
from omnimedia.fusion import Fuser
from omnimedia.media import MediaError, MediaInfo, probe
from omnimedia.schemas import AnalysisReport, AudioResult, MediaSummary, Verdict, VisualResult

if TYPE_CHECKING:
    from omnimedia.audio.analyze import AudioAnalyzer
    from omnimedia.vision.analyze import VisualAnalyzer

log = logging.getLogger(__name__)

BASE_LIMITATIONS = [
    "This is a statistical estimate, not proof. Scores are calibrated on benchmark data and can be wrong, "
    "especially for generators, compression levels or recording conditions that differ from training.",
    "The visual model was trained on face-swap / face-reenactment manipulations (FaceForensics++). It does not "
    "assess fully AI-generated scenes, objects or non-face edits.",
    "The audio model was trained on ASVspoof 2019 LA synthetic speech. Accuracy drops on real-world recordings "
    "(see the In-the-Wild results in the model card).",
]


class Pipeline:
    def __init__(self, models_dir: Path | None = None) -> None:
        self.settings = get_settings()
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._visual: VisualAnalyzer | None = None
        self._audio: AudioAnalyzer | None = None
        self.fuser = Fuser.load(models_dir)

    @property
    def visual(self) -> VisualAnalyzer:
        with self._lock:
            if self._visual is None:
                from omnimedia.vision.analyze import VisualAnalyzer

                self._visual = VisualAnalyzer(self.models_dir)
            return self._visual

    @property
    def audio(self) -> AudioAnalyzer:
        with self._lock:
            if self._audio is None:
                from omnimedia.audio.analyze import AudioAnalyzer

                self._audio = AudioAnalyzer(self.models_dir)
            return self._audio

    def warm_up(self) -> None:
        _ = self.visual, self.audio

    def validate(self, path: Path) -> MediaInfo:
        info = probe(path)
        s = self.settings
        if info.kind == "image" and (info.width or 0) * (info.height or 0) > s.max_image_pixels:
            raise MediaError("Image resolution exceeds the configured limit.")
        if info.kind == "video" and (info.duration_s or 0) > s.max_video_seconds:
            raise MediaError(f"Video longer than {s.max_video_seconds:.0f} s is not accepted.")
        if info.kind == "audio" and (info.duration_s or 0) > s.max_audio_seconds:
            raise MediaError(f"Audio longer than {s.max_audio_seconds:.0f} s is not accepted.")
        return info

    def analyze(self, path: Path, analysis_id: str, filename: str, out_dir: Path, url_prefix: str,
                progress: Callable[[str], None] | None = None) -> AnalysisReport:
        t0 = time.perf_counter()
        def report_progress(stage: str) -> None:
            if progress is not None:
                progress(stage)
        info = self.validate(path)
        visual: VisualResult | None = None
        audio: AudioResult | None = None

        if info.kind in ("image", "video"):
            report_progress("visual")
            try:
                if info.kind == "image":
                    visual = self.visual.analyze_image(path, out_dir, url_prefix)
                else:
                    visual = self.visual.analyze_video(path, out_dir, url_prefix)
            except MediaError as exc:
                visual = VisualResult(status="failed", reason=str(exc))
            except Exception:
                log.exception("visual branch failed for %s", analysis_id)
                visual = VisualResult(status="failed", reason="Internal error in the visual branch.")

        if info.kind == "audio" or (info.kind == "video" and info.has_audio):
            report_progress("audio")
            try:
                audio = self.audio.analyze_file(path, out_dir, url_prefix)
            except MediaError as exc:
                audio = AudioResult(status="failed", reason=str(exc))
            except Exception:
                log.exception("audio branch failed for %s", analysis_id)
                audio = AudioResult(status="failed", reason="Internal error in the audio branch.")
        elif info.kind == "video":
            audio = AudioResult(status="skipped", reason="The video has no audio track.")

        report_progress("fusion")
        pv = visual.p_fake if visual and visual.status == "analyzed" else None
        pa = audio.p_fake if audio and audio.status == "analyzed" else None
        p, fusion = self.fuser.fuse(pv, pa)

        return AnalysisReport(
            id=analysis_id, filename=filename, created_at=datetime.now(UTC),
            processing_ms=int((time.perf_counter() - t0) * 1000),
            media=MediaSummary(kind=info.kind, duration_s=info.duration_s, width=info.width, height=info.height,
                               fps=info.fps, has_audio=info.has_audio, container=info.container),
            verdict=self.verdict(p), p_fake=p,
            thresholds={"fake": self.settings.threshold_fake, "review": self.settings.threshold_review},
            fusion=fusion, visual=visual, audio=audio, limitations=self._limitations(info, visual, audio),
        )

    def verdict(self, p: float | None) -> Verdict:
        if p is None:
            return "inconclusive"
        if p >= self.settings.threshold_fake:
            return "likely_fake"
        if p >= self.settings.threshold_review:
            return "needs_review"
        return "likely_real"

    @staticmethod
    def _limitations(info: MediaInfo, visual: VisualResult | None, audio: AudioResult | None) -> list[str]:
        out = list(BASE_LIMITATIONS)
        if visual and visual.status == "analyzed" and len(visual.tracks) > 1:
            out.append("Several faces were found; the overall visual score is driven by the most suspicious "
                       "persistent face, which raises the chance of a false alarm.")
        if visual and visual.status == "analyzed" and visual.frames_with_face < max(4, visual.frames_sampled // 3):
            out.append("Faces were visible in few sampled frames, so the video-level estimate rests on little "
                       "evidence.")
        if audio and audio.status == "analyzed" and (audio.speech_s or 0) < 4:
            out.append("Less than 4 seconds of speech was analysed; audio estimates on short clips are less "
                       "reliable.")
        if info.kind == "video" and audio and audio.status != "analyzed":
            out.append("Only the visual channel was assessed; a manipulated soundtrack would not be detected.")
        return out
