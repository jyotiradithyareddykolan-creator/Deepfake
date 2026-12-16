"""Structured analysis report returned by the pipeline and the API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["likely_fake", "needs_review", "likely_real", "inconclusive"]
ModalityStatus = Literal["analyzed", "skipped", "failed"]


class ModelInfo(BaseModel):
    name: str
    backbone: str
    trained_on: str
    test_metrics: dict[str, float] = Field(default_factory=dict)
    card: str  # path of the model card relative to the repo


class FrameScore(BaseModel):
    frame_index: int
    timestamp_s: float
    p_fake: float | None  # None when no face was found in the frame
    track_id: int | None = None
    face_box: tuple[int, int, int, int] | None = None


class FaceEvidence(BaseModel):
    frame_index: int
    timestamp_s: float
    track_id: int
    p_fake: float
    crop_url: str
    heatmap_url: str | None
    heatmap_method: str | None


class TrackSummary(BaseModel):
    track_id: int
    frames: int
    p_fake: float
    logit_std: float  # frame-to-frame variability of the raw logit within the track
    used: bool = True  # False: seen too briefly to count towards the video score (often a false detection)


class VisualResult(BaseModel):
    status: ModalityStatus
    reason: str | None = None
    p_fake: float | None = None
    model: ModelInfo | None = None
    frames_sampled: int = 0
    frames_with_face: int = 0
    tracks: list[TrackSummary] = Field(default_factory=list)
    frames: list[FrameScore] = Field(default_factory=list)
    evidence: list[FaceEvidence] = Field(default_factory=list)


class SegmentScore(BaseModel):
    start_s: float
    end_s: float
    p_fake: float


class AudioResult(BaseModel):
    status: ModalityStatus
    reason: str | None = None
    p_fake: float | None = None
    model: ModelInfo | None = None
    duration_s: float | None = None
    speech_s: float | None = None
    segments: list[SegmentScore] = Field(default_factory=list)
    spectrogram_url: str | None = None


class FusionInfo(BaseModel):
    method: str
    description: str
    inputs: dict[str, float] = Field(default_factory=dict)


class MediaSummary(BaseModel):
    kind: Literal["image", "video", "audio"]
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    has_audio: bool = False
    container: str | None = None


class AnalysisReport(BaseModel):
    id: str
    filename: str
    created_at: datetime
    processing_ms: int
    media: MediaSummary
    verdict: Verdict
    p_fake: float | None
    thresholds: dict[str, float]
    fusion: FusionInfo | None
    visual: VisualResult | None
    audio: AudioResult | None
    limitations: list[str]
