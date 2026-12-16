"""End-to-end tests with the real trained heads and pretrained backbones (slow; first run downloads weights)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from deepfake_detector.config import REPO_ROOT, get_settings
from deepfake_detector.pipeline import Pipeline

MODELS = get_settings().models_dir
HEADS_PRESENT = all((MODELS / name / "card.json").exists() for name in ("vision_head", "audio_head"))
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not HEADS_PRESENT, reason="trained heads not present; run the ml/ training scripts first"),
]


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    return Pipeline()


def test_audio_file_end_to_end(pipeline: Pipeline, speech_like_wav: Path, tmp_path: Path) -> None:
    r = pipeline.analyze(speech_like_wav, "a" * 32, "speech.wav", tmp_path, "/results/x")
    assert r.media.kind == "audio" and r.visual is None
    assert r.audio is not None and r.audio.status == "analyzed"
    assert 0.0 <= r.audio.p_fake <= 1.0  # type: ignore[operator]
    assert r.p_fake == r.audio.p_fake and r.fusion is not None and r.fusion.method == "single_modality"
    assert r.audio.segments and (tmp_path / "spectrogram.png").exists()


def test_video_without_face_is_out_of_scope_not_scored(pipeline: Pipeline, test_video: Path, tmp_path: Path) -> None:
    r = pipeline.analyze(test_video, "b" * 32, "clip.mp4", tmp_path, "/results/x")
    assert r.visual is not None and r.visual.status == "skipped"
    assert r.visual.p_fake is None and "No face" in (r.visual.reason or "")


def test_silent_audio_is_inconclusive(pipeline: Pipeline, silent_wav: Path, tmp_path: Path) -> None:
    r = pipeline.analyze(silent_wav, "c" * 32, "silent.wav", tmp_path, "/results/x")
    assert r.audio is not None and r.audio.status == "skipped"
    assert r.p_fake is None and r.verdict == "inconclusive"


def _ffpp_test_video(label: str) -> Path | None:
    manifest = REPO_ROOT / "data" / "raw" / "ffpp" / "manifest.csv"
    if not manifest.exists():
        return None
    with open(manifest, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["label"] == label and Path(row["path"]).exists():
                return Path(row["path"])
    return None


@pytest.mark.parametrize("label", ["0", "1"])
def test_real_face_video_produces_evidence(pipeline: Pipeline, tmp_path: Path, label: str) -> None:
    video = _ffpp_test_video(label)
    if video is None:
        pytest.skip("FF++ data not downloaded")
    r = pipeline.analyze(video, "d" * 32, video.name, tmp_path, "/results/x")
    assert r.visual is not None and r.visual.status == "analyzed"
    assert r.visual.frames_with_face > 0 and r.visual.evidence
    used = [t for t in r.visual.tracks if t.used]
    assert used and r.visual.p_fake == max(t.p_fake for t in used)  # brief tracks never decide the score
    for e in r.visual.evidence:
        assert (tmp_path / Path(e.crop_url).name).exists()
        assert e.heatmap_url and (tmp_path / Path(e.heatmap_url).name).exists()
