"""Media probing / decoding tests on FFmpeg-generated fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector.audio.analyze import speech_windows
from deepfake_detector.audio.features import center_crop, trim_silence
from deepfake_detector.media import MediaError, load_audio, probe, sample_frames


def test_probe_identifies_kinds(test_video: Path, silent_video: Path, speech_like_wav: Path, test_image: Path) -> None:
    v = probe(test_video)
    assert v.kind == "video" and v.has_audio and v.width == 320 and v.fps == pytest.approx(25, rel=0.01)
    assert probe(silent_video).has_audio is False
    a = probe(speech_like_wav)
    assert a.kind == "audio" and a.duration_s == pytest.approx(6.0, abs=0.05)
    assert probe(test_image).kind == "image"


def test_probe_rejects_garbage_and_unknown_extension(garbage_mp4: Path, tmp_path: Path) -> None:
    with pytest.raises(MediaError):
        probe(garbage_mp4)
    bad = tmp_path / "x.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(MediaError):
        probe(bad)
    fake_png = tmp_path / "fake.png"
    fake_png.write_bytes(b"not an image")
    with pytest.raises(MediaError):
        probe(fake_png)


def test_load_audio_resamples_to_16k_mono(test_video: Path, speech_like_wav: Path) -> None:
    y = load_audio(speech_like_wav)
    assert y.dtype == np.float32 and len(y) == pytest.approx(6 * 16_000, abs=200)
    y2 = load_audio(test_video, max_seconds=2)
    assert len(y2) == pytest.approx(2 * 16_000, abs=400)


def test_load_audio_fails_cleanly_without_track(silent_video: Path) -> None:
    with pytest.raises(MediaError):
        load_audio(silent_video)


def test_sample_frames_uniform_and_bounded(test_video: Path) -> None:
    frames = sample_frames(test_video, 8)
    assert len(frames) == 8
    idx = [f.index for f in frames]
    assert idx[0] == 0 and idx[-1] >= 70 and idx == sorted(idx)
    assert frames[0].rgb.shape == (240, 320, 3)
    assert len(sample_frames(test_video, 500)) == 75  # never more frames than the video has


def test_trim_and_crop(speech_like_wav: Path) -> None:
    y = load_audio(speech_like_wav)
    trimmed = trim_silence(y)
    assert 3.6 * 16_000 < len(trimmed) < 4.4 * 16_000
    assert len(center_crop(y, 2.0)) == 32_000


def test_speech_windows(speech_like_wav: Path, silent_wav: Path) -> None:
    y = load_audio(speech_like_wav)
    windows, speech_s = speech_windows(y, 4.0, 2.0, 1.0)
    assert 3.5 < speech_s < 4.5
    assert windows and all(b - a == 64_000 for a, b in windows)
    none, silent_s = speech_windows(load_audio(silent_wav), 4.0, 2.0, 1.0)
    assert none == [] and silent_s == 0.0
