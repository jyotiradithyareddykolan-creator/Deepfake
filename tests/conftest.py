from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def speech_like_wav(media_dir: Path) -> Path:
    """6 s: 1 s silence, 4 s amplitude-modulated harmonic tone (speech-like energy), 1 s silence."""
    sr = 16_000
    t = np.arange(4 * sr) / sr
    harmonic = np.sin(2 * np.pi * 140 * t) + 0.5 * np.sin(2 * np.pi * 280 * t)
    voiced = 0.3 * harmonic * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    y = np.concatenate([np.zeros(sr), voiced, np.zeros(sr)]).astype(np.float32)
    path = media_dir / "speech.wav"
    sf.write(path, y, sr)
    return path


@pytest.fixture(scope="session")
def silent_wav(media_dir: Path) -> Path:
    path = media_dir / "silent.wav"
    sf.write(path, np.zeros(16_000 * 3, np.float32), 16_000)
    return path


@pytest.fixture(scope="session")
def test_video(media_dir: Path) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = media_dir / "clip.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=3", "-f", "lavfi", "-i",
            "sine=frequency=220:duration=3", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path))
    return path


@pytest.fixture(scope="session")
def silent_video(media_dir: Path) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = media_dir / "noaudio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2", "-c:v", "libx264", "-pix_fmt",
            "yuv420p", str(path))
    return path


@pytest.fixture(scope="session")
def test_image(media_dir: Path) -> Path:
    from PIL import Image

    path = media_dir / "img.png"
    Image.fromarray((np.random.default_rng(0).random((64, 80, 3)) * 255).astype(np.uint8)).save(path)
    return path


@pytest.fixture(scope="session")
def garbage_mp4(media_dir: Path) -> Path:
    path = media_dir / "garbage.mp4"
    path.write_bytes(b"this is not a video" * 100)
    return path
