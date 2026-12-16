"""Media probing, validation and decoding (ffmpeg / ffprobe / OpenCV / Pillow).

Media type is decided from file *content* (Pillow / ffprobe), never from the extension alone.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

MediaKind = Literal["image", "video", "audio"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS


class MediaError(ValueError):
    """Raised for unreadable, unsupported or out-of-limits media. Message is safe to show to users."""


@dataclass
class MediaInfo:
    kind: MediaKind
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    has_audio: bool = False
    container: str | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    extra: dict[str, str] = field(default_factory=dict)


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if path is None:
        raise RuntimeError(f"'{binary}' not found on PATH; install FFmpeg")
    return path


def _ffprobe(path: Path) -> dict:
    cmd = [_require("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise MediaError("File could not be decoded as audio or video.")
    return json.loads(proc.stdout or b"{}")


def _parse_rate(rate: str | None) -> float | None:
    if not rate or rate in ("0/0", "0"):
        return None
    num, _, den = rate.partition("/")
    try:
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def probe(path: Path) -> MediaInfo:
    """Identify the media type from content and return basic stream information."""
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise MediaError(f"Unsupported file extension '{path.suffix}'.")

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                return MediaInfo(kind="image", width=im.width, height=im.height, container=im.format)
        except (UnidentifiedImageError, OSError) as exc:
            raise MediaError("File is not a valid image.") from exc

    meta = _ffprobe(path)
    streams = meta.get("streams", [])
    video = [
        s for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    fmt = meta.get("format", {})
    duration = float(fmt["duration"]) if fmt.get("duration") not in (None, "N/A") else None

    if video:
        v = video[0]
        return MediaInfo(
            kind="video",
            duration_s=duration,
            width=v.get("width"),
            height=v.get("height"),
            fps=_parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate")),
            has_audio=bool(audio),
            container=fmt.get("format_name"),
            video_codec=v.get("codec_name"),
            audio_codec=audio[0].get("codec_name") if audio else None,
        )
    if audio:
        return MediaInfo(
            kind="audio",
            duration_s=duration,
            has_audio=True,
            container=fmt.get("format_name"),
            audio_codec=audio[0].get("codec_name"),
        )
    raise MediaError("File contains no audio or video streams.")


def load_audio(path: Path, sample_rate: int = 16_000, max_seconds: float | None = None) -> np.ndarray:
    """Decode the first audio stream to mono float32 at ``sample_rate`` using ffmpeg."""
    cmd = [_require("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1",
           "-ar", str(sample_rate), "-f", "f32le"]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd.append("pipe:1")
    proc = subprocess.run(cmd, capture_output=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise MediaError("Audio track could not be decoded.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


@dataclass
class SampledFrame:
    index: int
    timestamp_s: float
    rgb: np.ndarray


def sample_frames(path: Path, n_frames: int) -> list[SampledFrame]:
    """Uniformly sample ``n_frames`` frames across the video.

    Frames are skipped with ``grab()`` (no decode to RGB) and only target frames are retrieved, so memory
    stays at ``n_frames`` images regardless of video length.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MediaError("Video could not be opened.")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if total <= 0:
            # Some containers do not report a frame count: fall back to reading everything once.
            total = 0
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(str(path))
        if total <= 0:
            raise MediaError("Video contains no decodable frames.")
        n = min(n_frames, total)
        targets = sorted({int(round(x)) for x in np.linspace(0, total - 1, n)})
        frames: list[SampledFrame] = []
        target_iter = iter(targets)
        next_target = next(target_iter, None)
        idx = 0
        while next_target is not None and cap.grab():
            if idx == next_target:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    frames.append(SampledFrame(idx, idx / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                next_target = next(target_iter, None)
            idx += 1
        if not frames:
            raise MediaError("Video contains no decodable frames.")
        return frames
    finally:
        cap.release()
