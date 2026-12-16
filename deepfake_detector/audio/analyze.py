"""Audio branch: synthetic-speech detection over overlapping windows of detected speech."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from deepfake_detector.audio.features import SR, Wav2Vec2Embedder, spectral_stats, trim_silence
from deepfake_detector.config import get_settings
from deepfake_detector.heads import HeadArtifact
from deepfake_detector.media import load_audio
from deepfake_detector.schemas import AudioResult, ModelInfo, SegmentScore

log = logging.getLogger(__name__)

HEAD_DIR = "audio_head"
SPEECH_TOP_DB = 35.0
ABS_FLOOR_RMS = 10 ** (-50 / 20)


def speech_windows(y: np.ndarray, window_s: float, hop_s: float, min_speech_s: float,
                   sr: int = SR) -> tuple[list[tuple[int, int]], float]:
    """Return (start, end) sample windows that are at least half speech, and the total speech seconds."""
    import librosa

    if len(y) == 0:
        return [], 0.0
    intervals = librosa.effects.split(y, top_db=SPEECH_TOP_DB, frame_length=1024, hop_length=256)
    voiced = np.zeros(len(y), dtype=bool)
    for a, b in intervals:
        # split() is relative to the loudest frame, so digital silence would count as "speech";
        # an absolute floor (-50 dBFS RMS) rejects it.
        if np.sqrt(np.mean(np.square(y[a:b]))) >= ABS_FLOOR_RMS:
            voiced[a:b] = True
    speech_s = float(voiced.sum()) / sr
    if speech_s < min_speech_s:
        return [], speech_s
    win, hop = int(window_s * sr), int(hop_s * sr)
    if len(y) <= win:
        return [(0, len(y))], speech_s
    starts = list(range(0, len(y) - win + 1, hop))
    if starts[-1] + win < len(y):
        starts.append(len(y) - win)
    windows = [(s, s + win) for s in starts if voiced[s:s + win].mean() >= 0.5]
    return windows, speech_s


class AudioAnalyzer:
    def __init__(self, models_dir: Path | None = None) -> None:
        s = get_settings()
        self.settings = s
        self.dir = (models_dir or s.models_dir) / HEAD_DIR
        self.artifact = HeadArtifact.load(self.dir)
        card = self.artifact.card
        self.feature = card["feature"]  # "w2v_layer" | "spectral"
        self.layer = int(card.get("layer", 0))
        self.embedder = Wav2Vec2Embedder(card["backbone"]) if self.feature == "w2v_layer" else None
        self.model_info = ModelInfo(
            name=card["name"], backbone=card["backbone"], trained_on=card["trained_on"],
            test_metrics=card.get("headline_metrics", {}), card=f"artifacts/models/{HEAD_DIR}/card.json",
        )
        log.info("audio model loaded: %s", card["name"])

    def embed(self, clip: np.ndarray) -> np.ndarray:
        clip = trim_silence(clip)
        if self.embedder is not None:
            return self.embedder.all_layers([clip])[0, self.layer]
        return spectral_stats(clip)

    def analyze_waveform(self, y: np.ndarray, out_dir: Path | None = None, url_prefix: str = "") -> AudioResult:
        s = self.settings
        duration = len(y) / SR
        windows, speech_s = speech_windows(y, s.audio_window_s, s.audio_hop_s, s.audio_min_speech_s)
        if not windows:
            return AudioResult(status="skipped", model=self.model_info, duration_s=duration, speech_s=speech_s,
                               reason=f"Less than {s.audio_min_speech_s:.0f} s of detectable speech; the audio "
                                      "model only assesses synthetic speech.")
        feats = np.stack([self.embed(y[a:b]) for a, b in windows])
        raw = self.artifact.raw_logits(feats)
        probs = self.artifact.calibrator.prob(raw)
        # Clip-level decision: mean raw logit over windows, then the window-level Platt calibration.
        clip_p = float(self.artifact.calibrator.prob(float(np.mean(raw))))
        spec_url = None
        if out_dir is not None:
            spec_url = save_spectrogram(y, out_dir / "spectrogram.png", url_prefix + "/spectrogram.png")
        return AudioResult(
            status="analyzed", p_fake=clip_p, model=self.model_info, duration_s=round(duration, 3),
            speech_s=round(speech_s, 3),
            segments=[SegmentScore(start_s=round(a / SR, 3), end_s=round(b / SR, 3), p_fake=float(p))
                      for (a, b), p in zip(windows, probs, strict=True)],
            spectrogram_url=spec_url,
        )

    def analyze_file(self, path: Path, out_dir: Path | None = None, url_prefix: str = "") -> AudioResult:
        y = load_audio(path, SR, max_seconds=self.settings.max_audio_seconds)
        return self.analyze_waveform(y, out_dir, url_prefix)


def save_spectrogram(y: np.ndarray, path: Path, url: str) -> str:
    """Log-mel spectrogram image (time on x, 0-8 kHz on y), no axes: the frontend draws the scale."""
    import librosa
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=128, fmax=8000)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    path.parent.mkdir(parents=True, exist_ok=True)
    width = min(24.0, max(6.0, len(y) / SR / 2))
    fig = plt.figure(figsize=(width, 2.4), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma")
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)
    return url
