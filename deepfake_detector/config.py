"""Environment-driven configuration. Every value can be overridden with an ``OMNI_`` env var or ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OMNI_", env_file=".env", extra="ignore")

    # Storage
    var_dir: Path = REPO_ROOT / "var"
    artifacts_dir: Path = REPO_ROOT / "artifacts"

    # Upload limits
    max_upload_mb: int = 200
    max_video_seconds: float = 600.0
    max_audio_seconds: float = 600.0
    max_image_pixels: int = 40_000_000

    # Video analysis
    video_frames: int = 32  # frames sampled uniformly per video
    face_min_size: int = 48  # px, smaller detections are ignored
    face_score_threshold: float = 0.7
    explain_top_frames: int = 3

    # Audio analysis
    audio_sample_rate: int = 16_000
    audio_window_s: float = 2.0  # must match the window the audio head was trained on (ml/prepare_audio.py)
    audio_hop_s: float = 1.0
    audio_min_speech_s: float = 1.0

    # Decision thresholds on the calibrated P(fake)
    threshold_fake: float = 0.70
    threshold_review: float = 0.40

    # Runtime
    torch_threads: int = 0  # 0 = torch default
    workers: int = 1
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    log_level: str = "INFO"

    @property
    def uploads_dir(self) -> Path:
        return self.var_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.var_dir / "results"

    @property
    def db_path(self) -> Path:
        return self.var_dir / "deepfake_detector.sqlite3"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    def ensure_dirs(self) -> None:
        for d in (self.var_dir, self.uploads_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
