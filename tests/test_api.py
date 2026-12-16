"""API tests. The ML pipeline is replaced by a test double here so these tests cover HTTP behaviour
(validation, limits, job lifecycle, history) without loading models; tests/test_integration.py covers the
real pipeline end to end."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepfake_detector.api.app import create_app
from deepfake_detector.config import Settings
from deepfake_detector.pipeline import Pipeline
from deepfake_detector.schemas import AnalysisReport, AudioResult, MediaSummary


class RecordingPipeline(Pipeline):
    """Real validation, stand-in analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Path] = []

    def warm_up(self) -> None:
        pass

    def model_status(self) -> dict[str, bool]:
        return {"vision_head": True, "audio_head": True}

    def analyze(self, path, analysis_id, filename, out_dir, url_prefix, progress=None):  # type: ignore[no-untyped-def]
        self.calls.append(path)
        info = self.validate(path)
        if progress:
            progress("audio")
        return AnalysisReport(
            id=analysis_id, filename=filename, created_at=datetime.now(UTC), processing_ms=5,
            media=MediaSummary(kind=info.kind, duration_s=info.duration_s), verdict="likely_real", p_fake=0.1,
            thresholds={"fake": 0.7, "review": 0.4}, fusion=None, visual=None,
            audio=AudioResult(status="analyzed", p_fake=0.1), limitations=["test"],
        )


@pytest.fixture()
def client(tmp_path: Path):  # type: ignore[no-untyped-def]
    settings = Settings(var_dir=tmp_path / "var", max_upload_mb=1)
    pipe = RecordingPipeline()
    app = create_app(settings, pipe, warm_up=False)
    with TestClient(app) as c:
        c.pipe = pipe  # type: ignore[attr-defined]
        c.settings = settings  # type: ignore[attr-defined]
        yield c


def _wait(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        body = client.get(f"/api/analyses/{job_id}").json()
        if body["state"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "models": {"vision_head": True, "audio_head": True}}


def test_upload_refused_when_model_missing(tmp_path: Path, speech_like_wav: Path) -> None:
    pipe = RecordingPipeline()
    pipe.model_status = lambda: {"vision_head": True, "audio_head": False}  # type: ignore[method-assign]
    app = create_app(Settings(var_dir=tmp_path / "var"), pipe, warm_up=False)
    with TestClient(app) as c, open(speech_like_wav, "rb") as f:
        r = c.post("/api/analyses", files={"file": ("a.wav", f, "audio/wav")})
    assert r.status_code == 503 and "voice model" in r.json()["detail"]
    assert list((tmp_path / "var" / "uploads").iterdir()) == []


def test_upload_lifecycle_and_history(client: TestClient, speech_like_wav: Path) -> None:
    with open(speech_like_wav, "rb") as f:
        r = client.post("/api/analyses", files={"file": ("../../evil name.wav", f, "audio/wav")})
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["media_kind"] == "audio"
    done = _wait(client, body["id"])
    assert done["state"] == "done"
    assert done["filename"] == "evil name.wav"  # directory components stripped
    assert done["report"]["verdict"] == "likely_real"
    saved = client.pipe.calls[0]  # type: ignore[attr-defined]
    assert saved.name == f"{body['id']}.wav"  # stored under a server-generated name
    assert not saved.exists()  # upload deleted after analysis
    hist = client.get("/api/analyses").json()
    assert hist[0]["id"] == body["id"] and hist[0]["verdict"] == "likely_real"


def test_rejects_unsupported_extension(client: TestClient) -> None:
    r = client.post("/api/analyses", files={"file": ("payload.exe", b"MZ" * 10, "application/octet-stream")})
    assert r.status_code == 415


def test_rejects_undecodable_content(client: TestClient, garbage_mp4: Path) -> None:
    with open(garbage_mp4, "rb") as f:
        r = client.post("/api/analyses", files={"file": ("clip.mp4", f, "video/mp4")})
    assert r.status_code == 422
    assert list(client.settings.uploads_dir.iterdir()) == []  # type: ignore[attr-defined]


def test_rejects_oversized_upload(client: TestClient) -> None:
    r = client.post("/api/analyses", files={"file": ("big.wav", b"\0" * (2 * 1024 * 1024), "audio/wav")})
    assert r.status_code == 413
    assert list(client.settings.uploads_dir.iterdir()) == []  # type: ignore[attr-defined]


def test_rejects_empty_upload(client: TestClient) -> None:
    r = client.post("/api/analyses", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_interrupted_jobs_are_marked_failed_after_restart(tmp_path: Path) -> None:
    import json

    from deepfake_detector.api.jobs import JobManager

    job_dir = tmp_path / "results" / ("e" * 32)
    job_dir.mkdir(parents=True)
    (job_dir / "status.json").write_text(json.dumps({"id": "e" * 32, "filename": "x.mp4", "media_kind": "video",
                                                     "state": "running", "stage": "visual"}), encoding="utf-8")
    jobs = JobManager(RecordingPipeline(), tmp_path / "results")
    job = jobs.get("e" * 32)
    assert job is not None and job.state == "failed" and "restarted" in (job.error or "")
    jobs.shutdown()


def test_unknown_and_malformed_ids(client: TestClient) -> None:
    assert client.get("/api/analyses/" + "0" * 32).status_code == 404
    assert client.get("/api/analyses/..%2F..%2Fetc").status_code == 404
