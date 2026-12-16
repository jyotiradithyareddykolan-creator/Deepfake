"""Background analysis jobs.

Inference is CPU-heavy, so it never runs on the event loop: jobs go to a small thread pool (default one
worker, sized for a laptop). Job state is kept in memory and mirrored to ``var/results/<id>/status.json``;
finished reports are written to ``report.json`` so history survives restarts without a database.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from deepfake_detector.media import MediaError
from deepfake_detector.pipeline import Pipeline

log = logging.getLogger(__name__)

JobState = Literal["queued", "running", "done", "failed"]
ID_RE = re.compile(r"^[0-9a-f]{32}$")


@dataclass
class Job:
    id: str
    filename: str
    media_kind: str
    state: JobState = "queued"
    stage: str | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None


class JobManager:
    def __init__(self, pipeline: Pipeline, results_dir: Path, workers: int = 1, keep_uploads: bool = False) -> None:
        self.pipeline = pipeline
        self.results_dir = results_dir
        self.keep_uploads = keep_uploads
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analysis")
        self._load_existing()

    # -------------------------------------------------------------- persistence
    def _dir(self, job_id: str) -> Path:
        if not ID_RE.match(job_id):
            raise KeyError(job_id)
        return self.results_dir / job_id

    def _save(self, job: Job) -> None:
        d = self._dir(job.id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps(asdict(job)), encoding="utf-8")

    def _load_existing(self) -> None:
        if not self.results_dir.exists():
            return
        for status in self.results_dir.glob("*/status.json"):
            try:
                job = Job(**json.loads(status.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                continue
            if job.state in ("queued", "running"):  # interrupted by a restart
                job.state, job.error = "failed", "Server restarted before the analysis finished."
            self._jobs[job.id] = job

    # -------------------------------------------------------------- API
    def submit(self, job_id: str, path: Path, filename: str, media_kind: str) -> Job:
        job = Job(id=job_id, filename=filename, media_kind=media_kind)
        with self._lock:
            self._jobs[job_id] = job
        self._save(job)
        self._pool.submit(self._run, job, path)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def report(self, job_id: str) -> dict | None:
        try:
            path = self._dir(job_id) / "report.json"
        except KeyError:
            return None
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def history(self, limit: int = 50) -> list[dict]:
        jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
        out = []
        for j in jobs:
            item = asdict(j)
            rep = self.report(j.id) if j.state == "done" else None
            if rep:
                item.update(verdict=rep["verdict"], p_fake=rep["p_fake"], processing_ms=rep["processing_ms"])
            out.append(item)
        return out

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -------------------------------------------------------------- worker
    def _set(self, job: Job, **changes: object) -> None:
        for k, v in changes.items():
            setattr(job, k, v)
        self._save(job)

    def _run(self, job: Job, path: Path) -> None:
        self._set(job, state="running", stage="decoding")
        out_dir = self._dir(job.id)
        final: dict[str, object]
        try:
            report = self.pipeline.analyze(path, job.id, job.filename, out_dir, f"/results/{job.id}",
                                           progress=lambda stage: self._set(job, stage=stage))
            (out_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
            final = {"state": "done", "stage": None}
        except MediaError as exc:
            final = {"state": "failed", "error": str(exc)}
        except Exception:
            log.exception("analysis %s failed", job.id)
            final = {"state": "failed", "error": "Analysis failed due to an internal error."}
        # Remove the upload before publishing the final state, so "done" always means "cleaned up".
        if not self.keep_uploads:
            path.unlink(missing_ok=True)
        self._set(job, **final, finished_at=datetime.now(UTC).isoformat())
