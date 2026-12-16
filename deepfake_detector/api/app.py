"""FastAPI application: upload -> background analysis -> poll for the report.

Run:  uvicorn deepfake_detector.api.app:create_app --factory --port 8000
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from deepfake_detector.api.jobs import JobManager
from deepfake_detector.config import REPO_ROOT, Settings, get_settings
from deepfake_detector.media import ALLOWED_EXTENSIONS, MediaError
from deepfake_detector.pipeline import ModelUnavailable, Pipeline

log = logging.getLogger("deepfake_detector")
CHUNK = 1 << 20
WEB_DIR = REPO_ROOT / "web"


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None, warm_up: bool = True) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings.ensure_dirs()
    pipe = pipeline or Pipeline()
    jobs = JobManager(pipe, settings.results_dir, workers=settings.workers)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if warm_up:  # load models in the background so the first request is not slow
            threading.Thread(target=_warm, args=(pipe,), daemon=True).start()
        yield
        jobs.shutdown()

    app = FastAPI(title="Deepfake Detection API", version="1.0.0", lifespan=lifespan)
    app.state.jobs = jobs
    app.state.settings = settings
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["*"])

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "models": pipe.model_status()}

    @app.get("/api/models")
    def models() -> dict:
        cards = {}
        for name in ("vision_head", "audio_head"):
            p = settings.models_dir / name / "card.json"
            if p.exists():
                card = json.loads(p.read_text(encoding="utf-8"))
                card.pop("environment", None)
                cards[name] = card
        fusion = settings.models_dir / "fusion" / "fusion.json"
        if fusion.exists():
            cards["fusion"] = json.loads(fusion.read_text(encoding="utf-8"))
        return cards

    @app.post("/api/analyses", status_code=202)
    async def create_analysis(request: Request, file: UploadFile = File(...)) -> dict:
        original = Path(file.filename or "upload").name  # never trust client paths
        ext = Path(original).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type '{ext or 'none'}'. Allowed: "
                                     f"{', '.join(sorted(ALLOWED_EXTENSIONS))}")
        declared = request.headers.get("content-length")
        limit = settings.max_upload_mb * 1024 * 1024
        if declared and declared.isdigit() and int(declared) > limit + 1024 * 64:
            raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
        job_id = uuid.uuid4().hex
        dest = settings.uploads_dir / f"{job_id}{ext}"
        size = 0
        try:
            with open(dest, "wb") as out:
                while chunk := await file.read(CHUNK):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
                    out.write(chunk)
            if size == 0:
                raise HTTPException(400, "Empty file.")
            info = await run_in_threadpool(pipe.validate, dest)
            pipe.require_models(info.kind)
        except ModelUnavailable as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(503, str(exc)) from exc
        except MediaError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        job = jobs.submit(job_id, dest, original[:200], info.kind)
        return {"id": job.id, "state": job.state, "media_kind": info.kind}

    @app.get("/api/analyses")
    def list_analyses(limit: int = 50) -> list[dict]:
        return jobs.history(min(max(limit, 1), 200))

    @app.get("/api/analyses/{job_id}")
    def get_analysis(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Analysis not found.")
        body: dict = {"id": job.id, "state": job.state, "stage": job.stage, "error": job.error,
                      "filename": job.filename, "media_kind": job.media_kind}
        if job.state == "done":
            body["report"] = jobs.report(job_id)
        return body

    app.mount("/results", StaticFiles(directory=settings.results_dir), name="results")
    reports = REPO_ROOT / "reports"
    if reports.exists():  # evaluation figures shown on the models page
        app.mount("/reports", StaticFiles(directory=reports), name="reports")
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


def _warm(pipe: Pipeline) -> None:
    try:
        pipe.warm_up()
        log.info("models warmed up")
    except Exception:
        log.exception("model warm-up failed; analyses will report the error")

