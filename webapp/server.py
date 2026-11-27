"""Live website (by Tanmay Kumar Shrivastava): upload a scanned PDF or a ZIP of PDFs, get the
Chandra transcriptions side by side plus one downloadable ZIP (typed / side-by-side / searchable PDFs,
text, and an offline static website).

Run locally:
  .venv/bin/python webapp/server.py                       # http://127.0.0.1:8000
  uvicorn webapp.server:app --host 0.0.0.0 --port $PORT   # how hosting platforms start it

Environment (all optional):
  EHAR_CHANDRA_METHOD  hf (local GPU, default) | vllm (remote server: VLLM_API_BASE, VLLM_API_KEY, VLLM_MODEL_NAME)
  EHAR_PASSWORD        require HTTP Basic auth (any user name, this password) for every page and file
  EHAR_LIST_JOBS       1 = show all jobs to every visitor (default: visitors only see their own jobs)
  EHAR_KEEP_HOURS      delete jobs older than this many hours (default 0 = keep)
  EHAR_DATA_DIR        where uploads and results are stored (default outputs/web_jobs)
  EHAR_MAX_UPLOAD_MB   upload limit (default 500)
  EHAR_ALLOWED_ORIGINS comma-separated front-end origins allowed to call the API (Netlify/Vercel), or *
  HOST / PORT          bind address for `python webapp/server.py` (default 127.0.0.1:8000)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import queue
import secrets
import shutil
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import ROOT, load_config  # noqa: E402
from transcribe import AUTHOR, transcribe_batch  # noqa: E402

JOBS = Path(os.environ.get("EHAR_DATA_DIR", ROOT / "outputs" / "web_jobs")).resolve()
MAX_BYTES = int(os.environ.get("EHAR_MAX_UPLOAD_MB", "500")) * 1024 * 1024
PASSWORD = os.environ.get("EHAR_PASSWORD", "")
LIST_JOBS = os.environ.get("EHAR_LIST_JOBS", "") == "1"
KEEP_HOURS = float(os.environ.get("EHAR_KEEP_HOURS", "0") or 0)
METHOD = os.environ.get("EHAR_CHANDRA_METHOD", "hf").lower()
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("EHAR_ALLOWED_ORIGINS", "").split(",") if o.strip()]

tasks: queue.Queue[str] = queue.Queue()
lock = threading.Lock()
worker_started = threading.Event()


def _secret() -> bytes:
    """Per-installation key so job ids (and result URLs) cannot be derived from a file's public hash."""
    path = JOBS / ".secret"
    if not path.is_file():
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip().encode()


def status_path(job: str) -> Path:
    return JOBS / job / "status.json"


def read_status(job: str) -> dict:
    path = status_path(job)
    if not job.isalnum() or not path.is_file():
        raise HTTPException(404, "Unknown job")
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(job: str, **update) -> None:
    with lock:
        path = status_path(job)
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        current.update(update, updated=time.time())
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(current), encoding="utf-8")
        temporary.replace(path)


def purge_old_jobs() -> None:
    if KEEP_HOURS <= 0:
        return
    cutoff = time.time() - KEEP_HOURS * 3600
    for path in JOBS.glob("*/status.json"):
        status = json.loads(path.read_text(encoding="utf-8"))
        if status.get("state") in ("done", "error") and status.get("updated", 0) < cutoff:
            shutil.rmtree(path.parent, ignore_errors=True)


def worker() -> None:
    from chandra_wrapper import Chandra
    chandra = Chandra(load_config())  # loaded lazily on the first page, then kept in memory
    while True:
        try:
            job = tasks.get(timeout=600)
        except queue.Empty:
            purge_old_jobs()
            continue
        directory = JOBS / job
        try:
            write_status(job, state="running", done=0)
            output = directory / "result"
            for stale in (directory / "result_inputs", directory / "result.zip"):
                if stale.is_dir():
                    shutil.rmtree(stale)
                elif stale.exists():
                    stale.unlink()
            source = next(directory.glob("source.*"))
            # Raw Chandra dumps in `output` are reused, so a job interrupted by a restart resumes.
            batch = transcribe_batch(
                source, output, chandra=chandra, name=read_status(job).get("name"),
                progress=lambda done, total, name: write_status(job, done=done, total=total, current=name))
            failed = sum(1 for entry in batch["documents"] if entry["error"])
            warnings = sum(len(entry.get("warnings", [])) for entry in batch["documents"])
            write_status(job, state="done", current=None, documents=len(batch["documents"]), failed=failed,
                         warnings=warnings)
        except Exception as error:  # surfaced to the UI, never hidden
            traceback.print_exc()
            write_status(job, state="error", error=f"{type(error).__name__}: {error}")
        finally:
            tasks.task_done()
            purge_old_jobs()


def start_worker() -> None:
    if worker_started.is_set():
        return
    worker_started.set()
    for path in JOBS.glob("*/status.json"):  # re-queue work interrupted by a restart
        if json.loads(path.read_text(encoding="utf-8")).get("state") in ("queued", "running"):
            tasks.put(path.parent.name)
    threading.Thread(target=worker, daemon=True).start()


@asynccontextmanager
async def lifespan(_: FastAPI):
    start_worker()
    yield


app = FastAPI(title="E-HAR transcription", lifespan=lifespan)


@app.middleware("http")
async def password_gate(request: Request, call_next):
    if PASSWORD and request.url.path != "/healthz":
        supplied = ""
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                supplied = base64.b64decode(header[6:]).decode("utf-8").partition(":")[2]
            except ValueError:
                supplied = ""
        if not hmac.compare_digest(supplied.encode(), PASSWORD.encode()):
            # The external front end asks for the password itself; a native prompt would interrupt it.
            challenge = {} if request.headers.get("x-ehar-client") else {
                "WWW-Authenticate": 'Basic realm="E-HAR transcription"'}
            return Response("Password required", status_code=401, headers=challenge)
    return await call_next(request)


if ALLOWED_ORIGINS:
    # Added after the password gate so it wraps it: preflights and 401s carry CORS headers.
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "X-EHAR-Client"], max_age=600)


@app.post("/api/upload")
async def upload(file: UploadFile) -> dict:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Upload larger than {MAX_BYTES // 2**20} MB")
    if data.startswith(b"%PDF"):
        suffix = "pdf"
    elif data.startswith(b"PK\x03\x04"):
        suffix = "zip"
    else:
        raise HTTPException(400, "Upload a PDF or a ZIP of PDFs")
    job = hmac.new(_secret(), data, hashlib.sha256).hexdigest()[:24]
    directory = JOBS / job
    if status_path(job).is_file() and read_status(job)["state"] in ("queued", "running", "done"):
        return {"job": job, "reused": True}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"source.{suffix}").write_bytes(data)
    name = Path(file.filename or f"upload.{suffix}").name
    write_status(job, state="queued", name=name, kind=suffix, total=0, done=0, created=time.time(), error=None)
    tasks.put(job)
    return {"job": job, "reused": False}


@app.get("/api/jobs")
def jobs() -> list[dict]:
    if not LIST_JOBS:
        return []
    items = []
    for path in JOBS.glob("*/status.json"):
        status = json.loads(path.read_text(encoding="utf-8"))
        items.append({"job": path.parent.name, **status})
    return sorted(items, key=lambda item: item.get("created", 0), reverse=True)


@app.get("/api/jobs/{job}")
def job_status(job: str) -> dict:
    status = read_status(job)
    status["queue_position"] = list(tasks.queue).index(job) + 1 if job in tasks.queue else 0
    manifest = JOBS / job / "result" / "batch_manifest.json"
    if status["state"] == "done" and manifest.is_file():
        status["manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
        for entry in status["manifest"]["documents"]:
            document = JOBS / job / "result" / entry["folder"] / "manifest.json"
            if not entry["error"] and document.is_file():
                entry["pages_detail"] = json.loads(document.read_text(encoding="utf-8"))["pages"]
    return status


@app.get("/api/about")
def about() -> dict:
    return {"author": AUTHOR, "backend": METHOD, "list_jobs": LIST_JOBS,
            "max_upload_mb": MAX_BYTES // 2**20, "keep_hours": KEEP_HOURS}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "worker": worker_started.is_set(), "queued": tasks.qsize()}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


class JobFiles(StaticFiles):
    """Serve job results but never the uploaded source or the install secret."""

    async def get_response(self, path: str, scope):
        parts = Path(path).parts
        if not parts or parts[0].startswith(".") or (len(parts) == 2 and parts[1].startswith(("source.", "status"))):
            raise HTTPException(404)
        return await super().get_response(path, scope)


JOBS.mkdir(parents=True, exist_ok=True)
app.mount("/files", JobFiles(directory=JOBS), name="files")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
