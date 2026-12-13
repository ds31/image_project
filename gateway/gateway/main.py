import asyncio
import json
import shutil
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from pydantic import BaseModel

from .arbiter import GpuArbiter
from .auth import KeyStore, require_admin, require_key
from .controls import make_controls
from .db import open_db
from .dispatcher import Dispatcher
from .files import FileStore, FileTooLarge
from . import llm_proxy, voices
from .jobs import ACTIVE, Job, JobStore
from .logs import install_safe_logging
from .retention import purge_loop
from .registry import AppNotEnabled, Registry, enabled_services
from .settings import Settings
from .upload import MultipartFile

OVERHEAD = 64 * 1024  # multipart framing allowance over the file cap
WORKER_TIMEOUT_S = 30.0

IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
# app → (min files, max files, allowed content types); a violation is a 400
INPUT_RULES = {
    "image/edit": (1, 3, IMAGE_TYPES),
    "video/image-to-video": (1, 1, IMAGE_TYPES),
}
# Apps that take no user input files (tts/speech clones only from a saved voice).
NO_INPUT_APPS = ("tts/speech", "image/generate", "video/text-to-video")


class KeyCreate(BaseModel):
    name: str = ""


def _file_json(rec) -> dict:
    return {
        "id": rec.id, "content_type": rec.content_type, "size": rec.size,
        "kind": rec.kind, "created_at": rec.created_at,
    }


def _job_json(job: Job) -> dict:
    return {
        "job_id": job.id, "app": job.app, "status": job.status,
        "progress": job.progress, "error_type": job.error_type, "error": job.error,
        "created_at": job.created_at, "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


def create_app(
    settings: Settings,
    *,
    worker_http: httpx.AsyncClient | None = None,
    controls: dict | None = None,
    poll_s: float = 1.0,
    apps_timeout_s: float = 120.0,
    apps_interval_s: float = 2.0,
) -> FastAPI:
    """worker_http / controls are injectable so tests can talk to in-process workers."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        install_safe_logging()  # again: uvicorn configures logging after create_app
        async with AsyncExitStack() as stack:
            db = await open_db(settings.data_dir / "gateway.db")
            stack.push_async_callback(db.close)
            app.state.db = db
            app.state.keys = KeyStore(db)
            app.state.files = FileStore(
                db, settings.data_dir, settings.max_upload_mb * 1024 * 1024
            )
            app.state.jobs = JobStore(db)
            app.state.voices = voices.VoiceStore(db)

            http = worker_http
            if http is None:
                http = httpx.AsyncClient(timeout=WORKER_TIMEOUT_S)
                stack.push_async_callback(http.aclose)
            app.state.http = http
            services = enabled_services(settings)
            ctl = controls if controls is not None else make_controls(
                services, settings.worker_urls, http
            )
            registry = await Registry.build(
                settings, ctl, timeout_s=apps_timeout_s, interval_s=apps_interval_s
            )
            app.state.registry = registry
            app.state.arbiter = GpuArbiter(
                registry.services, ctl, unload_wait_s=settings.poll_grace_s, retry_s=poll_s
            )
            await app.state.arbiter.start()
            dispatcher = Dispatcher(
                app.state.jobs, app.state.files, registry, app.state.arbiter, http,
                poll_s=poll_s, voices=app.state.voices,
                poll_grace_s=settings.poll_grace_s,
            )
            # the dispatcher knows which runs it abandoned; the arbiter stops them
            # before it unloads their service to make room on the card
            app.state.arbiter.before_unload = dispatcher.cancel_orphans
            app.state.dispatcher = dispatcher
            stack.push_async_callback(dispatcher.close)
            await dispatcher.recover()
            purger = asyncio.create_task(purge_loop(
                app.state.jobs, app.state.files, settings.retention_hours
            ))

            async def stop_purger():
                purger.cancel()
                await asyncio.gather(purger, return_exceptions=True)

            stack.push_async_callback(stop_purger)
            yield

    install_safe_logging()
    app = FastAPI(title="gateway", lifespan=lifespan)
    app.state.settings = settings
    app.include_router(llm_proxy.router)
    app.include_router(voices.router)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.post("/v1/admin/keys", status_code=201, dependencies=[Depends(require_admin)])
    async def create_key(body: KeyCreate):
        key_id, secret = await app.state.keys.create(body.name)
        return {"key_id": key_id, "secret": secret}

    @app.get("/v1/admin/keys", dependencies=[Depends(require_admin)])
    async def list_keys():
        return [
            {"key_id": k.id, "name": k.name, "created_at": k.created_at, "revoked": k.revoked}
            for k in await app.state.keys.list()
        ]

    @app.delete("/v1/admin/keys/{key_id}", status_code=204,
                dependencies=[Depends(require_admin)])
    async def revoke_key(key_id: str):
        await app.state.keys.revoke(key_id)
        return Response(status_code=204)

    @app.post("/v1/files", status_code=201)
    async def upload(request: Request, key_id: str = Depends(require_key)):
        # Auth ran above; the body has not been read yet.
        limit = settings.max_upload_mb * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit + OVERHEAD:
            raise HTTPException(413, "file too large")
        mp = MultipartFile(request)
        await mp.start()
        try:
            rec = await app.state.files.save(
                key_id, "", mp.content_type, mp.data()
            )
        except FileTooLarge:
            raise HTTPException(413, "file too large")
        return _file_json(rec)

    @app.get("/v1/files/{file_id}")
    async def download(file_id: str, key_id: str = Depends(require_key)):
        rec = await app.state.files.get(file_id, key_id)
        if rec is None or not rec.path.exists():
            raise HTTPException(404, "file not found")
        return FileResponse(
            rec.path,
            media_type=rec.content_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": "attachment",
            },
        )

    @app.delete("/v1/files/{file_id}", status_code=204)
    async def delete_file(file_id: str, key_id: str = Depends(require_key)):
        if await app.state.files.get(file_id, key_id) is None:
            raise HTTPException(404, "file not found")
        await app.state.files.delete(file_id)
        return Response(status_code=204)

    @app.get("/v1/apps")
    async def list_apps(key_id: str = Depends(require_key)):
        apps = sorted(app.state.registry.apps.values(), key=lambda a: a.name)
        return {"apps": [
            {"name": a.name, "service": a.service, "schema": a.schema} for a in apps
        ]}

    @app.post("/v1/{app_name:path}/jobs", status_code=202)
    async def create_job(app_name: str, request: Request,
                         key_id: str = Depends(require_key)):
        try:
            service = app.state.registry.service_of(app_name)
        except AppNotEnabled as e:
            raise HTTPException(404, str(e))
        raw = await request.body()
        try:
            body = json.loads(raw) if raw.strip() else {}
        except ValueError:
            raise HTTPException(422, "body must be JSON")
        if not isinstance(body, dict):
            raise HTTPException(422, "body must be a JSON object")
        file_ids = body.pop("input_file_ids", [])
        if not isinstance(file_ids, list) or not all(isinstance(f, str) for f in file_ids):
            raise HTTPException(422, "input_file_ids must be a list of file ids")
        if file_ids and app_name in NO_INPUT_APPS:
            raise HTTPException(400, f"{app_name} takes no input files")

        error = best_match(
            Draft202012Validator(app.state.registry.apps[app_name].schema).iter_errors(body)
        )
        if error is not None:
            where = "/".join(str(p) for p in error.absolute_path) or "body"
            raise HTTPException(422, f"{where}: {error.message}")

        voice_id = body.get("voice")
        if (app_name == voices.SPEECH_APP and isinstance(voice_id, str)
                and voice_id.startswith(voices.VOICE_PREFIX)
                and await app.state.voices.get(voice_id) is None):
            raise HTTPException(404, f"voice not found: {voice_id}")

        recs = []
        for fid in file_ids:
            rec = await app.state.files.get(fid, key_id)
            if rec is None:
                raise HTTPException(404, f"file not found: {fid}")
            recs.append(rec)
        rule = INPUT_RULES.get(app_name)
        if rule is not None:
            lo, hi, types = rule
            if not lo <= len(recs) <= hi:
                raise HTTPException(400, f"{app_name} needs {lo} to {hi} input files")
            if any(r.content_type not in types for r in recs):
                raise HTTPException(
                    400, f"input files must be one of: {', '.join(types)}"
                )

        job = await app.state.jobs.create(key_id, app_name, body, file_ids, service=service)
        app.state.dispatcher.submit(job)
        return _job_json(job)

    async def _own_job(job_id: str, key_id: str) -> Job:
        job = await app.state.jobs.get(job_id, key_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str, key_id: str = Depends(require_key)):
        return _job_json(await _own_job(job_id, key_id))

    @app.get("/v1/jobs/{job_id}/result")
    async def job_result(job_id: str, key_id: str = Depends(require_key)):
        job = await _own_job(job_id, key_id)
        if job.status != "done":
            raise HTTPException(409, f"job is {job.status}")
        files = []
        for fid in job.output_file_ids:
            rec = await app.state.files.get(fid, key_id)
            if rec is not None:
                files.append({"file_id": rec.id, "url": f"/v1/files/{rec.id}",
                              "content_type": rec.content_type, "meta": rec.meta})
        return {"files": files}

    @app.post("/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, key_id: str = Depends(require_key)):
        job = await _own_job(job_id, key_id)
        if job.status not in ACTIVE:
            raise HTTPException(409, f"job is {job.status}")
        await app.state.dispatcher.cancel(job_id)
        return _job_json(await _own_job(job_id, key_id))

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str, key_id: str = Depends(require_key)):
        job = await _own_job(job_id, key_id)
        if job.status in ACTIVE:
            raise HTTPException(409, f"job is {job.status}; cancel it first")
        kept = False
        for fid in job.output_file_ids:
            kept |= not await app.state.files.delete_unused(fid)
        if not kept:
            shutil.rmtree(settings.data_dir / "results" / job.id, ignore_errors=True)
        await app.state.jobs.delete(job.id)
        return Response(status_code=204)

    return app


def create_app_from_env() -> FastAPI:
    return create_app(Settings())
