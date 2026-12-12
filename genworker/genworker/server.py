from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from .backend import Backend, OutputFile


class RunRequest(BaseModel):
    job_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    app: str
    params: dict = {}
    inputs: list[str] = []


@dataclass
class RunState:
    status: str = "running"
    progress: float = 0.0
    outputs: list[OutputFile] = field(default_factory=list)
    error_type: str | None = None
    error: str | None = None
    cancel: bool = False


def make_worker_app(backend: Backend, data_dir: Path) -> FastAPI:
    app = FastAPI(title=f"worker-{backend.service}")
    runs: dict[str, RunState] = {}
    busy = {"job": None}  # job_id of the running job, or None
    data_dir = Path(data_dir)

    def is_busy() -> bool:
        return busy["job"] is not None

    @app.get("/health")
    async def health():
        return {"service": backend.service, "loaded": backend.loaded, "busy": is_busy()}

    @app.get("/apps")
    async def apps():
        return {n: m.model_json_schema() for n, m in backend.apps.items()}

    @app.post("/load")
    async def load():
        if not backend.loaded:
            await asyncio.to_thread(backend.load)
        return {"loaded": backend.loaded}

    @app.post("/unload")
    async def unload():
        if is_busy():
            raise HTTPException(409, "busy")
        await asyncio.to_thread(backend.unload)
        return {"loaded": backend.loaded}

    async def execute(job_id: str, req: RunRequest, params: BaseModel, st: RunState):
        out_dir = data_dir / "results" / job_id
        try:
            out_dir.mkdir(parents=True, exist_ok=True)

            def work():
                if not backend.loaded:
                    backend.load()
                return backend.run(
                    req.app,
                    params,
                    [Path(p) for p in req.inputs],
                    out_dir,
                    lambda v: setattr(st, "progress", float(v)),
                    lambda: st.cancel,
                )

            outs = await asyncio.to_thread(work)
            if st.cancel:
                st.status = "cancelled"
            else:
                st.outputs = outs
                st.progress = 1.0
                st.status = "done"
        except Exception as e:  # noqa: BLE001
            st.status = "cancelled" if st.cancel else "failed"
            st.error_type = type(e).__name__
            st.error = str(e)
        finally:
            busy["job"] = None

    @app.post("/run", status_code=202)
    async def run(req: RunRequest):
        model = backend.apps.get(req.app)
        if model is None:
            raise HTTPException(404, "unknown app")
        try:
            params = model.model_validate(req.params)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_input=False, include_url=False, include_context=False))
        if is_busy():
            raise HTTPException(409, "busy")
        st = RunState()
        runs[req.job_id] = st
        busy["job"] = req.job_id
        task = asyncio.create_task(execute(req.job_id, req, params, st))
        st_tasks.add(task)
        task.add_done_callback(st_tasks.discard)
        return {"job_id": req.job_id}

    st_tasks: set[asyncio.Task] = set()

    @app.get("/run/{job_id}")
    async def status(job_id: str):
        st = runs.get(job_id)
        if st is None:
            raise HTTPException(404, "unknown job")
        return {
            "status": st.status,
            "progress": st.progress,
            "outputs": [
                {"path": str(o.path), "content_type": o.content_type, "meta": o.meta}
                for o in st.outputs
            ],
            "error_type": st.error_type,
            "error": st.error,
        }

    @app.post("/run/{job_id}/cancel", status_code=202)
    async def cancel(job_id: str):
        st = runs.get(job_id)
        if st is None:
            raise HTTPException(404, "unknown job")
        if st.status == "running":
            st.cancel = True
        return {"job_id": job_id}

    return app
