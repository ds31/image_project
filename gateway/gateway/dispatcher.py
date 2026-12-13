"""Runs jobs: waits for the GPU, hands the job to its worker, collects results."""

import asyncio
import time

import httpx

from .arbiter import GpuArbiter
from .files import FileStore
from .jobs import ACTIVE, Job, JobStore
from .logs import log_event
from .registry import Registry
from .voices import SPEECH_APP, VOICE_PREFIX, VoiceStore

TERMINAL = ("done", "failed", "cancelled")


class WorkerRejected(Exception):
    pass


class WorkerLostJob(Exception):
    pass


class WorkerUnreachable(Exception):
    pass


class InputMissing(Exception):
    pass


class Dispatcher:
    def __init__(self, store: JobStore, files: FileStore, registry: Registry,
                 arbiter: GpuArbiter, worker_http: httpx.AsyncClient, *,
                 poll_s: float = 1.0, voices: VoiceStore | None = None,
                 poll_grace_s: float = 300.0):
        self.voices = voices
        self.store = store
        self.files = files
        self.registry = registry
        self.arbiter = arbiter
        self.http = worker_http
        self.poll_s = poll_s
        self.poll_grace_s = poll_grace_s
        self._tasks: dict[str, asyncio.Task] = {}
        self._on_worker: set[str] = set()  # jobs past the arbiter, owned by a worker
        self._cancelling: set[str] = set()  # user asked to cancel
        # service → ids of runs we gave up on while the worker was unreachable
        self._orphans: dict[str, set[str]] = {}

    def submit(self, job: Job) -> None:
        log_event("job_submitted", job_id=job.id, app=job.app, key_id=job.key_id,
                  status="queued")
        task = asyncio.create_task(self._run(job))
        self._tasks[job.id] = task
        task.add_done_callback(lambda _t: self._forget(job.id))

    def _forget(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)
        self._on_worker.discard(job_id)
        self._cancelling.discard(job_id)

    async def cancel(self, job_id: str) -> None:
        """Stop an active job.

        Still waiting for the GPU: marked cancelled now and never reaches the
        worker. On the worker: the worker is told to stop and the job becomes
        cancelled once the worker reports it.
        """
        job = await self.store.fetch(job_id)
        if job is None or job.status not in ACTIVE:
            return
        self._cancelling.add(job_id)
        if job_id in self._on_worker:
            await self._cancel_on_worker(job)
            return
        task = self._tasks.get(job_id)
        if task is not None:
            task.cancel()
        await self.store.update(job_id, status="cancelled", finished_at=time.time())
        self._log_end(job, "cancelled")

    def _log_end(self, job: Job, status: str, error_type: str | None = None) -> None:
        log_event(f"job_{status}", job_id=job.id, app=job.app, key_id=job.key_id,
                  status=status, error_type=error_type,
                  duration_ms=round((time.time() - job.created_at) * 1000))

    async def recover(self) -> None:
        """On start: jobs that were running are lost, queued ones are resubmitted.

        A lost job may still be running on its worker: it becomes an orphan and is
        cancelled now, or, if the worker does not answer, before the service is next
        used or unloaded.
        """
        for job in await self.store.list_by_status("running"):
            await self.store.update(
                job.id, status="failed", error_type="GatewayRestart",
                error="gateway restarted while the job was running",
                finished_at=time.time(),
            )
            if job.service in self.registry.urls:
                self._orphans.setdefault(job.service, set()).add(job.id)
        for service in list(self._orphans):
            await self.cancel_orphans(service)
        for job in await self.store.list_by_status("queued"):
            self.submit(job)

    async def close(self) -> None:
        """Stop all tasks without touching job state (recover() handles it)."""
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, job: Job) -> None:
        try:
            async with self.arbiter.acquire(job.service):
                # From here cancel() goes through the worker instead of task.cancel().
                self._on_worker.add(job.id)
                await self.store.update(job.id, status="running", started_at=time.time())
                log_event("job_started", job_id=job.id, app=job.app, key_id=job.key_id,
                          status="running")
                st = await self._execute(job)
            await self._finish(job, st)
        except asyncio.CancelledError:
            if job.id in self._cancelling:
                return  # cancel() already recorded it
            raise  # shutdown: recover() sorts it out on next start
        except Exception as e:  # noqa: BLE001
            await self.store.update(
                job.id, status="failed", error_type=type(e).__name__,
                error=str(e) or type(e).__name__, finished_at=time.time(),
            )
            self._log_end(job, "failed", type(e).__name__)

    async def run_request(self, job: Job) -> dict:
        """Body of the worker's POST /run."""
        inputs = []
        params = job.params
        for fid in job.input_file_ids:
            rec = await self.files.get(fid, job.key_id)
            if rec is None or not rec.path.exists():
                raise InputMissing(f"input file is gone: {fid}")
            inputs.append(str(rec.path))
        voice_id = params.get("voice")
        if (job.app == SPEECH_APP and isinstance(voice_id, str)
                and voice_id.startswith(VOICE_PREFIX)):
            # A saved voice: its sample goes to the worker as an input.
            voice = await self.voices.get(voice_id) if self.voices else None
            rec = await self.files.get(voice.file_id, voice.key_id) if voice else None
            if rec is None or not rec.path.exists():
                raise InputMissing("voice is gone")
            inputs.insert(0, str(rec.path))  # the worker clones from inputs[0]
            params = {**params, "ref_text": voice.ref_text}
        return {"job_id": job.id, "app": job.app, "params": params, "inputs": inputs}

    async def _execute(self, job: Job) -> dict:
        url = self.registry.urls[job.service]
        body = await self.run_request(job)
        while True:
            await self.cancel_orphans(job.service)
            r = await self.http.post(f"{url}/run", json=body)
            if r.status_code != 409:
                break
            # Worker still busy with a run we do not own (e.g. from before a restart).
            if job.id in self._cancelling:
                return {"status": "cancelled"}
            await asyncio.sleep(self.poll_s)
        if r.status_code >= 400:
            raise WorkerRejected(f"worker answered {r.status_code}: {r.text[:500]}")
        acked = False  # the worker confirmed our cancel (2xx/404)
        progress = 0.0
        last_ok = time.monotonic()
        while True:
            if job.id in self._cancelling and not acked:
                # Also covers a cancel that came while /run was in flight or the
                # worker was unreachable: re-sent until the worker confirms.
                acked = await self._cancel_on_worker(job)
            await asyncio.sleep(self.poll_s)
            try:
                r = await self.http.get(f"{url}/run/{job.id}")
                broken = r.status_code >= 500
            except httpx.TransportError:
                broken = True
            if broken:
                # Network blip or worker busy restarting: keep the job (and the GPU)
                # until the worker has been silent for the whole grace window.
                if time.monotonic() - last_ok >= self.poll_grace_s:
                    if not acked:
                        # The run may still be alive: cancel it when the worker is back.
                        self._orphans.setdefault(job.service, set()).add(job.id)
                        log_event("job_orphaned", job_id=job.id, app=job.app,
                                  key_id=job.key_id)
                    if job.id in self._cancelling:
                        return {"status": "cancelled"}
                    raise WorkerUnreachable("the worker stopped answering")
                continue
            last_ok = time.monotonic()
            if r.status_code == 404:
                raise WorkerLostJob("the worker restarted and lost the job")
            r.raise_for_status()
            st = r.json()
            if st["status"] in TERMINAL:
                return st
            if st["progress"] != progress:
                progress = st["progress"]
                await self.store.update(job.id, progress=progress)

    async def _finish(self, job: Job, st: dict) -> None:
        now = time.time()
        if st["status"] == "done":
            ids = []
            for o in st["outputs"]:
                rec = await self.files.register(
                    job.key_id, o["path"], o["content_type"], "output", o.get("meta")
                )
                ids.append(rec.id)
            await self.store.update(job.id, status="done", progress=1.0,
                                    output_file_ids=ids, finished_at=now)
            self._log_end(job, "done")
        elif st["status"] == "failed":
            await self.store.update(job.id, status="failed", error_type=st["error_type"],
                                    error=st["error"], finished_at=now)
            self._log_end(job, "failed", st["error_type"])
        else:
            await self.store.update(job.id, status="cancelled", finished_at=now)
            self._log_end(job, "cancelled")

    async def _cancel_on_worker(self, job: Job) -> bool:
        """Ask the worker to stop; True once it answered 2xx or 404."""
        return await self._post_cancel(job.service, job.id)

    async def _post_cancel(self, service: str, job_id: str) -> bool:
        try:
            r = await self.http.post(f"{self.registry.urls[service]}/run/{job_id}/cancel")
        except httpx.HTTPError:
            return False  # unreachable worker: retried by the poll loop / orphan sweep
        return r.status_code < 300 or r.status_code == 404

    async def cancel_orphans(self, service: str) -> None:
        """Stop runs we gave up on (outage, gateway restart) before the service takes
        new work or is unloaded. Unconfirmed cancels stay for the next call."""
        orphans = self._orphans.get(service)
        for job_id in list(orphans or ()):
            if await self._post_cancel(service, job_id):
                orphans.discard(job_id)
                log_event("orphan_cancelled", job_id=job_id)
