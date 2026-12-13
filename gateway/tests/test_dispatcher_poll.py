import asyncio
import time
from contextlib import AsyncExitStack

import httpx
from genworker.fake import EchoParams, FakeBackend
from genworker.server import make_worker_app

from gateway.auth import KeyStore
from gateway.db import open_db
from gateway.jobs import JobStore
from gateway.main import create_app
from gateway.settings import Settings
from test_jobs import ADMIN, H, BlockingFake, Recorder, gateway, submit, wait_status  # noqa: F401


class Flaky(httpx.AsyncBaseTransport):
    """Wraps a worker transport; GET /run/{id} follows a script, then passes through."""

    def __init__(self, inner, script):
        self.inner = inner
        self.script = list(script)

    async def handle_async_request(self, request):
        if request.method == "GET" and request.url.path.startswith("/run/") and self.script:
            step = self.script.pop(0) if self.script[0] != "always" else "always"
            if step == "connect" or step == "always":
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(step, request=request)
        return await self.inner.handle_async_request(request)


def flaky(g, script):
    rec = g.workers["image"]
    rec.inner = Flaky(rec.inner, script)


async def test_poll_survives_transient_errors(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    flaky(g, [503, "connect", 502])
    job_id = await submit(g.client)
    assert (await wait_status(g.client, job_id, ("done", "failed")))["status"] == "done"


async def test_poll_gives_up_after_grace(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=0.5)}, poll_grace_s=0.3)
    flaky(g, ["always"])
    job_id = await submit(g.client)
    job = await wait_status(g.client, job_id, ("done", "failed"))
    assert (job["status"], job["error_type"]) == ("failed", "WorkerUnreachable")


async def test_poll_404_still_fails_fast(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=0.5)}, poll_grace_s=60)
    flaky(g, [404])
    job_id = await submit(g.client)
    job = await wait_status(g.client, job_id, ("done", "failed"), timeout=2)
    assert (job["status"], job["error_type"]) == ("failed", "WorkerLostJob")


class Outage(httpx.AsyncBaseTransport):
    """Worker transport that can be switched off; keeps a call log."""

    def __init__(self, inner):
        self.inner = inner
        self.down = False
        self.calls = []

    async def handle_async_request(self, request):
        self.calls.append((request.method, request.url.path))
        if self.down:
            raise httpx.ConnectError("down", request=request)
        return await self.inner.handle_async_request(request)


def outage(g):
    rec = g.workers["image"]
    rec.inner = Outage(rec.inner)
    return rec.inner


async def test_cancel_during_outage_is_resent(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=1.0)},
                      poll_grace_s=30)
    out = outage(g)
    job_id = await submit(g.client)
    await wait_status(g.client, job_id, ("running",))
    await asyncio.sleep(0.1)  # the run reached the worker
    out.down = True
    r = await g.client.post(f"/v1/jobs/{job_id}/cancel", headers=H)
    assert r.status_code < 300
    await asyncio.sleep(0.1)
    out.down = False
    job = await wait_status(g.client, job_id, ("done", "failed", "cancelled"))
    assert job["status"] == "cancelled"
    assert ("POST", f"/run/{job_id}/cancel") in out.calls


async def test_grace_expiry_on_cancelled_job_is_cancelled(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=1.0)},
                      poll_grace_s=0.3)
    out = outage(g)
    job_id = await submit(g.client)
    await wait_status(g.client, job_id, ("running",))
    await asyncio.sleep(0.1)  # the run reached the worker
    out.down = True
    await g.client.post(f"/v1/jobs/{job_id}/cancel", headers=H)
    job = await wait_status(g.client, job_id, ("done", "failed", "cancelled"))
    assert job["status"] == "cancelled"


async def test_orphan_cancelled_when_worker_returns(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=1.0)},
                      poll_grace_s=0.3)
    out = outage(g)
    first = await submit(g.client)
    await wait_status(g.client, first, ("running",))
    await asyncio.sleep(0.1)  # the run reached the worker
    out.down = True
    job = await wait_status(g.client, first, ("failed",))
    assert job["error_type"] == "WorkerUnreachable"
    out.down = False
    out.calls.clear()
    second = await submit(g.client)
    await wait_status(g.client, second, ("done", "failed", "cancelled"), timeout=5)
    cancel = ("POST", f"/run/{first}/cancel")
    assert cancel in out.calls
    assert out.calls.index(cancel) < out.calls.index(("POST", "/run"))


# --- runs left on a worker that shares the card with another service -------------------

SHARED = {"video": (0, False), "image": (0, False)}  # one card, nothing resident


def video_backend():
    b = BlockingFake(service="video")
    b.apps = {"video/echo": EchoParams}
    return b


async def stop_runs(rec, *job_ids):
    """Never leave a blocking worker thread behind."""
    async with httpx.AsyncClient(transport=rec.inner, base_url="http://w") as w:
        for jid in job_ids:
            await w.post(f"/run/{jid}/cancel")


async def test_image_waits_for_video_orphan_to_be_cancelled(gateway):
    g = await gateway({"video": video_backend(), "image": FakeBackend(service="image")},
                      services=SHARED, poll_grace_s=0.3)
    video = g.workers["video"]
    first = await submit(g.client, app="video/echo", body={"text": "block"})
    try:
        await wait_status(g.client, first, ("running",))
        await asyncio.sleep(0.1)  # the run reached the worker
        video.down = True
        job = await wait_status(g.client, first, ("failed",))
        assert job["error_type"] == "WorkerUnreachable"  # the run itself goes on
        video.down = False
        video.calls.clear()
        img = await submit(g.client)
        job = await wait_status(g.client, img, ("done", "failed"))
        assert job["status"] == "done", job
        assert ("POST", f"/run/{first}/cancel") in video.calls
        assert video.calls.index(("POST", f"/run/{first}/cancel")) < len(video.calls) - 1
        assert video.calls[-1] == ("POST", "/unload")
    finally:
        await stop_runs(video, first)


async def test_unload_fails_only_after_grace_when_worker_stays_busy(gateway):
    g = await gateway({"video": video_backend(), "image": FakeBackend(service="image")},
                      services=SHARED, poll_grace_s=0.3)
    video = g.workers["video"]
    async with httpx.AsyncClient(transport=video.inner, base_url="http://w") as w:
        # a run the gateway knows nothing about: no orphan to cancel
        r = await w.post("/run", json={"job_id": "foreign", "app": "video/echo",
                                       "params": {"text": "block"}})
        assert r.status_code == 202
    try:
        t = time.monotonic()
        img = await submit(g.client)
        job = await wait_status(g.client, img, ("done", "failed"))
        assert job["status"] == "failed" and "409" in job["error"]
        assert time.monotonic() - t >= 0.3
        assert video.calls.count(("POST", "/unload")) > 1  # retried while busy
    finally:
        await stop_runs(video, "foreign")


class CancelDown(httpx.AsyncBaseTransport):
    """Worker transport whose /run/{id}/cancel is unreachable while `down`."""

    def __init__(self, inner):
        self.inner = inner
        self.down = True
        self.calls = []

    async def handle_async_request(self, request):
        self.calls.append((request.method, request.url.path))
        if self.down and request.url.path.endswith("/cancel"):
            raise httpx.ConnectError("down", request=request)
        return await self.inner.handle_async_request(request)


async def _restart_with_running_video(tmp_path, profile_yaml, cancel_down: bool):
    """A gateway starting over a DB that says a video job is running, while the video
    worker is in fact still running it. Returns (stack, app, client, video transport, id)."""
    db = await open_db(tmp_path / "gateway.db")
    key_id, _ = await KeyStore(db).create("k")
    running = await JobStore(db).create(key_id, "video/echo", {"text": "block"}, [],
                                        service="video")
    await JobStore(db).update(running.id, status="running", started_at=1.0)
    await db.close()

    video = Recorder(make_worker_app(video_backend(), tmp_path))
    image = Recorder(make_worker_app(FakeBackend(service="image"), tmp_path))
    async with httpx.AsyncClient(transport=video.inner, base_url="http://w") as w:
        r = await w.post("/run", json={"job_id": running.id, "app": "video/echo",
                                       "params": {"text": "block"}})
        assert r.status_code == 202
    vt = CancelDown(video) if cancel_down else video
    stack = AsyncExitStack()
    http = await stack.enter_async_context(httpx.AsyncClient(
        mounts={"http://video": vt, "http://image": image}))
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml(SHARED),
        hw_profile="test", compose_profiles="video,image",
        worker_urls={"video": "http://video", "image": "http://image"}, poll_grace_s=2.0,
    )
    app = create_app(settings, worker_http=http, poll_s=0.01, apps_interval_s=0)
    await stack.enter_async_context(app.router.lifespan_context(app))
    client = await stack.enter_async_context(
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://g"))
    return stack, app, client, video, vt, running.id


async def worker_busy(rec) -> bool:
    async with httpx.AsyncClient(transport=rec.inner, base_url="http://w") as w:
        return (await w.get("/health")).json()["busy"]


async def test_restart_cancels_running_video_on_worker(tmp_path, profile_yaml):
    stack, app, client, video, _, jid = await _restart_with_running_video(
        tmp_path, profile_yaml, cancel_down=False)
    try:
        assert ("POST", f"/run/{jid}/cancel") in video.calls
        async with asyncio.timeout(2):
            while await worker_busy(video):
                await asyncio.sleep(0.01)
        img = await submit(client)
        assert (await wait_status(client, img, ("done", "failed")))["status"] == "done"
    finally:
        await stop_runs(video, jid)
        await stack.aclose()


async def test_restart_keeps_orphan_when_worker_unreachable(tmp_path, profile_yaml):
    stack, app, client, video, vt, jid = await _restart_with_running_video(
        tmp_path, profile_yaml, cancel_down=True)
    try:
        assert ("POST", f"/run/{jid}/cancel") in vt.calls  # tried at start
        assert await worker_busy(video)  # ... but it did not get through
        vt.down = False
        img = await submit(client)  # the swap to image cancels it, then waits
        assert (await wait_status(client, img, ("done", "failed")))["status"] == "done"
        assert not await worker_busy(video)
    finally:
        await stop_runs(video, jid)
        await stack.aclose()
