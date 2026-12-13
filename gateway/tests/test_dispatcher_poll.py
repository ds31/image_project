import asyncio

import httpx
from genworker.fake import FakeBackend
from genworker.server import make_worker_app

from test_jobs import H, gateway, submit, wait_status  # noqa: F401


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
