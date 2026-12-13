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
