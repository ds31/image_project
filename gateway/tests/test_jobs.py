import asyncio
import re
import time
from contextlib import AsyncExitStack
from types import SimpleNamespace

import httpx
import pytest
from genworker.fake import EchoParams, FakeBackend
from genworker.server import make_worker_app
from pydantic import BaseModel

from gateway.auth import KeyStore
from gateway.controls import GenWorkerControl
from gateway.db import open_db
from gateway.jobs import JobStore
from gateway.main import create_app
from gateway.settings import Settings

ADMIN = "a" * 40
H = {"Authorization": f"Bearer {ADMIN}"}
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class OutOfMemoryError(RuntimeError):
    """Looks like torch.cuda.OutOfMemoryError to the worker."""


class EditParams(BaseModel):
    text: str


class Recorder(httpx.AsyncBaseTransport):
    """ASGI transport to an in-process worker that records requests; can play dead."""

    def __init__(self, app):
        self.inner = httpx.ASGITransport(app=app)
        self.calls: list[tuple[str, str]] = []
        self.down = False

    async def handle_async_request(self, request):
        self.calls.append((request.method, request.url.path))
        if self.down:
            raise httpx.ConnectError("worker is down", request=request)
        return await self.inner.handle_async_request(request)

    def runs(self) -> int:
        return self.calls.count(("POST", "/run"))


@pytest.fixture
async def gateway(tmp_path, profile_yaml):
    stack = AsyncExitStack()

    async def _start(backends: dict, services: dict | None = None, profiles: str | None = None,
                     controls=None, **settings_kw):
        services = services or {name: (0, False) for name in backends}
        workers = {s: Recorder(make_worker_app(b, tmp_path)) for s, b in backends.items()}
        http = await stack.enter_async_context(
            httpx.AsyncClient(mounts={f"http://{s}": t for s, t in workers.items()})
        )
        settings = Settings(
            data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml(services),
            hw_profile="test",
            compose_profiles=profiles if profiles is not None else ",".join(services),
            worker_urls={s: f"http://{s}" for s in services}, **settings_kw,
        )
        app = create_app(settings, worker_http=http, poll_s=0.01, apps_interval_s=0,
                         controls=controls(http) if controls else None)
        await stack.enter_async_context(app.router.lifespan_context(app))
        client = await stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://g")
        )
        return SimpleNamespace(app=app, client=client, workers=workers)

    yield _start
    await stack.aclose()


async def wait_status(client, job_id, until, headers=H, timeout=5.0):
    async with asyncio.timeout(timeout):
        while True:
            r = await client.get(f"/v1/jobs/{job_id}", headers=headers)
            assert r.status_code == 200, r.text
            if r.json()["status"] in until:
                return r.json()
            await asyncio.sleep(0.01)


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


async def submit(client, app="fake/echo", body=None, headers=H):
    r = await client.post(f"/v1/{app}/jobs", json=body or {"text": "hi"}, headers=headers)
    assert r.status_code == 202, r.text
    return r.json()["job_id"]


async def upload(client, data: bytes, ctype: str, headers=H) -> str:
    r = await client.post("/v1/files", files={"file": ("x", data, ctype)}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()["id"]


async def test_jobstore_roundtrip(tmp_path):
    db = await open_db(tmp_path / "g.db")
    try:
        store = JobStore(db)
        job = await store.create("k_1", "fake/echo", {"text": "hi"}, ["f_1"], service="image")
        assert re.fullmatch(r"j_[0-9a-f]{16}", job.id) and job.status == "queued"
        assert await store.get(job.id, "k_other") is None
        await store.update(job.id, status="running", progress=0.5, output_file_ids=["f_2"])
        got = await store.get(job.id, "k_1")
        assert (got.status, got.progress, got.params) == ("running", 0.5, {"text": "hi"})
        assert got.input_file_ids == ["f_1"] and got.output_file_ids == ["f_2"]
        assert [j.id for j in await store.list_by_status("queued", "running")] == [job.id]
        with pytest.raises(ValueError):
            await store.update(job.id, key_id="k_evil")
    finally:
        await db.close()


async def test_disabled_service_app_is_404_with_message(gateway):
    g = await gateway({}, services={"llm": (0, False), "image": (0, False)}, profiles="llm")
    r = await g.client.post("/v1/fake/echo/jobs", json={"text": "hi"}, headers=H)
    assert r.status_code == 404
    assert r.json()["detail"] == "service not enabled: fake"
    assert (await g.client.get("/v1/apps", headers=H)).json()["apps"] == []


async def test_apps_lists_enabled_apps(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    apps = (await g.client.get("/v1/apps", headers=H)).json()["apps"]
    assert [(a["name"], a["service"]) for a in apps] == [("fake/echo", "image")]
    assert apps[0]["schema"]["required"] == ["text"]
    assert (await g.client.get("/v1/apps")).status_code == 401


async def test_job_lifecycle_done(gateway):
    g = await gateway({"image": FakeBackend(service="image", delay_s=0.2)})
    async with g.app.state.arbiter.acquire("image"):  # card busy → job waits
        r = await g.client.post("/v1/fake/echo/jobs", json={"text": "hi"}, headers=H)
        assert r.status_code == 202
        jid = r.json()["job_id"]
        assert re.fullmatch(r"j_[0-9a-f]{16}", jid) and r.json()["status"] == "queued"
        await settle()
        assert (await g.client.get(f"/v1/jobs/{jid}", headers=H)).json()["status"] == "queued"
        r = await g.client.get(f"/v1/jobs/{jid}/result", headers=H)
        assert r.status_code == 409
    await wait_status(g.client, jid, {"running"})
    st = await wait_status(g.client, jid, {"done", "failed"})
    assert st["status"] == "done" and st["progress"] == 1.0
    assert st["app"] == "fake/echo" and st["started_at"] and st["finished_at"]

    res = (await g.client.get(f"/v1/jobs/{jid}/result", headers=H)).json()
    (f,) = res["files"]
    assert f["content_type"] == "text/plain" and f["meta"] == {}
    assert f["url"] == f"/v1/files/{f['file_id']}"
    assert (await g.client.get(f["url"], headers=H)).text == "hi"


async def test_other_key_cannot_see_job_404(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    keys = []
    for name in ("a", "b"):
        r = await g.client.post("/v1/admin/keys", json={"name": name}, headers=H)
        keys.append({"Authorization": f"Bearer {r.json()['secret']}"})
    a, b = keys
    jid = await submit(g.client, headers=a)
    await wait_status(g.client, jid, {"done"}, headers=a)
    assert (await g.client.get(f"/v1/jobs/{jid}", headers=b)).status_code == 404
    assert (await g.client.get(f"/v1/jobs/{jid}/result", headers=b)).status_code == 404
    assert (await g.client.post(f"/v1/jobs/{jid}/cancel", headers=b)).status_code == 404
    assert (await g.client.delete(f"/v1/jobs/{jid}", headers=b)).status_code == 404
    assert (await g.client.get(f"/v1/jobs/{jid}/result", headers=a)).status_code == 200


async def test_invalid_params_422_worker_not_called(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    for body in ({"text": 5}, {}, {"text": "hi", "input_file_ids": "f_1"}):
        r = await g.client.post("/v1/fake/echo/jobs", json=body, headers=H)
        assert r.status_code == 422, body
    r = await g.client.post("/v1/fake/echo/jobs", json=["text"], headers=H)
    assert r.status_code == 422
    r = await g.client.post("/v1/image/nope/jobs", json={}, headers=H)
    assert r.status_code == 404 and r.json()["detail"] == "unknown app: image/nope"
    assert g.workers["image"].runs() == 0


async def test_edit_rejects_wrong_inputs_400(gateway):
    backend = FakeBackend(service="image")
    backend.apps["image/edit"] = EditParams
    g = await gateway({"image": backend})
    txt = await upload(g.client, b"not an image", "text/plain")
    pngs = [await upload(g.client, PNG, "image/png") for _ in range(4)]

    async def edit(ids):
        return await g.client.post(
            "/v1/image/edit/jobs", json={"text": "x", "input_file_ids": ids}, headers=H
        )

    r = await edit([txt])
    assert r.status_code == 400 and "image/png" in r.json()["detail"]
    assert (await edit([])).status_code == 400
    assert (await edit(pngs)).status_code == 400  # 4 > 3
    assert (await edit(["f_0000000000000000"])).status_code == 404
    assert g.workers["image"].runs() == 0

    r = await edit(pngs[:3])
    assert r.status_code == 202
    await wait_status(g.client, r.json()["job_id"], {"done"})
    assert g.workers["image"].runs() == 1


async def test_generate_rejects_input_files_400(gateway):
    backend = FakeBackend(service="image")
    backend.apps["image/generate"] = EditParams
    g = await gateway({"image": backend})
    fid = await upload(g.client, PNG, "image/png")
    r = await g.client.post(
        "/v1/image/generate/jobs", json={"text": "x", "input_file_ids": [fid]}, headers=H
    )
    assert r.status_code == 400, r.text
    assert g.workers["image"].runs() == 0


async def test_foreign_input_file_404(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    r = await g.client.post("/v1/admin/keys", json={"name": "b"}, headers=H)
    b = {"Authorization": f"Bearer {r.json()['secret']}"}
    fid = await upload(g.client, PNG, "image/png")  # belongs to admin
    r = await g.client.post(
        "/v1/fake/echo/jobs", json={"text": "x", "input_file_ids": [fid]}, headers=b
    )
    assert r.status_code == 404
    assert g.workers["image"].runs() == 0


async def test_worker_crash_marks_failed_and_frees_gpu(gateway):
    backend = FakeBackend(
        service="image", fail_with=OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
    )
    g = await gateway({"image": backend})
    jid = await submit(g.client)
    st = await wait_status(g.client, jid, {"done", "failed"})
    assert st["status"] == "failed"
    assert st["error_type"] == "OutOfMemoryError" and "out of memory" in st["error"]
    assert (await g.client.get(f"/v1/jobs/{jid}/result", headers=H)).status_code == 409

    backend.fail_with = None
    jid2 = await submit(g.client)
    assert (await wait_status(g.client, jid2, {"done", "failed"}))["status"] == "done"


async def test_worker_unreachable_marks_failed_and_frees_gpu(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    async with g.app.state.arbiter.acquire("image"):  # model loaded, card held
        jid = await submit(g.client)
        g.workers["image"].down = True
    st = await wait_status(g.client, jid, {"done", "failed"})
    assert st["status"] == "failed" and st["error_type"] == "ConnectError"
    g.workers["image"].down = False
    jid2 = await submit(g.client)
    assert (await wait_status(g.client, jid2, {"done", "failed"}))["status"] == "done"


async def test_recover_after_restart(gateway, tmp_path):
    db = await open_db(tmp_path / "gateway.db")
    key_id, secret = await KeyStore(db).create("k")
    store = JobStore(db)
    running = await store.create(key_id, "fake/echo", {"text": "lost"}, [], service="image")
    await store.update(running.id, status="running", started_at=1.0)
    queued = await store.create(key_id, "fake/echo", {"text": "again"}, [], service="image")
    await db.close()

    g = await gateway({"image": FakeBackend(service="image")})
    h = {"Authorization": f"Bearer {secret}"}
    st = await wait_status(g.client, running.id, {"failed"}, headers=h)
    assert st["error_type"] == "GatewayRestart"
    assert (await wait_status(g.client, queued.id, {"done"}, headers=h))["status"] == "done"
    res = (await g.client.get(f"/v1/jobs/{queued.id}/result", headers=h)).json()
    assert (await g.client.get(res["files"][0]["url"], headers=h)).text == "again"
    assert g.workers["image"].runs() == 1  # the lost running job is not re-run


async def test_cancel_queued_and_running(gateway):
    backend = FakeBackend(service="image", delay_s=30)
    g = await gateway({"image": backend})

    # queued: the card is held, the job never reaches the worker
    async with g.app.state.arbiter.acquire("image"):
        jid = await submit(g.client)
        await settle()
        r = await g.client.post(f"/v1/jobs/{jid}/cancel", headers=H)
        assert r.status_code == 200 and r.json()["status"] == "cancelled"
    await settle()
    assert (await g.client.get(f"/v1/jobs/{jid}", headers=H)).json()["status"] == "cancelled"
    assert g.workers["image"].runs() == 0

    # running: the worker is told to stop
    jid = await submit(g.client)
    await wait_status(g.client, jid, {"running"})
    r = await g.client.post(f"/v1/jobs/{jid}/cancel", headers=H)
    assert r.status_code == 200
    st = await wait_status(g.client, jid, {"cancelled", "done", "failed"})
    assert st["status"] == "cancelled" and st["finished_at"]
    assert (await g.client.post(f"/v1/jobs/{jid}/cancel", headers=H)).status_code == 409

    # the card is free again
    backend.delay_s = 0
    jid = await submit(g.client)
    assert (await wait_status(g.client, jid, {"done", "failed"}))["status"] == "done"


async def test_delete_job_removes_outputs(gateway):
    g = await gateway({"image": FakeBackend(service="image")})
    async with g.app.state.arbiter.acquire("image"):
        jid = await submit(g.client)
        assert (await g.client.delete(f"/v1/jobs/{jid}", headers=H)).status_code == 409
    await wait_status(g.client, jid, {"done"})
    url = (await g.client.get(f"/v1/jobs/{jid}/result", headers=H)).json()["files"][0]["url"]
    assert (await g.client.delete(f"/v1/jobs/{jid}", headers=H)).status_code == 204
    assert (await g.client.get(f"/v1/jobs/{jid}", headers=H)).status_code == 404
    assert (await g.client.get(url, headers=H)).status_code == 404


class BlockingFake(FakeBackend):
    """text == "block" runs until cancelled; anything else echoes at once."""

    def run(self, app, params, inputs, out_dir, progress, cancelled):
        if params.text == "block":
            while not cancelled():
                time.sleep(0.01)
            return []
        return super().run(app, params, inputs, out_dir, progress, cancelled)


async def test_waits_while_worker_busy_and_can_be_cancelled_there(gateway):
    g = await gateway({"image": BlockingFake(service="image")})
    w = httpx.AsyncClient(transport=g.workers["image"].inner, base_url="http://w")

    async def occupy(job_id):  # a run the gateway does not know about (e.g. pre-restart)
        r = await w.post("/run", json={"job_id": job_id, "app": "fake/echo",
                                       "params": {"text": "block"}})
        assert r.status_code == 202

    async with w:
        try:
            await _busy_scenario(g, occupy, w)
        finally:  # never leave a blocking worker thread behind
            for other in ("other1", "other2"):
                await w.post(f"/run/{other}/cancel")


async def _busy_scenario(g, occupy, w):
    await occupy("other1")
    jid = await submit(g.client)
    await wait_status(g.client, jid, {"running"})
    await asyncio.sleep(0.05)  # several gateway polls (poll_s=0.01) get 409 busy
    assert (await g.client.get(f"/v1/jobs/{jid}", headers=H)).json()["status"] == "running"
    await w.post("/run/other1/cancel")  # worker frees up → our job goes through
    assert (await wait_status(g.client, jid, {"done", "failed"}))["status"] == "done"

    await occupy("other2")
    jid = await submit(g.client)
    await wait_status(g.client, jid, {"running"})
    assert (await g.client.post(f"/v1/jobs/{jid}/cancel", headers=H)).status_code == 200
    st = await wait_status(g.client, jid, {"cancelled", "done", "failed"})
    assert st["status"] == "cancelled"


class LoggedControl(GenWorkerControl):
    """Real genworker control that logs; image's load can be held on a gate."""

    def __init__(self, name, http, log, gate=None, started=None):
        super().__init__(f"http://{name}", http)
        self.name, self.log, self.gate, self.started = name, log, gate, started

    async def load(self):
        if self.gate is not None:
            self.log.append(("load-start", self.name))
            self.started.set()
            try:
                await self.gate.wait()
            except asyncio.CancelledError:
                self.log.append(("load-interrupted", self.name))
                raise
        await super().load()
        self.log.append(("load", self.name))

    async def unload(self):
        await super().unload()
        self.log.append(("unload", self.name))


async def test_cancel_during_model_load_does_not_abandon_the_load(gateway):
    log: list = []
    gate, started = asyncio.Event(), asyncio.Event()
    tts_backend = FakeBackend(service="tts")
    tts_backend.apps = {"tts/echo": EchoParams}
    g = await gateway(
        {"image": FakeBackend(service="image"), "tts": tts_backend},
        controls=lambda http: {
            "image": LoggedControl("image", http, log, gate, started),
            "tts": LoggedControl("tts", http, log),
        },
    )
    img = await submit(g.client)
    async with asyncio.timeout(5):
        await started.wait()
    r = await g.client.post(f"/v1/jobs/{img}/cancel", headers=H)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    tts = await submit(g.client, app="tts/echo")
    await settle()
    assert log == [("unload", "tts"), ("load-start", "image")]  # tts waits for the swap

    gate.set()
    assert (await wait_status(g.client, tts, {"done", "failed"}))["status"] == "done"
    assert log[1:] == [("load-start", "image"), ("load", "image"),
                       ("unload", "image"), ("load", "tts")]
    assert (await g.client.get(f"/v1/jobs/{img}", headers=H)).json()["status"] == "cancelled"
    assert g.workers["image"].runs() == 0


async def test_text_to_video_rejects_inputs(gateway):
    backend = FakeBackend(service="video")
    backend.apps = {"video/text-to-video": EchoParams}
    g = await gateway({"video": backend})
    r = await g.client.post("/v1/video/text-to-video/jobs", headers=H,
                            json={"text": "hi", "input_file_ids": ["f_x"]})
    assert r.status_code == 400, r.text


async def test_image_to_video_needs_exactly_one_image_400(gateway):
    backend = FakeBackend(service="video")
    backend.apps = {"video/image-to-video": EchoParams}
    g = await gateway({"video": backend})
    txt = await upload(g.client, b"not an image", "text/plain")
    pngs = [await upload(g.client, PNG, "image/png") for _ in range(2)]

    async def i2v(ids):
        return await g.client.post("/v1/video/image-to-video/jobs", headers=H,
                                   json={"text": "x", "input_file_ids": ids})

    for ids in ([], pngs, [txt]):
        r = await i2v(ids)
        assert r.status_code == 400, (ids, r.text)
    assert g.workers["video"].runs() == 0
    r = await i2v(pngs[:1])
    assert r.status_code == 202
    await wait_status(g.client, r.json()["job_id"], {"done"})
    assert g.workers["video"].runs() == 1
