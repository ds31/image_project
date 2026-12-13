import json
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from gateway.main import create_app
from gateway.settings import Settings

ADMIN = "a" * 40
H = {"Authorization": f"Bearer {ADMIN}"}


class FakeControl:
    async def load(self): ...
    async def unload(self): ...
    async def loaded(self):
        return True


def fake_vllm(state):
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        state.bodies.append(body)
        state.held_during.append(state.held)
        state.auth.append(request.headers.get("authorization"))
        if body.get("stream"):
            async def gen():
                for i in range(3):
                    state.held_during.append(state.held)
                    yield f'data: {{"n": {i}}}\n\n'.encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")
        return {"id": "c1", "choices": [{"message": {"role": "assistant", "content": "hi"}}]}

    return app


@pytest.fixture
async def llm(tmp_path, profile_yaml):
    stack = AsyncExitStack()
    state = SimpleNamespace(bodies=[], held=False, held_during=[], auth=[])
    http = await stack.enter_async_context(
        httpx.AsyncClient(mounts={"http://llm": httpx.ASGITransport(app=fake_vllm(state))})
    )
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml({"llm": (0, False)}),
        hw_profile="test", compose_profiles="llm", worker_urls={"llm": "http://llm"},
    )
    app = create_app(settings, worker_http=http, controls={"llm": FakeControl()})
    await stack.enter_async_context(app.router.lifespan_context(app))

    real = app.state.arbiter.acquire

    @asynccontextmanager
    async def spy(service):
        async with real(service):
            state.held = service == "llm"
            try:
                yield
            finally:
                state.held = False

    app.state.arbiter.acquire = spy
    client = await stack.enter_async_context(
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://g")
    )
    yield SimpleNamespace(client=client, state=state, app=app)
    await stack.aclose()


async def test_chat_proxies_to_vllm_and_rewrites_model(llm):
    r = await llm.client.post(
        "/v1/chat/completions", headers=H,
        json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hi"
    assert llm.state.bodies[0]["model"] == "llm"
    assert llm.state.held_during == [True]
    assert llm.state.auth == [None]  # the client's key is not forwarded
    assert llm.state.held is False


async def test_chat_requires_key(llm):
    r = await llm.client.post("/v1/chat/completions", json={})
    assert r.status_code == 401
    assert (await llm.client.get("/v1/models")).status_code == 401


async def test_models(llm):
    r = await llm.client.get("/v1/models", headers=H)
    assert r.json() == {"data": [{"id": "llm"}]}


async def test_chat_file_url_inlined_and_foreign_file_404(llm, new_key):
    other = await new_key("other")
    png = b"\x89PNG\r\n\x1a\n" + b"1" * 16
    up = await llm.client.post(
        "/v1/files", files={"file": ("x", png, "image/png")}, headers=H
    )
    fid = up.json()["id"]

    def body(url):
        return {"model": "x", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": url}},
        ]}]}

    r = await llm.client.post("/v1/chat/completions", json=body(f"file:{fid}"), headers=H)
    assert r.status_code == 200
    import base64
    sent = llm.state.bodies[-1]["messages"][0]["content"][1]["image_url"]["url"]
    assert sent == "data:image/png;base64," + base64.b64encode(png).decode()
    n = len(llm.state.bodies)

    foreign = {"Authorization": f"Bearer {other['secret']}"}
    r = await llm.client.post("/v1/chat/completions", json=body(f"file:{fid}"), headers=foreign)
    assert r.status_code == 404
    r = await llm.client.post("/v1/chat/completions", json=body("file:f_nope"), headers=H)
    assert r.status_code == 404
    assert len(llm.state.bodies) == n  # never reached vLLM


async def test_chat_stream_passthrough(llm):
    async with llm.client.stream(
        "POST", "/v1/chat/completions", headers=H,
        json={"model": "x", "stream": True, "messages": []},
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join([c async for c in r.aiter_text()])
    events = [e for e in text.split("\n\n") if e]
    assert events == ['data: {"n": 0}', 'data: {"n": 1}', 'data: {"n": 2}', "data: [DONE]"]
    assert llm.state.bodies[0]["model"] == "llm"
    assert llm.state.held_during == [True, True, True, True]  # held while streaming
    assert llm.state.held is False


async def test_llm_not_enabled_is_404(tmp_path, profile_yaml):
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN,
        config_path=profile_yaml({"llm": (0, False), "image": (0, False)}),
        hw_profile="test", compose_profiles="image",
        worker_urls={"llm": "http://llm", "image": "http://image"},
    )
    from genworker.fake import FakeBackend
    from genworker.server import make_worker_app

    http = httpx.AsyncClient(mounts={
        "http://image": httpx.ASGITransport(app=make_worker_app(FakeBackend(service="image"), tmp_path))
    })
    app = create_app(settings, worker_http=http, apps_interval_s=0)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://g"
    ) as c:
        r = await c.post("/v1/chat/completions", json={"messages": []}, headers=H)
        assert (r.status_code, r.json()["detail"]) == (404, "service not enabled: llm")
        assert (await c.get("/v1/models", headers=H)).status_code == 404
    await http.aclose()


def _parts_body(part):
    return {"model": "x", "messages": [{"role": "user", "content": [part]}]}


async def test_chat_rejects_remote_urls(llm):
    for part in (
        {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
        {"type": "image_url", "image_url": {"url": "https://x/a.png"}},
        {"type": "video_url", "video_url": {"url": "https://x/a.mp4"}},
        {"type": "audio_url", "audio_url": {"url": "http://x/a.wav"}},
        {"type": "input_audio", "input_audio": {"url": "http://x/a.wav"}},
        {"type": "image_url", "image_url": {"url": 5}},
        {"type": "image_url", "image_url": {}},
        {"type": "video_url", "video_url": "http://x/a.mp4"},
    ):
        r = await llm.client.post("/v1/chat/completions", json=_parts_body(part), headers=H)
        assert r.status_code == 400, part
    assert llm.state.bodies == []


async def test_chat_allows_data_and_file_urls(llm):
    up = await llm.client.post(
        "/v1/files", files={"file": ("x", b"\x89PNG\r\n\x1a\n" + b"1" * 8, "image/png")},
        headers=H,
    )
    fid = up.json()["id"]
    for part in (
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": f"file:{fid}"}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
    ):
        r = await llm.client.post("/v1/chat/completions", json=_parts_body(part), headers=H)
        assert r.status_code == 200, part


async def test_chat_rejects_remote_urls_by_key_not_type(llm):
    # vLLM reads these keys whatever the part's type is (or with no type at all)
    for part in (
        {"image_url": "http://x/a.png"},
        {"image_url": {"url": "https://x/a.png"}},
        {"video_url": {"url": "https://x/a.mp4"}},
        {"audio_url": "http://x/a.wav"},
        {"input_audio": {"url": "http://x/a.wav"}},
        {"input_audio": {"data": "https://x/a.wav", "format": "wav"}},
        {"type": "input_image", "image_url": "https://x/a.png"},
        {"type": "input_image", "input_image": "https://x/a.png"},
        {"type": "text", "text": "hi", "image_url": "http://x/a.png"},
        {"type": "image_url", "image_url": {"url": "data:,x"}, "video_url": "http://x/a.mp4"},
        {"type": "image_url", "image_url": "ftp://x/a.png"},
        {"image_url": None},
        {"input_audio": {"format": "wav"}},
    ):
        r = await llm.client.post("/v1/chat/completions", json=_parts_body(part), headers=H)
        assert r.status_code == 400, part
    assert llm.state.bodies == []


async def test_chat_inlines_file_refs_in_string_and_typeless_parts(llm):
    import base64

    png = b"\x89PNG\r\n\x1a\n" + b"2" * 8
    up = await llm.client.post("/v1/files", files={"file": ("x", png, "image/png")}, headers=H)
    fid = up.json()["id"]
    want = "data:image/png;base64," + base64.b64encode(png).decode()
    for part, get in (
        ({"type": "input_image", "image_url": f"file:{fid}"}, lambda p: p["image_url"]),
        ({"image_url": {"url": f"file:{fid}"}}, lambda p: p["image_url"]["url"]),
        ({"image_url": "data:image/png;base64,AAAA"}, None),
    ):
        r = await llm.client.post("/v1/chat/completions", json=_parts_body(part), headers=H)
        assert r.status_code == 200, part
        sent = llm.state.bodies[-1]["messages"][0]["content"][0]
        if get is not None:
            assert get(sent) == want
