import io
import wave

import httpx
import pytest
from genworker.fake import FakeBackend
from genworker.server import make_worker_app

from gateway.main import create_app
from gateway.retention import purge_expired
from gateway.settings import Settings

ADMIN = "a" * 40
H = {"Authorization": f"Bearer {ADMIN}"}


def wav_bytes(seconds: float, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


async def upload(client, data, headers=H, ctype="audio/wav"):
    r = await client.post("/v1/files", files={"file": ("s", data, ctype)}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()["id"]


class TtsBackend(FakeBackend):
    """Fake tts worker: advertises voice presets and records what run() got."""

    def __init__(self):
        super().__init__(service="tts")
        self.seen: list[tuple[dict, list]] = []
        from pydantic import BaseModel

        class Speech(BaseModel):
            text: str
            voice: str
            ref_text: str | None = None

        self.apps = {"tts/speech": Speech}
        self.params_cls = Speech

    def run(self, app, params, inputs, out_dir, progress, cancelled):
        self.seen.append((params.model_dump(), [p.name for p in inputs]))
        out = out_dir / "o.txt"
        out.write_text("x")
        from genworker.backend import OutputFile

        return [OutputFile(out, "text/plain", {})]


@pytest.fixture
async def tts(tmp_path, profile_yaml):
    backend = TtsBackend()
    worker = make_worker_app(backend, tmp_path)

    http = httpx.AsyncClient(mounts={"http://tts": httpx.ASGITransport(app=worker)})
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml({"tts": (0, False)}),
        hw_profile="test", compose_profiles="tts", worker_urls={"tts": "http://tts"},
    )
    app = create_app(settings, worker_http=http, poll_s=0.01, apps_interval_s=0)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://g"
    ) as c:
        # give the registry a voice enum, as the real tts worker schema has
        info = app.state.registry.apps["tts/speech"]
        info.schema.setdefault("properties", {})["voice"] = {
            "anyOf": [{"enum": ["alice", "bob"]}, {"pattern": "^v_"}]
        }
        c.backend = backend
        c.app = app
        yield c
    await http.aclose()


async def test_voice_create_admin_only_and_survives_purge(tts, new_key):
    key = await new_key("user")
    user = {"Authorization": f"Bearer {key['secret']}"}
    fid = await upload(tts, wav_bytes(2), headers=H)
    body = {"name": "anna", "file_id": fid, "ref_text": "privet"}

    uid = await upload(tts, wav_bytes(2), headers=user)
    r = await tts.post("/v1/voices", json={**body, "file_id": uid}, headers=user)
    assert r.status_code == 403

    r = await tts.post("/v1/voices", json=body, headers=H)
    assert r.status_code == 201, r.text
    vid = r.json()["voice_id"]
    assert vid.startswith("v_")

    rec = await tts.app.state.files.get(fid, "admin")
    assert rec.kind == "voice"

    from datetime import datetime, timedelta, timezone
    future = datetime.now(timezone.utc) + timedelta(days=365)
    await purge_expired(tts.app.state.jobs, tts.app.state.files, future, 24)
    assert (await tts.app.state.files.get(fid, "admin")) is not None

    listed = (await tts.get("/v1/voices", headers=user)).json()
    assert [v["voice_id"] for v in listed["voices"]] == [vid]
    assert listed["voices"][0]["name"] == "anna"
    assert listed["presets"] == ["alice", "bob"]
    assert (await tts.get("/v1/voices")).status_code == 401

    assert (await tts.delete(f"/v1/voices/{vid}", headers=user)).status_code == 403
    assert (await tts.delete(f"/v1/voices/{vid}", headers=H)).status_code == 204
    assert (await tts.delete(f"/v1/voices/{vid}", headers=H)).status_code == 404
    assert (await tts.app.state.files.get(fid, "admin")) is None
    assert (await tts.get("/v1/voices", headers=user)).json()["voices"] == []


async def test_voice_sample_over_30s_422(tts):
    fid = await upload(tts, wav_bytes(31))
    r = await tts.post("/v1/voices", json={"name": "n", "file_id": fid, "ref_text": "t"}, headers=H)
    assert r.status_code == 422
    rec = await tts.app.state.files.get(fid, "admin")
    assert rec.kind == "input"


async def test_voice_sample_not_audio_422_and_unknown_file_404(tts):
    fid = await upload(tts, b"not audio at all", ctype="text/plain")
    r = await tts.post("/v1/voices", json={"name": "n", "file_id": fid, "ref_text": "t"}, headers=H)
    assert r.status_code == 422
    r = await tts.post("/v1/voices", json={"name": "n", "file_id": "f_x", "ref_text": "t"}, headers=H)
    assert r.status_code == 404


async def test_saved_voice_adds_sample_and_ref_text_to_tts_job(tts, new_key):
    fid = await upload(tts, wav_bytes(2))
    vid = (await tts.post("/v1/voices", json={"name": "a", "file_id": fid, "ref_text": "privet"},
                          headers=H)).json()["voice_id"]
    key = await new_key("user")
    user = {"Authorization": f"Bearer {key['secret']}"}
    r = await tts.post("/v1/tts/speech/jobs", json={"text": "hello", "voice": vid}, headers=user)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    import asyncio
    async with asyncio.timeout(5):
        while (await tts.get(f"/v1/jobs/{jid}", headers=user)).json()["status"] != "done":
            await asyncio.sleep(0.01)
    params, inputs = tts.backend.seen[-1]
    assert params["ref_text"] == "privet" and params["voice"] == vid
    assert inputs == [fid]  # the sample file was passed as an input


async def test_presets_empty_when_tts_not_enabled(tmp_path, profile_yaml):
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml({"llm": (0, False)}),
        hw_profile="test", compose_profiles="llm",
    )

    class C:
        async def load(self): ...
        async def unload(self): ...
        async def loaded(self):
            return True

    app = create_app(settings, controls={"llm": C()})
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://g"
    ) as c:
        r = await c.get("/v1/voices", headers=H)
        assert r.json() == {"voices": [], "presets": []}


async def test_voice_from_job_output_survives_job_delete(tts):
    r = await tts.post("/v1/tts/speech/jobs", json={"text": "hi", "voice": "alice"}, headers=H)
    jid = r.json()["job_id"]
    import asyncio
    async with asyncio.timeout(5):
        while (await tts.get(f"/v1/jobs/{jid}", headers=H)).json()["status"] != "done":
            await asyncio.sleep(0.01)
    out = (await tts.get(f"/v1/jobs/{jid}/result", headers=H)).json()["files"][0]["file_id"]
    # replace the worker output with a real wav so it can become a voice
    rec = await tts.app.state.files.get(out, "admin")
    rec.path.write_bytes(wav_bytes(1))
    r = await tts.post("/v1/voices", json={"name": "n", "file_id": out, "ref_text": "t"}, headers=H)
    assert r.status_code == 201, r.text
    assert (await tts.delete(f"/v1/jobs/{jid}", headers=H)).status_code == 204
    kept = await tts.app.state.files.get(out, "admin")
    assert kept is not None and kept.path.exists() and kept.kind == "voice"


async def test_speech_rejects_input_files_400(tts):
    fid = await upload(tts, wav_bytes(1))
    r = await tts.post(
        "/v1/tts/speech/jobs",
        json={"text": "hi", "voice": "alice", "input_file_ids": [fid]}, headers=H,
    )
    assert r.status_code == 400, r.text
    assert tts.backend.seen == []


async def test_voice_sample_is_first_input(tts):
    sample = await upload(tts, wav_bytes(2))
    other = await upload(tts, wav_bytes(1))
    vid = (await tts.post("/v1/voices", json={"name": "a", "file_id": sample, "ref_text": "p"},
                          headers=H)).json()["voice_id"]
    # the gateway refuses user inputs here; build the job directly to check the order
    job = await tts.app.state.jobs.create(
        "admin", "tts/speech", {"text": "x", "voice": vid}, [other], service="tts"
    )
    body = await tts.app.state.dispatcher.run_request(job)
    voice = await tts.app.state.voices.get(vid)
    sample_rec = await tts.app.state.files.get(voice.file_id, voice.key_id)
    other_rec = await tts.app.state.files.get(other, "admin")
    assert body["inputs"] == [str(sample_rec.path), str(other_rec.path)]
