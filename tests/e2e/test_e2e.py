"""Offline e2e against the gateway. Runs inside the compose network (see compose.offline.yaml).

E2E_FAKE=1 (set by compose.fake.yaml) means CPU fakes instead of real models:
then only the shape of the results is checked (a PNG, a WAV, an mp4), not their content.
"""
import io
import os
import socket
import time
from pathlib import Path

import httpx
import pytest
import soundfile as sf

GATEWAY = os.environ.get("GATEWAY_URL", "http://gateway:8080")
ADMIN_KEY = os.environ["ADMIN_KEY"]
FAKE = os.environ.get("E2E_FAKE") == "1"
ENABLED = {s.strip() for s in os.environ.get("COMPOSE_PROFILES", "").split(",") if s.strip()}
PHOTO = Path(__file__).parent / "assets" / "part.jpg"
# real models: image and speech take minutes, video up to 30 min; fakes answer at once
JOB_TIMEOUT_S = 60 if FAKE else 1800

APPS_BY_SERVICE = {
    "image": {"image/generate", "image/edit"},
    "tts": {"tts/speech"},
    "video": {"video/image-to-video", "video/text-to-video"},
    "llm": set(),  # chat is not an app
}


def needs(service: str):
    return pytest.mark.skipif(service not in ENABLED, reason=f"service {service} is off")


@pytest.fixture(scope="module")
def api():
    with httpx.Client(base_url=GATEWAY, timeout=60) as c:
        r = c.post("/v1/admin/keys", json={"name": "e2e"},
                   headers={"Authorization": f"Bearer {ADMIN_KEY}"})
        assert r.status_code == 201, r.text
        c.headers["Authorization"] = f"Bearer {r.json()['secret']}"
        yield c


def upload_photo(api) -> str:
    r = api.post("/v1/files", files={"file": ("part.jpg", PHOTO.read_bytes(), "image/jpeg")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def run_job(api, app: str, body: dict) -> list[dict]:
    r = api.post(f"/v1/{app}/jobs", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while time.monotonic() < deadline:
        job = api.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            assert job["status"] == "done", job
            return api.get(f"/v1/jobs/{job_id}/result").json()["files"]
        time.sleep(1)
    pytest.fail(f"{app} did not finish in {JOB_TIMEOUT_S} s")


def test_apps_list_matches_enabled(api):
    expected = set().union(*(APPS_BY_SERVICE[s] for s in ENABLED if s in APPS_BY_SERVICE))
    got = {a["name"] for a in api.get("/v1/apps").json()["apps"]}
    assert got == expected


@needs("llm")
def test_chat_with_photo(api):
    file_id = upload_photo(api)
    r = api.post("/v1/chat/completions", timeout=600, json={
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Что на фото?"},
            {"type": "image_url", "image_url": {"url": f"file:{file_id}"}},
        ]}],
        "max_tokens": 200,
    })
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"].strip()


@needs("image")
def test_image_generate_and_edit(api):
    gen = run_job(api, "image/generate",
                  {"prompt": "Стальная шайба на белом фоне", "width": 512, "height": 512})
    edit = run_job(api, "image/edit", {"prompt": "Сделай шайбу золотой"} | {
        "input_file_ids": [upload_photo(api)]})
    for f in gen + edit:
        assert f["content_type"] == "image/png"
        data = api.get(f["url"]).content
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        if not FAKE:
            assert len(data) > 10_000  # a real picture, not an empty canvas


@needs("tts")
def test_tts_speech_ru(api):
    files = run_job(api, "tts/speech",
                    {"text": "Проверка синтеза речи.", "voice": "serena", "language": "ru"})
    assert len(files) == 1
    data, rate = sf.read(io.BytesIO(api.get(files[0]["url"]).content))
    assert len(data) / rate > 0.5


@needs("video")
def test_video_image_to_video(api):
    files = run_job(api, "video/image-to-video", {
        "prompt": "Деталь медленно вращается", "duration_s": 2, "resolution": "480p",
        "input_file_ids": [upload_photo(api)]})
    assert len(files) == 1
    assert files[0]["content_type"] == "video/mp4"
    data = api.get(files[0]["url"]).content
    assert data[4:8] == b"ftyp"
    if not FAKE:
        assert len(data) > 10_000


def test_no_egress():
    with pytest.raises(OSError):
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
