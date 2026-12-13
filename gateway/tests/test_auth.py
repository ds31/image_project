import pytest
from pydantic import ValidationError

from gateway.settings import Settings


async def test_no_key_401(client):
    assert (await client.get("/v1/files/x")).status_code == 401


async def test_admin_creates_key_and_key_works(client, new_key, bearer):
    k = await new_key()
    assert k["key_id"].startswith("k_") and k["secret"].startswith("sk-")
    r = await client.get("/v1/files/f_nope", headers=bearer(k["secret"]))
    assert r.status_code == 404  # authenticated, file just absent


async def test_revoked_key_401(client, admin, new_key, bearer):
    k = await new_key()
    r = await client.delete(f"/v1/admin/keys/{k['key_id']}", headers=admin)
    assert r.status_code == 204
    r = await client.get("/v1/files/f_nope", headers=bearer(k["secret"]))
    assert r.status_code == 401
    listed = (await client.get("/v1/admin/keys", headers=admin)).json()
    assert listed[0]["revoked"] is True and "secret" not in listed[0]


async def test_non_admin_cannot_create_keys_403(client, new_key, bearer):
    k = await new_key()
    r = await client.post(
        "/v1/admin/keys", json={"name": "x"}, headers=bearer(k["secret"])
    )
    assert r.status_code == 403


async def test_healthz_open(client):
    assert (await client.get("/healthz")).status_code == 200


def test_admin_key_too_short_fails_settings():
    with pytest.raises(ValidationError):
        Settings(admin_key="x")


def test_worker_urls_default():
    s = Settings(admin_key="a" * 32)
    assert s.worker_urls["llm"] == "http://llm:8000"
    assert set(s.worker_urls) == {"llm", "image", "video", "tts"}


def test_compose_profiles_from_env(monkeypatch):
    monkeypatch.setenv("COMPOSE_PROFILES", "llm,tts")
    monkeypatch.setenv("ADMIN_KEY", "a" * 32)
    assert Settings().compose_profiles == "llm,tts"
