import json
import logging

import httpx
from genworker.fake import FakeBackend
from genworker.server import make_worker_app

from gateway.logs import ALLOWED_FIELDS, install_safe_logging, log_event
from gateway.main import create_app
from gateway.settings import Settings

ADMIN = "a" * 40
H = {"Authorization": f"Bearer {ADMIN}"}
SECRET = "SECRET-PROMPT-123"


def lines(text):
    return [json.loads(x) for x in text.splitlines() if x.strip().startswith("{")]


def test_log_event_only_allowed_fields(capsys):
    log_event("job_done", job_id="j_1", app="a/b", key_id="k", status="done",
              duration_ms=5, error_type="X", prompt=SECRET, path="/data/f", error="boom")
    out = capsys.readouterr().out
    (rec,) = lines(out)
    assert set(rec) <= set(ALLOWED_FIELDS) and rec["event"] == "job_done"
    assert "prompt" not in rec and SECRET not in out and "/data/f" not in out


def test_install_safe_logging_logs_exceptions_by_type_only(capsys):
    install_safe_logging()
    install_safe_logging()  # idempotent
    log = logging.getLogger("uvicorn.error")
    try:
        raise ValueError(SECRET)
    except ValueError:
        log.exception("Exception in ASGI application %s", SECRET)
    logging.getLogger("uvicorn.access").info('127.0.0.1 "POST /v1/files/f_secret HTTP/1.1" 200')
    logging.getLogger("other").warning("something with %s", SECRET)
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err and "f_secret" not in cap.out + cap.err
    recs = lines(cap.out)
    assert any(r.get("error_type") == "ValueError" for r in recs)


async def test_prompt_never_in_logs(capsys, tmp_path, profile_yaml):
    backend = FakeBackend(service="image", fail_with=RuntimeError(SECRET))
    http = httpx.AsyncClient(
        mounts={"http://image": httpx.ASGITransport(app=make_worker_app(backend, tmp_path))}
    )
    settings = Settings(
        data_dir=tmp_path, admin_key=ADMIN, config_path=profile_yaml({"image": (0, False)}),
        hw_profile="test", compose_profiles="image", worker_urls={"image": "http://image"},
    )
    app = create_app(settings, worker_http=http, poll_s=0.01, apps_interval_s=0)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://g"
    ) as c:
        r = await c.post("/v1/fake/echo/jobs", json={"text": SECRET}, headers=H)
        jid = r.json()["job_id"]
        import asyncio
        async with asyncio.timeout(5):
            while (await c.get(f"/v1/jobs/{jid}", headers=H)).json()["status"] != "failed":
                await asyncio.sleep(0.01)
        # the API still reports the error to its owner
        assert SECRET in (await c.get(f"/v1/jobs/{jid}", headers=H)).text
    await http.aclose()
    cap = capsys.readouterr()
    assert SECRET not in cap.out + cap.err
    events = lines(cap.out)
    assert [e["event"] for e in events if e.get("job_id") == jid] == [
        "job_submitted", "job_started", "job_failed"]
    failed = events[-1]
    assert failed["error_type"] == "RuntimeError" and failed["status"] == "failed"
    assert set(failed) <= set(ALLOWED_FIELDS)


async def test_lifespan_reinstalls_safe_logging_after_uvicorn_config(tmp_path, profile_yaml):
    import uvicorn

    settings = Settings(data_dir=tmp_path, admin_key=ADMIN)
    app = create_app(settings)
    uvicorn.Config(app)  # applies uvicorn's LOGGING_CONFIG: handlers and access log back
    assert logging.getLogger("uvicorn.access").handlers
    async with app.router.lifespan_context(app):
        assert logging.getLogger("uvicorn.access").disabled
        err = logging.getLogger("uvicorn.error")
        assert all(h.__class__.__name__ == "_TypeOnlyHandler" for h in err.handlers)
        assert not logging.getLogger("uvicorn").handlers


def test_launcher_disables_uvicorn_logging(monkeypatch):
    import uvicorn

    from gateway import __main__ as launcher

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(args=a, **kw))
    launcher.main()
    assert seen["factory"] is True and seen["log_config"] is None
    assert seen["access_log"] is False and seen["port"] == 8080
