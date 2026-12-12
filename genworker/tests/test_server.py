import asyncio

BODY = {"job_id": "j1", "app": "fake/echo", "params": {"text": "hi"}, "inputs": []}


async def wait(client, job_id, until=("done", "failed", "cancelled")):
    for _ in range(200):
        r = await client.get(f"/run/{job_id}")
        if r.json()["status"] in until:
            return r.json()
        await asyncio.sleep(0.02)
    raise AssertionError("timeout")


async def test_run_echo_writes_result(client, tmp_path):
    assert (await client.post("/run", json=BODY)).status_code == 202
    st = await wait(client, "j1")
    assert st["status"] == "done"
    assert st["outputs"][0]["content_type"] == "text/plain"
    assert (tmp_path / "results" / "j1" / "out.txt").read_text() == "hi"
    assert st["outputs"][0]["path"].endswith("out.txt")


async def test_busy_returns_409(make_client):
    _, c = make_client(delay_s=0.5)
    async with c:
        assert (await c.post("/run", json=BODY)).status_code == 202
        r = await c.post("/run", json={**BODY, "job_id": "j2"})
        assert r.status_code == 409
        assert (await c.get("/health")).json()["busy"] is True
        await wait(c, "j1")


async def test_unload_while_busy_409(make_client):
    _, c = make_client(delay_s=0.5)
    async with c:
        await c.post("/run", json=BODY)
        assert (await c.post("/unload")).status_code == 409
        await wait(c, "j1")
        assert (await c.post("/unload")).json() == {"loaded": False}


async def test_unknown_app_404(client):
    r = await client.post("/run", json={**BODY, "app": "nope/x"})
    assert r.status_code == 404


async def test_bad_params_422(client):
    r = await client.post("/run", json={**BODY, "params": {"text": 5}})
    assert r.status_code == 422


async def test_backend_exception_marks_failed(make_client):
    _, c = make_client(fail_with=RuntimeError("secret prompt"))
    async with c:
        await c.post("/run", json=BODY)
        st = await wait(c, "j1")
        assert st["status"] == "failed"
        assert st["error_type"] == "RuntimeError"


async def test_cancel(make_client):
    _, c = make_client(delay_s=2)
    async with c:
        await c.post("/run", json=BODY)
        assert (await c.post("/run/j1/cancel")).status_code == 202
        st = await wait(c, "j1")
        assert st["status"] == "cancelled"


async def test_run_autoloads(make_client):
    b, c = make_client()
    async with c:
        assert (await c.get("/health")).json()["loaded"] is False
        await c.post("/run", json=BODY)
        await wait(c, "j1")
        assert (await c.get("/health")).json()["loaded"] is True
        assert b.loaded


async def test_apps_and_load(client):
    apps = (await client.get("/apps")).json()
    assert "text" in apps["fake/echo"]["properties"]
    assert (await client.post("/load")).json() == {"loaded": True}


async def test_unknown_job_404(client):
    assert (await client.get("/run/zzz")).status_code == 404


async def test_bad_job_id_422(client):
    r = await client.post("/run", json={**BODY, "job_id": "../x"})
    assert r.status_code == 422
