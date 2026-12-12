import time
from datetime import datetime, timezone

import pytest

from gateway.db import open_db
from gateway.files import FileStore
from gateway.jobs import JobStore
from gateway.retention import purge_expired

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
HOUR = 3600


@pytest.fixture
async def env(tmp_path):
    db = await open_db(tmp_path / "g.db")
    files = FileStore(db, tmp_path, 10**6)
    store = JobStore(db)
    yield store, files, tmp_path
    await db.close()


async def mkfile(files, tmp_path, name, kind, age_h):
    p = tmp_path / "files" / name
    p.write_bytes(b"x")
    rec = await files.register("k", p, "application/octet-stream", kind)
    await files.db.execute(
        "UPDATE files SET created_at=? WHERE id=?", (NOW.timestamp() - age_h * HOUR, rec.id)
    )
    await files.db.commit()
    return rec


async def mkjob(store, status, age_h, inputs=(), outputs=()):
    job = await store.create("k", "fake/echo", {}, list(inputs), service="image")
    await store.update(
        job.id, status=status, output_file_ids=list(outputs),
        finished_at=None if status in ("queued", "running") else NOW.timestamp() - age_h * HOUR,
    )
    await store.db.execute(
        "UPDATE jobs SET created_at=? WHERE id=?", (NOW.timestamp() - age_h * HOUR, job.id)
    )
    await store.db.commit()
    return job


async def test_purge_deletes_old_done_jobs_and_outputs(env):
    store, files, tmp = env
    inp = await mkfile(files, tmp, "in", "input", 30)
    out = await mkfile(files, tmp, "out", "output", 30)
    old = await mkjob(store, "done", 30, [inp.id], [out.id])
    failed = await mkjob(store, "failed", 48)
    cancelled = await mkjob(store, "cancelled", 25)
    fresh_out = await mkfile(files, tmp, "fresh", "output", 1)
    fresh = await mkjob(store, "done", 1, [], [fresh_out.id])

    assert await purge_expired(store, files, NOW, 24) == 3
    for j in (old, failed, cancelled):
        assert await store.fetch(j.id) is None
    assert await store.fetch(fresh.id) is not None
    assert await files.get(out.id, "k") is None and not out.path.exists()
    assert await files.get(inp.id, "k") is None and not inp.path.exists()
    assert await files.get(fresh_out.id, "k") is not None


async def test_purge_keeps_inputs_of_running_jobs(env):
    store, files, tmp = env
    inp = await mkfile(files, tmp, "in", "input", 100)
    queued_inp = await mkfile(files, tmp, "in2", "input", 100)
    await mkjob(store, "running", 100, [inp.id])
    await mkjob(store, "queued", 100, [queued_inp.id])
    orphan = await mkfile(files, tmp, "orphan", "input", 100)

    await purge_expired(store, files, NOW, 24)
    assert await files.get(inp.id, "k") is not None and inp.path.exists()
    assert await files.get(queued_inp.id, "k") is not None
    assert await files.get(orphan.id, "k") is None  # unreferenced old upload expires


async def test_purge_never_touches_voices(env):
    store, files, tmp = env
    voice = await mkfile(files, tmp, "voice", "voice", 1000)
    job = await mkjob(store, "done", 30, [voice.id])  # a job that used the voice
    assert await purge_expired(store, files, NOW, 24) == 1
    assert await store.fetch(job.id) is None
    assert await files.get(voice.id, "k") is not None and voice.path.exists()


async def test_voice_from_job_output_survives_purge(env):
    store, files, tmp = env
    results = tmp / "results" / "jx"
    results.mkdir(parents=True)
    p = results / "o.wav"
    p.write_bytes(b"x")
    out = await files.register("k", p, "audio/wav", "output")
    job = await mkjob(store, "done", 30, [], [out.id])
    await files.make_voice(out.id)
    assert await purge_expired(store, files, NOW, 24) == 1
    rec = await files.get(out.id, "k")
    assert rec is not None and rec.kind == "voice" and rec.path.exists()
    assert rec.path.parent == files.dir
    assert await store.fetch(job.id) is None


async def test_purge_keeps_old_output_used_by_queued_job(env):
    store, files, tmp = env
    out = await mkfile(files, tmp, "out", "output", 30)
    await mkjob(store, "done", 30, [], [out.id])
    await mkjob(store, "queued", 1, [out.id])
    await purge_expired(store, files, NOW, 24)
    assert await files.get(out.id, "k") is not None and out.path.exists()
