"""Periodic cleanup of finished jobs and their files."""

import asyncio
import json
import shutil
from datetime import datetime

from .files import FileStore
from .jobs import JobStore

PURGE_INTERVAL_S = 600.0


async def purge_expired(store: JobStore, files: FileStore, now: datetime,
                        retention_hours: int) -> int:
    """Delete finished jobs and expired files older than the retention; returns jobs removed.

    Voices (kind=voice) are never deleted, and neither are inputs of queued or
    running jobs.
    """
    cutoff = now.timestamp() - retention_hours * 3600
    db = store.db
    async with db.execute(
        "SELECT input_file_ids FROM jobs WHERE status IN ('queued','running')"
    ) as cur:
        protected = {fid for r in await cur.fetchall() for fid in json.loads(r[0])}

    async with db.execute(
        "SELECT id, output_file_ids FROM jobs WHERE status IN ('done','failed','cancelled')"
        " AND COALESCE(finished_at, created_at) < ?", (cutoff,)
    ) as cur:
        old_jobs = [(r["id"], json.loads(r["output_file_ids"])) for r in await cur.fetchall()]
    for job_id, outputs in old_jobs:
        for fid in outputs:
            await files.delete(fid)
        shutil.rmtree(files.dir.parent / "results" / job_id, ignore_errors=True)
        await store.delete(job_id)

    async with db.execute(
        "SELECT id FROM files WHERE kind != 'voice' AND created_at < ?", (cutoff,)
    ) as cur:
        stale = [r["id"] for r in await cur.fetchall()]
    for fid in stale:
        if fid not in protected:
            await files.delete(fid)
    return len(old_jobs)


async def purge_loop(store: JobStore, files: FileStore, retention_hours: int,
                     interval_s: float = PURGE_INTERVAL_S) -> None:
    from .logs import log_event

    while True:
        try:
            await purge_expired(store, files, datetime.now(), retention_hours)
        except Exception as e:  # noqa: BLE001 - keep the loop alive
            log_event("purge_failed", error_type=type(e).__name__)
        await asyncio.sleep(interval_s)
