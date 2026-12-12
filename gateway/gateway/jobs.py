"""Jobs table: what was asked, by which key, and how it went."""

import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Literal

import aiosqlite

Status = Literal["queued", "running", "done", "failed", "cancelled"]
ACTIVE = ("queued", "running")

_JSON = ("params", "input_file_ids", "output_file_ids")
_UPDATABLE = {
    "status", "params", "input_file_ids", "output_file_ids", "progress",
    "error_type", "error", "started_at", "finished_at",
}


@dataclass
class Job:
    id: str
    key_id: str
    app: str
    service: str
    status: Status
    params: dict
    input_file_ids: list[str]
    progress: float = 0.0
    output_file_ids: list[str] = field(default_factory=list)
    error_type: str | None = None
    error: str | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None


def _job(r: aiosqlite.Row) -> Job:
    return Job(
        id=r["id"], key_id=r["key_id"], app=r["app"], service=r["service"],
        status=r["status"], params=json.loads(r["params"]),
        input_file_ids=json.loads(r["input_file_ids"]), progress=r["progress"],
        output_file_ids=json.loads(r["output_file_ids"]),
        error_type=r["error_type"], error=r["error"], created_at=r["created_at"],
        started_at=r["started_at"], finished_at=r["finished_at"],
    )


class JobStore:
    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    async def create(self, key_id: str, app: str, params: dict,
                     input_file_ids: list[str], *, service: str) -> Job:
        # Pattern matches genworker's RunRequest.job_id.
        job = Job("j_" + secrets.token_hex(8), key_id, app, service, "queued",
                  params, list(input_file_ids), created_at=time.time())
        await self.db.execute(
            "INSERT INTO jobs (id, key_id, app, service, status, params,"
            " input_file_ids, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (job.id, key_id, app, service, job.status, json.dumps(params),
             json.dumps(job.input_file_ids), job.created_at),
        )
        await self.db.commit()
        return job

    async def get(self, job_id: str, key_id: str) -> Job | None:
        """The job if it belongs to key_id."""
        async with self.db.execute(
            "SELECT * FROM jobs WHERE id=? AND key_id=?", (job_id, key_id)
        ) as cur:
            row = await cur.fetchone()
        return _job(row) if row else None

    async def fetch(self, job_id: str) -> Job | None:
        """The job whoever owns it (internal use, never for API lookups)."""
        async with self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)) as cur:
            row = await cur.fetchone()
        return _job(row) if row else None

    async def update(self, job_id: str, **fields) -> None:
        bad = set(fields) - _UPDATABLE
        if bad:
            raise ValueError(f"not updatable: {sorted(bad)}")
        if not fields:
            return
        values = [json.dumps(v) if k in _JSON else v for k, v in fields.items()]
        cols = ", ".join(f"{k}=?" for k in fields)
        await self.db.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*values, job_id))
        await self.db.commit()

    async def list_by_status(self, *statuses: str) -> list[Job]:
        marks = ",".join("?" * len(statuses))
        async with self.db.execute(
            f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created_at, rowid",
            statuses,
        ) as cur:
            return [_job(r) async for r in cur]

    async def delete(self, job_id: str) -> None:
        await self.db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        await self.db.commit()
