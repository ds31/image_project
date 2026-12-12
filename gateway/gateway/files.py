import json
import os
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import aiosqlite

Kind = Literal["input", "output", "voice"]


class FileTooLarge(Exception):
    pass


@dataclass
class FileRec:
    id: str
    key_id: str
    path: Path
    content_type: str
    size: int
    kind: Kind
    created_at: float
    meta: dict = field(default_factory=dict)


def _rec(r: aiosqlite.Row) -> FileRec:
    return FileRec(
        r["id"], r["key_id"], Path(r["path"]), r["content_type"],
        r["size"], r["kind"], r["created_at"], json.loads(r["meta"]),
    )


class FileStore:
    def __init__(self, db: aiosqlite.Connection, data_dir: Path, max_bytes: int):
        self.db = db
        self.dir = Path(data_dir) / "files"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    @staticmethod
    def _new_id() -> str:
        return "f_" + secrets.token_hex(8)

    async def _insert(self, rec: FileRec) -> FileRec:
        await self.db.execute(
            "INSERT INTO files (id, key_id, path, content_type, size, kind, meta,"
            " created_at) VALUES (?,?,?,?,?,?,?,?)",
            (rec.id, rec.key_id, str(rec.path), rec.content_type, rec.size,
             rec.kind, json.dumps(rec.meta), rec.created_at),
        )
        await self.db.commit()
        return rec

    async def save(
        self, key_id: str, filename: str, content_type: str,
        stream: AsyncIterator[bytes], kind: Kind = "input",
    ) -> FileRec:
        """Write the stream to data_dir/files/{id}; raises FileTooLarge over the limit.

        filename is accepted for the interface but never used as a path.
        """
        file_id = self._new_id()
        path = self.dir / file_id
        size = 0
        try:
            with open(path, "wb") as f:
                async for chunk in stream:
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise FileTooLarge
                    f.write(chunk)
            return await self._insert(
                FileRec(file_id, key_id, path, content_type, size, kind, time.time())
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    async def register(
        self, key_id: str, path: Path, content_type: str, kind: Kind,
        meta: dict | None = None,
    ) -> FileRec:
        path = Path(path)
        return await self._insert(
            FileRec(self._new_id(), key_id, path, content_type,
                    os.stat(path).st_size, kind, time.time(), meta or {})
        )

    async def get(self, file_id: str, key_id: str) -> FileRec | None:
        async with self.db.execute(
            "SELECT * FROM files WHERE id=? AND key_id=?", (file_id, key_id)
        ) as cur:
            row = await cur.fetchone()
        return _rec(row) if row else None

    async def delete(self, file_id: str) -> None:
        async with self.db.execute("SELECT path FROM files WHERE id=?", (file_id,)) as cur:
            row = await cur.fetchone()
        if row:
            Path(row["path"]).unlink(missing_ok=True)
        await self.db.execute("DELETE FROM files WHERE id=?", (file_id,))
        await self.db.commit()

    async def set_kind(self, file_id: str, kind: Kind) -> None:
        await self.db.execute("UPDATE files SET kind=? WHERE id=?", (kind, file_id))
        await self.db.commit()
