import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass

import aiosqlite
from fastapi import Depends, HTTPException, Request


@dataclass
class KeyRec:
    id: str
    name: str
    created_at: float
    revoked: bool


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class KeyStore:
    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    async def create(self, name: str) -> tuple[str, str]:
        key_id = "k_" + secrets.token_hex(8)
        secret = "sk-" + secrets.token_urlsafe(30)[:40]
        await self.db.execute(
            "INSERT INTO keys (id, name, hash, created_at) VALUES (?,?,?,?)",
            (key_id, name, _hash(secret), time.time()),
        )
        await self.db.commit()
        return key_id, secret

    async def verify(self, secret: str) -> str | None:
        async with self.db.execute(
            "SELECT id FROM keys WHERE hash=? AND revoked=0", (_hash(secret),)
        ) as cur:
            row = await cur.fetchone()
        return row["id"] if row else None

    async def revoke(self, key_id: str) -> None:
        await self.db.execute("UPDATE keys SET revoked=1 WHERE id=?", (key_id,))
        await self.db.commit()

    async def list(self) -> list[KeyRec]:
        async with self.db.execute(
            "SELECT id, name, created_at, revoked FROM keys ORDER BY created_at"
        ) as cur:
            return [
                KeyRec(r["id"], r["name"], r["created_at"], bool(r["revoked"]))
                async for r in cur
            ]


def _bearer(request: Request) -> str:
    h = request.headers.get("authorization", "")
    scheme, _, token = h.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(401, "missing or invalid credentials")
    return token.strip()


async def require_key(request: Request) -> str:
    token = _bearer(request)
    admin_key = request.app.state.settings.admin_key
    if hmac.compare_digest(token.encode(), admin_key.encode()):
        return "admin"
    key_id = await request.app.state.keys.verify(token)
    if key_id is None:
        raise HTTPException(401, "missing or invalid credentials")
    return key_id


async def require_admin(key_id: str = Depends(require_key)) -> None:
    if key_id != "admin":
        raise HTTPException(403, "admin only")
