"""Saved voices (clone samples) and the list of the tts worker's preset speakers."""

import asyncio
import secrets
import time
from dataclasses import dataclass

import aiosqlite
import soundfile
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from .auth import require_admin, require_key

MAX_SAMPLE_S = 30.0
SPEECH_APP = "tts/speech"
VOICE_PREFIX = "v_"


@dataclass
class Voice:
    id: str
    key_id: str
    name: str
    file_id: str
    ref_text: str
    created_at: float


def _voice(r: aiosqlite.Row) -> Voice:
    return Voice(r["id"], r["key_id"], r["name"], r["file_id"], r["ref_text"], r["created_at"])


class VoiceStore:
    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    async def create(self, key_id: str, name: str, file_id: str, ref_text: str) -> Voice:
        v = Voice(VOICE_PREFIX + secrets.token_hex(8), key_id, name, file_id, ref_text,
                  time.time())
        await self.db.execute(
            "INSERT INTO voices (id, key_id, name, file_id, ref_text, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (v.id, v.key_id, v.name, v.file_id, v.ref_text, v.created_at),
        )
        await self.db.commit()
        return v

    async def get(self, voice_id: str) -> Voice | None:
        async with self.db.execute("SELECT * FROM voices WHERE id=?", (voice_id,)) as cur:
            row = await cur.fetchone()
        return _voice(row) if row else None

    async def list(self) -> list[Voice]:
        async with self.db.execute("SELECT * FROM voices ORDER BY created_at, rowid") as cur:
            return [_voice(r) async for r in cur]

    async def delete(self, voice_id: str) -> None:
        await self.db.execute("DELETE FROM voices WHERE id=?", (voice_id,))
        await self.db.commit()


class VoiceCreate(BaseModel):
    name: str
    file_id: str
    ref_text: str


def presets(registry) -> list[str]:
    """Speaker names from the `voice` enum of the tts/speech schema (empty without tts)."""
    info = registry.apps.get(SPEECH_APP)
    if info is None:
        return []
    prop = info.schema.get("properties", {}).get("voice", {})
    names: list[str] = []
    for node in [prop, *prop.get("anyOf", [])]:
        names += [n for n in node.get("enum", []) if isinstance(n, str)]
    return names


def _duration_s(path) -> float:
    return soundfile.info(str(path)).duration


router = APIRouter()


@router.post("/v1/voices", status_code=201, dependencies=[Depends(require_admin)])
async def create_voice(body: VoiceCreate, request: Request,
                       key_id: str = Depends(require_key)):
    st = request.app.state
    rec = await st.files.get(body.file_id, key_id)
    if rec is None or not rec.path.exists():
        raise HTTPException(404, f"file not found: {body.file_id}")
    try:
        duration = await asyncio.to_thread(_duration_s, rec.path)
    except Exception:  # noqa: BLE001 - libsndfile errors are not worth exposing
        raise HTTPException(422, "sample must be a wav or mp3 audio file")
    if duration > MAX_SAMPLE_S:
        raise HTTPException(422, f"sample must be at most {MAX_SAMPLE_S:g} s")
    await st.files.set_kind(rec.id, "voice")
    voice = await st.voices.create(key_id, body.name, rec.id, body.ref_text)
    return {"voice_id": voice.id}


@router.get("/v1/voices")
async def list_voices(request: Request, key_id: str = Depends(require_key)):
    st = request.app.state
    return {
        "voices": [
            {"voice_id": v.id, "name": v.name, "ref_text": v.ref_text}
            for v in await st.voices.list()
        ],
        "presets": presets(st.registry),
    }


@router.delete("/v1/voices/{voice_id}", status_code=204,
               dependencies=[Depends(require_admin)])
async def delete_voice(voice_id: str, request: Request):
    st = request.app.state
    voice = await st.voices.get(voice_id)
    if voice is None:
        raise HTTPException(404, "voice not found")
    await st.voices.delete(voice_id)
    await st.files.delete(voice.file_id)
