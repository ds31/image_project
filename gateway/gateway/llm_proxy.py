"""OpenAI-compatible proxy to vLLM. The GPU is held for the whole request."""

import asyncio
import base64
import json

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .auth import require_key

MODEL = "llm"
FILE_PREFIX = "file:"
# Generation can be slow; only the connection and the gap between chunks are bounded.
LLM_TIMEOUT = httpx.Timeout(600.0, connect=10.0)

router = APIRouter()


def _llm_url(request: Request) -> str:
    registry = request.app.state.registry
    if "llm" not in registry.services:
        raise HTTPException(404, "service not enabled: llm")
    return registry.urls["llm"]


MEDIA_PARTS = ("image_url", "video_url", "audio_url", "input_audio")
ONLY_LOCAL = "only file: and data: urls are allowed"


def _url_holder(part: dict) -> tuple[dict, str] | None:
    """(dict, key) holding the part's reference: url, or input_audio's data/url."""
    kind = part["type"]
    inner = part.get(kind)
    if not isinstance(inner, dict):
        raise HTTPException(400, ONLY_LOCAL)
    if kind == "input_audio":
        for key in ("data", "url"):
            if key in inner:
                return inner, key
        return None  # raw base64 payload is not here: nothing to fetch
    return inner, "url"


async def _inline_files(body: dict, files, key_id: str) -> None:
    """Allow only file:/data: media URLs; replace "file:<id>" with a data: URL.

    Remote URLs would make vLLM fetch from the network (400); foreign or missing
    files are a 404.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in MEDIA_PARTS:
                continue
            holder = _url_holder(part)
            if holder is None:
                continue
            inner, key = holder
            url = inner.get(key)
            if not isinstance(url, str):
                raise HTTPException(400, ONLY_LOCAL)
            if part["type"] == "input_audio" and key == "data" and not url.startswith(
                    (FILE_PREFIX, "data:", "http:", "https:")):
                continue  # input_audio.data is plain base64 by spec
            if url.startswith("data:"):
                continue
            if not url.startswith(FILE_PREFIX):
                raise HTTPException(400, ONLY_LOCAL)
            fid = url[len(FILE_PREFIX):]
            rec = await files.get(fid, key_id)
            if rec is None or not rec.path.exists():
                raise HTTPException(404, f"file not found: {fid}")
            data = await asyncio.to_thread(rec.path.read_bytes)
            inner[key] = f"data:{rec.content_type};base64,{base64.b64encode(data).decode()}"


@router.get("/v1/models")
async def models(request: Request, key_id: str = Depends(require_key)):
    _llm_url(request)
    return {"data": [{"id": MODEL}]}


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, key_id: str = Depends(require_key)):
    st = request.app.state
    url = _llm_url(request) + "/v1/chat/completions"
    try:
        body = json.loads(await request.body())
    except ValueError:
        raise HTTPException(422, "body must be JSON")
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    body["model"] = MODEL
    await _inline_files(body, st.files, key_id)
    http: httpx.AsyncClient = st.http

    if not body.get("stream"):
        async with st.arbiter.acquire("llm"):
            r = await http.post(url, json=body, timeout=LLM_TIMEOUT)
        return Response(r.content, r.status_code,
                        media_type=r.headers.get("content-type", "application/json"))

    async def events():
        # Acquired inside the generator: released when the stream ends, fails or the
        # client goes away (the generator is then closed), and never leaked if the
        # response is never started.
        async with st.arbiter.acquire("llm"):
            async with http.stream("POST", url, json=body, timeout=LLM_TIMEOUT) as r:
                if r.status_code >= 400:
                    detail = (await r.aread()).decode(errors="replace")[:500]
                    yield f"data: {json.dumps({'error': {'code': r.status_code, 'message': detail}})}\n\n".encode()
                    return
                async for chunk in r.aiter_raw():
                    yield chunk

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})
