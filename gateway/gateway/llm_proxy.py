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


# Keys vLLM reads media references from, whatever the part's "type" says (or without one).
MEDIA_KEYS = ("image_url", "video_url", "audio_url", "input_audio", "input_image")
ONLY_LOCAL = "only file: and data: urls are allowed"


def _refs(part: dict) -> list[tuple[dict, str]]:
    """Every (container, key) in the part that holds a media reference.

    A media key's value is either the reference itself (a string) or a dict with "url"
    (input_audio: "data" and/or "url"). Anything else is refused.
    """
    refs = []
    for kind in MEDIA_KEYS:
        if kind not in part:
            continue
        value = part[kind]
        if isinstance(value, str):
            refs.append((part, kind))
            continue
        if not isinstance(value, dict):
            raise HTTPException(400, ONLY_LOCAL)
        keys = [k for k in (("data", "url") if kind == "input_audio" else ("url",))
                if k in value]
        if not keys:
            raise HTTPException(400, ONLY_LOCAL)
        refs.extend((value, k) for k in keys)
    return refs


async def _inline_files(body: dict, files, key_id: str) -> None:
    """Allow only file:/data: media references; replace "file:<id>" with a data: URL.

    Remote URLs would make vLLM fetch from the network (400); foreign or missing
    files are a 404. input_audio.data may also be plain base64.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            for holder, key in _refs(part):
                ref = holder[key]
                if not isinstance(ref, str):
                    raise HTTPException(400, ONLY_LOCAL)
                if key == "data" and ":" not in ref:
                    continue  # input_audio.data is plain base64 by spec
                if ref.startswith("data:"):
                    continue
                if not ref.startswith(FILE_PREFIX):
                    raise HTTPException(400, ONLY_LOCAL)
                fid = ref[len(FILE_PREFIX):]
                rec = await files.get(fid, key_id)
                if rec is None or not rec.path.exists():
                    raise HTTPException(404, f"file not found: {fid}")
                data = await asyncio.to_thread(rec.path.read_bytes)
                holder[key] = f"data:{rec.content_type};base64,{base64.b64encode(data).decode()}"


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
