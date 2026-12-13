"""CPU stand-in for vLLM (served model "llm", sleep mode). Used only by compose.fake.yaml."""
from __future__ import annotations

import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

REPLY = "Это тестовый ответ без модели."


def create_app() -> FastAPI:
    app = FastAPI(title="fake-vllm")
    state = {"sleeping": False}

    @app.get("/health")
    async def health():
        return {}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "llm", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if state["sleeping"]:
            return JSONResponse({"error": "sleeping"}, status_code=503)
        if body.get("stream"):
            async def events():
                for word in REPLY.split():
                    chunk = {"object": "chat.completion.chunk", "model": "llm",
                             "choices": [{"index": 0, "delta": {"content": word + " "}}]}
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")
        return {"object": "chat.completion", "model": "llm", "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": REPLY}}]}

    @app.post("/sleep")
    async def sleep(level: int = 1):
        state["sleeping"] = True
        return {}

    @app.post("/wake_up")
    async def wake_up():
        state["sleeping"] = False
        return {}

    @app.get("/is_sleeping")
    async def is_sleeping():
        return {"is_sleeping": state["sleeping"]}

    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=8000, log_config=None, access_log=False)
