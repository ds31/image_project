from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .auth import KeyStore, require_admin, require_key
from .db import open_db
from .files import FileStore, FileTooLarge
from .settings import Settings
from .upload import MultipartFile

OVERHEAD = 64 * 1024  # multipart framing allowance over the file cap


class KeyCreate(BaseModel):
    name: str = ""


def _file_json(rec) -> dict:
    return {
        "id": rec.id, "content_type": rec.content_type, "size": rec.size,
        "kind": rec.kind, "created_at": rec.created_at,
    }


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = await open_db(settings.data_dir / "gateway.db")
        app.state.db = db
        app.state.keys = KeyStore(db)
        app.state.files = FileStore(
            db, settings.data_dir, settings.max_upload_mb * 1024 * 1024
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(title="gateway", lifespan=lifespan)
    app.state.settings = settings

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.post("/v1/admin/keys", status_code=201, dependencies=[Depends(require_admin)])
    async def create_key(body: KeyCreate):
        key_id, secret = await app.state.keys.create(body.name)
        return {"key_id": key_id, "secret": secret}

    @app.get("/v1/admin/keys", dependencies=[Depends(require_admin)])
    async def list_keys():
        return [
            {"key_id": k.id, "name": k.name, "created_at": k.created_at, "revoked": k.revoked}
            for k in await app.state.keys.list()
        ]

    @app.delete("/v1/admin/keys/{key_id}", status_code=204,
                dependencies=[Depends(require_admin)])
    async def revoke_key(key_id: str):
        await app.state.keys.revoke(key_id)
        return Response(status_code=204)

    @app.post("/v1/files", status_code=201)
    async def upload(request: Request, key_id: str = Depends(require_key)):
        # Auth ran above; the body has not been read yet.
        limit = settings.max_upload_mb * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit + OVERHEAD:
            raise HTTPException(413, "file too large")
        mp = MultipartFile(request)
        await mp.start()
        try:
            rec = await app.state.files.save(
                key_id, "", mp.content_type, mp.data()
            )
        except FileTooLarge:
            raise HTTPException(413, "file too large")
        return _file_json(rec)

    @app.get("/v1/files/{file_id}")
    async def download(file_id: str, key_id: str = Depends(require_key)):
        rec = await app.state.files.get(file_id, key_id)
        if rec is None or not rec.path.exists():
            raise HTTPException(404, "file not found")
        return FileResponse(
            rec.path,
            media_type=rec.content_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": "attachment",
            },
        )

    @app.delete("/v1/files/{file_id}", status_code=204)
    async def delete_file(file_id: str, key_id: str = Depends(require_key)):
        if await app.state.files.get(file_id, key_id) is None:
            raise HTTPException(404, "file not found")
        await app.state.files.delete(file_id)
        return Response(status_code=204)

    return app
