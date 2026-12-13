import httpx
import pytest

from genworker.fake import FakeBackend
from genworker.server import make_worker_app


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def _make(**kw):
        backend = FakeBackend(**kw)
        app = make_worker_app(backend, tmp_path)
        return backend, httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://w"
        )

    yield _make


@pytest.fixture
async def client(make_client):
    _, c = make_client()
    async with c:
        yield c
