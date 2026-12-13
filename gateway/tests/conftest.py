import httpx
import pytest

from gateway.main import create_app
from gateway.settings import Settings

ADMIN = "a" * 40


@pytest.fixture
def make_client(tmp_path):
    async def _make(**kw):
        settings = Settings(data_dir=tmp_path, admin_key=ADMIN, **kw)
        app = create_app(settings)
        return app, httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://g"
        )

    return _make


@pytest.fixture
async def client(make_client):
    app, c = await make_client()
    async with app.router.lifespan_context(app), c:
        yield c


@pytest.fixture
async def small_client(make_client):
    app, c = await make_client(max_upload_mb=1)
    async with app.router.lifespan_context(app), c:
        yield c


def _bearer(secret: str) -> dict:
    return {"Authorization": f"Bearer {secret}"}


@pytest.fixture
def bearer():
    return _bearer


@pytest.fixture
def admin():
    return _bearer(ADMIN)


@pytest.fixture
async def new_key(client, admin):
    async def _new(name="k"):
        r = await client.post("/v1/admin/keys", json={"name": name}, headers=admin)
        assert r.status_code == 201, r.text
        return r.json()

    return _new


@pytest.fixture
def profile_yaml(tmp_path):
    """Write a hardware-profile file; services: {name: (gpu, resident)}."""

    def _write(services: dict[str, tuple[int, bool]], name: str = "test"):
        lines = ["profiles:", f"  {name}:"]
        for svc, (gpu, resident) in services.items():
            lines.append(
                f"    {svc}: {{model: m-{svc}, gpu: {gpu}, resident: {str(resident).lower()}}}"
            )
        path = tmp_path / "profiles.yaml"
        path.write_text("\n".join(lines) + "\n")
        return path

    return _write
