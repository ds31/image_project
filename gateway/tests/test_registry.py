import httpx
import pytest
from genworker.fake import FakeBackend
from genworker.server import make_worker_app

from gateway.controls import GenWorkerControl
from gateway.registry import AppNotEnabled, Registry, enabled_services
from gateway.settings import Settings

ADMIN = "a" * 40


def settings(path, profiles: str) -> Settings:
    return Settings(admin_key=ADMIN, config_path=path, hw_profile="test",
                    compose_profiles=profiles)


class FlakyControl:
    """GET /apps fails `failures` times, then answers."""

    def __init__(self, failures: int, apps: dict):
        self.failures = failures
        self.calls = 0
        self._apps = apps

    async def apps(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise httpx.ConnectError("not up yet")
        return self._apps


def test_enabled_is_compose_profiles_intersect_profile(profile_yaml):
    path = profile_yaml({"llm": (0, True), "image": (0, False), "tts": (0, False)})
    got = enabled_services(settings(path, "llm, image,video"))
    assert set(got) == {"llm", "image"}  # video is not in the profile, tts not wanted
    assert got["llm"].resident and got["image"].gpu == 0


def test_no_compose_profiles_means_nothing_enabled(tmp_path):
    s = Settings(admin_key=ADMIN, config_path=tmp_path / "missing.yaml")
    assert enabled_services(s) == {}


def test_unknown_hw_profile_fails(profile_yaml):
    path = profile_yaml({"image": (0, False)})
    s = Settings(admin_key=ADMIN, config_path=path, hw_profile="nope",
                 compose_profiles="image")
    with pytest.raises(KeyError):
        enabled_services(s)


async def test_build_reads_apps_from_real_worker(profile_yaml, tmp_path):
    path = profile_yaml({"llm": (0, True), "image": (0, False)})
    worker = make_worker_app(FakeBackend(service="image"), tmp_path)
    async with httpx.AsyncClient(
        mounts={"http://image": httpx.ASGITransport(app=worker)}
    ) as http:
        controls = {"image": GenWorkerControl("http://image", http), "llm": object()}
        reg = await Registry.build(settings(path, "llm,image"), controls)
    assert set(reg.apps) == {"fake/echo"}
    info = reg.apps["fake/echo"]
    assert info.service == "image" and info.schema["properties"]["text"]["type"] == "string"
    assert reg.service_of("fake/echo") == "image"
    assert set(reg.services) == {"llm", "image"}


async def test_build_retries_until_worker_answers(profile_yaml):
    path = profile_yaml({"image": (0, False)})
    flaky = FlakyControl(2, {"image/generate": {"type": "object"}})
    reg = await Registry.build(settings(path, "image"), {"image": flaky},
                               timeout_s=5, interval_s=0)
    assert flaky.calls == 3 and reg.service_of("image/generate") == "image"


async def test_build_gives_up_after_timeout(profile_yaml):
    path = profile_yaml({"image": (0, False)})
    flaky = FlakyControl(10**9, {})
    with pytest.raises(RuntimeError, match="image"):
        await Registry.build(settings(path, "image"), {"image": flaky},
                             timeout_s=0.05, interval_s=0.01)


async def test_service_of_errors(profile_yaml):
    path = profile_yaml({"llm": (0, False), "image": (0, False)})
    flaky = FlakyControl(0, {"image/generate": {"type": "object"}})
    reg = await Registry.build(settings(path, "llm,image"), {"image": flaky})
    with pytest.raises(AppNotEnabled, match="service not enabled: video"):
        reg.service_of("video/image-to-video")
    with pytest.raises(AppNotEnabled, match="unknown app: image/nope"):
        reg.service_of("image/nope")
