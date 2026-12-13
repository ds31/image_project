"""Which services are enabled and which apps they serve."""

import asyncio
import time
from dataclasses import dataclass

import httpx
import yaml
from genworker.profile import ServiceCfg, load_profile

from .settings import Settings


class AppNotEnabled(Exception):
    pass


@dataclass(frozen=True)
class AppInfo:
    name: str
    service: str
    schema: dict


def enabled_services(settings: Settings) -> dict[str, ServiceCfg]:
    """COMPOSE_PROFILES ∩ services of the hardware profile."""
    wanted = [s.strip() for s in settings.compose_profiles.split(",") if s.strip()]
    if not wanted:
        return {}
    data = yaml.safe_load(settings.config_path.read_text()) or {}
    profiles = data.get("profiles", {})
    if settings.hw_profile not in profiles:
        raise KeyError(f"unknown hardware profile: {settings.hw_profile}")
    present = profiles[settings.hw_profile] or {}
    return {
        s: load_profile(settings.config_path, settings.hw_profile, s)
        for s in wanted if s in present
    }


class Registry:
    def __init__(self, services: dict[str, ServiceCfg], apps: dict[str, AppInfo],
                 urls: dict[str, str]):
        self.services = services
        self.apps = apps
        self.urls = urls  # service → worker base URL

    @classmethod
    async def build(cls, settings: Settings, controls: dict, *,
                    timeout_s: float = 120.0, interval_s: float = 2.0) -> "Registry":
        """Ask every enabled worker (except llm) for its apps.

        Workers may still be starting, so each is retried until timeout_s.
        """
        services = enabled_services(settings)
        apps: dict[str, AppInfo] = {}
        for service in services:
            if service == "llm":
                continue
            schemas = await _apps_with_retry(service, controls[service], timeout_s, interval_s)
            for name, schema in schemas.items():
                apps[name] = AppInfo(name, service, schema)
        urls = {s: settings.worker_urls[s] for s in services}
        return cls(services, apps, urls)

    def service_of(self, app: str) -> str:
        if app in self.apps:
            return self.apps[app].service
        prefix = app.split("/", 1)[0]
        if prefix in self.services:
            raise AppNotEnabled(f"unknown app: {app}")
        raise AppNotEnabled(f"service not enabled: {prefix}")


async def _apps_with_retry(service: str, control, timeout_s: float,
                           interval_s: float) -> dict[str, dict]:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return await control.apps()
        except httpx.HTTPError as e:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"worker {service} did not answer GET /apps") from e
        await asyncio.sleep(interval_s)
