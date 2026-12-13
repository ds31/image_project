"""How the gateway loads and unloads models in the worker containers."""

from typing import Protocol

import httpx

LOAD_TIMEOUT_S = 1800.0  # loading big weights from disk can take minutes


class WorkerControl(Protocol):
    async def load(self) -> None: ...

    async def unload(self) -> None: ...

    async def loaded(self) -> bool: ...


class GenWorkerControl:
    """Worker built on genworker: /load, /unload, /health, /apps."""

    def __init__(self, base_url: str, http: httpx.AsyncClient):
        self.base_url = base_url.rstrip("/")
        self.http = http

    async def load(self) -> None:
        r = await self.http.post(f"{self.base_url}/load", timeout=LOAD_TIMEOUT_S)
        r.raise_for_status()

    async def unload(self) -> None:
        r = await self.http.post(f"{self.base_url}/unload", timeout=LOAD_TIMEOUT_S)
        r.raise_for_status()

    async def loaded(self) -> bool:
        r = await self.http.get(f"{self.base_url}/health")
        r.raise_for_status()
        return bool(r.json()["loaded"])

    async def apps(self) -> dict[str, dict]:
        """App name → JSON schema of its params."""
        r = await self.http.get(f"{self.base_url}/apps")
        r.raise_for_status()
        return r.json()


class VllmControl:
    """vLLM started with --enable-sleep-mode: wake up / sleep level 1."""

    def __init__(self, base_url: str, http: httpx.AsyncClient):
        self.base_url = base_url.rstrip("/")
        self.http = http

    async def load(self) -> None:
        r = await self.http.post(f"{self.base_url}/wake_up", timeout=LOAD_TIMEOUT_S)
        r.raise_for_status()

    async def unload(self) -> None:
        r = await self.http.post(
            f"{self.base_url}/sleep", params={"level": 1}, timeout=LOAD_TIMEOUT_S
        )
        r.raise_for_status()

    async def loaded(self) -> bool:
        r = await self.http.get(f"{self.base_url}/is_sleeping")
        r.raise_for_status()
        return not r.json()["is_sleeping"]


def make_controls(services, urls: dict[str, str], http: httpx.AsyncClient) -> dict:
    """llm runs on vLLM, everything else on genworker."""
    return {
        s: (VllmControl if s == "llm" else GenWorkerControl)(urls[s], http)
        for s in services
    }
