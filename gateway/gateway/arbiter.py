"""GPU arbiter: who may use which card, and which model is loaded on it.

Rules:
- resident services are loaded at start, never unloaded and never wait;
- on each card at most one non-resident service holds the card at a time;
- waiters are served by (PRIORITY[service], arrival order);
- before a non-resident service is loaded, the other non-resident services
  on the same card are unloaded. A running job is never pre-empted.
- a worker can still be busy with a run the gateway gave up on (grace expiry,
  gateway restart). Before unloading it, `before_unload(service)` lets the
  dispatcher cancel such runs; while the worker answers 409 busy, the unload is
  retried for up to `unload_wait_s`, and only then fails.
"""

import asyncio
import heapq
import itertools
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from genworker.profile import ServiceCfg

from .controls import WorkerControl

PRIORITY = {"llm": 0, "tts": 1, "image": 2, "video": 3}


class _Gpu:
    def __init__(self) -> None:
        self.cond = asyncio.Condition()
        self.waiting: list[tuple[int, int]] = []  # heap of (priority, seq)
        self.busy = False
        self.current: str | None = None  # non-resident service believed loaded


class GpuArbiter:
    def __init__(self, services: dict[str, ServiceCfg], controls: dict[str, WorkerControl],
                 *, unload_wait_s: float = 300.0, retry_s: float = 1.0,
                 before_unload: Callable[[str], Awaitable[None]] | None = None):
        self.services = services
        self.controls = controls
        self.unload_wait_s = unload_wait_s
        self.retry_s = retry_s
        self.before_unload = before_unload  # set by the gateway: cancel orphaned runs
        self._gpus = {cfg.gpu: _Gpu() for cfg in services.values()}
        self._seq = itertools.count()

    async def start(self) -> None:
        """Load resident services (idempotent)."""
        for name, cfg in self.services.items():
            if cfg.resident and not await self.controls[name].loaded():
                await self.controls[name].load()

    @asynccontextmanager
    async def acquire(self, service: str) -> AsyncIterator[None]:
        cfg = self.services[service]
        if cfg.resident:
            yield
            return
        gpu = self._gpus[cfg.gpu]
        await self._wait_turn(gpu, PRIORITY[service])
        try:
            await self._switch_uninterrupted(gpu, cfg.gpu, service)
            yield
        finally:
            await self._release(gpu)

    async def _switch_uninterrupted(self, gpu: _Gpu, index: int, service: str) -> None:
        """Swap models; a cancel waits for the swap to finish before the card is freed.

        Interrupting the HTTP call would not stop the worker's /load, and the
        next holder would then load its model next to a half-loaded one.
        """
        swap = asyncio.ensure_future(self._switch_to(gpu, index, service))
        cancelled = False
        while not swap.done():
            try:
                await asyncio.shield(swap)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:  # noqa: BLE001 - re-raised below
                pass
        error = swap.exception()  # also marks it retrieved
        if cancelled:
            raise asyncio.CancelledError
        if error is not None:
            raise error

    async def _wait_turn(self, gpu: _Gpu, priority: int) -> None:
        entry = (priority, next(self._seq))
        async with gpu.cond:
            heapq.heappush(gpu.waiting, entry)
            try:
                await gpu.cond.wait_for(
                    lambda: not gpu.busy and gpu.waiting[0] == entry
                )
            except BaseException:
                # Cancelled while waiting: leave the queue, let the next one in.
                gpu.waiting.remove(entry)
                heapq.heapify(gpu.waiting)
                gpu.cond.notify_all()
                raise
            heapq.heappop(gpu.waiting)
            gpu.busy = True

    async def _release(self, gpu: _Gpu) -> None:
        # The condition's lock is never held across a suspension point (see
        # _wait_turn), so taking it here returns at once and cannot be
        # interrupted, even in the finally of a cancelled task.
        async with gpu.cond:
            gpu.busy = False
            gpu.cond.notify_all()

    async def _switch_to(self, gpu: _Gpu, index: int, service: str) -> None:
        if gpu.current == service:
            return
        gpu.current = None  # unknown until the swap completes
        for other, cfg in self.services.items():
            if other != service and cfg.gpu == index and not cfg.resident:
                await self._unload(other)
        await self.controls[service].load()
        gpu.current = service

    async def _unload(self, service: str) -> None:
        """Unload `service`, first stopping a run left on its worker (409 busy)."""
        deadline = time.monotonic() + self.unload_wait_s
        while True:
            if self.before_unload is not None:
                await self.before_unload(service)
            try:
                await self.controls[service].unload()
                return
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 409 or time.monotonic() >= deadline:
                    raise
            await asyncio.sleep(self.retry_s)
