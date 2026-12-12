import asyncio

import pytest
from genworker.profile import ServiceCfg

from gateway.arbiter import PRIORITY, GpuArbiter


class FakeControl:
    """Records load/unload calls into a shared log."""

    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log
        self.is_loaded = False

    async def load(self):
        self.log.append(("load", self.name))
        self.is_loaded = True

    async def unload(self):
        self.log.append(("unload", self.name))
        self.is_loaded = False

    async def loaded(self):
        return self.is_loaded


def make(cfgs: dict[str, tuple[int, bool]]):
    log: list = []
    services = {s: ServiceCfg(model="m", gpu=g, resident=r) for s, (g, r) in cfgs.items()}
    controls = {s: FakeControl(s, log) for s in cfgs}
    return GpuArbiter(services, controls), controls, log


async def wait(aw, timeout=2.0):
    """Await with a guard so a broken arbiter fails the test instead of hanging it."""
    async with asyncio.timeout(timeout):
        return await aw


async def settle():
    """Let every ready task run until it blocks (no wall-clock waiting)."""
    for _ in range(20):
        await asyncio.sleep(0)


async def hold(arb, service, entered: asyncio.Event, gate: asyncio.Event, order=None):
    async with arb.acquire(service):
        if order is not None:
            order.append(service)
        entered.set()
        await gate.wait()


def test_priority_values():
    assert PRIORITY == {"llm": 0, "tts": 1, "image": 2, "video": 3}


async def test_priority_order_on_one_gpu():
    arb, _, _ = make({"image": (0, False), "video": (0, False), "tts": (0, False)})
    order: list[str] = []
    ev = {s: (asyncio.Event(), asyncio.Event()) for s in ("image", "video", "tts")}

    t_img = asyncio.create_task(hold(arb, "image", *ev["image"], order))
    await wait(ev["image"][0].wait())
    t_vid = asyncio.create_task(hold(arb, "video", *ev["video"], order))
    await settle()
    t_tts = asyncio.create_task(hold(arb, "tts", *ev["tts"], order))
    await settle()
    assert order == ["image"]  # both others are waiting

    ev["image"][1].set()  # release image → tts (priority 1) before video (3)
    await wait(ev["tts"][0].wait())
    await settle()
    assert order == ["image", "tts"]
    ev["tts"][1].set()
    await wait(ev["video"][0].wait())
    ev["video"][1].set()
    await wait(asyncio.gather(t_img, t_vid, t_tts))
    assert order == ["image", "tts", "video"]


async def test_same_priority_is_fifo():
    arb, _, _ = make({"image": (0, False), "video": (0, False)})
    order: list[str] = []
    first = (asyncio.Event(), asyncio.Event())
    t0 = asyncio.create_task(hold(arb, "video", *first, order))
    await wait(first[0].wait())
    evs = [(asyncio.Event(), asyncio.Event()) for _ in range(3)]
    tasks = []
    for e in evs:
        tasks.append(asyncio.create_task(hold(arb, "image", *e, order)))
        await settle()
    first[1].set()
    for e in evs:
        await wait(e[0].wait())
        e[1].set()
    await wait(asyncio.gather(t0, *tasks))
    assert order == ["video", "image", "image", "image"]


async def test_swaps_non_resident_on_same_gpu():
    arb, controls, log = make({"tts": (0, False), "image": (0, False)})
    async with arb.acquire("tts"):
        pass
    assert ("load", "tts") in log
    log.clear()
    async with arb.acquire("image"):
        assert log.index(("unload", "tts")) < log.index(("load", "image"))
        assert controls["image"].is_loaded and not controls["tts"].is_loaded
    log.clear()
    async with arb.acquire("image"):  # already loaded → no reload, no unload
        pass
    assert log == []


async def test_resident_never_unloaded_and_never_waits():
    arb, controls, log = make({"llm": (0, True), "image": (0, False)})
    await arb.start()
    assert log == [("load", "llm")]
    entered, gate = asyncio.Event(), asyncio.Event()
    t = asyncio.create_task(hold(arb, "image", entered, gate))
    await wait(entered.wait())
    # image holds GPU 0; the resident llm on the same card goes straight through
    async with asyncio.timeout(1):
        async with arb.acquire("llm"):
            pass
    gate.set()
    await wait(t)
    assert ("unload", "llm") not in log
    assert controls["llm"].is_loaded


async def test_start_skips_already_loaded_resident():
    arb, controls, log = make({"llm": (0, True)})
    controls["llm"].is_loaded = True
    await arb.start()
    assert log == []


async def test_different_gpus_run_concurrently():
    arb, _, _ = make({"image": (0, False), "tts": (1, False)})
    entered, gate = asyncio.Event(), asyncio.Event()
    t = asyncio.create_task(hold(arb, "image", entered, gate))
    await wait(entered.wait())
    async with asyncio.timeout(1):
        async with arb.acquire("tts"):
            pass
    gate.set()
    await wait(t)


async def test_cancelled_waiter_leaves_queue():
    arb, _, _ = make({"image": (0, False), "video": (0, False), "tts": (0, False)})
    order: list[str] = []
    img = (asyncio.Event(), asyncio.Event())
    t_img = asyncio.create_task(hold(arb, "image", *img, order))
    await wait(img[0].wait())
    tts = (asyncio.Event(), asyncio.Event())
    t_tts = asyncio.create_task(hold(arb, "tts", *tts, order))
    vid = (asyncio.Event(), asyncio.Event())
    t_vid = asyncio.create_task(hold(arb, "video", *vid, order))
    await settle()
    t_tts.cancel()  # head of the queue gives up
    with pytest.raises(asyncio.CancelledError):
        await wait(t_tts)
    img[1].set()
    await wait(vid[0].wait())
    vid[1].set()
    await wait(asyncio.gather(t_img, t_vid))
    assert order == ["image", "video"]


async def test_waiter_cancelled_after_wakeup_passes_the_turn_on():
    """The head waiter is woken by a release, then cancelled before it runs."""
    arb, _, _ = make({"image": (0, False), "video": (0, False), "tts": (0, False)})
    order: list[str] = []
    img_in, img_gate = asyncio.Event(), asyncio.Event()
    vid = (asyncio.Event(), asyncio.Event())
    t_tts = None

    async def image_then_cancel_tts():
        async with arb.acquire("image"):
            img_in.set()
            await img_gate.wait()
        t_tts.cancel()  # same step as the release: tts was notified but has not run

    t_img = asyncio.create_task(image_then_cancel_tts())
    await wait(img_in.wait())
    t_vid = asyncio.create_task(hold(arb, "video", *vid, order))  # woken first
    await settle()
    t_tts = asyncio.create_task(hold(arb, "tts", asyncio.Event(), asyncio.Event(), order))
    await settle()
    img_gate.set()
    await wait(vid[0].wait())
    vid[1].set()
    await wait(asyncio.gather(t_img, t_vid))
    assert t_tts.cancelled() and order == ["video"]


async def test_exception_inside_releases_gpu():
    arb, _, _ = make({"image": (0, False), "tts": (0, False)})
    with pytest.raises(RuntimeError):
        async with arb.acquire("image"):
            raise RuntimeError("boom")
    async with asyncio.timeout(1):
        async with arb.acquire("tts"):
            pass


async def test_failed_load_releases_gpu_and_retries_next_time():
    arb, controls, log = make({"image": (0, False), "tts": (0, False)})

    async def bad_load():
        raise RuntimeError("load failed")

    controls["image"].load = bad_load
    with pytest.raises(RuntimeError):
        async with arb.acquire("image"):
            pytest.fail("body must not run when load fails")
    async with asyncio.timeout(1):
        async with arb.acquire("tts"):
            pass
    assert controls["tts"].is_loaded


async def test_cancel_during_load_finishes_swap_before_release():
    """A cancelled acquirer must not abandon an in-flight load and free the card."""
    arb, controls, log = make({"image": (0, False), "tts": (0, False)})
    started, gate = asyncio.Event(), asyncio.Event()
    plain_load = controls["image"].load

    async def gated_load():
        log.append(("load-start", "image"))
        started.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            log.append(("load-interrupted", "image"))
            raise
        await plain_load()

    controls["image"].load = gated_load
    t_img = asyncio.create_task(hold(arb, "image", asyncio.Event(), asyncio.Event()))
    await wait(started.wait())
    t_img.cancel()
    tts = (asyncio.Event(), asyncio.Event())
    t_tts = asyncio.create_task(hold(arb, "tts", *tts))
    await settle()
    assert not t_img.done()  # still finishing the swap
    assert log == [("unload", "tts"), ("load-start", "image")]  # tts not touched yet

    gate.set()
    await wait(tts[0].wait())
    tts[1].set()
    await wait(t_tts)
    with pytest.raises(asyncio.CancelledError):
        await wait(t_img)
    assert log[1:] == [("load-start", "image"), ("load", "image"),
                       ("unload", "image"), ("load", "tts")]
