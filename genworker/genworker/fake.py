from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from .backend import OutputFile


class EchoParams(BaseModel):
    text: str


class FakeBackend:
    def __init__(
        self,
        service: str = "fake",
        fail_with: Exception | None = None,
        delay_s: float = 0,
    ):
        self.service = service
        self.fail_with = fail_with
        self.delay_s = delay_s
        self.apps: dict[str, type[BaseModel]] = {"fake/echo": EchoParams}
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def run(
        self,
        app: str,
        params: BaseModel,
        inputs: list[Path],
        out_dir: Path,
        progress: Callable[[float], None],
        cancelled: Callable[[], bool],
    ) -> list[OutputFile]:
        deadline = time.monotonic() + self.delay_s
        while time.monotonic() < deadline:
            if cancelled():
                return []
            time.sleep(0.02)
        if self.fail_with is not None:
            raise self.fail_with
        out = out_dir / "out.txt"
        out.write_text(params.text)  # type: ignore[attr-defined]
        progress(1.0)
        return [OutputFile(out, "text/plain", {})]
