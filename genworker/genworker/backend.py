from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


@dataclass
class OutputFile:
    path: Path
    content_type: str
    meta: dict = field(default_factory=dict)


class Backend(Protocol):
    service: str
    apps: dict[str, type[BaseModel]]
    loaded: bool

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def run(
        self,
        app: str,
        params: BaseModel,
        inputs: list[Path],
        out_dir: Path,
        progress: Callable[[float], None],
        cancelled: Callable[[], bool],
    ) -> list[OutputFile]: ...
