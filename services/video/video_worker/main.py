from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from genworker.profile import apply_gpu, load_profile
from genworker.server import make_worker_app

from .backends import build_backend


def create_app():
    cfg = load_profile(
        Path(os.environ.get("CONFIG_PATH", "/config/profiles.yaml")),
        os.environ["HW_PROFILE"],
        "video",
    )
    apply_gpu(cfg)  # before torch touches CUDA
    backend = build_backend(cfg.model, Path(os.environ.get("MODELS_ROOT", "/models")))
    return make_worker_app(backend, Path(os.environ.get("DATA_DIR", "/data")))


def main() -> None:
    uvicorn.run(create_app(), host="0.0.0.0", port=8000, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
