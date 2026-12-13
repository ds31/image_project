"""vLLM container entrypoint: profile + manifest -> `vllm serve` (exec, no shell)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from genworker.profile import ServiceCfg, apply_gpu, load_profile


def serve_meta(manifest_path: Path, model_key: str) -> dict:
    models = yaml.safe_load(Path(manifest_path).read_text())["models"]
    return dict(models[model_key]["serve"])


def build_args(cfg: ServiceCfg, models_root: Path, model_meta: dict) -> list[str]:
    args = [
        "serve", str(Path(models_root) / cfg.model),
        "--served-model-name", "llm",
        "--host", "0.0.0.0", "--port", "8000",
        "--enable-sleep-mode",
        "--max-model-len", str(model_meta["max_model_len"]),
        "--gpu-memory-utilization", str(model_meta["gpu_memory_utilization"]),
        "--disable-log-requests",
    ]
    # Hybrid (Mamba) models: the default 256 seqs exceeds the Mamba cache blocks left on small GPUs.
    if "max_num_seqs" in model_meta:
        args += ["--max-num-seqs", str(model_meta["max_num_seqs"])]
    return args


def main() -> None:
    cfg = load_profile(
        Path(os.environ.get("CONFIG_PATH", "/config/profiles.yaml")),
        os.environ["HW_PROFILE"],
        "llm",
    )
    apply_gpu(cfg)
    meta = serve_meta(Path(os.environ.get("MANIFEST_PATH", "/config/manifest.yaml")), cfg.model)
    args = build_args(cfg, Path(os.environ.get("MODELS_ROOT", "/models")), meta)
    sys.stdout.flush()
    os.execvp("vllm", ["vllm", *args])


if __name__ == "__main__":
    main()
