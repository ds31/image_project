from pathlib import Path

import pytest
import yaml

import entrypoint
from genworker.profile import ServiceCfg

ROOT = Path(__file__).resolve().parents[3]


def _manifest():
    return yaml.safe_load((ROOT / "models" / "manifest.yaml").read_text())["models"]


def test_build_args_dev_profile():
    cfg = ServiceCfg(model="qwen3.5-4b", gpu=0, resident=False)
    args = entrypoint.build_args(cfg, Path("/models"), _manifest()["qwen3.5-4b"]["serve"])
    assert args == [
        "serve", "/models/qwen3.5-4b",
        "--served-model-name", "llm",
        "--host", "0.0.0.0", "--port", "8000",
        "--enable-sleep-mode",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.85",
        "--disable-log-requests",
        "--max-num-seqs", "64",
    ]


def test_build_args_uses_models_root_and_manifest_values():
    cfg = ServiceCfg(model="qwen3.8-27b-fp8", gpu=0, resident=True)
    args = entrypoint.build_args(
        cfg, Path("/data/m"), {"max_model_len": 32768, "gpu_memory_utilization": 0.9}
    )
    assert args[1] == "/data/m/qwen3.8-27b-fp8"
    assert "--max-num-seqs" not in args
    assert args[args.index("--max-model-len") + 1] == "32768"
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.9"


def test_serve_meta_reads_manifest_key(tmp_path):
    m = tmp_path / "manifest.yaml"
    m.write_text(yaml.safe_dump({"models": {"k": {"serve": {"max_model_len": 1, "gpu_memory_utilization": 0.5}}}}))
    assert entrypoint.serve_meta(m, "k") == {"max_model_len": 1, "gpu_memory_utilization": 0.5}
    with pytest.raises(KeyError):
        entrypoint.serve_meta(m, "missing")
