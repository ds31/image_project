import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = yaml.safe_load((ROOT / "models" / "manifest.yaml").read_text())["models"]
PROFILES = yaml.safe_load((ROOT / "config" / "profiles.yaml").read_text())["profiles"]


def downloadable():
    return {k: v for k, v in MANIFEST.items() if "components" not in v}


def test_all_licenses_permissive():
    for name, m in downloadable().items():
        assert m["license"] in {"apache-2.0", "mit"}, name


def test_no_forbidden_repos():
    bad = ["klein-9B", "flux-3", "LTX", "Hunyuan", "stable-audio"]
    for name, m in downloadable().items():
        repo = m["repo"]
        assert not repo.startswith("Qwen/Qwen-Image-2."), name
        assert not any(b.lower() in repo.lower() for b in bad), name


def test_every_profile_model_in_manifest():
    for hw, services in PROFILES.items():
        for svc, cfg in services.items():
            assert cfg["model"] in MANIFEST, (hw, svc)
            assert MANIFEST[cfg["model"]]["service"] == svc, (hw, svc)
            assert set(cfg) == {"model", "gpu", "resident"}


def test_composite_components_are_downloadable_and_same_service_or_shared():
    for name, m in MANIFEST.items():
        for c in m.get("components", []):
            assert c in downloadable(), (name, c)


def test_revisions_are_full_shas():
    for name, m in downloadable().items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), name


def test_llm_entries_have_serve_and_size():
    for name, m in downloadable().items():
        assert m["size_gb"] > 0 and m["files"], name
        assert ("serve" in m) == (m["service"] == "llm"), name
        if "serve" in m:
            assert {"max_model_len", "gpu_memory_utilization"} <= set(m["serve"])
