import sys

import pytest

from tools import fetch_models as fm

MANIFEST = {
    "models": {
        "llm-a": {"repo": "o/llm-a", "revision": "a" * 40, "license": "apache-2.0",
                  "service": "llm", "size_gb": 1, "files": ["*.json"]},
        "tts-base": {"repo": "o/tts-base", "revision": "b" * 40, "license": "apache-2.0",
                     "service": "tts", "size_gb": 1, "files": ["*.json"]},
        "tts-tok": {"repo": "o/tts-tok", "revision": "c" * 40, "license": "apache-2.0",
                    "service": "tts", "size_gb": 1, "files": ["*.json"]},
        "tts": {"service": "tts", "components": ["tts-base", "tts-tok"]},
    }
}


@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def fake(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision, str(local_dir), allow_patterns))
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "config.json").write_text('{"x": 1}')
        (local_dir / "sub").mkdir(exist_ok=True)
        (local_dir / "sub" / "w.bin").write_bytes(b"weights")
        return str(local_dir)

    monkeypatch.setattr(fm, "snapshot_download", fake)
    return calls


def test_verify_detects_tampering(tmp_path, fake_download):
    fm.fetch(MANIFEST, ["llm-a"], tmp_path)
    assert fake_download[0][:2] == ("o/llm-a", "a" * 40)
    assert (tmp_path / "llm-a" / ".sha256").exists()
    assert fm.verify(tmp_path, "llm-a") is True
    (tmp_path / "llm-a" / "sub" / "w.bin").write_bytes(b"weighTs")
    assert fm.verify(tmp_path, "llm-a") is False


def test_verify_false_when_missing(tmp_path):
    assert fm.verify(tmp_path, "nope") is False


def test_composite_expands_to_components(tmp_path, fake_download):
    fm.fetch(MANIFEST, ["tts"], tmp_path)
    assert [c[0] for c in fake_download] == ["o/tts-base", "o/tts-tok"]
    assert fm.verify(tmp_path, "tts-tok")


def test_services_filter_limits_download(tmp_path, fake_download, monkeypatch):
    profiles = {"profiles": {"dev": {
        "llm": {"model": "llm-a", "gpu": 0, "resident": False},
        "tts": {"model": "tts", "gpu": 0, "resident": False}}}}
    monkeypatch.setattr(fm, "load_yaml", lambda p: MANIFEST if "manifest" in str(p) else profiles)
    monkeypatch.setattr(sys, "argv", ["fetch_models", "--profile", "dev", "--services", "tts",
                                      "--dest", str(tmp_path)])
    assert fm.main() == 0
    assert {c[0] for c in fake_download} == {"o/tts-base", "o/tts-tok"}
