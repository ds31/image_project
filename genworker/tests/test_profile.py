import os

import pytest

from genworker.profile import ServiceCfg, apply_gpu, load_profile

YAML = """
profiles:
  dev:
    image: {model: flux2-klein-4b, gpu: 0, resident: false}
    tts: {model: qwen3-tts-0.6b, gpu: 1, resident: true}
"""


def test_load_profile_picks_service(tmp_path):
    p = tmp_path / "profiles.yaml"
    p.write_text(YAML)
    assert load_profile(p, "dev", "image") == ServiceCfg("flux2-klein-4b", 0, False)


def test_unknown_profile_raises_keyerror(tmp_path):
    p = tmp_path / "profiles.yaml"
    p.write_text(YAML)
    with pytest.raises(KeyError):
        load_profile(p, "prod", "image")
    with pytest.raises(KeyError):
        load_profile(p, "dev", "video")


def test_apply_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    apply_gpu(ServiceCfg("m", 1, True))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
