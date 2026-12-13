import os
import time
from pathlib import Path

import pytest
import soundfile as sf

from tts_worker.backends import Qwen3TTSBackend, SpeechParams

pytestmark = pytest.mark.gpu

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/mnt/data/image_project_models"))
DIRS = [MODELS_ROOT / n for n in
        ("qwen3-tts-0.6b-base", "qwen3-tts-0.6b-customvoice", "qwen3-tts-tokenizer")]
TEXT = "Проверка синтеза речи."


@pytest.fixture(scope="module")
def backend():
    if not all(d.is_dir() for d in DIRS):
        pytest.skip("qwen3-tts-0.6b weights not found")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    b = Qwen3TTSBackend(*DIRS)
    t = time.monotonic()
    b.load()
    print(f"\nLOAD_S={time.monotonic() - t:.1f}")
    yield b
    b.unload()


def _run(b, params, inputs, out_dir):
    t = time.monotonic()
    outs = b.run("tts/speech", params, inputs, out_dir, lambda v: None, lambda: False)
    return outs, time.monotonic() - t


def test_preset_russian_smoke(backend, tmp_path_factory):
    d = tmp_path_factory.mktemp("preset")
    outs, dt = _run(backend, SpeechParams(text=TEXT, voice="serena"), [], d)
    print(f"\nPRESET_S={dt:.1f}")
    (o,) = outs
    info = sf.info(str(o.path))
    assert o.content_type == "audio/wav" and info.samplerate == 24000
    assert 1.0 <= info.duration <= 5.0
    assert o.meta["sample_rate"] == 24000 and abs(o.meta["duration_s"] - info.duration) < 0.05
    pytest.sample = o.path


def test_clone_smoke(backend, tmp_path):
    sample = getattr(pytest, "sample", None)
    if sample is None:
        pytest.skip("preset test did not run")
    params = SpeechParams(text="Это проверка клонирования голоса.", voice="v_test", ref_text=TEXT)
    outs, dt = _run(backend, params, [Path(sample)], tmp_path)
    print(f"\nCLONE_S={dt:.1f}")
    info = sf.info(str(outs[0].path))
    assert info.samplerate == 24000 and info.duration > 0.5
