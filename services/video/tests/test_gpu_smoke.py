import os
import time
from pathlib import Path

import pytest

from video_worker.backends import T2VParams, WanTI2VBackend

pytestmark = pytest.mark.gpu

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/mnt/data/image_project_models"))
MODEL_DIR = MODELS_ROOT / "wan2.2-ti2v-5b"


@pytest.fixture(scope="module")
def backend():
    if not MODEL_DIR.is_dir():
        pytest.skip("wan2.2-ti2v-5b weights not found")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    b = WanTI2VBackend(MODEL_DIR)
    t = time.monotonic()
    b.load()
    print(f"\nLOAD_S={time.monotonic() - t:.1f}")
    yield b
    b.unload()


def test_ti2v_smoke(backend, tmp_path):
    t = time.monotonic()
    outs = backend.run("video/text-to-video",
                       T2VParams(prompt="a red cube rotating on a table", duration_s=1,
                                 resolution="480p", steps=4, seed=1),
                       [], tmp_path, lambda v: None, lambda: False)
    print(f"\nT2V_S={time.monotonic() - t:.1f}")
    assert len(outs) == 1 and outs[0].content_type == "video/mp4"
    assert outs[0].meta["width"] == 832 and outs[0].meta["height"] == 480
    assert outs[0].path.read_bytes()[4:8] == b"ftyp"
