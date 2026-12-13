import os
import time
from pathlib import Path

import pytest

from video_worker.backends import I2VParams, T2VParams, WanTI2VBackend

pytestmark = pytest.mark.gpu

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/mnt/data/image_project_models"))
MODEL_DIR = MODELS_ROOT / "wan2.2-ti2v-5b"
PHOTO = Path(__file__).resolve().parents[3] / "tests" / "e2e" / "assets" / "part.jpg"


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


def test_i2v_smoke_portrait(backend, tmp_path):
    from PIL import Image

    if not PHOTO.is_file():
        pytest.skip("tests/e2e/assets/part.jpg not found")
    photo = tmp_path / "portrait.jpg"
    with Image.open(PHOTO) as im:  # 320x240 landscape -> 240x320 portrait
        im.transpose(Image.Transpose.ROTATE_90).save(photo)
    t = time.monotonic()
    outs = backend.run("video/image-to-video",
                       I2VParams(prompt="the part slowly rotates", duration_s=1,
                                 resolution="480p", steps=4, seed=1),
                       [photo], tmp_path, lambda v: None, lambda: False)
    print(f"\nI2V_S={time.monotonic() - t:.1f}")
    assert len(outs) == 1 and outs[0].content_type == "video/mp4"
    assert outs[0].meta["width"] == 480 and outs[0].meta["height"] == 832
    assert outs[0].meta["num_frames"] == 25
    assert outs[0].path.read_bytes()[4:8] == b"ftyp"
