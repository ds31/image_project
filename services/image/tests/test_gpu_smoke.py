import os
import time
from pathlib import Path

import pytest
from PIL import Image

from image_worker.backends import EditParams, FluxKleinBackend, GenerateParams

pytestmark = pytest.mark.gpu

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/mnt/data/image_project_models"))
MODEL_DIR = MODELS_ROOT / "flux2-klein-4b"


@pytest.fixture(scope="module")
def backend():
    if not MODEL_DIR.is_dir():
        pytest.skip("flux2-klein-4b weights not found")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    b = FluxKleinBackend(MODEL_DIR)
    t = time.monotonic()
    b.load()
    print(f"\nLOAD_S={time.monotonic() - t:.1f}")
    yield b
    b.unload()


def test_flux_klein_generate_smoke(backend, tmp_path):
    t = time.monotonic()
    outs = backend.run("image/generate", GenerateParams(prompt="a red cube on a table", width=512,
                       height=512, steps=4, seed=1), [], tmp_path, lambda v: None, lambda: False)
    dt = time.monotonic() - t
    print(f"\nGENERATE_S={dt:.1f}")
    assert len(outs) == 1 and outs[0].content_type == "image/png"
    assert outs[0].meta == {"seed": 1, "width": 512, "height": 512}
    assert Image.open(outs[0].path).size == (512, 512)
    assert dt < 60


def test_flux_klein_edit_smoke(backend, tmp_path):
    src = tmp_path / "in.png"
    Image.new("RGB", (512, 512), (200, 30, 30)).save(src)
    t = time.monotonic()
    outs = backend.run("image/edit", EditParams(prompt="make it blue", steps=4, seed=2), [src],
                       tmp_path, lambda v: None, lambda: False)
    print(f"\nEDIT_S={time.monotonic() - t:.1f}")
    assert len(outs) == 1
    w, h = Image.open(outs[0].path).size
    assert (w, h) == (outs[0].meta["width"], outs[0].meta["height"])
