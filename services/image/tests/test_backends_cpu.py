from pathlib import Path

import pytest
from pydantic import ValidationError

from image_worker.backends import (
    EditParams,
    FluxKleinBackend,
    GenerateParams,
    QwenImageBackend,
    build_backend,
)


def test_params_validation():
    GenerateParams(prompt="x", width=512, height=768)
    with pytest.raises(ValidationError):
        GenerateParams(prompt="x", width=500)
    with pytest.raises(ValidationError):
        GenerateParams(prompt="x", num_images=5)
    with pytest.raises(ValidationError):
        GenerateParams(prompt="x", num_images=0)
    EditParams(prompt="x")


def test_build_backend_by_profile_name(tmp_path):
    b = build_backend("flux2-klein-4b", tmp_path)
    assert isinstance(b, FluxKleinBackend) and b.model_dir == tmp_path / "flux2-klein-4b"
    q = build_backend("qwen-image", tmp_path)
    assert isinstance(q, QwenImageBackend)
    assert q.gen_dir == tmp_path / "qwen-image-2512"
    assert q.edit_dir == tmp_path / "qwen-image-edit-2511"
    for be in (b, q):
        assert be.service == "image" and not be.loaded
        assert set(be.apps) == {"image/generate", "image/edit"}


def test_build_backend_unknown_model_raises(tmp_path):
    with pytest.raises(ValueError):
        build_backend("nope", tmp_path)


def test_edit_requires_1_to_3_inputs(tmp_path):
    b = FluxKleinBackend(Path("/nonexistent"))
    for n in (0, 4):
        with pytest.raises(ValueError):
            b.run("image/edit", EditParams(prompt="x"), [tmp_path / "a.png"] * n,
                  tmp_path, lambda v: None, lambda: False)


def test_unknown_app_raises(tmp_path):
    b = FluxKleinBackend(Path("/nonexistent"))
    with pytest.raises(KeyError):
        b.run("image/zzz", EditParams(prompt="x"), [], tmp_path, lambda v: None, lambda: False)
