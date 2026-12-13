from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from video_worker.backends import (
    FPS,
    I2VParams,
    T2VParams,
    WanA14BBackend,
    WanTI2VBackend,
    build_backend,
    frame_size,
    num_frames,
    write_mp4,
)


def test_num_frames_is_4k_plus_1():
    assert num_frames(5, 24) == 121
    assert num_frames(5, 16) == 81
    assert num_frames(1, 16) == 17
    assert num_frames(0.1, 16) == 5
    for d in (1, 1.3, 2.7, 5, 7.77, 10):
        for fps in (16, 24):
            assert num_frames(d, fps) % 4 == 1


def test_frame_size_portrait_swaps():
    assert frame_size("720p", "ti2v", False) == (1280, 704)
    assert frame_size("720p", "ti2v", True) == (704, 1280)
    assert frame_size("480p", "a14b", False) == (832, 480)
    assert frame_size("720p", "a14b", False) == (1280, 720)
    assert frame_size("480p", "ti2v", True) == (480, 832)
    assert FPS == {"ti2v": 24, "a14b": 16}


def test_params_validation():
    p = I2VParams(prompt="x")
    assert (p.duration_s, p.resolution) == (5.0, "720p")
    T2VParams(prompt="x", duration_s=10, steps=100, seed=2**32 - 1, guidance=20)
    for bad in ({"duration_s": 0.5}, {"duration_s": 11}, {"resolution": "1080p"},
                {"steps": 0}, {"seed": -1}, {"guidance": 21}):
        with pytest.raises(ValidationError):
            I2VParams(prompt="x", **bad)


class _Boom:
    def __call__(self, *a, **k):
        raise AssertionError("pipeline must not be touched")


def _stub(backend):
    backend.loaded = True
    return backend


def _run(backend, app, inputs, tmp_path):
    cls = I2VParams if app == "video/image-to-video" else T2VParams
    return backend.run(app, cls(prompt="x"), inputs, tmp_path, lambda v: None, lambda: False)


@pytest.mark.parametrize("make", [
    lambda r: WanTI2VBackend(r / "t"), lambda r: WanA14BBackend(r / "i", r / "t")])
def test_i2v_requires_exactly_one_image(make, tmp_path):
    b = _stub(make(tmp_path))
    b.pipe = _Boom()
    a, c = tmp_path / "a.png", tmp_path / "b.png"
    for inputs in ([], [a, c]):
        with pytest.raises(ValueError):
            _run(b, "video/image-to-video", inputs, tmp_path)


@pytest.mark.parametrize("make", [
    lambda r: WanTI2VBackend(r / "t"), lambda r: WanA14BBackend(r / "i", r / "t")])
def test_t2v_rejects_inputs(make, tmp_path):
    b = _stub(make(tmp_path))
    b.pipe = _Boom()
    with pytest.raises(ValueError):
        _run(b, "video/text-to-video", [tmp_path / "a.png"], tmp_path)


def test_unknown_app_raises_key_error(tmp_path):
    with pytest.raises(KeyError):
        _run(WanTI2VBackend(tmp_path), "video/nope", [], tmp_path)


def test_build_backend_unknown_model_raises(tmp_path):
    with pytest.raises(ValueError):
        build_backend("nope", tmp_path)


def test_build_backend_maps_composite(tmp_path):
    b = build_backend("wan2.2-ti2v-5b", tmp_path)
    assert isinstance(b, WanTI2VBackend) and b.model_dir == tmp_path / "wan2.2-ti2v-5b"
    a = build_backend("wan2.2-a14b", tmp_path)
    assert isinstance(a, WanA14BBackend)
    assert a.i2v_dir == tmp_path / "wan2.2-i2v-a14b"
    assert a.t2v_dir == tmp_path / "wan2.2-t2v-a14b"
    for be in (b, a):
        assert be.service == "video" and not be.loaded
        assert set(be.apps) == {"video/image-to-video", "video/text-to-video"}


class _StubOut:
    def __init__(self, frames):
        self.frames = [frames]


class _StubPipe:
    def __init__(self):
        self.kw = None

    def __call__(self, **kw):
        self.kw = kw
        h, w, n = kw["height"], kw["width"], kw["num_frames"]
        kw["callback_on_step_end"](self, 0, 0, {})
        return _StubOut(np.zeros((n, h, w, 3), dtype=np.float32))


def test_ti2v_t2v_run_with_stub_pipeline(tmp_path):
    b = WanTI2VBackend(tmp_path)
    b.loaded = True
    b.pipe_t2v = _StubPipe()
    seen = []
    outs = b.run("video/text-to-video",
                 T2VParams(prompt="x", duration_s=1, resolution="480p", steps=2, seed=7),
                 [], tmp_path, seen.append, lambda: False)
    assert b.pipe_t2v.kw["num_frames"] == 25 and (b.pipe_t2v.kw["width"], b.pipe_t2v.kw["height"]) == (832, 480)
    assert outs[0].content_type == "video/mp4" and seen
    assert outs[0].meta == {"seed": 7, "width": 832, "height": 480, "fps": 24,
                            "num_frames": 25, "duration_s": 25 / 24}
    assert outs[0].path.read_bytes()[4:8] == b"ftyp"


def test_write_mp4_h264_yuv420p(tmp_path):
    frames = [np.full((64, 96, 3), i * 40, dtype=np.uint8) for i in range(6)]
    path = tmp_path / "v.mp4"
    write_mp4(frames, path, fps=16)
    data = path.read_bytes()
    assert data[4:8] == b"ftyp"
    assert b"avc1" in data  # H.264
