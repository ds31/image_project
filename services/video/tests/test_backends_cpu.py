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


def test_share_pipe_keeps_module_dtypes():
    import torch
    from diffusers import (AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline,
                           WanPipeline, WanTransformer3DModel)

    from video_worker.backends import _share_pipe

    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
        out_channels=4, text_dim=8, freq_dim=16, ffn_dim=32, num_layers=1,
        cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
    ).to(torch.bfloat16)
    vae = AutoencoderKLWan(base_dim=3, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True])  # float32
    from transformers import UMT5Config, UMT5EncoderModel

    text_encoder = UMT5EncoderModel(UMT5Config(
        vocab_size=32, d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2)).to(torch.bfloat16)
    t2v = WanPipeline(tokenizer=None, text_encoder=text_encoder, transformer=transformer,
                      vae=vae, scheduler=UniPCMultistepScheduler(), expand_timesteps=True)
    i2v = _share_pipe(WanImageToVideoPipeline, t2v, torch.bfloat16)
    assert i2v.transformer is t2v.transformer
    assert t2v.transformer.dtype == torch.bfloat16
    assert next(t2v.text_encoder.parameters()).dtype == torch.bfloat16
    assert t2v.vae.dtype == torch.float32
    assert i2v.config.expand_timesteps is True


def test_input_photo_is_exif_transposed(tmp_path):
    from PIL import Image

    from video_worker.backends import _open_image

    im = Image.new("RGB", (64, 32), (200, 10, 10))  # landscape pixels
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to view
    path = tmp_path / "p.jpg"
    im.save(path, format="JPEG", exif=exif)
    opened = _open_image(path)
    assert opened.height > opened.width  # portrait after transposition


def test_needs_offload_uses_bf16_load_size():
    from video_worker.backends import LOAD_GB, _needs_offload

    assert LOAD_GB["wan2.2-i2v-a14b"] == 70.0 and LOAD_GB["wan2.2-ti2v-5b"] == 17.0
    assert not _needs_offload(LOAD_GB["wan2.2-i2v-a14b"], 96.0)  # 96 GB card: no offload
    assert _needs_offload(LOAD_GB["wan2.2-i2v-a14b"], 80.0)
    assert _needs_offload(LOAD_GB["wan2.2-ti2v-5b"], 16.0)


def test_a14b_load_is_lazy_and_loads_needed_kind(tmp_path):
    b = WanA14BBackend(tmp_path / "i", tmp_path / "t")
    calls = []

    def fake_load(kind):
        calls.append(kind)
        b.pipe, b.kind = _StubPipe(), kind

    b._load_kind = fake_load
    b.load()
    assert b.loaded and calls == []
    outs = b.run("video/text-to-video", T2VParams(prompt="x", duration_s=1, resolution="480p",
                 steps=2, seed=1), [], tmp_path, lambda v: None, lambda: False)
    assert calls == ["t2v"] and outs[0].content_type == "video/mp4"
    b.unload()
    assert b.pipe is None and b.kind is None and not b.loaded


def test_prompt_length_bounds():
    for cls in (I2VParams, T2VParams):
        cls(prompt="x" * 2000)
        for bad in ("", "x" * 2001):
            with pytest.raises(ValidationError):
                cls(prompt=bad)


def test_extreme_aspect_ratio_rejected_before_load(tmp_path):
    from PIL import Image

    b = WanTI2VBackend(tmp_path)
    b.loaded = True
    b.pipe_i2v = _Boom()
    for size in ((400, 100), (100, 401)):
        p = tmp_path / f"{size[0]}x{size[1]}.png"
        Image.new("RGB", size).save(p)
        if size == (400, 100):  # exactly 4:1 is allowed: fails later, on the stub pipeline
            with pytest.raises(AssertionError):
                _run(b, "video/image-to-video", [p], tmp_path)
        else:
            with pytest.raises(ValueError):
                _run(b, "video/image-to-video", [p], tmp_path)
