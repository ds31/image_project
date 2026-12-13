from __future__ import annotations

import gc
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from genworker.backend import OutputFile
from pydantic import BaseModel, Field

# Approximate GPU footprint of one loaded pipeline in bf16 (the on-disk size_gb in
# models/manifest.yaml is fp32 and about twice as large). Used only for the offload decision.
# ESTIMATES: to be measured on hardware in stage 2.
LOAD_GB = {"wan2.2-ti2v-5b": 17.0, "wan2.2-i2v-a14b": 70.0, "wan2.2-t2v-a14b": 70.0}
MAX_ASPECT = 4.0
OFFLOAD_MARGIN = 1.2
FPS = {"ti2v": 24, "a14b": 16}
_SIZES = {
    ("ti2v", "720p"): (1280, 704),
    ("ti2v", "480p"): (832, 480),
    ("a14b", "720p"): (1280, 720),
    ("a14b", "480p"): (832, 480),
}


class _VideoParams(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    duration_s: float = Field(5.0, ge=1, le=10)
    resolution: Literal["480p", "720p"] = "720p"
    steps: int | None = Field(None, ge=1, le=100)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    guidance: float | None = Field(None, ge=0, le=20)


class I2VParams(_VideoParams):
    pass


class T2VParams(_VideoParams):
    pass


I2V_APP = "video/image-to-video"
T2V_APP = "video/text-to-video"
APPS: dict[str, type[BaseModel]] = {I2V_APP: I2VParams, T2V_APP: T2VParams}


def num_frames(duration_s: float, fps: int) -> int:
    """Nearest 4k+1 to duration_s * fps (the Wan VAE needs 4k+1 frames), at least 5."""
    k = round((duration_s * fps - 1) / 4)
    return max(k, 1) * 4 + 1


def frame_size(resolution: str, family: Literal["ti2v", "a14b"], portrait: bool) -> tuple[int, int]:
    """(width, height) of the video frame."""
    w, h = _SIZES[(family, resolution)]
    return (h, w) if portrait else (w, h)


def write_mp4(frames: list[Any], path: Path, fps: int) -> None:
    """H.264 / yuv420p mp4 through imageio-ffmpeg (bundled ffmpeg, no system binary needed)."""
    import imageio
    import numpy as np

    with imageio.get_writer(
        str(path), format="FFMPEG", fps=fps, codec="libx264", pixelformat="yuv420p",
        quality=8, macro_block_size=1, ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart"],
    ) as writer:
        for f in frames:
            writer.append_data(np.asarray(f))


def _free_vram_gb() -> float:
    import torch

    return torch.cuda.mem_get_info()[0] / 1024**3


def _needs_offload(load_gb: float, free_gb: float) -> bool:
    return free_gb < load_gb * OFFLOAD_MARGIN


def _place(pipes: Any, load_gb: float) -> Any:
    """Whole pipeline(s) on the GPU if they fit with margin, otherwise model CPU offload.

    `pipes` may be one pipeline or several that share modules; every one gets offload hooks so
    that each frees the GPU after its own run.
    """
    group = pipes if isinstance(pipes, (list, tuple)) else [pipes]
    offload = _needs_offload(load_gb, _free_vram_gb())
    for pipe in group:
        if offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    return pipes


def _release() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _step_hooks(progress: Callable[[float], None], cancelled: Callable[[], bool], total: int):
    def on_step(pipe, i, t, kwargs):
        progress(min((i + 1) / total, 1.0))
        if cancelled():
            pipe._interrupt = True
        return kwargs

    return on_step


def _share_pipe(cls: Any, pipe: Any, dtype: Any) -> Any:
    """cls.from_pipe(pipe) without changing the dtype of the shared modules.

    diffusers 0.43 casts the new pipeline (and so the shared modules) to float32 unless told
    otherwise; pass the working dtype and put back any module whose dtype still changed
    (the VAE is kept in float32 on purpose).
    """
    import torch

    def dtype_of(m: Any) -> Any:
        return next(m.parameters()).dtype

    before = {k: dtype_of(v) for k, v in pipe.components.items()
              if isinstance(v, torch.nn.Module) and next(v.parameters(), None) is not None}
    new = cls.from_pipe(pipe, torch_dtype=dtype)
    for k, d in before.items():
        m = pipe.components[k]
        if dtype_of(m) != d:
            m.to(dtype=d)
    return new


def _open_image(path: Path) -> Any:
    from PIL import Image

    from PIL import ImageOps

    with Image.open(path) as im:
        # phone photos carry the rotation in EXIF; orientation and crop must see the upright image
        return ImageOps.exif_transpose(im).convert("RGB")


def _check_aspect(im: Any) -> None:
    if max(im.width, im.height) > MAX_ASPECT * min(im.width, im.height):
        raise ValueError("input image aspect ratio is above 4:1")


def _fit_cover(im: Any, width: int, height: int) -> Any:
    """Scale keeping proportions, then center-crop to exactly width x height."""
    from PIL import Image

    scale = max(width / im.width, height / im.height)
    nw, nh = max(round(im.width * scale), width), max(round(im.height * scale), height)
    im = im.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - width) // 2, (nh - height) // 2
    return im.crop((left, top, left + width, top + height))


class _BaseBackend:
    service = "video"
    family: Literal["ti2v", "a14b"]

    def __init__(self) -> None:
        self.apps = dict(APPS)
        self.loaded = False

    @staticmethod
    def _check(app: str, inputs: list[Path]) -> None:
        if app not in APPS:
            raise KeyError(app)
        if app == I2V_APP and len(inputs) != 1:
            raise ValueError("video/image-to-video takes exactly 1 input image")
        if app == T2V_APP and inputs:
            raise ValueError("video/text-to-video takes no input images")

    def _pipe_for(self, app: str) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def _defaults(self, app: str) -> tuple[int, float, float | None]:
        """(steps, guidance_scale, guidance_scale_2)"""
        raise NotImplementedError

    def run(self, app, params, inputs, out_dir, progress, cancelled) -> list[OutputFile]:
        self._check(app, inputs)
        fps = FPS[self.family]
        frames_n = num_frames(params.duration_s, fps)
        image = None
        portrait = False
        if app == I2V_APP:
            image = _open_image(inputs[0])
            _check_aspect(image)
            portrait = image.height > image.width
        width, height = frame_size(params.resolution, self.family, portrait)
        steps, guidance, guidance_2 = self._defaults(app)
        steps = params.steps or steps
        if params.guidance is not None:
            guidance, guidance_2 = params.guidance, (None if guidance_2 is None else params.guidance)
        seed = params.seed if params.seed is not None else random.randrange(2**32)
        pipe = self._pipe_for(app)
        import torch

        kw: dict[str, Any] = dict(
            prompt=params.prompt, height=height, width=width, num_frames=frames_n,
            num_inference_steps=steps, guidance_scale=guidance,
            generator=torch.Generator("cpu").manual_seed(seed),
            callback_on_step_end=_step_hooks(progress, cancelled, steps),
        )
        if guidance_2 is not None:
            kw["guidance_scale_2"] = guidance_2
        if image is not None:
            kw["image"] = _fit_cover(image, width, height)
        pipe._interrupt = False
        frames = pipe(**kw, output_type="np").frames[0]
        if cancelled():
            return []
        path = Path(out_dir) / "video.mp4"
        write_mp4([(f * 255).clip(0, 255).astype("uint8") for f in frames], path, fps)
        return [OutputFile(path, "video/mp4", {
            "seed": seed, "width": width, "height": height, "fps": fps,
            "num_frames": frames_n, "duration_s": frames_n / fps,
        })]


class WanTI2VBackend(_BaseBackend):
    """Wan2.2-TI2V-5B: one set of components, WanPipeline for text and
    WanImageToVideoPipeline (from_pipe) for a photo."""

    family = "ti2v"
    DEFAULT_STEPS = 50
    DEFAULT_GUIDANCE = 5.0

    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.pipe_t2v: Any = None
        self.pipe_i2v: Any = None

    def load(self) -> None:
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

        vae = AutoencoderKLWan.from_pretrained(
            str(self.model_dir), subfolder="vae", torch_dtype=torch.float32, local_files_only=True
        )
        pipe = WanPipeline.from_pretrained(
            str(self.model_dir), vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
        )
        # same modules, no second copy of the weights; built before placement so both
        # pipelines get offload hooks
        i2v = _share_pipe(WanImageToVideoPipeline, pipe, torch.bfloat16)
        self.pipe_t2v, self.pipe_i2v = _place([pipe, i2v], LOAD_GB["wan2.2-ti2v-5b"])
        self.loaded = True

    def unload(self) -> None:
        self.pipe_t2v = self.pipe_i2v = None
        self.loaded = False
        _release()

    def _pipe_for(self, app: str) -> Any:
        if not self.loaded:
            self.load()
        return self.pipe_i2v if app == I2V_APP else self.pipe_t2v

    def _defaults(self, app: str):
        return self.DEFAULT_STEPS, self.DEFAULT_GUIDANCE, None


class WanA14BBackend(_BaseBackend):
    """Wan2.2 A14B: one pipeline resident (transformer + transformer_2, switched by the
    repo's boundary_ratio), the other loaded on demand."""

    family = "a14b"
    DEFAULT_STEPS = 40

    def __init__(self, i2v_dir: Path, t2v_dir: Path) -> None:
        super().__init__()
        self.i2v_dir = Path(i2v_dir)
        self.t2v_dir = Path(t2v_dir)
        self.pipe: Any = None
        self.kind: str | None = None  # "i2v" | "t2v": the pipeline currently held

    def _load_kind(self, kind: str) -> None:
        import torch
        from diffusers import AutoencoderKLWan

        if self.kind == kind:
            return
        self.pipe = None
        self.kind = None
        _release()
        if kind == "i2v":
            from diffusers import WanImageToVideoPipeline as Pipe

            path, key = self.i2v_dir, "wan2.2-i2v-a14b"
        else:
            from diffusers import WanPipeline as Pipe

            path, key = self.t2v_dir, "wan2.2-t2v-a14b"
        vae = AutoencoderKLWan.from_pretrained(
            str(path), subfolder="vae", torch_dtype=torch.float32, local_files_only=True
        )
        pipe = Pipe.from_pretrained(
            str(path), vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
        )
        self.pipe = _place(pipe, LOAD_GB[key])
        self.kind = kind

    def load(self) -> None:
        # lazy: _pipe_for loads the pipeline the app needs, so a cold text-to-video job
        # never reads the I2V weights first
        self.loaded = True

    def unload(self) -> None:
        self.pipe = None
        self.kind = None
        self.loaded = False
        _release()

    def _pipe_for(self, app: str) -> Any:
        self._load_kind("i2v" if app == I2V_APP else "t2v")
        self.loaded = True
        return self.pipe

    def _defaults(self, app: str):
        # (steps, guidance for the high-noise expert, guidance for the low-noise expert)
        return (self.DEFAULT_STEPS, 3.5, 3.5) if app == I2V_APP else (self.DEFAULT_STEPS, 4.0, 3.0)


def build_backend(model: str, models_root: Path):
    root = Path(models_root)
    if model == "wan2.2-ti2v-5b":
        return WanTI2VBackend(root / "wan2.2-ti2v-5b")
    if model == "wan2.2-a14b":
        return WanA14BBackend(root / "wan2.2-i2v-a14b", root / "wan2.2-t2v-a14b")
    raise ValueError(f"unknown video model: {model}")
