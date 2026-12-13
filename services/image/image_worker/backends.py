from __future__ import annotations

import gc
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from genworker.backend import OutputFile
from pydantic import BaseModel, Field, field_validator

# size_gb of the manifest entries (models/manifest.yaml); used only for the offload decision.
SIZE_GB = {"flux2-klein-4b": 16.0, "qwen-image-2512": 57.7, "qwen-image-edit-2511": 57.7}
OFFLOAD_MARGIN = 1.2


class GenerateParams(BaseModel):
    prompt: str
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    steps: int | None = Field(None, ge=1, le=100)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    num_images: int = Field(1, ge=1, le=4)

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_16(cls, v: int) -> int:
        if v % 16:
            raise ValueError("must be a multiple of 16")
        return v


class EditParams(BaseModel):
    prompt: str
    steps: int | None = Field(None, ge=1, le=100)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)


APPS: dict[str, type[BaseModel]] = {"image/generate": GenerateParams, "image/edit": EditParams}


class _Cancelled(Exception):
    pass


def _free_vram_gb() -> float:
    import torch

    return torch.cuda.mem_get_info()[0] / 1024**3


def _place(pipe: Any, size_gb: float) -> Any:
    """Whole pipeline on the GPU if it fits with margin, otherwise model CPU offload."""
    if _free_vram_gb() < size_gb * OFFLOAD_MARGIN:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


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


def _open_inputs(inputs: list[Path]) -> list[Any]:
    from PIL import Image

    imgs = []
    for p in inputs:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB"))
    return imgs


class _BaseBackend:
    service = "image"

    def __init__(self) -> None:
        self.apps = dict(APPS)
        self.loaded = False

    @staticmethod
    def _check(app: str, inputs: list[Path]) -> None:
        if app not in APPS:
            raise KeyError(app)
        if app == "image/edit" and not 1 <= len(inputs) <= 3:
            raise ValueError("image/edit takes 1 to 3 input images")

    @staticmethod
    def _save(images: list[Any], seed: int, out_dir: Path) -> list[OutputFile]:
        outs = []
        for i, im in enumerate(images):
            path = Path(out_dir) / f"out_{i}.png"
            im.save(path, format="PNG")
            outs.append(OutputFile(path, "image/png",
                                   {"seed": seed, "width": im.width, "height": im.height}))
        return outs

    @staticmethod
    def _generator(seed: int):
        import torch

        return torch.Generator("cpu").manual_seed(seed)


class FluxKleinBackend(_BaseBackend):
    DEFAULT_STEPS = 4

    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.pipe: Any = None

    def load(self) -> None:
        import torch
        from diffusers import Flux2KleinPipeline

        pipe = Flux2KleinPipeline.from_pretrained(
            str(self.model_dir), torch_dtype=torch.bfloat16, local_files_only=True
        )
        self.pipe = _place(pipe, SIZE_GB["flux2-klein-4b"])
        self.loaded = True

    def unload(self) -> None:
        self.pipe = None
        self.loaded = False
        _release()

    def run(self, app, params, inputs, out_dir, progress, cancelled) -> list[OutputFile]:
        self._check(app, inputs)
        if not self.loaded:
            self.load()
        steps = params.steps or self.DEFAULT_STEPS
        seed = params.seed if params.seed is not None else random.randrange(2**32)
        kw: dict[str, Any] = dict(
            prompt=params.prompt,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=self._generator(seed),
            callback_on_step_end=_step_hooks(progress, cancelled, steps),
        )
        if app == "image/generate":
            kw.update(height=params.height, width=params.width,
                      num_images_per_prompt=params.num_images)
        else:
            kw["image"] = _open_inputs(inputs)
        self.pipe._interrupt = False
        images = self.pipe(**kw).images
        if cancelled():
            return []
        return self._save(images, seed, out_dir)


class QwenImageBackend(_BaseBackend):
    GEN_STEPS = 30
    EDIT_STEPS = 40

    def __init__(self, gen_dir: Path, edit_dir: Path) -> None:
        super().__init__()
        self.gen_dir = Path(gen_dir)
        self.edit_dir = Path(edit_dir)
        self.pipe: Any = None
        self.kind: str | None = None  # "gen" | "edit": the pipeline currently held

    def _load_kind(self, kind: str) -> None:
        import torch

        if self.kind == kind:
            return
        self.pipe = None
        self.kind = None
        _release()
        if kind == "gen":
            from diffusers import QwenImagePipeline as Pipe

            path, key = self.gen_dir, "qwen-image-2512"
        else:
            from diffusers import QwenImageEditPlusPipeline as Pipe

            path, key = self.edit_dir, "qwen-image-edit-2511"
        pipe = Pipe.from_pretrained(str(path), torch_dtype=torch.bfloat16, local_files_only=True)
        self.pipe = _place(pipe, SIZE_GB[key])
        self.kind = kind

    def load(self) -> None:
        self._load_kind("gen")
        self.loaded = True

    def unload(self) -> None:
        self.pipe = None
        self.kind = None
        self.loaded = False
        _release()

    def run(self, app, params, inputs, out_dir, progress, cancelled) -> list[OutputFile]:
        self._check(app, inputs)
        seed = params.seed if params.seed is not None else random.randrange(2**32)
        if app == "image/generate":
            self._load_kind("gen")
            steps = params.steps or self.GEN_STEPS
            kw: dict[str, Any] = dict(
                prompt=params.prompt, negative_prompt=" ", true_cfg_scale=4.0,
                height=params.height, width=params.width,
                num_images_per_prompt=params.num_images,
            )
        else:
            self._load_kind("edit")
            steps = params.steps or self.EDIT_STEPS
            kw = dict(prompt=params.prompt, image=_open_inputs(inputs), negative_prompt=" ",
                      true_cfg_scale=4.0, guidance_scale=1.0)
        self.loaded = True
        self.pipe._interrupt = False
        images = self.pipe(
            num_inference_steps=steps, generator=self._generator(seed),
            callback_on_step_end=_step_hooks(progress, cancelled, steps), **kw,
        ).images
        if cancelled():
            return []
        return self._save(images, seed, out_dir)


def build_backend(model: str, models_root: Path):
    root = Path(models_root)
    if model == "flux2-klein-4b":
        return FluxKleinBackend(root / "flux2-klein-4b")
    if model == "qwen-image":
        return QwenImageBackend(root / "qwen-image-2512", root / "qwen-image-edit-2511")
    raise ValueError(f"unknown image model: {model}")
