"""CPU stand-ins for the image, video and tts workers: same app names and param schemas, fake output.

Used only by compose.fake.yaml to run the offline e2e on a host without GPU.
FAKE_SERVICE=image|video|tts picks which worker to imitate.
"""
from __future__ import annotations

import io
import math
import os
import struct
import zlib
from collections.abc import Callable
from pathlib import Path

import soundfile as sf
import uvicorn
from genworker.backend import OutputFile
from genworker.server import make_worker_app
from image_worker.backends import APPS as IMAGE_APPS
from pydantic import BaseModel
from video_worker.backends import APPS as VIDEO_APPS
from video_worker.backends import I2V_APP
from tts_worker.backends import APPS as TTS_APPS
from tts_worker.backends import SAMPLE_RATE


# 64x64 grey, 0.2 s, H.264: a real, playable mp4 (ftyp box first)
TINY_MP4 = Path(__file__).with_name("tiny.mp4")


def _png(width: int, height: int) -> bytes:
    """A flat grey PNG (stdlib only)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    raw = b"".join(b"\x00" + b"\x80" * (width * 3) for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _wav(seconds: float = 1.0) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    samples = [0.2 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE) for i in range(n)]
    buf = io.BytesIO()
    sf.write(buf, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class FakeWorker:
    def __init__(self, service: str):
        self.service = service
        self.apps: dict[str, type[BaseModel]] = dict(
            {"image": IMAGE_APPS, "video": VIDEO_APPS, "tts": TTS_APPS}[service])
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def run(self, app: str, params: BaseModel, inputs: list[Path], out_dir: Path,
            progress: Callable[[float], None], cancelled: Callable[[], bool]) -> list[OutputFile]:
        if app == "tts/speech":
            out = out_dir / "speech.wav"
            out.write_bytes(_wav())
            return [OutputFile(out, "audio/wav", {"sample_rate": SAMPLE_RATE})]
        if app in VIDEO_APPS:
            if (app == I2V_APP) != (len(inputs) == 1):
                raise ValueError("video/image-to-video needs exactly 1 image, text-to-video none")
            out = out_dir / "video.mp4"
            out.write_bytes(TINY_MP4.read_bytes())
            return [OutputFile(out, "video/mp4", {"fps": 5, "duration_s": 0.2})]
        if app == "image/edit" and not inputs:
            raise ValueError("image/edit needs input images")
        w = getattr(params, "width", 256)
        h = getattr(params, "height", 256)
        count = getattr(params, "num_images", 1)
        outs = []
        for i in range(count):
            out = out_dir / f"image_{i}.png"
            out.write_bytes(_png(min(w, 256), min(h, 256)))
            outs.append(OutputFile(out, "image/png", {"width": w, "height": h}))
        return outs


def create_app():
    return make_worker_app(FakeWorker(os.environ["FAKE_SERVICE"]),
                           Path(os.environ.get("DATA_DIR", "/data")))


def main() -> None:
    uvicorn.run(create_app(), host="0.0.0.0", port=8000, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
