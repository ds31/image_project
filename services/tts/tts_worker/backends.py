from __future__ import annotations

import gc
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
from genworker.backend import OutputFile
from pydantic import BaseModel, Field, field_validator

SAMPLE_RATE = 24000
VOICE_PREFIX = "v_"
CHUNK_LIMIT = 500  # characters per synthesis call
PAUSE_S = 0.12  # silence glued between chunks

# Speaker names of the Qwen3-TTS CustomVoice models (talker_config.spk_id in their config.json).
PRESET_SPEAKERS = ["serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan"]

LANGUAGES = {
    "ru": "russian", "en": "english", "zh": "chinese", "de": "german", "it": "italian",
    "pt": "portuguese", "es": "spanish", "ja": "japanese", "ko": "korean", "fr": "french",
    "auto": "auto",
}


class SpeechParams(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = Field(json_schema_extra={
        "anyOf": [{"enum": PRESET_SPEAKERS}, {"pattern": "^" + VOICE_PREFIX}]})
    language: str = "ru"
    format: Literal["wav", "mp3"] = "wav"
    ref_text: str | None = None

    @field_validator("voice")
    @classmethod
    def _known_voice(cls, v: str) -> str:
        if v not in PRESET_SPEAKERS and not v.startswith(VOICE_PREFIX):
            raise ValueError("unknown voice")
        return v

    @field_validator("language")
    @classmethod
    def _known_language(cls, v: str) -> str:
        if v not in LANGUAGES:
            raise ValueError("unsupported language")
        return v


APPS: dict[str, type[BaseModel]] = {"tts/speech": SpeechParams}

_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+")


def _hard_split(piece: str, limit: int) -> list[str]:
    out, cur = [], ""
    for word in piece.split():
        while len(word) > limit:  # a single "word" longer than the limit
            if cur:
                out.append(cur)
                cur = ""
            out.append(word[:limit])
            word = word[limit:]
        if cur and len(cur) + 1 + len(word) > limit:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def split_text(text: str, limit: int = CHUNK_LIMIT) -> list[str]:
    """Cut text on sentence boundaries into chunks of at most `limit` characters."""
    pieces: list[str] = []
    for s in _SENTENCE_END.split(text.strip()):
        s = s.strip()
        if not s:
            continue
        pieces += [s] if len(s) <= limit else _hard_split(s, limit)
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1]) + 1 + len(p) <= limit:
            chunks[-1] += " " + p
        else:
            chunks.append(p)
    return chunks


def encode_mp3(wav: np.ndarray, sample_rate: int, out: Path) -> None:
    """Encode a float mono waveform to mp3 with the ffmpeg binary."""
    data = np.clip(np.asarray(wav, dtype="float32"), -1.0, 1.0)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1",
         "-i", "pipe:0", "-codec:a", "libmp3lame", "-q:a", "2", str(out)],
        input=data.tobytes(), capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("mp3 encoding failed")


def _release() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Qwen3TTSBackend:
    service = "tts"

    def __init__(self, base_dir: Path, custom_dir: Path, tokenizer_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.custom_dir = Path(custom_dir)
        # The library loads the 12 Hz speech tokenizer from speech_tokenizer/ inside each model
        # dir (checked in load()); this dir is only kept for the model layout.
        self.tokenizer_dir = Path(tokenizer_dir)
        self.apps = dict(APPS)
        self.loaded = False
        self.base: Any = None
        self.custom: Any = None

    def load(self) -> None:
        for d in (self.base_dir, self.custom_dir):
            if not (d / "speech_tokenizer" / "config.json").is_file():
                raise FileNotFoundError("speech_tokenizer/ is missing in a Qwen3-TTS model dir")
        import torch
        from qwen_tts import Qwen3TTSModel

        kw = dict(device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                  local_files_only=True)
        self.base = Qwen3TTSModel.from_pretrained(str(self.base_dir), **kw)
        self.custom = Qwen3TTSModel.from_pretrained(str(self.custom_dir), **kw)
        supported = self.custom.get_supported_speakers() or []
        if not set(PRESET_SPEAKERS) <= set(supported):
            raise RuntimeError("preset speakers do not match the CustomVoice model")
        self.loaded = True

    def unload(self) -> None:
        self.base = self.custom = None
        self.loaded = False
        _release()

    @staticmethod
    def _check(app: str, params: SpeechParams, inputs: list[Path]) -> None:
        if app not in APPS:
            raise KeyError(app)
        if params.voice.startswith(VOICE_PREFIX):
            if not inputs:
                raise ValueError("a cloned voice needs a sample in inputs[0]")
            if not params.ref_text:
                raise ValueError("a cloned voice needs ref_text")

    def run(self, app, params, inputs, out_dir, progress, cancelled) -> list[OutputFile]:
        self._check(app, params, inputs)
        if not self.loaded:
            self.load()
        language = LANGUAGES[params.language]
        clone = params.voice.startswith(VOICE_PREFIX)
        prompt = None
        if clone:
            prompt = self.base.create_voice_clone_prompt(
                ref_audio=str(inputs[0]), ref_text=params.ref_text)
        chunks = split_text(params.text)
        pause = np.zeros(int(PAUSE_S * SAMPLE_RATE), dtype="float32")
        parts: list[np.ndarray] = []
        for i, chunk in enumerate(chunks):
            if cancelled():
                return []
            if clone:
                wavs, sr = self.base.generate_voice_clone(
                    text=chunk, language=language, voice_clone_prompt=prompt)
            else:
                wavs, sr = self.custom.generate_custom_voice(
                    text=chunk, speaker=params.voice, language=language)
            if sr != SAMPLE_RATE:
                raise RuntimeError("unexpected sample rate")
            if parts:
                parts.append(pause)
            parts.append(np.asarray(wavs[0], dtype="float32").reshape(-1))
            progress((i + 1) / len(chunks))
        audio = np.concatenate(parts)
        path = Path(out_dir) / f"speech.{params.format}"
        if params.format == "mp3":
            encode_mp3(audio, SAMPLE_RATE, path)
            ctype = "audio/mpeg"
        else:
            sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
            ctype = "audio/wav"
        return [OutputFile(path, ctype, {"duration_s": round(len(audio) / SAMPLE_RATE, 3),
                                         "sample_rate": SAMPLE_RATE})]


def build_backend(model: str, models_root: Path):
    root = Path(models_root)
    if model in ("qwen3-tts-0.6b", "qwen3-tts-1.7b"):
        return Qwen3TTSBackend(root / f"{model}-base", root / f"{model}-customvoice",
                               root / "qwen3-tts-tokenizer")
    raise ValueError(f"unknown tts model: {model}")
