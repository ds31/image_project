import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from tts_worker.backends import (
    PRESET_SPEAKERS,
    Qwen3TTSBackend,
    SpeechParams,
    build_backend,
    encode_mp3,
    split_text,
)

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/mnt/data/image_project_models"))


def test_text_split_keeps_sentences():
    sents = [chr(ord("а") + i) * 399 + "." for i in range(3)]
    assert all(len(s) >= 390 for s in sents)
    chunks = split_text(" ".join(sents))
    assert chunks == sents


def test_text_split_long_sentence_is_cut_below_limit():
    chunks = split_text(" ".join(["слово"] * 400), limit=500)
    assert len(chunks) > 1 and all(len(c) <= 500 for c in chunks)
    assert " ".join(chunks).split() == ["слово"] * 400


def test_clone_requires_sample_and_ref_text(tmp_path):
    b = Qwen3TTSBackend(Path("/x/base"), Path("/x/custom"), Path("/x/tok"))
    run = lambda params, inputs: b.run(  # noqa: E731
        "tts/speech", params, inputs, tmp_path, lambda v: None, lambda: False)
    with pytest.raises(ValueError):
        run(SpeechParams(text="Привет.", voice="v_x", ref_text="текст"), [])
    with pytest.raises(ValueError):
        run(SpeechParams(text="Привет.", voice="v_x"), [tmp_path / "s.wav"])


def test_params_and_schema():
    with pytest.raises(ValidationError):
        SpeechParams(text="", voice="serena")
    with pytest.raises(ValidationError):
        SpeechParams(text="x" * 5001, voice="serena")
    with pytest.raises(ValidationError):
        SpeechParams(text="x", voice="nobody")
    with pytest.raises(ValidationError):
        SpeechParams(text="x", voice="serena", format="ogg")
    p = SpeechParams(text="x", voice="v_ab12")
    assert p.language == "ru" and p.format == "wav" and p.ref_text is None
    prop = SpeechParams.model_json_schema()["properties"]["voice"]
    enums = [n for n in prop["anyOf"] if "enum" in n][0]["enum"]
    assert enums == PRESET_SPEAKERS and "serena" in enums
    assert {"pattern": "^v_"} in prop["anyOf"]
    from jsonschema import Draft202012Validator
    v = Draft202012Validator(SpeechParams.model_json_schema())
    for ok in ("serena", "v_0123abcd"):
        assert not list(v.iter_errors({"text": "x", "voice": ok, "ref_text": "t"}))
    assert list(v.iter_errors({"text": "x", "voice": "nobody"}))


def test_presets_match_customvoice_config():
    cfg = MODELS_ROOT / "qwen3-tts-0.6b-customvoice" / "config.json"
    if not cfg.is_file():
        pytest.skip("customvoice config not found")
    spk = json.loads(cfg.read_text())["talker_config"]["spk_id"]
    assert sorted(spk) == sorted(PRESET_SPEAKERS)


def test_build_backend_by_profile_name(tmp_path):
    for size in ("0.6b", "1.7b"):
        b = build_backend(f"qwen3-tts-{size}", tmp_path)
        assert isinstance(b, Qwen3TTSBackend)
        assert b.base_dir == tmp_path / f"qwen3-tts-{size}-base"
        assert b.custom_dir == tmp_path / f"qwen3-tts-{size}-customvoice"
        assert b.tokenizer_dir == tmp_path / "qwen3-tts-tokenizer"
        assert b.service == "tts" and not b.loaded and set(b.apps) == {"tts/speech"}
    with pytest.raises(ValueError):
        build_backend("nope", tmp_path)


def test_unknown_app_raises(tmp_path):
    b = build_backend("qwen3-tts-0.6b", tmp_path)
    with pytest.raises(KeyError):
        b.run("tts/zzz", SpeechParams(text="x", voice="serena"), [], tmp_path,
              lambda v: None, lambda: False)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed on host")
def test_mp3_encoding(tmp_path):
    sr = 24000
    t = np.arange(sr) / sr
    wav = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    out = tmp_path / "o.mp3"
    encode_mp3(wav, sr, out)
    assert out.stat().st_size > 0
    assert abs(sf.info(str(out)).duration - 1.0) <= 0.05


def test_load_requires_speech_tokenizer_dir(tmp_path):
    for n in ("base", "custom"):
        (tmp_path / n).mkdir()
    b = Qwen3TTSBackend(tmp_path / "base", tmp_path / "custom", tmp_path / "tok")
    with pytest.raises(FileNotFoundError, match="speech_tokenizer"):
        b.load()
    assert not b.loaded
