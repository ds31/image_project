from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICES = ("llm", "image", "video", "tts")


def _default_worker_urls() -> dict[str, str]:
    return {s: f"http://{s}:8000" for s in SERVICES}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(populate_by_name=True)

    data_dir: Path = Path("/data")
    config_path: Path = Path("/config/profiles.yaml")
    hw_profile: str = ""
    compose_profiles: str = Field(
        default="", validation_alias=AliasChoices("COMPOSE_PROFILES", "compose_profiles")
    )
    admin_key: str = Field(min_length=32)
    retention_hours: int = 24
    max_upload_mb: int = 50
    poll_grace_s: float = 300.0  # how long a worker may stay unreachable mid-job
    webhook_allowlist: list[str] = []
    worker_urls: dict[str, str] = Field(default_factory=_default_worker_urls)
