from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ServiceCfg:
    model: str
    gpu: int
    resident: bool


def load_profile(path: Path, hw_profile: str, service: str) -> ServiceCfg:
    data = yaml.safe_load(Path(path).read_text()) or {}
    profiles = data.get("profiles", {})
    if hw_profile not in profiles:
        raise KeyError(f"unknown hardware profile: {hw_profile}")
    services = profiles[hw_profile] or {}
    if service not in services:
        raise KeyError(f"service {service} not in profile {hw_profile}")
    c = services[service]
    return ServiceCfg(model=str(c["model"]), gpu=int(c["gpu"]), resident=bool(c["resident"]))


def apply_gpu(cfg: ServiceCfg) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
