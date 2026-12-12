"""Загрузка весов из манифеста: python tools/fetch_models.py --profile dev --dest /models"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
SHA_FILE = ".sha256"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def expand(manifest: dict, names: list[str]) -> list[str]:
    """Раскрывает составные записи в загружаемые компоненты (без дублей, порядок сохранён)."""
    models = manifest["models"]
    out: list[str] = []
    for name in names:
        if name not in models:
            raise KeyError(f"unknown model: {name}")
        for n in models[name].get("components", [name]):
            if n not in out:
                out.append(n)
    return out


def _digest(model_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(model_dir.rglob("*")):
        rel = p.relative_to(model_dir)
        if not p.is_file() or p.name == SHA_FILE or rel.parts[0] == ".cache":
            continue
        h.update(rel.as_posix().encode() + b"\0")
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def fetch(manifest: dict, names: list[str], dest: Path) -> None:
    dest = Path(dest)
    for name in expand(manifest, names):
        m = manifest["models"][name]
        local = dest / name
        snapshot_download(
            repo_id=m["repo"],
            revision=m["revision"],
            local_dir=local,
            allow_patterns=m["files"],
        )
        (local / SHA_FILE).write_text(_digest(local) + "\n")


def verify(dest: Path, name: str) -> bool:
    local = Path(dest) / name
    sha = local / SHA_FILE
    if not sha.is_file():
        return False
    return sha.read_text().strip() == _digest(local)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--services", help="через запятую, например llm,image")
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=ROOT / "models" / "manifest.yaml")
    ap.add_argument("--profiles", type=Path, default=ROOT / "config" / "profiles.yaml")
    a = ap.parse_args()

    manifest = load_yaml(a.manifest)
    profile = load_yaml(a.profiles)["profiles"][a.profile]
    wanted = a.services.split(",") if a.services else list(profile)
    missing = [s for s in wanted if s not in profile]
    if missing:
        ap.error(f"services not in profile {a.profile}: {','.join(missing)}")
    names = expand(manifest, [profile[s]["model"] for s in wanted])
    fetch(manifest, names, a.dest)
    ok = True
    for n in names:
        res = verify(a.dest, n)
        ok &= res
        print(f"verify {n}: {res}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
