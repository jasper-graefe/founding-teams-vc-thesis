"""Paths and settings. All input locations come from the environment, never from the code."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"


def _read_env_file() -> dict[str, str]:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return {}
    pairs = (line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
    return {k.strip(): v.strip() for k, v in pairs if not k.strip().startswith("#")}


def setting(name: str, default: str | None = None) -> str:
    value = os.environ.get(name) or _read_env_file().get(name) or default
    if value is None:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def data_dir() -> Path:
    path = Path(setting("TEAMCOMP_DATA_DIR", "synthetic_data"))
    return path if path.is_absolute() else ROOT / path


def is_synthetic() -> bool:
    """Invented data carry a marker file. A folder name alone proves nothing."""
    return (data_dir() / "SYNTHETIC").exists()


def interim_dir() -> Path:
    """Pseudonymized working files. They stay next to the input data, outside this repository."""
    own = data_dir() / "interim"
    # Invented data never share a folder with real working files, whatever .env says.
    path = own if is_synthetic() else Path(setting("TEAMCOMP_INTERIM_DIR", str(own)))
    path.mkdir(parents=True, exist_ok=True)
    return path
