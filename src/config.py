"""Configuration helpers for paths and environment variables."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.json"

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"


def ensure_directories() -> None:
    """Ensure required directories exist."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_openai_api_key() -> str | None:
    """Return the OpenAI API key from the environment if present."""
    return os.environ.get(OPENAI_API_KEY_ENV)
