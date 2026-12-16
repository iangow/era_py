"""Resolve settings for the calling project without changing os.environ."""

from __future__ import annotations

import os
from collections import ChainMap
from pathlib import Path

from dotenv import dotenv_values, find_dotenv


def project_values() -> dict[str, str]:
    disabled = os.getenv("PYTHON_DOTENV_DISABLED", "").strip().lower()
    if disabled in {"1", "true", "yes", "on", "t", "y"}:
        return {}
    path = find_dotenv(usecwd=True)
    if not path:
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def settings() -> ChainMap[str, str]:
    # As in db2pq, recheck the nearest file on every call. A notebook may
    # change directories or edit .env during a session.
    return ChainMap(project_values(), os.environ)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    return Path(data_dir or settings()["DATA_DIR"]).expanduser()
