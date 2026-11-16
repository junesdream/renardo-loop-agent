"""Shared test setup."""

from __future__ import annotations

from pathlib import Path

import pytest

from renardo_loop_agent.memory.db import DB_ENV_VAR


@pytest.fixture(autouse=True)
def memory_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own memory DB, never data/memory/ in the repo."""
    path = tmp_path / "memory" / "checkpoints.sqlite"
    monkeypatch.setenv(DB_ENV_VAR, str(path))
    return path
